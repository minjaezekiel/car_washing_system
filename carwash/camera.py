"""Frame capture.

Handles the "connect to any camera available on site" part of the brief: a USB or
built-in camera by index, a CCTV stream by RTSP/HTTP URL, or a video file (which is what
makes the whole system demonstrable and testable without hardware).

Two defects from the original are fixed here.

**The busy-wait.** The old capture thread did
``if not queue.full(): queue.put(frame)`` against a ``maxsize=1`` queue. With a slow
consumer the queue was always full, so the loop span at full speed reading and
discarding, pinning a core — and because a full queue *blocks the newest* frame, the
consumer was served whichever stale frame won the race. Here a single slot holds the
latest frame under a lock: a new frame always replaces the old one, the consumer always
gets the freshest, and the producer is paced by the camera itself.

**The fallback.** The old code, on failing to open index 0, looped ``range(3)`` starting
again at 0, re-applied no settings to whatever it found, and on total failure returned
from the thread leaving ``is_running`` true. Here a failed open is a state the object
reports, with bounded exponential-backoff reconnection, which is what an RTSP stream on
site actually needs.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import CameraSettings
from .models import utcnow

log = logging.getLogger(__name__)

__all__ = ["CameraSource", "FrameGrabber", "Frame", "CameraError", "SourceKind"]


class CameraError(RuntimeError):
    """Raised when a camera source cannot be opened at all."""


class SourceKind:
    DEVICE = "device"
    STREAM = "stream"
    FILE = "file"


@dataclass(frozen=True, slots=True)
class Frame:
    """One captured frame and what is known about it."""

    image: np.ndarray
    index: int
    timestamp: datetime

    @property
    def size(self) -> tuple[int, int]:
        return (self.image.shape[1], self.image.shape[0])


@dataclass(frozen=True, slots=True)
class CameraSource:
    """A resolved camera specification."""

    spec: str
    kind: str
    name: str = "Camera"

    @property
    def opencv_target(self) -> int | str:
        return int(self.spec) if self.kind == SourceKind.DEVICE else self.spec

    @property
    def is_live(self) -> bool:
        """Live sources pace themselves; files must be paced by us."""
        return self.kind in (SourceKind.DEVICE, SourceKind.STREAM)

    @classmethod
    def parse(cls, spec: str, name: str = "Camera") -> CameraSource:
        """Classify a source string.

        A bare integer is a device index, a URL is a stream, anything else is a file
        path — and a path that does not exist is rejected here rather than becoming a
        mysterious "could not open camera" later.
        """
        text = str(spec).strip()
        if text.isdigit() or (text.startswith("-") and text[1:].isdigit()):
            return cls(text, SourceKind.DEVICE, name)
        lowered = text.lower()
        if "://" in lowered:
            return cls(text, SourceKind.STREAM, name)
        path = Path(text).expanduser()
        if not path.exists():
            raise CameraError(
                f"camera source {spec!r} is not a device index, not a URL, and does "
                f"not exist as a file"
            )
        return cls(str(path), SourceKind.FILE, name)


@dataclass
class CaptureStats:
    """Observable health of a capture, for the status panel and the doctor check."""

    frames: int = 0
    dropped: int = 0
    reconnects: int = 0
    failures: int = 0
    opened_at: datetime | None = None
    last_frame_at: datetime | None = None
    fps: float = 0.0
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frames": self.frames, "dropped": self.dropped,
            "reconnects": self.reconnects, "failures": self.failures,
            "fps": round(self.fps, 1),
            "opened_at": self.opened_at.isoformat() if self.opened_at else None,
            "last_frame_at": (self.last_frame_at.isoformat()
                              if self.last_frame_at else None),
            "error": self.error, **self.extra,
        }


def _configure_ffmpeg_for_rtsp(transport: str) -> None:
    """Ask OpenCV's FFmpeg backend to use TCP for RTSP.

    UDP is FFmpeg's default and it loses packets under load, producing torn and smeared
    frames that a detector reads as motion. This must be set before the capture is
    constructed, since FFmpeg reads it at open time.
    """
    if transport:
        existing = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS", "")
        option = f"rtsp_transport;{transport}"
        if option not in existing:
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                f"{existing}|{option}" if existing else option)


class FrameGrabber:
    """Reads frames from a source in a background thread, newest-frame-wins.

    Use as a context manager, or call :meth:`start` and :meth:`stop`.
    """

    def __init__(self, settings: CameraSettings) -> None:
        self.settings = settings
        self.source = CameraSource.parse(settings.source, settings.name)
        self.stats = CaptureStats()

        self._capture: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest: Frame | None = None
        self._new_frame = threading.Event()
        self._frame_index = 0
        self._file_fps = 0.0
        self._fps_window: list[float] = []

    # -- lifecycle ------------------------------------------------------------
    def start(self) -> FrameGrabber:
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name=f"grabber-{self.source.name}", daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self._new_frame.set()
        thread, self._thread = self._thread, None
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        self._release()

    def __enter__(self) -> FrameGrabber:
        return self.start()

    def __exit__(self, *exc_info: object) -> None:
        self.stop()

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def is_open(self) -> bool:
        return self._capture is not None and self._capture.isOpened()

    # -- reading ------------------------------------------------------------
    def latest(self) -> Frame | None:
        """The most recent frame, or ``None`` if none has arrived yet.

        Does not block and does not consume: calling twice returns the same frame.
        """
        with self._lock:
            return self._latest

    def wait_for_frame(self, timeout: float = 5.0) -> Frame | None:
        """Block until a frame newer than the last observed one arrives."""
        if self._new_frame.wait(timeout=timeout):
            self._new_frame.clear()
            return self.latest()
        return None

    # -- the capture thread ------------------------------------------------------
    def _open(self) -> bool:
        self._release()
        if self.source.kind == SourceKind.STREAM:
            _configure_ffmpeg_for_rtsp(self.settings.rtsp_transport)

        capture = cv2.VideoCapture(self.source.opencv_target)
        if not capture.isOpened():
            capture.release()
            self.stats.error = f"could not open {self.source.spec!r}"
            return False

        if self.source.kind == SourceKind.DEVICE:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.height)
        if self.source.kind in (SourceKind.DEVICE, SourceKind.STREAM):
            # Keep the driver's queue short so we read live frames, not a backlog.
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if self.source.kind == SourceKind.FILE:
            self._file_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)

        self._capture = capture
        self.stats.opened_at = utcnow()
        self.stats.error = None
        self.stats.extra["source"] = self.source.spec
        self.stats.extra["kind"] = self.source.kind
        self.stats.extra["resolution"] = (
            f"{int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
            f"{int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
        log.info("Opened %s source %s (%s)", self.source.kind, self.source.spec,
                 self.stats.extra["resolution"])
        return True

    def _release(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def _publish(self, image: np.ndarray) -> None:
        self._frame_index += 1
        now = utcnow()
        frame = Frame(image=image, index=self._frame_index, timestamp=now)
        with self._lock:
            if self._latest is not None:
                # The previous frame was never consumed. That is normal and intended:
                # we would rather drop a stale frame than process one.
                self.stats.dropped += 1
            self._latest = frame
        self.stats.frames += 1
        self.stats.last_frame_at = now
        self._update_fps(now.timestamp())
        self._new_frame.set()

    def _update_fps(self, timestamp: float) -> None:
        self._fps_window.append(timestamp)
        if len(self._fps_window) > 30:
            self._fps_window.pop(0)
        span = self._fps_window[-1] - self._fps_window[0]
        if len(self._fps_window) > 1 and span > 0:
            self.stats.fps = (len(self._fps_window) - 1) / span

    def _run(self) -> None:
        delay = self.settings.reconnect_delay_s
        frame_interval = 0.0
        next_frame_at = time.monotonic()

        while not self._stop.is_set():
            if not self.is_open:
                if not self._open():
                    self.stats.failures += 1
                    log.warning("Camera %s unavailable (%s); retrying in %.0fs",
                                self.source.spec, self.stats.error, delay)
                    if self._stop.wait(delay):
                        break
                    # Exponential backoff: a camera that is unplugged should not be
                    # hammered, and a transient network blip should recover quickly.
                    delay = min(delay * 2, self.settings.reconnect_max_delay_s)
                    continue
                delay = self.settings.reconnect_delay_s
                if (self.source.kind == SourceKind.FILE
                        and self.settings.realtime_file_playback
                        and self._file_fps > 0):
                    frame_interval = 1.0 / self._file_fps
                next_frame_at = time.monotonic()

            assert self._capture is not None
            ok, image = self._capture.read()

            if not ok or image is None:
                if self.source.kind == SourceKind.FILE:
                    log.info("Reached the end of %s", self.source.spec)
                    self.stats.error = "end of file"
                    break
                log.warning("Lost frames from %s; reconnecting", self.source.spec)
                self.stats.reconnects += 1
                self._release()
                if self._stop.wait(self.settings.reconnect_delay_s):
                    break
                continue

            self._publish(image)

            if frame_interval > 0:
                # Pace file playback to its real frame rate. Without this a video file
                # is consumed as fast as the disk allows, so a 2-minute clip finishes in
                # seconds and every dwell-time measurement is meaningless.
                next_frame_at += frame_interval
                sleep_for = next_frame_at - time.monotonic()
                if sleep_for > 0:
                    if self._stop.wait(sleep_for):
                        break
                else:
                    next_frame_at = time.monotonic()

        self._release()
        log.debug("Capture thread for %s stopped", self.source.spec)


def probe_sources(max_index: int = 5) -> list[dict[str, Any]]:
    """Find usable local camera indices, for the GUI's camera picker.

    Opening a device is the only reliable way to know it exists, so this is slow and is
    only ever run on demand from the settings panel, never on a hot path.
    """
    found: list[dict[str, Any]] = []
    for index in range(max_index):
        capture = cv2.VideoCapture(index)
        try:
            if capture.isOpened():
                ok, frame = capture.read()
                if ok and frame is not None:
                    found.append({
                        "spec": str(index),
                        "kind": SourceKind.DEVICE,
                        "resolution": f"{frame.shape[1]}x{frame.shape[0]}",
                    })
        finally:
            capture.release()
    return found
