"""Frame capture.

Handles the "connect to any camera available on site" part of the brief: a USB or
built-in camera by index, a network camera by RTSP/HTTP URL, or a video file (which is
what makes the whole system demonstrable and testable without hardware).

**Wi-Fi cameras** need nothing special here. A Wi-Fi camera is a network camera: it joins
the network over its radio and then serves video at an ``rtsp://`` or ``http://``
address, exactly as a wired one does, and no software on this side can tell the
difference. What a forecourt owner actually needs is help *finding* the camera and
*writing its address*, so this module provides :func:`discover_network_cameras` (ONVIF
discovery over the local network) and :func:`build_stream_url` (address recipes for the
common makes).

**Bluetooth cameras** do not exist in any useful sense, and this module says so rather
than pretending. Bluetooth has no standard profile for live video in current use and
nothing like the bandwidth; where a camera advertises Bluetooth — an action camera, a
doorbell during setup — it is used to pair and configure the device, after which the
video comes over Wi-Fi. A ``bluetooth://`` source is therefore rejected at parse time
with an explanation of what to use instead.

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
import re
import socket
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote

import cv2
import numpy as np

from .config import CameraSettings
from .models import utcnow

log = logging.getLogger(__name__)

__all__ = ["CameraSource", "FrameGrabber", "Frame", "CameraError", "SourceKind",
           "CONNECTIONS", "StreamTemplate", "STREAM_TEMPLATES", "build_stream_url",
           "discover_network_cameras", "infer_connection", "probe_sources"]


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
        scheme = lowered.split("://", 1)[0] if "://" in lowered else ""
        if scheme in _BLUETOOTH_SCHEMES:
            raise CameraError(f"{spec!r}: {_BLUETOOTH_EXPLANATION}")
        if "://" in lowered:
            return cls(text, SourceKind.STREAM, name)
        path = Path(text).expanduser()
        if not path.exists():
            raise CameraError(
                f"camera source {spec!r} is not a device index, not a URL, and does "
                f"not exist as a file"
            )
        return cls(str(path), SourceKind.FILE, name)


# -- how a camera is attached ------------------------------------------------------

#: Ways a camera can be attached, as far as this code is concerned.
#:
#: Wi-Fi and Ethernet are deliberately the same thing to the capture code: both arrive as
#: a network stream at an ``rtsp://`` or ``http://`` address, and OpenCV cannot tell them
#: apart. Recording which one it is anyway is worth it, because the advice differs — a
#: Wi-Fi camera that drops twice an hour has a signal problem, a wired one has a cable
#: problem, and telling someone to check the wrong one wastes an afternoon.
CONNECTIONS: tuple[str, ...] = ("auto", "usb", "wifi", "ethernet", "file")

#: Schemes people try when they assume Bluetooth carries video. It does not; see
#: :func:`CameraSource.parse`.
_BLUETOOTH_SCHEMES = ("bluetooth", "bt", "ble", "rfcomm", "obex", "a2dp")

_BLUETOOTH_EXPLANATION = (
    "Bluetooth cannot carry a camera feed. Bluetooth is used to *pair* and control a "
    "camera (a GoPro or an action camera, say); the video itself then comes over Wi-Fi "
    "at an http:// or rtsp:// address, which is what belongs here. Pair the camera in "
    "your system's Bluetooth settings, turn on its Wi-Fi or streaming mode, and use the "
    "address it gives you. A phone can also be used as a camera over Wi-Fi with an app "
    "such as IP Webcam or DroidCam."
)


def infer_connection(spec: str) -> str:
    """Guess how a camera is attached, from its source string."""
    text = str(spec).strip().lower()
    if text.isdigit() or (text.startswith("-") and text[1:].isdigit()):
        return "usb"
    if "://" in text:
        # A network stream. Which radio it travels over is invisible from here, so this
        # reports the honest answer rather than guessing between wifi and ethernet.
        return "network"
    return "file"


@dataclass(frozen=True, slots=True)
class StreamTemplate:
    """A recipe for one manufacturer's stream address."""

    brand: str
    label: str
    template: str
    port: int
    notes: str = ""

    def build(self, host: str, *, username: str = "", password: str = "",
              port: int | None = None, channel: int = 1) -> str:
        """Fill the recipe in, escaping the username and password properly."""
        credentials = ""
        if username or password:
            credentials = (f"{quote(username, safe='')}:"
                           f"{quote(password, safe='')}@")
        return self.template.format(
            credentials=credentials, host=host.strip(), port=port or self.port,
            channel=int(channel), channel2=f"{int(channel):02d}",
            channel_hik=f"{int(channel)}01")


#: Address recipes for cameras people actually buy. A Wi-Fi camera and a wired one from
#: the same range use the same address, so these cover both.
#:
#: These are a starting point, not gospel: firmware changes paths, and the only authority
#: is the camera's own manual or its ONVIF service. Anything not listed here can be
#: entered as a full address, and :func:`discover_network_cameras` will often find it.
STREAM_TEMPLATES: dict[str, StreamTemplate] = {
    t.brand: t for t in (
        StreamTemplate("hikvision", "Hikvision / HiLook",
                       "rtsp://{credentials}{host}:{port}/Streaming/Channels/"
                       "{channel_hik}", 554,
                       "Channel 1 main stream. Use 102 for the smaller sub-stream."),
        StreamTemplate("dahua", "Dahua / Amcrest / Lorex",
                       "rtsp://{credentials}{host}:{port}/cam/realmonitor"
                       "?channel={channel}&subtype=0", 554,
                       "subtype=1 is the smaller sub-stream."),
        StreamTemplate("reolink", "Reolink",
                       "rtsp://{credentials}{host}:{port}/h264Preview_{channel2}_main",
                       554, "Use _sub instead of _main for the smaller stream."),
        StreamTemplate("tapo", "TP-Link Tapo / Kasa",
                       "rtsp://{credentials}{host}:{port}/stream1", 554,
                       "Create a camera account in the Tapo app first; your TP-Link "
                       "login will not work."),
        StreamTemplate("axis", "Axis",
                       "rtsp://{credentials}{host}:{port}/axis-media/media.amp", 554),
        StreamTemplate("foscam", "Foscam",
                       "rtsp://{credentials}{host}:{port}/videoMain", 554),
        StreamTemplate("uniview", "Uniview",
                       "rtsp://{credentials}{host}:{port}/media/video{channel}", 554),
        StreamTemplate("onvif", "Any ONVIF camera",
                       "rtsp://{credentials}{host}:{port}/onvif1", 554,
                       "Many ONVIF cameras answer on /onvif1 or /onvif2. If not, run "
                       "the discovery command and read the address it reports."),
        StreamTemplate("ip_webcam", "Android phone, IP Webcam app",
                       "http://{credentials}{host}:{port}/video", 8080,
                       "Start the app's server, then use the address it shows. A spare "
                       "phone on a charger makes a perfectly good Wi-Fi camera."),
        StreamTemplate("droidcam", "Android or iPhone, DroidCam app",
                       "http://{host}:{port}/video", 4747),
        StreamTemplate("mjpeg", "Generic MJPEG over HTTP",
                       "http://{credentials}{host}:{port}/video.mjpg", 80),
        StreamTemplate("rtsp", "Generic RTSP",
                       "rtsp://{credentials}{host}:{port}/", 554,
                       "The path after the port comes from the camera's manual."),
    )
}


def build_stream_url(brand: str, host: str, *, username: str = "", password: str = "",
                     port: int | None = None, channel: int = 1) -> str:
    """Build a stream address for a known make of camera.

    Saves someone hunting through a manual for the one line that matters. The password is
    percent-escaped, which matters more than it sounds: camera passwords are full of
    ``@`` and ``/``, and an unescaped one produces an address that silently points
    somewhere else.
    """
    key = str(brand).strip().lower().replace("-", "_").replace(" ", "_")
    template = STREAM_TEMPLATES.get(key)
    if template is None:
        raise CameraError(
            f"unknown camera make {brand!r}. Known: {', '.join(sorted(STREAM_TEMPLATES))}"
            ". Any other camera can be entered as a full rtsp:// or http:// address.")
    if not str(host).strip():
        raise CameraError("a camera address needs a host: its IP address on your network")
    return template.build(host, username=username, password=password, port=port,
                          channel=channel)


_WS_DISCOVERY_ADDRESS = ("239.255.255.250", 3702)

_WS_DISCOVERY_PROBE = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<e:Envelope xmlns:e="http://www.w3.org/2003/05/soap-envelope" '
    'xmlns:w="http://schemas.xmlsoap.org/ws/2004/08/addressing" '
    'xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery" '
    'xmlns:dn="http://www.onvif.org/ver10/network/wsdl">'
    "<e:Header>"
    "<w:MessageID>uuid:{message_id}</w:MessageID>"
    "<w:To>urn:schemas-xmlsoap-org:ws:2005:04:discovery</w:To>"
    "<w:Action>http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe</w:Action>"
    "</e:Header>"
    "<e:Body><d:Probe><d:Types>dn:NetworkVideoTransmitter</d:Types></d:Probe></e:Body>"
    "</e:Envelope>"
)

_XADDRS = re.compile(r"<[^<>]*XAddrs[^<>]*>(.*?)</[^<>]*XAddrs[^<>]*>",
                     re.IGNORECASE | re.DOTALL)
_SCOPES = re.compile(r"<[^<>]*Scopes[^<>]*>(.*?)</[^<>]*Scopes[^<>]*>",
                     re.IGNORECASE | re.DOTALL)


def _parse_discovery_reply(payload: str, sender: str) -> dict[str, Any] | None:
    """Pull the useful parts out of one ONVIF discovery reply.

    Parsed with regular expressions rather than an XML parser on purpose: this is
    unvalidated data from whatever answered on the local network, and there is no reason
    to hand it to a parser when two fields are wanted.
    """
    addresses = [a for match in _XADDRS.findall(payload)
                 for a in match.split() if a.strip()]
    scopes = [s for match in _SCOPES.findall(payload)
              for s in match.split() if s.strip()]

    def scope_value(key: str) -> str:
        marker = f"/{key}/"
        for scope in scopes:
            if marker in scope:
                return unquote(scope.split(marker, 1)[1]).strip()
        return ""

    if not addresses and not scopes:
        return None
    return {
        "address": sender,
        "service_urls": addresses,
        "name": scope_value("name") or scope_value("hardware"),
        "hardware": scope_value("hardware"),
        "location": scope_value("location"),
        # The ONVIF service address is not the video address; the camera has to be asked
        # for that, and asking needs credentials. Offering the usual guess is more honest
        # than implying this is the stream.
        "likely_source": f"rtsp://{sender}:554/",
        "note": "ONVIF camera. Its video address comes from the camera's manual or its "
                "own app; the address above is a common default.",
    }


def discover_network_cameras(timeout: float = 3.0,
                             probes: int = 2) -> list[dict[str, Any]]:
    """Find ONVIF cameras on the local network, Wi-Fi or wired.

    Sends a WS-Discovery probe to the standard multicast group and collects whatever
    answers for ``timeout`` seconds. Needs no credentials, no cloud account and no extra
    dependency; most CCTV and Wi-Fi cameras sold in the last decade answer it.

    Returns one entry per camera, deduplicated by address. An empty list is a normal
    result: the camera may be on another subnet, on a guest Wi-Fi network that blocks
    multicast, or simply not ONVIF.
    """
    found: dict[str, dict[str, Any]] = {}
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 2)
        sock.settimeout(0.4)
        sock.bind(("", 0))
        for _ in range(max(1, int(probes))):
            probe = _WS_DISCOVERY_PROBE.format(message_id=uuid.uuid4())
            try:
                sock.sendto(probe.encode("utf-8"), _WS_DISCOVERY_ADDRESS)
            except OSError as exc:
                raise CameraError(
                    f"could not send a discovery probe on this network ({exc}). "
                    "Some networks block multicast; enter the camera's address by hand."
                ) from exc

        deadline = time.monotonic() + max(0.5, float(timeout))
        while time.monotonic() < deadline:
            try:
                payload, (sender, _port) = sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                break
            entry = _parse_discovery_reply(
                payload.decode("utf-8", errors="replace"), sender)
            if entry and sender not in found:
                found[sender] = entry
    finally:
        sock.close()
    return sorted(found.values(), key=lambda e: e["address"])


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
