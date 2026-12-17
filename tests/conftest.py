"""Shared test fixtures.

Everything here runs without a camera, without a network and without the detection
model, so the suite is fast and works in CI. Tests that genuinely need the model are
marked ``model`` and skipped when it is absent.
"""

from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

import numpy as np
import pytest

from carwash.camera import CaptureStats, Frame
from carwash.config import (CameraSettings, DetectorSettings, PricingSettings, Settings,
                            TrackerSettings, WashSettings)
from carwash.currency import CURRENCIES
from carwash.detection.base import Detector, DetectorInfo
from carwash.models import BBox, Detection, utcnow
from carwash.pricing import ServiceCatalogue
from carwash.storage import Repository
from carwash.zones import Zone, ZoneMap, ZoneRole

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "yolov10n.onnx"

requires_model = pytest.mark.skipif(
    not MODEL_PATH.is_file(),
    reason="detection model not installed; run 'carwash model fetch'")


# -- time ---------------------------------------------------------------------
@pytest.fixture
def t0() -> datetime:
    """A fixed start time, so ageing can be driven deterministically."""
    return datetime(2026, 6, 1, 9, 0, 0, tzinfo=timezone.utc)


# -- fakes ------------------------------------------------------------------
class ScriptedDetector(Detector):
    """Returns a pre-programmed list of detections per call.

    ``script`` is a list of per-call detection lists. Once exhausted it returns ``[]``,
    which is how a vehicle "leaves".
    """

    def __init__(self, script: list[list[Detection]] | None = None,
                 backend: str = "scripted") -> None:
        self.script = script or []
        self.calls = 0
        self.frames_seen: list[tuple[int, int]] = []
        self._backend = backend

    @property
    def info(self) -> DetectorInfo:
        return DetectorInfo(backend=self._backend, model="scripted",
                            classifies_vehicles=True)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        self.frames_seen.append((frame.shape[1], frame.shape[0]))
        index = self.calls
        self.calls += 1
        return list(self.script[index]) if index < len(self.script) else []


class DrivingDetector(Detector):
    """A vehicle that drives in, parks in the lower half, then leaves.

    Optionally drops detections on given call numbers to simulate an occlusion.
    """

    def __init__(self, *, enter_calls: int = 20, leave_after: int = 60,
                 drop: frozenset[int] = frozenset(), label: str = "car") -> None:
        self.enter_calls = enter_calls
        self.leave_after = leave_after
        self.drop = drop
        self.label = label
        self.calls = 0

    @property
    def info(self) -> DetectorInfo:
        return DetectorInfo(backend="scripted", model="driving")

    def detect(self, frame: np.ndarray) -> list[Detection]:
        self.calls += 1
        height, width = frame.shape[:2]
        if self.calls > self.leave_after or self.calls in self.drop:
            return []
        progress = min(self.calls, self.enter_calls) / self.enter_calls
        y = 0.05 + 0.50 * progress          # glides from the top into the bay
        return [Detection(
            BBox(int(width * 0.40), int(height * y),
                 int(width * 0.20), int(height * 0.28)),
            0.95, self.label)]


class FakeGrabber:
    """Serves synthetic frames with no camera.

    Deliberately duck-typed rather than subclassing FrameGrabber: the pipeline only ever
    uses ``start``, ``stop``, ``latest``, ``is_open``, ``stats`` and ``source``, and
    keeping the fake to that set documents the real coupling.
    """

    def __init__(self, width: int = 640, height: int = 480,
                 noise: bool = True) -> None:
        self.width = width
        self.height = height
        self.noise = noise
        self.index = 0
        self.stats = CaptureStats()
        self.source = type("Src", (), {"spec": "fake", "kind": "fake"})()
        self._lock = threading.Lock()

    def start(self) -> "FakeGrabber":
        return self

    def stop(self, timeout: float = 5.0) -> None:
        return None

    @property
    def is_open(self) -> bool:
        return True

    @property
    def is_running(self) -> bool:
        return True

    def latest(self) -> Frame:
        with self._lock:
            self.index += 1
            index = self.index
        image = np.full((self.height, self.width, 3), 70, dtype=np.uint8)
        if self.noise:
            rng = np.random.default_rng(index)
            image = np.clip(
                image.astype(np.int16)
                + rng.integers(-8, 9, image.shape, dtype=np.int16), 0, 255
            ).astype(np.uint8)
        return Frame(image=image, index=index, timestamp=utcnow())

    def wait_for_frame(self, timeout: float = 5.0) -> Frame:
        return self.latest()


class StallingGrabber(FakeGrabber):
    """Delivers a fixed number of frames, then goes silent for good.

    Models the common site failure: an RTSP camera whose socket stays open while the
    stream stops, or a feed that simply ends. The grabber keeps answering ``latest()``
    with the *same* frame, which is how the real FrameGrabber behaves once its
    newest-wins slot stops being refilled.
    """

    def __init__(self, frames_before_stall: int = 5, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.frames_before_stall = frames_before_stall
        self._frozen: Frame | None = None

    def latest(self) -> Frame:
        if self.index >= self.frames_before_stall:
            if self._frozen is None:
                self._frozen = super().latest()
            return self._frozen
        return super().latest()


@pytest.fixture
def stalling_grabber() -> StallingGrabber:
    return StallingGrabber()


@pytest.fixture
def scripted_detector() -> type[ScriptedDetector]:
    return ScriptedDetector


@pytest.fixture
def fake_grabber() -> FakeGrabber:
    return FakeGrabber()


# -- settings and storage ------------------------------------------------------
@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Settings pointed entirely at a temporary directory.

    Thresholds are compressed so the job state machine can be exercised in seconds
    rather than minutes; the defaults are checked separately in test_config.
    """
    s = Settings(
        data_dir=str(tmp_path / "data"),
        models_dir=str(tmp_path / "models"),
        site_name="Test Wash",
    )
    s.camera = CameraSettings(source="0", name="Test cam")
    s.detector = DetectorSettings(backend="onnx", detect_fps=30, input_size=640)
    s.tracker = TrackerSettings(min_hits=2, min_age_s=0.0, max_age_s=0.4)
    s.wash = WashSettings(min_bay_seconds=0.3, min_activity_score=0.0,
                          min_appearance_delta=2.0, min_signals=2,
                          require_confirmation=True, activity_sample_fps=50)
    s.ensure_dirs()
    return s


@pytest.fixture
def repository(settings: Settings) -> Iterator[Repository]:
    repo = Repository(settings.database_path)
    yield repo
    repo.close()


@pytest.fixture
def catalogue(settings: Settings) -> ServiceCatalogue:
    """A USD catalogue on an isolated currency registry."""
    return ServiceCatalogue.from_settings(settings.pricing,
                                          registry=CURRENCIES.copy())


@pytest.fixture
def tzs_pricing() -> PricingSettings:
    """A Tanzanian price list: shilling prices, shilling billing."""
    return PricingSettings(
        price_currency="TZS",
        charge_currency="TZS",
        default_service="basic",
        services={
            "basic": {"name": "Basic Wash", "price": "8000", "minutes": 15},
            "full": {"name": "Full Wash", "price": "20000", "minutes": 30},
            "premium": {"name": "Premium Detail", "price": "35000", "minutes": 60},
        },
    )


@pytest.fixture
def bay_zones() -> ZoneMap:
    """One wash bay covering the lower half of the frame."""
    return ZoneMap([
        Zone.rectangle("Bay 1", ZoneRole.BAY, 0.05, 0.45, 0.95, 1.0),
        Zone.rectangle("Entry", ZoneRole.ENTRY, 0.05, 0.0, 0.95, 0.44),
    ])


@pytest.fixture
def pipeline(settings, repository, catalogue, bay_zones, fake_grabber):
    """A started pipeline driven by a scripted detector and synthetic frames."""
    from carwash.pipeline import Pipeline

    def _make(detector=None):
        pipe = Pipeline(settings, repository, catalogue, bay_zones,
                        detector=detector or DrivingDetector(),
                        grabber=fake_grabber)
        return pipe

    return _make
