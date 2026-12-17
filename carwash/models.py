"""Domain types.

Pure data with no I/O and no third-party imports, so every rule in here is directly
unit-testable without a camera, a database, or a model file.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .money import Money

__all__ = [
    "utcnow", "BBox", "Detection", "Track", "JobStatus", "PaymentStatus",
    "WashVerdict", "Job", "VEHICLE_LABELS",
]

#: Labels this system treats as a billable vehicle. "motorbike" is the COCO-80 spelling
#: and "motorcycle" the COCO-91 spelling; both appear in the wild, so both are accepted.
VEHICLE_LABELS: frozenset[str] = frozenset(
    {"car", "truck", "bus", "motorcycle", "motorbike", "van"}
)


def utcnow() -> datetime:
    """Current time as a timezone-aware UTC datetime.

    The original system used naive ``datetime.now()``, which made durations wrong
    across daylight-saving boundaries and unorderable across machines. Every timestamp
    in this package is aware and in UTC; local time is applied for display only.
    """
    return datetime.now(timezone.utc)


@dataclass(frozen=True, slots=True)
class BBox:
    """An axis-aligned box in pixels: top-left corner plus size."""

    x: int
    y: int
    w: int
    h: int

    def __post_init__(self) -> None:
        if self.w < 0 or self.h < 0:
            raise ValueError(f"BBox cannot have negative size: w={self.w} h={self.h}")

    # -- derived geometry -------------------------------------------------------
    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    @property
    def area(self) -> int:
        return self.w * self.h

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.w / 2, self.y + self.h / 2)

    @property
    def bottom_center(self) -> tuple[float, float]:
        """The midpoint of the bottom edge: a vehicle's ground contact point.

        Zone membership is tested here rather than at the box centre. Under a typical
        mounted-camera perspective the centre of a bounding box rides upward as a
        vehicle approaches the lens, so a car can appear to leave a zone it is still
        standing in. The bottom edge stays on the ground.
        """
        return (self.x + self.w / 2, float(self.y2))

    # -- operations -------------------------------------------------------------
    def intersection_area(self, other: BBox) -> int:
        dx = min(self.x2, other.x2) - max(self.x, other.x)
        dy = min(self.y2, other.y2) - max(self.y, other.y)
        return dx * dy if dx > 0 and dy > 0 else 0

    def iou(self, other: BBox) -> float:
        """Intersection over union, in [0.0, 1.0]. 0.0 if either box is degenerate."""
        inter = self.intersection_area(other)
        if inter == 0:
            return 0.0
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def contains_point(self, point: tuple[float, float]) -> bool:
        px, py = point
        return self.x <= px <= self.x2 and self.y <= py <= self.y2

    def scaled(self, fx: float, fy: float | None = None) -> BBox:
        """Scale by a factor — used to map boxes from detection resolution to full frame."""
        fy = fx if fy is None else fy
        return BBox(round(self.x * fx), round(self.y * fy),
                    round(self.w * fx), round(self.h * fy))

    def clipped(self, width: int, height: int) -> BBox:
        """Clamp inside a frame of the given size, never producing a negative extent."""
        x = max(0, min(int(self.x), width))
        y = max(0, min(int(self.y), height))
        return BBox(x, y, max(0, min(self.x2, width) - x), max(0, min(self.y2, height) - y))

    def as_xyxy(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.x2, self.y2)

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)

    @classmethod
    def from_xyxy(cls, x1: float, y1: float, x2: float, y2: float) -> BBox:
        """Build from corner coordinates, tolerating inverted or float inputs."""
        x1, x2 = sorted((float(x1), float(x2)))
        y1, y2 = sorted((float(y1), float(y2)))
        return cls(round(x1), round(y1), round(x2 - x1), round(y2 - y1))


@dataclass(frozen=True, slots=True)
class Detection:
    """One detector output for one frame."""

    bbox: BBox
    confidence: float
    label: str = "car"

    @property
    def is_vehicle(self) -> bool:
        return self.label in VEHICLE_LABELS


@dataclass(slots=True)
class Track:
    """A vehicle followed across frames.

    ``hits``/``misses`` and the timestamps drive the confirm/retire hysteresis that
    stops a single dropped frame from creating a duplicate billable record — see
    docs/DIAGNOSIS.md section 2.1.
    """

    track_id: int
    bbox: BBox
    label: str
    confidence: float
    first_seen: datetime
    last_seen: datetime
    hits: int = 1
    misses: int = 0
    confirmed: bool = False
    #: Cumulative seconds spent with the ground point inside each named zone.
    dwell: dict[str, float] = field(default_factory=dict)
    current_zones: tuple[str, ...] = ()
    #: Set once a job row exists for this track.
    job_id: int | None = None

    @property
    def age_seconds(self) -> float:
        return (self.last_seen - self.first_seen).total_seconds()

    def dwell_in(self, zone_name: str) -> float:
        return self.dwell.get(zone_name, 0.0)

    def add_dwell(self, zone_name: str, seconds: float) -> None:
        if seconds > 0:
            self.dwell[zone_name] = self.dwell.get(zone_name, 0.0) + seconds


class JobStatus(enum.StrEnum):
    """Lifecycle of one visit to the site."""

    PENDING = "pending"                 # on site, not yet in a wash bay
    IN_SERVICE = "in_service"           # currently in a wash bay
    AWAITING_REVIEW = "awaiting_review"  # left the site; a human must confirm the wash
    COMPLETED = "completed"             # settled: washed and priced, or not washed
    CANCELLED = "cancelled"             # discarded, e.g. a false detection

    @property
    def is_open(self) -> bool:
        return self in (JobStatus.PENDING, JobStatus.IN_SERVICE)

    @property
    def is_final(self) -> bool:
        return self in (JobStatus.COMPLETED, JobStatus.CANCELLED)


class PaymentStatus(enum.StrEnum):
    NOT_APPLICABLE = "not_applicable"  # no service rendered, nothing to pay
    UNPAID = "unpaid"
    PAID = "paid"
    WAIVED = "waived"                  # service given, deliberately not charged


@dataclass(frozen=True, slots=True)
class WashVerdict:
    """Why the system does or does not believe a vehicle was washed.

    ``reasons`` exists so the operator sees the evidence rather than a bare verdict.
    A confirmation step the operator cannot reason about is one they will rubber-stamp.
    """

    washed: bool
    score: float
    reasons: tuple[str, ...] = ()

    def explain(self) -> str:
        return "; ".join(self.reasons) if self.reasons else "no evidence recorded"


@dataclass(slots=True)
class Job:
    """One billable visit. The unit of work the operator sees and settles."""

    id: int | None = None
    plate_number: str | None = None
    plate_confidence: float | None = None
    vehicle_class: str = "car"
    entry_time: datetime = field(default_factory=utcnow)
    exit_time: datetime | None = None
    bay_seconds: float = 0.0
    site_seconds: float = 0.0
    activity_score: float = 0.0
    appearance_delta: float = 0.0
    wash_detected: bool = False
    #: ``None`` until a human reviews it; then True/False. Overrides ``wash_detected``.
    wash_confirmed: bool | None = None
    wash_reasons: tuple[str, ...] = ()
    service_code: str | None = None
    amount_due: Money = 0
    currency: str = "USD"
    status: JobStatus = JobStatus.PENDING
    payment_status: PaymentStatus = PaymentStatus.NOT_APPLICABLE
    payment_method: str | None = None
    snapshot_entry: str | None = None
    snapshot_exit: str | None = None
    camera: str | None = None
    notes: str | None = None
    created_at: datetime = field(default_factory=utcnow)
    updated_at: datetime = field(default_factory=utcnow)

    @property
    def was_washed(self) -> bool:
        """The effective answer to "was this car washed?".

        A human decision always wins over the detector's guess. This single property is
        what pricing keys off, so there is exactly one place where that precedence lives.
        """
        return self.wash_detected if self.wash_confirmed is None else self.wash_confirmed

    @property
    def needs_review(self) -> bool:
        return self.status is JobStatus.AWAITING_REVIEW

    @property
    def is_settled(self) -> bool:
        return self.status.is_final and self.payment_status is not PaymentStatus.UNPAID

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-safe mapping, for the API and for CSV export."""
        from .money import format_money
        return {
            "id": self.id,
            "plate_number": self.plate_number,
            "plate_confidence": self.plate_confidence,
            "vehicle_class": self.vehicle_class,
            "entry_time": self.entry_time.isoformat() if self.entry_time else None,
            "exit_time": self.exit_time.isoformat() if self.exit_time else None,
            "bay_seconds": round(self.bay_seconds, 1),
            "site_seconds": round(self.site_seconds, 1),
            "activity_score": round(self.activity_score, 3),
            "appearance_delta": round(self.appearance_delta, 3),
            "wash_detected": self.wash_detected,
            "wash_confirmed": self.wash_confirmed,
            "was_washed": self.was_washed,
            "wash_reasons": list(self.wash_reasons),
            "service_code": self.service_code,
            "amount_due": self.amount_due,
            "amount_due_display": format_money(self.amount_due, self.currency),
            "currency": self.currency,
            "status": str(self.status),
            "payment_status": str(self.payment_status),
            "payment_method": self.payment_method,
            "snapshot_entry": self.snapshot_entry,
            "snapshot_exit": self.snapshot_exit,
            "camera": self.camera,
            "notes": self.notes,
            "needs_review": self.needs_review,
        }
