"""The detector interface.

One rule, learned the hard way from the original system: **a detector that cannot work
must say so loudly.** The old code loaded corrupt weights, silently fell back through a
dead Haar branch to motion differencing, and reported nothing wrong while detecting
nothing at all (docs/DIAGNOSIS.md section 1).

So :class:`DetectorError` is raised eagerly at construction when a model is missing or
invalid, every detector reports its real identity through :attr:`Detector.info`, and
non-finite network output is treated as a fault rather than filtered away.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from ..models import Detection

__all__ = ["Detector", "DetectorError", "DetectorInfo", "COCO_VEHICLE_CLASSES"]


#: COCO-80 class ids this system treats as vehicles, mapped to our own labels.
#: Deliberately wider than the original code's ``class_id == 2``, which recognised only
#: "car" and so ignored every pickup, van and minibus that arrived at the wash.
COCO_VEHICLE_CLASSES: dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


class DetectorError(RuntimeError):
    """Raised when a detector cannot be built or has failed irrecoverably."""


@dataclass(frozen=True, slots=True)
class DetectorInfo:
    """What a detector actually is, for the status panel and the doctor check."""

    backend: str
    model: str = ""
    input_size: int = 0
    #: ``True`` when this detector recognises vehicles as such, ``False`` when it only
    #: reports that *something* changed. The GUI warns the operator in the latter case.
    classifies_vehicles: bool = True
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"backend": self.backend, "model": self.model,
                "input_size": self.input_size,
                "classifies_vehicles": self.classifies_vehicles,
                "notes": self.notes, **self.extra}


class Detector(abc.ABC):
    """Finds vehicles in a frame.

    Implementations must be safe to call from a single worker thread. They are not
    required to be thread-safe across threads; the pipeline owns exactly one.
    """

    @property
    @abc.abstractmethod
    def info(self) -> DetectorInfo:
        """Identity of this detector. Must not lie about ``classifies_vehicles``."""

    @abc.abstractmethod
    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Return the vehicles found in one BGR frame.

        Boxes are in the coordinate system of the frame passed in. Scaling to full
        resolution is the caller's business, because only the caller knows what it
        downscaled.
        """

    def warmup(self) -> None:
        """Optional: run a throwaway inference so the first real frame is not slow."""

    def close(self) -> None:
        """Optional: release any resources."""

    def __enter__(self) -> Detector:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- shared helpers ------------------------------------------------------------
    @staticmethod
    def _filter_by_area(detections: Sequence[Detection], frame_shape: tuple[int, ...],
                        min_area_fraction: float) -> list[Detection]:
        """Drop boxes too small to be a vehicle at this site.

        Expressed as a fraction of frame area rather than the original's absolute
        ``MIN_CAR_AREA = 5000`` pixels, which meant something different at every
        resolution and nothing at all after a camera swap.
        """
        if min_area_fraction <= 0:
            return list(detections)
        height, width = frame_shape[:2]
        minimum = min_area_fraction * width * height
        return [d for d in detections if d.bbox.area >= minimum]
