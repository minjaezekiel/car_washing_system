"""Background-subtraction detector.

The fallback for a site with no model file. It is **honest about being a fallback**:
``info.classifies_vehicles`` is ``False``, and the GUI shows a warning, because this
detector cannot tell a car from a person with a hose.

It is a real improvement on the original motion path even so:

* MOG2 background subtraction rather than differencing consecutive frames, so a vehicle
  that stops moving stays visible as foreground instead of vanishing the moment it parks
  — which, for a car wash, is the entire time that matters.
* Shadow detection, with shadow pixels excluded, so a car's shadow is not a second car.
* An aspect-ratio filter, because a person is tall and narrow and a car is not.
* Area as a fraction of the frame, not an absolute pixel count.

A low learning rate keeps a stationary vehicle in the foreground for several minutes
before it is absorbed into the background model. That is a fundamental limit of the
approach, not a tuning problem, and it is why the ONNX detector is the default.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

from ..models import BBox, Detection
from .base import Detector, DetectorInfo

log = logging.getLogger(__name__)

__all__ = ["MotionDetector"]


class MotionDetector(Detector):
    """Detects "something large that was not there before"."""

    def __init__(
        self,
        *,
        min_area_fraction: float = 0.004,
        history: int = 600,
        var_threshold: float = 24.0,
        learning_rate: float = 0.0015,
        min_aspect: float = 0.6,
        max_aspect: float = 6.0,
    ) -> None:
        self.min_area_fraction = min_area_fraction
        self.learning_rate = learning_rate
        self.min_aspect = min_aspect
        self.max_aspect = max_aspect
        self._subtractor = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=var_threshold, detectShadows=True)
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self._frames = 0

    @property
    def info(self) -> DetectorInfo:
        return DetectorInfo(
            backend="motion",
            model="MOG2 background subtraction",
            classifies_vehicles=False,
            notes=(
                "Fallback detector: reports moving regions, and cannot distinguish a "
                "vehicle from a person or equipment. Install a detection model for "
                "reliable results."
            ),
            extra={"frames_seen": self._frames},
        )

    @property
    def is_warm(self) -> bool:
        """MOG2 needs frames before its model means anything."""
        return self._frames >= 30

    def detect(self, frame: np.ndarray) -> list[Detection]:
        self._frames += 1
        mask = self._subtractor.apply(frame, learningRate=self.learning_rate)
        if not self.is_warm:
            # Everything looks like foreground until the model settles. Reporting that
            # would create a site-wide phantom vehicle on startup.
            return []

        # MOG2 marks shadows as 127 and hard foreground as 255. Keeping only 255 stops
        # a vehicle's shadow being detected as a second vehicle beside it.
        _, binary = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, self._kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, self._kernel, iterations=2)

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        height, width = frame.shape[:2]
        min_area = self.min_area_fraction * width * height

        detections: list[Detection] = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if h == 0:
                continue
            aspect = w / h
            if not (self.min_aspect <= aspect <= self.max_aspect):
                continue
            # How much of the box the blob actually fills. A vehicle is a solid mass;
            # a scatter of foam or a thin spray plume is not.
            fill = area / float(w * h) if w * h else 0.0
            if fill < 0.35:
                continue
            detections.append(Detection(
                bbox=BBox(int(x), int(y), int(w), int(h)),
                confidence=round(min(0.5 + fill / 2, 0.95), 3),
                label="vehicle",
            ))
        return detections

    def reset(self) -> None:
        self._frames = 0
        self._subtractor.clear()
