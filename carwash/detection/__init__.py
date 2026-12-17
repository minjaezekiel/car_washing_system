"""Vehicle detectors.

Every detector implements :class:`~carwash.detection.base.Detector`, so the pipeline
never learns which one it has. Use :func:`~carwash.detection.registry.build_detector`
to construct one from settings.
"""

from .base import Detector, DetectorError, DetectorInfo
from .motion import MotionDetector
from .registry import available_backends, build_detector

__all__ = ["Detector", "DetectorError", "DetectorInfo", "MotionDetector",
           "build_detector", "available_backends"]
