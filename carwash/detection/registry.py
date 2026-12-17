"""Choosing a detector.

The original system's fallback chain was invisible: it tried YOLO, silently fell through
a Haar branch that could never load, and ended up on frame differencing while printing
nothing that told the operator detection had been downgraded.

Here, every fallback is logged at WARNING, the chosen backend is reported through
``Detector.info`` and surfaced in the GUI, and ``backend="onnx"`` means *onnx or an
error* — an explicit choice is never quietly substituted.
"""

from __future__ import annotations

import logging
from pathlib import Path

from ..config import DetectorSettings
from ..modeldl import MODEL_REGISTRY, ModelError, ensure_model
from .base import Detector, DetectorError
from .motion import MotionDetector

log = logging.getLogger(__name__)

__all__ = ["build_detector", "available_backends"]


def available_backends() -> dict[str, bool]:
    """Which backends this installation can actually run."""
    try:
        import onnxruntime  # noqa: F401
        onnx_available = True
    except ImportError:
        onnx_available = False
    return {"onnx": onnx_available, "motion": True}


def _build_onnx(settings: DetectorSettings, models_dir: str | Path,
                *, allow_download: bool) -> Detector:
    from .onnx_yolo import OnnxYoloDetector

    spec = MODEL_REGISTRY.get(settings.model_name)
    if spec is None:
        # An unregistered name is treated as a path to a model the operator supplied.
        candidate = Path(models_dir) / settings.model_name
        model_path = candidate if candidate.is_file() else Path(settings.model_name)
        if not model_path.is_file():
            raise DetectorError(
                f"unknown model {settings.model_name!r}: it is not in the built-in "
                f"registry ({sorted(MODEL_REGISTRY)}) and is not a file on disk"
            )
        input_size = settings.input_size
    else:
        try:
            model_path = ensure_model(spec, models_dir, allow_download=allow_download)
        except ModelError as exc:
            raise DetectorError(str(exc)) from exc
        input_size = spec.input_size

    return OnnxYoloDetector(
        model_path,
        input_size=input_size,
        confidence_threshold=settings.confidence_threshold,
        nms_threshold=settings.nms_threshold,
        min_area_fraction=settings.min_area_fraction,
        threads=settings.onnx_threads,
        providers=settings.onnx_providers,
        model_name=settings.model_name,
    )


def build_detector(settings: DetectorSettings, models_dir: str | Path,
                   *, allow_download: bool = True) -> Detector:
    """Construct the configured detector.

    ``backend``:

    * ``"onnx"``   — ONNX Runtime, or raise. No silent downgrade.
    * ``"motion"`` — background subtraction, no model needed.
    * ``"auto"``   — try ONNX, fall back to motion with a loud warning.
    """
    backend = (settings.backend or "auto").lower()

    if backend == "motion":
        return MotionDetector(min_area_fraction=settings.min_area_fraction)

    if backend == "onnx":
        return _build_onnx(settings, models_dir, allow_download=allow_download)

    if backend != "auto":
        raise DetectorError(
            f"unknown detector backend {settings.backend!r}; "
            "expected 'onnx', 'motion' or 'auto'")

    try:
        detector = _build_onnx(settings, models_dir, allow_download=allow_download)
    except DetectorError as exc:
        log.warning(
            "Falling back to motion detection: %s. Motion detection cannot tell a "
            "vehicle from a person, so wash records will need closer review. Run "
            "'carwash model fetch' to install a detection model.", exc)
        return MotionDetector(min_area_fraction=settings.min_area_fraction)
    log.info("Using %s detector (%s)", detector.info.backend, detector.info.model)
    return detector
