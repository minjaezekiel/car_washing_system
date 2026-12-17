"""YOLO detector on ONNX Runtime.

The default and recommended backend. Replaces OpenCV-DNN YOLOv3, which took 1.73 s per
frame on this project's reference machine against 33 ms here, from a 9.4 MB model file
instead of a 248 MB one (docs/DIAGNOSIS.md section 1.3).

Two output layouts are decoded, because exported YOLO models differ and pinning to one
would mean a code change every time the model is replaced:

``yolov10``  ``(1, N, 6)``   — ``[x1, y1, x2, y2, score, class]``, already NMS-free and
                              sorted by score. No suppression step needed at all.
``yolov8``   ``(1, 4+C, N)`` — ``[cx, cy, w, h, class scores...]``, needs NMS.
``yolov5``   ``(1, N, 5+C)`` — ``[cx, cy, w, h, objectness, class scores...]``, needs NMS.

The layout is detected from the output tensor's shape, and the declared layout in the
model spec is only a hint.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from ..models import BBox, Detection
from .base import COCO_VEHICLE_CLASSES, Detector, DetectorError, DetectorInfo

log = logging.getLogger(__name__)

__all__ = ["OnnxYoloDetector", "letterbox", "LetterboxTransform"]


class LetterboxTransform:
    """The scale and padding used to fit a frame into a square network input.

    Kept as an object because the inverse mapping is needed to put boxes back into frame
    coordinates, and getting that inverse wrong puts every box in the wrong place —
    a failure that looks like "the detector is bad" rather than "the maths is off".
    """

    __slots__ = ("scale", "pad_x", "pad_y", "source_width", "source_height")

    def __init__(self, scale: float, pad_x: int, pad_y: int,
                 source_width: int, source_height: int) -> None:
        self.scale = scale
        self.pad_x = pad_x
        self.pad_y = pad_y
        self.source_width = source_width
        self.source_height = source_height

    def to_source(self, x1: float, y1: float, x2: float, y2: float) -> BBox:
        """Map a box from network coordinates back to the original frame."""
        inv = 1.0 / self.scale
        return BBox.from_xyxy(
            (x1 - self.pad_x) * inv, (y1 - self.pad_y) * inv,
            (x2 - self.pad_x) * inv, (y2 - self.pad_y) * inv,
        ).clipped(self.source_width, self.source_height)


def letterbox(frame: np.ndarray, size: int,
              pad_value: int = 114) -> tuple[np.ndarray, LetterboxTransform]:
    """Resize preserving aspect ratio and pad to ``size`` x ``size``.

    Aspect ratio is preserved rather than stretched: a car squashed into a square looks
    like no car in the training distribution, and detection quality drops measurably.
    """
    height, width = frame.shape[:2]
    if height == 0 or width == 0:
        raise DetectorError("cannot letterbox an empty frame")
    scale = min(size / width, size / height)
    new_width, new_height = max(1, round(width * scale)), max(1, round(height * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (new_width, new_height), interpolation=interpolation)

    canvas = np.full((size, size, 3), pad_value, dtype=np.uint8)
    pad_x, pad_y = (size - new_width) // 2, (size - new_height) // 2
    canvas[pad_y:pad_y + new_height, pad_x:pad_x + new_width] = resized
    return canvas, LetterboxTransform(scale, pad_x, pad_y, width, height)


class OnnxYoloDetector(Detector):
    """Runs a YOLO ONNX model and returns vehicle detections."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        input_size: int = 640,
        confidence_threshold: float = 0.35,
        nms_threshold: float = 0.45,
        min_area_fraction: float = 0.004,
        threads: int = 4,
        providers: Sequence[str] = (),
        class_map: dict[int, str] | None = None,
        model_name: str = "",
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - depends on the install
            raise DetectorError(
                "onnxruntime is not installed. Install it with "
                "'pip install onnxruntime', or set detector.backend to 'motion'."
            ) from exc

        self._model_path = Path(model_path)
        if not self._model_path.is_file():
            raise DetectorError(f"model file not found: {self._model_path}")

        self.input_size = int(input_size)
        self.confidence_threshold = float(confidence_threshold)
        self.nms_threshold = float(nms_threshold)
        self.min_area_fraction = float(min_area_fraction)
        self.class_map = dict(class_map or COCO_VEHICLE_CLASSES)
        self._model_name = model_name or self._model_path.stem

        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, int(threads))
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        requested = [*providers, "CPUExecutionProvider"]
        installed = set(ort.get_available_providers())
        usable = [p for p in dict.fromkeys(requested) if p in installed]
        if not usable:
            usable = ["CPUExecutionProvider"]

        try:
            self._session = ort.InferenceSession(
                str(self._model_path), options, providers=usable)
        except Exception as exc:
            raise DetectorError(
                f"could not load {self._model_path.name}: {exc}. "
                "If this file was downloaded manually it may be incomplete; "
                "run 'carwash model fetch' to replace it with a verified copy."
            ) from exc

        self._input_name = self._session.get_inputs()[0].name
        self._providers = list(self._session.get_providers())

        # Honour a fixed input size baked into the model rather than fighting it.
        model_shape = self._session.get_inputs()[0].shape
        if len(model_shape) == 4 and isinstance(model_shape[2], int) \
                and isinstance(model_shape[3], int):
            if model_shape[2] != self.input_size:
                log.info("Model %s expects %dx%d input; using that instead of %d",
                         self._model_path.name, model_shape[3], model_shape[2],
                         self.input_size)
                self.input_size = int(model_shape[2])

        self._layout: str | None = None

    @property
    def info(self) -> DetectorInfo:
        return DetectorInfo(
            backend="onnx",
            model=self._model_name,
            input_size=self.input_size,
            classifies_vehicles=True,
            notes="",
            extra={
                "providers": self._providers,
                "output_layout": self._layout or "undetermined",
                "confidence_threshold": self.confidence_threshold,
                "model_path": str(self._model_path),
            },
        )

    def warmup(self) -> None:
        blank = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
        try:
            self.detect(blank)
        except DetectorError:
            raise
        except Exception as exc:  # pragma: no cover - defensive
            raise DetectorError(f"warmup inference failed: {exc}") from exc

    # -- inference -----------------------------------------------------------------
    def detect(self, frame: np.ndarray) -> list[Detection]:
        if frame is None or frame.size == 0:
            return []
        padded, transform = letterbox(frame, self.input_size)
        tensor = self._preprocess(padded)

        try:
            outputs = self._session.run(None, {self._input_name: tensor})
        except Exception as exc:
            raise DetectorError(f"inference failed: {exc}") from exc

        raw = outputs[0]
        # The original system's defining bug was a corrupt model emitting NaN, which
        # every comparison then silently rejected, so the system detected nothing and
        # reported no error. Non-finite output is a fault, and it is raised as one.
        if not np.all(np.isfinite(raw)):
            raise DetectorError(
                f"model {self._model_name} produced non-finite output (NaN or inf). "
                "The model file is almost certainly corrupt — run "
                "'carwash model verify' to check it."
            )

        detections = self._decode(raw, transform)
        return self._filter_by_area(detections, frame.shape, self.min_area_fraction)

    @staticmethod
    def _preprocess(padded: np.ndarray) -> np.ndarray:
        """BGR uint8 HWC -> RGB float32 NCHW in 0..1."""
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        tensor = rgb.astype(np.float32, copy=False) * np.float32(1.0 / 255.0)
        return np.ascontiguousarray(tensor.transpose(2, 0, 1)[None])

    def _decode(self, raw: np.ndarray, transform: LetterboxTransform) -> list[Detection]:
        array = raw[0] if raw.ndim == 3 else raw
        class_count = len(self.class_map)

        # (N, 6) -> NMS-free [x1, y1, x2, y2, score, class]
        if array.ndim == 2 and array.shape[1] == 6:
            self._layout = "yolov10"
            return self._decode_nms_free(array, transform)

        # (4 + C, N) -> YOLOv8 style, channels first
        if array.ndim == 2 and array.shape[0] < array.shape[1] and array.shape[0] > 4:
            self._layout = "yolov8"
            return self._decode_with_nms(array.T, transform, has_objectness=False)

        # (N, 5 + C) -> YOLOv5 style with an objectness column
        if array.ndim == 2 and array.shape[1] > 5:
            self._layout = "yolov5"
            return self._decode_with_nms(array, transform, has_objectness=True)

        raise DetectorError(
            f"unrecognised model output shape {raw.shape}; this build understands "
            "(1,N,6) NMS-free, (1,4+C,N) YOLOv8 and (1,N,5+C) YOLOv5 layouts"
        )

    def _decode_nms_free(self, array: np.ndarray,
                         transform: LetterboxTransform) -> list[Detection]:
        """Decode already-suppressed output. No NMS, no sorting — it arrives sorted."""
        detections: list[Detection] = []
        for row in array:
            score = float(row[4])
            if score < self.confidence_threshold:
                # Rows are ordered by descending score, so the first failure ends it.
                break
            label = self.class_map.get(int(row[5]))
            if label is None:
                continue
            bbox = transform.to_source(row[0], row[1], row[2], row[3])
            if bbox.w > 0 and bbox.h > 0:
                detections.append(Detection(bbox, round(score, 4), label))
        return detections

    def _decode_with_nms(self, rows: np.ndarray, transform: LetterboxTransform,
                         *, has_objectness: bool) -> list[Detection]:
        """Decode centre-form output and suppress overlapping boxes."""
        offset = 5 if has_objectness else 4
        class_scores = rows[:, offset:]
        if has_objectness:
            class_scores = class_scores * rows[:, 4:5]

        best_class = np.argmax(class_scores, axis=1)
        best_score = class_scores[np.arange(class_scores.shape[0]), best_class]

        wanted = np.isin(best_class, list(self.class_map))
        keep = wanted & (best_score >= self.confidence_threshold)
        if not np.any(keep):
            return []

        centre_boxes = rows[keep, :4]
        scores = best_score[keep].astype(float)
        classes = best_class[keep]

        # NMSBoxes wants integer x, y, w, h in the network's coordinate space.
        xywh = np.empty_like(centre_boxes)
        xywh[:, 0] = centre_boxes[:, 0] - centre_boxes[:, 2] / 2
        xywh[:, 1] = centre_boxes[:, 1] - centre_boxes[:, 3] / 2
        xywh[:, 2] = centre_boxes[:, 2]
        xywh[:, 3] = centre_boxes[:, 3]

        boxes = [[int(v) for v in row] for row in xywh]
        indices = cv2.dnn.NMSBoxes(boxes, scores.tolist(),
                                   self.confidence_threshold, self.nms_threshold)
        if len(indices) == 0:
            return []

        detections: list[Detection] = []
        for index in np.asarray(indices).flatten():
            x, y, w, h = xywh[index]
            label = self.class_map.get(int(classes[index]))
            if label is None:
                continue
            bbox = transform.to_source(x, y, x + w, y + h)
            if bbox.w > 0 and bbox.h > 0:
                detections.append(Detection(bbox, round(float(scores[index]), 4), label))
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    def close(self) -> None:
        self._session = None  # type: ignore[assignment]
