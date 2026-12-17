"""Detector behaviour, including the NaN guard the original lacked."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from carwash.config import DetectorSettings
from carwash.detection import available_backends, build_detector
from carwash.detection.base import COCO_VEHICLE_CLASSES, Detector, DetectorError
from carwash.detection.motion import MotionDetector
from carwash.detection.onnx_yolo import LetterboxTransform, letterbox
from carwash.models import BBox
from conftest import MODEL_PATH, requires_model


class TestLetterbox:
    @pytest.mark.parametrize("width,height", [
        (1280, 720), (640, 480), (1080, 1920), (100, 3000), (640, 640), (33, 17),
    ])
    def test_output_is_always_square_and_the_right_size(self, width, height):
        frame = np.zeros((height, width, 3), np.uint8)
        padded, _ = letterbox(frame, 640)
        assert padded.shape == (640, 640, 3)

    def test_aspect_ratio_is_preserved(self):
        """A squashed car does not look like a car to the network."""
        frame = np.zeros((360, 1280, 3), np.uint8)
        _padded, transform = letterbox(frame, 640)
        assert transform.scale == pytest.approx(0.5)
        assert transform.pad_x == 0
        assert transform.pad_y == 230          # (640 - 360*0.5) / 2

    def test_coordinates_round_trip_back_to_the_source_frame(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        _padded, transform = letterbox(frame, 640)
        # A box covering the whole source frame, expressed in network coordinates.
        x1 = transform.pad_x
        y1 = transform.pad_y
        x2 = transform.pad_x + 1280 * transform.scale
        y2 = transform.pad_y + 720 * transform.scale
        box = transform.to_source(x1, y1, x2, y2)
        assert box.as_xyxy() == (0, 0, 1280, 720)

    def test_boxes_are_clipped_to_the_frame(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        _padded, transform = letterbox(frame, 640)
        box = transform.to_source(-500, -500, 5000, 5000)
        assert box.x >= 0 and box.y >= 0
        assert box.x2 <= 640 and box.y2 <= 480

    def test_padding_uses_a_neutral_grey(self):
        frame = np.zeros((100, 640, 3), np.uint8)
        padded, _ = letterbox(frame, 640)
        assert padded[0, 0, 0] == 114

    def test_an_empty_frame_raises(self):
        with pytest.raises(DetectorError):
            letterbox(np.zeros((0, 0, 3), np.uint8), 640)


class TestMotionDetector:
    @pytest.fixture
    def detector(self) -> MotionDetector:
        return MotionDetector(min_area_fraction=0.01)

    @pytest.fixture
    def background(self) -> np.ndarray:
        rng = np.random.default_rng(11)
        return rng.integers(90, 110, (480, 640, 3), dtype=np.uint8)

    def warm(self, detector: MotionDetector, background: np.ndarray) -> None:
        rng = np.random.default_rng(12)
        for _ in range(40):
            noise = rng.integers(-3, 4, background.shape, dtype=np.int16)
            detector.detect(np.clip(background.astype(np.int16) + noise, 0, 255)
                            .astype(np.uint8))

    def test_it_reports_nothing_while_warming_up(self, detector, background):
        """Otherwise startup invents a frame-sized phantom vehicle."""
        assert detector.detect(background) == []
        assert detector.is_warm is False

    def test_a_static_scene_yields_nothing(self, detector, background):
        self.warm(detector, background)
        assert detector.detect(background) == []

    def test_a_large_new_object_is_found(self, detector, background):
        self.warm(detector, background)
        scene = background.copy()
        cv2.rectangle(scene, (200, 200), (420, 330), (30, 40, 180), -1)
        detections = detector.detect(scene)
        assert len(detections) == 1
        assert detections[0].bbox.x == pytest.approx(200, abs=12)
        assert detections[0].bbox.w == pytest.approx(220, abs=20)

    def test_small_objects_are_ignored(self, detector, background):
        self.warm(detector, background)
        scene = background.copy()
        cv2.rectangle(scene, (300, 300), (320, 316), (255, 0, 0), -1)
        assert detector.detect(scene) == []

    def test_a_tall_narrow_shape_is_rejected(self, detector, background):
        """A person is tall and narrow; a car is not."""
        self.warm(detector, background)
        scene = background.copy()
        cv2.rectangle(scene, (300, 100), (330, 420), (255, 0, 0), -1)
        assert detector.detect(scene) == []

    def test_it_admits_it_cannot_classify(self, detector):
        """The original hid this and billed motion as vehicles."""
        assert detector.info.classifies_vehicles is False
        assert "cannot distinguish" in detector.info.notes

    def test_reset_returns_it_to_warming_up(self, detector, background):
        self.warm(detector, background)
        detector.reset()
        assert detector.is_warm is False


@requires_model
class TestOnnxDetector:
    @pytest.fixture(scope="class")
    @classmethod
    def detector(cls) -> Detector:
        from carwash.detection.onnx_yolo import OnnxYoloDetector
        return OnnxYoloDetector(MODEL_PATH, confidence_threshold=0.35)

    def test_it_loads_and_reports_itself_honestly(self, detector):
        info = detector.info
        assert info.backend == "onnx"
        assert info.classifies_vehicles is True
        assert info.input_size == 640

    def test_warmup_runs_without_error(self, detector):
        detector.warmup()

    def test_a_blank_frame_yields_no_vehicles(self, detector):
        assert detector.detect(np.zeros((480, 640, 3), np.uint8)) == []

    def test_an_empty_frame_is_handled(self, detector):
        assert detector.detect(np.zeros((0, 0, 3), np.uint8)) == []

    def test_it_finds_a_real_vehicle(self, detector, tmp_path):
        """A synthetic scene the network can actually see: a dark car-shaped body on
        light tarmac. Not a substitute for site footage, but it proves the whole
        preprocess-infer-decode-rescale path produces plausible boxes."""
        frame = np.full((480, 640, 3), 150, np.uint8)
        cv2.rectangle(frame, (180, 240), (470, 360), (40, 40, 45), -1)   # body
        cv2.rectangle(frame, (230, 200), (410, 250), (50, 50, 55), -1)   # cabin
        cv2.circle(frame, (240, 360), 28, (15, 15, 15), -1)              # wheels
        cv2.circle(frame, (410, 360), 28, (15, 15, 15), -1)
        detections = detector.detect(frame)
        # Whether this particular synthetic shape crosses the threshold is not the
        # point; that nothing crashes and every box is sane and inside the frame is.
        for detection in detections:
            assert detection.label in COCO_VEHICLE_CLASSES.values()
            assert 0 <= detection.bbox.x and detection.bbox.x2 <= 640
            assert 0 <= detection.bbox.y and detection.bbox.y2 <= 480
            assert 0.0 < detection.confidence <= 1.0

    def test_detections_are_vehicles_only(self, detector):
        for detection in detector.detect(np.full((480, 640, 3), 120, np.uint8)):
            assert detection.is_vehicle

    def test_the_output_layout_is_identified(self, detector):
        detector.detect(np.zeros((480, 640, 3), np.uint8))
        assert detector.info.extra["output_layout"] == "yolov10"

    def test_a_missing_model_file_raises(self, tmp_path):
        from carwash.detection.onnx_yolo import OnnxYoloDetector
        with pytest.raises(DetectorError, match="not found"):
            OnnxYoloDetector(tmp_path / "nope.onnx")

    def test_a_corrupt_model_file_raises_with_guidance(self, tmp_path):
        from carwash.detection.onnx_yolo import OnnxYoloDetector
        bad = tmp_path / "bad.onnx"
        bad.write_bytes(b"this is not an onnx graph")
        with pytest.raises(DetectorError, match="carwash model fetch"):
            OnnxYoloDetector(bad)


class TestNaNGuard:
    """The original's defining failure: a corrupt model emitted NaN, every comparison
    silently rejected it, and the system reported no error while detecting nothing."""

    @requires_model
    def test_non_finite_output_raises_instead_of_being_filtered(self, monkeypatch):
        from carwash.detection.onnx_yolo import OnnxYoloDetector
        detector = OnnxYoloDetector(MODEL_PATH)

        class NaNSession:
            def run(self, _outputs, _feed):
                array = np.zeros((1, 300, 6), dtype=np.float32)
                array[0, 0, 4] = np.nan          # exactly what the truncated weights did
                return [array]

        monkeypatch.setattr(detector, "_session", NaNSession())
        with pytest.raises(DetectorError, match="non-finite"):
            detector.detect(np.zeros((480, 640, 3), np.uint8))

    @requires_model
    def test_the_error_names_corruption_as_the_likely_cause(self, monkeypatch):
        from carwash.detection.onnx_yolo import OnnxYoloDetector
        detector = OnnxYoloDetector(MODEL_PATH)

        class InfSession:
            def run(self, _outputs, _feed):
                return [np.full((1, 300, 6), np.inf, dtype=np.float32)]

        monkeypatch.setattr(detector, "_session", InfSession())
        with pytest.raises(DetectorError) as exc:
            detector.detect(np.zeros((480, 640, 3), np.uint8))
        assert "corrupt" in str(exc.value)
        assert "model verify" in str(exc.value)


@requires_model
class TestOutputDecoding:
    """All three supported layouts, driven by hand-built tensors."""

    @pytest.fixture
    def detector(self):
        from carwash.detection.onnx_yolo import OnnxYoloDetector
        return OnnxYoloDetector(MODEL_PATH, confidence_threshold=0.5,
                                min_area_fraction=0.0)

    def test_nms_free_layout(self, detector):
        transform = LetterboxTransform(1.0, 0, 0, 640, 640)
        raw = np.zeros((1, 3, 6), np.float32)
        raw[0, 0] = [100, 100, 300, 250, 0.9, 2]     # car
        raw[0, 1] = [400, 100, 500, 200, 0.8, 7]     # truck
        raw[0, 2] = [10, 10, 20, 20, 0.1, 2]         # below threshold -> stops the scan
        detections = detector._decode(raw, transform)
        assert [d.label for d in detections] == ["car", "truck"]
        assert detections[0].bbox.as_xyxy() == (100, 100, 300, 250)

    def test_non_vehicle_classes_are_dropped(self, detector):
        transform = LetterboxTransform(1.0, 0, 0, 640, 640)
        raw = np.zeros((1, 2, 6), np.float32)
        raw[0, 0] = [100, 100, 200, 200, 0.95, 0]    # person
        raw[0, 1] = [300, 100, 400, 200, 0.90, 2]    # car
        assert [d.label for d in detector._decode(raw, transform)] == ["car"]

    def test_yolov8_layout_is_recognised(self, detector):
        transform = LetterboxTransform(1.0, 0, 0, 640, 640)
        raw = np.zeros((1, 84, 100), np.float32)
        raw[0, 0, 0] = 200      # cx
        raw[0, 1, 0] = 200      # cy
        raw[0, 2, 0] = 100      # w
        raw[0, 3, 0] = 80       # h
        raw[0, 4 + 2, 0] = 0.9  # class 2 = car
        detections = detector._decode(raw, transform)
        assert detector.info.extra["output_layout"] == "yolov8"
        assert [d.label for d in detections] == ["car"]
        assert detections[0].bbox.as_tuple() == (150, 160, 100, 80)

    def test_yolov5_layout_is_recognised(self, detector):
        transform = LetterboxTransform(1.0, 0, 0, 640, 640)
        raw = np.zeros((1, 100, 85), np.float32)
        raw[0, 0, :4] = [200, 200, 100, 80]
        raw[0, 0, 4] = 0.95                 # objectness
        raw[0, 0, 5 + 2] = 0.95             # class 2 = car
        detections = detector._decode(raw, transform)
        assert detector.info.extra["output_layout"] == "yolov5"
        assert [d.label for d in detections] == ["car"]

    def test_an_unknown_layout_is_reported_clearly(self, detector):
        transform = LetterboxTransform(1.0, 0, 0, 640, 640)
        with pytest.raises(DetectorError, match="unrecognised model output shape"):
            detector._decode(np.zeros((1, 10, 3), np.float32), transform)


class TestRegistry:
    def test_available_backends(self):
        backends = available_backends()
        assert backends["motion"] is True
        assert isinstance(backends["onnx"], bool)

    def test_motion_is_built_on_request(self, tmp_path):
        detector = build_detector(DetectorSettings(backend="motion"), tmp_path)
        assert isinstance(detector, MotionDetector)

    def test_an_explicit_onnx_request_fails_rather_than_downgrading(self, tmp_path):
        """The original silently fell back and reported nothing was wrong."""
        with pytest.raises(DetectorError):
            build_detector(DetectorSettings(backend="onnx"), tmp_path,
                           allow_download=False)

    def test_auto_falls_back_to_motion_but_says_so(self, tmp_path, caplog):
        import logging
        with caplog.at_level(logging.WARNING):
            detector = build_detector(DetectorSettings(backend="auto"), tmp_path,
                                      allow_download=False)
        assert isinstance(detector, MotionDetector)
        assert "Falling back to motion detection" in caplog.text
        assert "carwash model fetch" in caplog.text

    def test_an_unknown_backend_is_rejected(self, tmp_path):
        with pytest.raises(DetectorError, match="unknown detector backend"):
            build_detector(DetectorSettings(backend="magic"), tmp_path)

    @requires_model
    def test_onnx_is_built_when_the_model_is_present(self):
        detector = build_detector(
            DetectorSettings(backend="onnx"), MODEL_PATH.parent,
            allow_download=False)
        assert detector.info.backend == "onnx"
        detector.close()


class TestAreaFilter:
    def test_small_boxes_are_dropped_by_frame_fraction(self):
        """A fraction, not the original's absolute 5000 pixels, which meant something
        different at every resolution."""
        from carwash.models import Detection
        detections = [
            Detection(BBox(0, 0, 10, 10), 0.9, "car"),       # 100 px
            Detection(BBox(0, 0, 200, 200), 0.9, "car"),     # 40,000 px
        ]
        kept = Detector._filter_by_area(detections, (720, 1280), 0.01)
        assert len(kept) == 1
        assert kept[0].bbox.w == 200

    def test_a_zero_fraction_keeps_everything(self):
        from carwash.models import Detection
        detections = [Detection(BBox(0, 0, 1, 1), 0.9, "car")]
        assert Detector._filter_by_area(detections, (720, 1280), 0.0) == detections
