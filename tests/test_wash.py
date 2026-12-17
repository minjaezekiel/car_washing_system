"""The wash verdict: evidence in, decision plus reasoning out."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from carwash.config import WashSettings
from carwash.models import BBox
from carwash.wash import WashEvaluator, WashSignals, evaluate_wash


@pytest.fixture
def policy() -> WashSettings:
    return WashSettings(min_bay_seconds=120, min_activity_score=0.02,
                        min_appearance_delta=0.08, min_signals=2)


def signals(*, bay: float = 0.0, activity: float = 0.0,
            appearance: float = 0.0, samples: int = 20) -> WashSignals:
    sig = WashSignals(bay_seconds=bay, appearance_delta=appearance)
    for _ in range(samples):
        sig.add_activity_sample(activity)
    return sig


class TestVerdict:
    def test_a_full_wash_is_detected(self, policy):
        verdict = evaluate_wash(signals(bay=300, activity=0.08, appearance=0.2), policy)
        assert verdict.washed is True
        assert verdict.score == 1.0

    def test_two_of_three_signals_is_enough(self, policy):
        verdict = evaluate_wash(signals(bay=300, activity=0.08, appearance=0.0), policy)
        assert verdict.washed is True
        assert verdict.score == pytest.approx(2 / 3)

    def test_parked_in_the_bay_with_nobody_working_is_not_a_wash(self, policy):
        """Long dwell alone must not bill a customer."""
        verdict = evaluate_wash(signals(bay=1800, activity=0.0, appearance=0.0), policy)
        assert verdict.washed is False

    def test_driving_through_the_bay_is_not_a_wash(self, policy):
        """Dwell is a hard prerequisite, whatever the other signals say."""
        verdict = evaluate_wash(signals(bay=12, activity=0.9, appearance=0.9), policy)
        assert verdict.washed is False
        assert any("never dwelt" in reason for reason in verdict.reasons)

    def test_a_vehicle_that_never_entered_a_bay_is_not_a_wash(self, policy):
        verdict = evaluate_wash(signals(bay=0, activity=0.5, appearance=0.5), policy)
        assert verdict.washed is False

    def test_nothing_at_all_is_not_a_wash(self, policy):
        assert evaluate_wash(WashSignals(), policy).washed is False

    @pytest.mark.parametrize("required,expected", [(1, True), (2, True), (3, False)])
    def test_min_signals_is_honoured(self, policy, required, expected):
        policy.min_signals = required
        verdict = evaluate_wash(signals(bay=300, activity=0.08, appearance=0.0), policy)
        assert verdict.washed is expected

    def test_min_signals_is_clamped_to_a_sane_range(self, policy):
        policy.min_signals = 99
        assert evaluate_wash(signals(bay=300, activity=9, appearance=9),
                             policy).washed is True
        policy.min_signals = 0
        assert evaluate_wash(signals(bay=300), policy).washed is True

    @pytest.mark.parametrize("bay,washed", [(119.9, False), (120.0, True), (120.1, True)])
    def test_the_dwell_threshold_is_inclusive(self, policy, bay, washed):
        verdict = evaluate_wash(signals(bay=bay, activity=0.08, appearance=0.2), policy)
        assert verdict.washed is washed


class TestExplanation:
    def test_every_signal_is_explained(self, policy):
        verdict = evaluate_wash(signals(bay=300, activity=0.08, appearance=0.2), policy)
        text = " ".join(verdict.reasons)
        assert "wash bay" in text
        assert "activity" in text
        assert "appearance" in text

    def test_reasons_lead_with_the_tally(self, policy):
        verdict = evaluate_wash(signals(bay=300, activity=0.08), policy)
        assert verdict.reasons[0].startswith("2/3 signals passed")

    def test_thresholds_appear_so_a_person_can_judge_the_call(self, policy):
        verdict = evaluate_wash(signals(bay=60), policy)
        assert "needs 120s" in " ".join(verdict.reasons)

    def test_missing_activity_is_distinguished_from_low_activity(self, policy):
        never_measured = evaluate_wash(WashSignals(bay_seconds=300), policy)
        assert "no bay activity measured" in " ".join(never_measured.reasons)
        measured_low = evaluate_wash(signals(bay=300, activity=0.001), policy)
        assert "little bay activity" in " ".join(measured_low.reasons)

    def test_explain_is_a_single_readable_string(self, policy):
        assert "signals passed" in evaluate_wash(signals(bay=300), policy).explain()


class TestActivitySampling:
    def test_the_running_mean_is_correct(self):
        sig = WashSignals()
        for value in (0.0, 0.5, 1.0):
            sig.add_activity_sample(value)
        assert sig.activity_score == pytest.approx(0.5)
        assert sig.activity_samples == 3

    def test_samples_are_clamped(self):
        sig = WashSignals()
        sig.add_activity_sample(5.0)
        sig.add_activity_sample(-5.0)
        assert 0.0 <= sig.activity_score <= 1.0

    def test_one_busy_frame_does_not_outweigh_a_quiet_visit(self):
        """A mean, not a peak: someone walking past is not a wash."""
        sig = WashSignals()
        sig.add_activity_sample(1.0)
        for _ in range(99):
            sig.add_activity_sample(0.0)
        assert sig.activity_score == pytest.approx(0.01)


class TestMeasurement:
    @pytest.fixture
    def evaluator(self) -> WashEvaluator:
        return WashEvaluator(WashSettings())

    @pytest.fixture
    def scene(self) -> np.ndarray:
        rng = np.random.default_rng(7)
        return rng.integers(80, 120, (240, 320, 3), dtype=np.uint8)

    def test_warmup_returns_none_so_samples_are_not_polluted(self, evaluator, scene):
        """MOG2 calls everything foreground until its model settles.

        Exactly ``WARMUP_FRAMES`` samples are discarded; the next one is usable.
        """
        region = BBox(0, 0, 320, 240)
        for frame in range(WashEvaluator.WARMUP_FRAMES):
            assert evaluator.measure_activity(scene, region) is None, \
                f"sample {frame} should have been discarded"
            assert evaluator.is_warm("bay") is False
        assert evaluator.measure_activity(scene, region) is not None
        assert evaluator.is_warm("bay") is True

    def test_a_static_scene_reads_as_no_activity(self, evaluator, scene):
        region = BBox(0, 0, 320, 240)
        for _ in range(WashEvaluator.WARMUP_FRAMES + 5):
            evaluator.measure_activity(scene, region)
        assert evaluator.measure_activity(scene, region) == pytest.approx(0.0, abs=0.02)

    def test_movement_reads_as_activity(self, evaluator, scene):
        region = BBox(0, 0, 320, 240)
        for _ in range(WashEvaluator.WARMUP_FRAMES + 5):
            evaluator.measure_activity(scene, region)
        moved = scene.copy()
        moved[60:180, 80:240] = 255
        assert evaluator.measure_activity(moved, region) > 0.05

    @pytest.mark.parametrize("region", [BBox(0, 0, 0, 0), BBox(0, 0, 1, 1),
                                        BBox(500, 500, 100, 100)])
    def test_degenerate_regions_return_none_rather_than_raising(self, evaluator, scene,
                                                                region):
        assert evaluator.measure_activity(scene, region) is None

    def test_reset_clears_the_background_models(self, evaluator, scene):
        evaluator.measure_activity(scene, BBox(0, 0, 320, 240))
        evaluator.reset()
        assert evaluator.is_warm("bay") is False


class TestAppearanceDelta:
    @pytest.fixture
    def evaluator(self) -> WashEvaluator:
        return WashEvaluator(WashSettings())

    @pytest.fixture
    def car(self) -> np.ndarray:
        rng = np.random.default_rng(3)
        image = rng.integers(60, 120, (120, 200, 3), dtype=np.uint8)
        cv2.rectangle(image, (20, 30), (180, 100), (90, 70, 60), -1)
        return image

    def test_identical_crops_have_no_delta(self, evaluator, car):
        assert evaluator.appearance_delta(car, car) == pytest.approx(0.0, abs=1e-6)

    def test_a_wet_car_differs_from_a_dry_one(self, evaluator, car):
        wet = cv2.convertScaleAbs(car, alpha=0.65, beta=-8)
        assert evaluator.appearance_delta(car, wet) > 0.08

    def test_trivial_lighting_drift_is_not_a_wash(self, evaluator, car):
        drifted = cv2.convertScaleAbs(car, alpha=0.98, beta=1)
        assert evaluator.appearance_delta(car, drifted) < 0.08

    @pytest.mark.parametrize("a,b", [(None, None), ("car", None), (None, "car")])
    def test_missing_crops_give_zero_not_an_error(self, evaluator, car, a, b):
        left = car if a == "car" else None
        right = car if b == "car" else None
        assert evaluator.appearance_delta(left, right) == 0.0

    def test_empty_arrays_give_zero(self, evaluator, car):
        assert evaluator.appearance_delta(np.array([]), car) == 0.0

    def test_the_result_stays_in_range(self, evaluator):
        """compareHist can return a negative correlation; the score must still be 0-1."""
        black = np.zeros((60, 60, 3), np.uint8)
        white = np.full((60, 60, 3), 255, np.uint8)
        assert 0.0 <= evaluator.appearance_delta(black, white) <= 1.0
