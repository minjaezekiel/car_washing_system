"""Domain types: geometry, timestamps and the was-it-washed precedence rule."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from carwash.models import (VEHICLE_LABELS, BBox, Detection, Job, JobStatus,
                            PaymentStatus, Track, WashVerdict, utcnow)


class TestBBox:
    def test_derived_geometry(self):
        box = BBox(10, 20, 100, 50)
        assert box.x2 == 110
        assert box.y2 == 70
        assert box.area == 5000
        assert box.center == (60.0, 45.0)
        assert box.bottom_center == (60.0, 70.0)
        assert box.as_xyxy() == (10, 20, 110, 70)
        assert box.as_tuple() == (10, 20, 100, 50)

    def test_negative_size_is_refused(self):
        with pytest.raises(ValueError, match="negative size"):
            BBox(0, 0, -10, 10)
        with pytest.raises(ValueError):
            BBox(0, 0, 10, -10)

    def test_a_zero_size_box_is_allowed_but_has_no_area(self):
        assert BBox(5, 5, 0, 0).area == 0

    def test_it_is_immutable_and_hashable(self):
        box = BBox(0, 0, 10, 10)
        with pytest.raises(AttributeError):
            box.x = 5
        assert {box, BBox(0, 0, 10, 10)} == {box}

    @pytest.mark.parametrize("a,b,expected", [
        (BBox(0, 0, 10, 10), BBox(0, 0, 10, 10), 1.0),
        (BBox(0, 0, 10, 10), BBox(20, 20, 10, 10), 0.0),
        (BBox(0, 0, 10, 10), BBox(5, 0, 10, 10), 50 / 150),
        (BBox(0, 0, 10, 10), BBox(5, 5, 10, 10), 25 / 175),
        (BBox(0, 0, 10, 10), BBox(10, 0, 10, 10), 0.0),      # edge-adjacent
        (BBox(0, 0, 100, 100), BBox(25, 25, 50, 50), 2500 / 10000),
    ])
    def test_iou(self, a, b, expected):
        assert a.iou(b) == pytest.approx(expected)

    def test_iou_is_symmetric(self):
        a, b = BBox(0, 0, 30, 20), BBox(10, 5, 30, 20)
        assert a.iou(b) == pytest.approx(b.iou(a))

    def test_iou_of_a_degenerate_box_is_zero(self):
        assert BBox(0, 0, 0, 0).iou(BBox(0, 0, 10, 10)) == 0.0

    def test_scaling(self):
        assert BBox(10, 20, 100, 50).scaled(2.0).as_tuple() == (20, 40, 200, 100)
        assert BBox(10, 20, 100, 50).scaled(2.0, 0.5).as_tuple() == (20, 10, 200, 25)

    def test_clipping(self):
        assert BBox(-5, -5, 20, 20).clipped(10, 10).as_tuple() == (0, 0, 10, 10)
        assert BBox(5, 5, 100, 100).clipped(10, 10).as_tuple() == (5, 5, 5, 5)
        # Entirely outside: a zero-size box, never a negative one.
        outside = BBox(50, 50, 10, 10).clipped(10, 10)
        assert outside.w == 0 and outside.h == 0

    def test_from_xyxy_tolerates_inverted_and_float_corners(self):
        assert BBox.from_xyxy(10, 10, 0, 0).as_tuple() == (0, 0, 10, 10)

    def test_from_xyxy_rounds_the_origin_and_the_extent(self):
        """Origin and size are each rounded, rather than both corners independently.

        0.4 -> 10.6 spans 10.2, which becomes origin 0 and width 10. Rounding the
        corners separately would give width 11, so a box would grow or shrink by a pixel
        depending on its sub-pixel position — which perturbs IoU and destabilises
        tracking.
        """
        assert BBox.from_xyxy(0.4, 0.4, 10.6, 10.6).as_tuple() == (0, 0, 10, 10)
        assert BBox.from_xyxy(0.6, 0.6, 10.4, 10.4).as_tuple() == (1, 1, 10, 10)

    def test_contains_point(self):
        box = BBox(10, 10, 20, 20)
        assert box.contains_point((15, 15)) is True
        assert box.contains_point((5, 15)) is False


class TestDetection:
    def test_vehicle_labels(self):
        assert Detection(BBox(0, 0, 1, 1), 0.9, "car").is_vehicle is True
        assert Detection(BBox(0, 0, 1, 1), 0.9, "truck").is_vehicle is True
        assert Detection(BBox(0, 0, 1, 1), 0.9, "person").is_vehicle is False

    def test_both_coco_spellings_of_motorcycle_are_accepted(self):
        assert "motorcycle" in VEHICLE_LABELS
        assert "motorbike" in VEHICLE_LABELS


class TestTimestamps:
    def test_utcnow_is_timezone_aware(self):
        """The original used naive datetime.now(), which broke across DST."""
        now = utcnow()
        assert now.tzinfo is not None
        assert now.utcoffset() == timedelta(0)


class TestTrack:
    def test_age_uses_total_seconds(self):
        start = datetime(2026, 6, 1, 9, 0, tzinfo=timezone.utc)
        track = Track(1, BBox(0, 0, 10, 10), "car", 0.9, start,
                      start + timedelta(days=2, seconds=5))
        assert track.age_seconds == pytest.approx(172805.0)

    def test_dwell_accumulates_and_ignores_negatives(self):
        now = utcnow()
        track = Track(1, BBox(0, 0, 10, 10), "car", 0.9, now, now)
        track.add_dwell("Bay", 10.0)
        track.add_dwell("Bay", 5.0)
        track.add_dwell("Bay", -100.0)
        assert track.dwell_in("Bay") == 15.0
        assert track.dwell_in("Elsewhere") == 0.0


class TestJobStatus:
    def test_open_and_final_classification(self):
        assert JobStatus.PENDING.is_open
        assert JobStatus.IN_SERVICE.is_open
        assert not JobStatus.AWAITING_REVIEW.is_open
        assert JobStatus.COMPLETED.is_final
        assert JobStatus.CANCELLED.is_final
        assert not JobStatus.AWAITING_REVIEW.is_final

    def test_statuses_serialise_as_their_value(self):
        assert str(JobStatus.AWAITING_REVIEW) == "awaiting_review"
        assert str(PaymentStatus.NOT_APPLICABLE) == "not_applicable"


class TestWasWashed:
    """One property decides what is billed, so its precedence is pinned down here."""

    @pytest.mark.parametrize("detected,confirmed,expected", [
        (False, None, False),   # nothing detected, nobody looked
        (True, None, True),     # detected, not yet reviewed
        (True, True, True),     # detected and confirmed
        (True, False, False),   # detected but a person said no
        (False, True, True),    # missed by the detector, a person said yes
        (False, False, False),
    ])
    def test_precedence(self, detected, confirmed, expected):
        job = Job(wash_detected=detected, wash_confirmed=confirmed)
        assert job.was_washed is expected

    def test_needs_review(self):
        assert Job(status=JobStatus.AWAITING_REVIEW).needs_review is True
        assert Job(status=JobStatus.COMPLETED).needs_review is False

    def test_is_settled(self):
        assert Job(status=JobStatus.COMPLETED,
                   payment_status=PaymentStatus.PAID).is_settled is True
        assert Job(status=JobStatus.COMPLETED,
                   payment_status=PaymentStatus.UNPAID).is_settled is False
        assert Job(status=JobStatus.AWAITING_REVIEW,
                   payment_status=PaymentStatus.PAID).is_settled is False


class TestJobSerialisation:
    def test_to_dict_is_json_safe_and_complete(self):
        import json
        job = Job(id=1, plate_number="T123ABC", amount_due=2500, currency="USD",
                  wash_detected=True, wash_reasons=("in bay 300s",),
                  status=JobStatus.AWAITING_REVIEW)
        data = job.to_dict()
        json.dumps(data)        # must not raise
        assert data["amount_due"] == 2500
        assert data["amount_due_display"] == "$25.00"
        assert data["status"] == "awaiting_review"
        assert data["wash_reasons"] == ["in bay 300s"]
        assert data["needs_review"] is True

    def test_tzs_amounts_are_displayed_correctly(self):
        job = Job(amount_due=25000, currency="TZS")
        assert job.to_dict()["amount_due_display"] == "TSh 25,000"


class TestWashVerdict:
    def test_explain_joins_the_reasons(self):
        verdict = WashVerdict(True, 1.0, ("in bay 300s", "activity 0.08"))
        assert verdict.explain() == "in bay 300s; activity 0.08"

    def test_explain_handles_no_reasons(self):
        assert WashVerdict(False, 0.0).explain() == "no evidence recorded"
