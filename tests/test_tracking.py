"""Tracker behaviour, and the duplicate-billing regression.

The original matched vehicles by "box centres within 100 pixels", built its
"still present" list from the current frame only, and retired anything missing from it.
One dropped detection therefore created a second database row for a car that had never
left, and both rows were billed (docs/DIAGNOSIS.md section 2.1).
"""

from __future__ import annotations

from datetime import timedelta

import pytest

from carwash.models import BBox, Detection
from carwash.tracking import IoUTracker


def car(x: int, y: int = 100, w: int = 120, h: int = 90,
        confidence: float = 0.9, label: str = "car") -> Detection:
    return Detection(BBox(x, y, w, h), confidence, label)


@pytest.fixture
def tracker() -> IoUTracker:
    return IoUTracker(iou_threshold=0.25, min_hits=3, min_age_s=1.0, max_age_s=6.0,
                      frame_size=(1280, 720))


class TestIdentity:
    def test_a_creeping_vehicle_keeps_one_id(self, tracker, t0):
        for step in range(10):
            tracker.update([car(300 + step * 6)], t0 + timedelta(seconds=step * 0.5))
        assert [t.track_id for t in tracker.tracks] == [1]
        assert tracker.tracks[0].hits == 10

    def test_a_stationary_vehicle_keeps_one_id(self, tracker, t0):
        for step in range(20):
            tracker.update([car(500)], t0 + timedelta(seconds=step * 0.5))
        assert len(tracker.tracks) == 1

    def test_two_vehicles_get_two_ids(self, tracker, t0):
        for step in range(5):
            tracker.update([car(200), car(600)], t0 + timedelta(seconds=step * 0.5))
        assert sorted(t.track_id for t in tracker.tracks) == [1, 2]

    def test_adjacent_vehicles_do_not_merge(self, tracker, t0):
        """The original's 100-pixel centre gate merged a queue into one session."""
        for step in range(5):
            tracker.update([car(300, w=120), car(430, w=120)],
                           t0 + timedelta(seconds=step * 0.5))
        assert len(tracker.tracks) == 2

    def test_each_detection_is_used_at_most_once(self, tracker, t0):
        tracker.update([car(300)], t0)
        tracker.update([car(305), car(310)], t0 + timedelta(seconds=0.5))
        # Two detections, one pre-existing track: exactly one new track, not two.
        assert len(tracker.tracks) == 2

    def test_association_is_deterministic(self, t0):
        """Two runs of the same input must give the same ids, whatever dict order does."""
        results = []
        for _ in range(3):
            tracker = IoUTracker(min_hits=1, min_age_s=0.0)
            for step in range(4):
                tracker.update([car(200 + step), car(700 - step), car(450)],
                               t0 + timedelta(seconds=step * 0.5))
            results.append(sorted((t.track_id, t.bbox.x) for t in tracker.tracks))
        assert results[0] == results[1] == results[2]


class TestRetireHysteresis:
    def test_one_dropped_frame_does_not_retire_a_vehicle(self, tracker, t0):
        """THE regression. A momentary occlusion must not end a visit."""
        for step in range(5):
            tracker.update([car(400)], t0 + timedelta(seconds=step * 0.5))
        assert len(tracker.tracks) == 1

        tracker.update([], t0 + timedelta(seconds=3.0))          # staff walk past

        assert len(tracker.tracks) == 1, "the vehicle was retired after a single miss"
        assert tracker.take_retired() == []

        tracker.update([car(400)], t0 + timedelta(seconds=3.5))  # visible again
        assert [t.track_id for t in tracker.tracks] == [1], "a duplicate was created"
        assert tracker.tracks[0].misses == 0

    @pytest.mark.parametrize("misses", [1, 2, 5, 11])
    def test_repeated_misses_within_the_window_do_not_retire(self, tracker, t0, misses):
        tracker.update([car(400)], t0)
        for step in range(misses):
            # 11 misses at 0.5 s is 5.5 s, still inside the 6 s window.
            tracker.update([], t0 + timedelta(seconds=0.5 * (step + 1)))
        assert len(tracker.tracks) == 1

    def test_a_sustained_absence_does_retire(self, tracker, t0):
        tracker.update([car(400)], t0)
        tracker.update([], t0 + timedelta(seconds=6.5))
        assert tracker.tracks == []
        retired = tracker.take_retired()
        assert [t.track_id for t in retired] == [1]

    def test_retired_tracks_are_handed_over_once(self, tracker, t0):
        tracker.update([car(400)], t0)
        tracker.update([], t0 + timedelta(seconds=10))
        assert len(tracker.take_retired()) == 1
        assert tracker.take_retired() == []

    def test_retire_all_empties_the_tracker(self, tracker, t0):
        tracker.update([car(200), car(600)], t0)
        retired = tracker.retire_all(t0 + timedelta(seconds=1))
        assert len(retired) == 2
        assert tracker.tracks == []


class TestConfirmHysteresis:
    def test_a_single_detection_does_not_confirm(self, tracker, t0):
        tracker.update([car(400)], t0)
        assert tracker.tracks[0].confirmed is False
        assert tracker.confirmed_tracks == []

    def test_confirmation_needs_both_hits_and_age(self, tracker, t0):
        # Three hits, but all within 0.2 s: too young to be real.
        for step in range(3):
            tracker.update([car(400)], t0 + timedelta(seconds=step * 0.1))
        assert tracker.tracks[0].confirmed is False

        tracker.update([car(400)], t0 + timedelta(seconds=1.2))
        assert tracker.tracks[0].confirmed is True

    def test_a_permissive_policy_confirms_immediately(self, t0):
        tracker = IoUTracker(min_hits=1, min_age_s=0.0)
        tracker.update([car(400)], t0)
        assert tracker.tracks[0].confirmed is True

    def test_a_one_frame_blip_never_becomes_billable(self, tracker, t0):
        tracker.update([car(900, y=50, w=130, h=100)], t0)
        tracker.update([], t0 + timedelta(seconds=7))
        retired = tracker.take_retired()
        assert len(retired) == 1
        assert retired[0].confirmed is False     # the pipeline will not bill it


class TestAssociationGates:
    def test_a_moderate_jump_is_bridged_by_the_centre_gate(self, t0):
        """Boxes that no longer overlap but are close enough to be the same vehicle.

        At 1280x720 the default gate is 6% of the 1469 px diagonal, so about 88 px. An
        80 px step leaves the boxes with zero overlap, so only the centre fallback can
        keep the identity.
        """
        tracker = IoUTracker(min_hits=1, min_age_s=0.0, center_gate_fraction=0.06,
                             frame_size=(1280, 720))
        tracker.update([car(300, w=70, h=80)], t0)
        tracker.update([car(380, w=70, h=80)], t0 + timedelta(seconds=0.5))
        assert tracker.tracks[0].bbox.iou(BBox(300, 100, 70, 80)) == 0.0, \
            "the two boxes should not overlap, or this is not testing the fallback"
        assert len(tracker.tracks) == 1, "an 80 px step should stay one vehicle"

    def test_a_step_beyond_the_gate_is_not_bridged(self, t0):
        tracker = IoUTracker(min_hits=1, min_age_s=0.0, center_gate_fraction=0.06,
                             frame_size=(1280, 720))
        tracker.update([car(300, w=70, h=80)], t0)
        tracker.update([car(500, w=70, h=80)], t0 + timedelta(seconds=0.5))
        assert len(tracker.tracks) == 2

    def test_a_teleport_creates_a_new_track(self, t0):
        tracker = IoUTracker(min_hits=1, min_age_s=0.0, frame_size=(1280, 720))
        tracker.update([car(100, y=50)], t0)
        tracker.update([car(1000, y=600)], t0 + timedelta(seconds=0.5))
        assert len(tracker.tracks) == 2

    @pytest.mark.parametrize("step_fraction", [0.01, 0.03, 0.05, 0.08, 0.15, 0.30])
    def test_association_depends_on_relative_motion_not_pixels(self, t0, step_fraction):
        """The same motion *as a fraction of the frame* must give the same answer at
        every resolution.

        This is the property the original lacked: its 100-pixel gate meant one thing at
        640x480 and something quite different at 1920x1080, so swapping a camera
        silently changed how vehicles were matched. The absolute pixel distances here
        differ by 3x between the two resolutions; the outcome must not.
        """
        outcomes = []
        for width, height in ((640, 360), (1920, 1080)):
            tracker = IoUTracker(min_hits=1, min_age_s=0.0, frame_size=(width, height))
            size = int(width * 0.08)
            step = int(width * step_fraction)
            tracker.update([Detection(BBox(int(width * 0.2), 100, size, size),
                                      0.9, "car")], t0)
            tracker.update([Detection(BBox(int(width * 0.2) + step, 100, size, size),
                                      0.9, "car")], t0 + timedelta(seconds=0.5))
            outcomes.append(len(tracker.tracks))
        assert outcomes[0] == outcomes[1], (
            f"a {step_fraction:.0%} step gave {outcomes[0]} track(s) at 640x360 but "
            f"{outcomes[1]} at 1920x1080")

    def test_small_relative_motion_keeps_identity_at_every_resolution(self, t0):
        for width, height in ((640, 360), (1280, 720), (1920, 1080)):
            tracker = IoUTracker(min_hits=1, min_age_s=0.0, frame_size=(width, height))
            size = int(width * 0.08)
            tracker.update([Detection(BBox(int(width * 0.2), 100, size, size),
                                      0.9, "car")], t0)
            tracker.update([Detection(BBox(int(width * 0.2) + int(width * 0.02), 100,
                                           size, size), 0.9, "car")],
                           t0 + timedelta(seconds=0.5))
            assert len(tracker.tracks) == 1, f"failed at {width}x{height}"

    def test_an_overlap_outranks_a_near_miss(self, t0):
        """A genuinely overlapping box must win over a merely nearby one."""
        tracker = IoUTracker(min_hits=1, min_age_s=0.0, iou_threshold=0.25)
        tracker.update([car(300, w=100, h=100)], t0)
        overlapping = car(320, w=100, h=100)          # high IoU
        nearby = car(300, y=190, w=100, h=100)        # no overlap, close centre
        tracker.update([nearby, overlapping], t0 + timedelta(seconds=0.5))
        track = tracker.get(1)
        assert track is not None and track.bbox.x == 320


class TestDwell:
    def test_dwell_accumulates_per_zone(self, tracker, t0):
        tracker.update([car(400)], t0)
        track = tracker.tracks[0]
        track.add_dwell("Bay 1", 1.5)
        track.add_dwell("Bay 1", 2.0)
        track.add_dwell("Entry", 0.5)
        assert track.dwell_in("Bay 1") == 3.5
        assert track.dwell_in("Entry") == 0.5
        assert track.dwell_in("nowhere") == 0.0

    def test_negative_dwell_is_ignored(self, tracker, t0):
        """A clock stepping backwards must not subtract from a billable duration."""
        tracker.update([car(400)], t0)
        track = tracker.tracks[0]
        track.add_dwell("Bay 1", 5.0)
        track.add_dwell("Bay 1", -3.0)
        assert track.dwell_in("Bay 1") == 5.0

    def test_age_uses_total_seconds_not_the_intraday_remainder(self, tracker, t0):
        """``timedelta.seconds`` drops whole days; the original used it."""
        tracker.update([car(400)], t0)
        tracker.update([car(400)], t0 + timedelta(days=1, seconds=30))
        assert tracker.tracks[0].age_seconds == pytest.approx(86430.0)


class TestConstruction:
    @pytest.mark.parametrize("kwargs", [
        {"iou_threshold": 0.0}, {"iou_threshold": 1.0}, {"iou_threshold": -0.1},
        {"max_age_s": 0}, {"max_age_s": -1},
    ])
    def test_invalid_settings_are_rejected(self, kwargs):
        with pytest.raises(ValueError):
            IoUTracker(**kwargs)

    def test_reset_clears_everything(self, tracker, t0):
        tracker.update([car(400)], t0)
        tracker.reset()
        assert tracker.tracks == []
        tracker.update([car(400)], t0)
        assert tracker.tracks[0].track_id == 1
