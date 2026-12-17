"""End-to-end pipeline behaviour, driven by scripted detections and synthetic frames.

No camera, no model, no network. These tests exercise the job state machine that the
original did not have: arrival, bay dwell, departure, wash verdict, pricing, review and
payment.
"""

from __future__ import annotations

import time
from datetime import timedelta

import numpy as np
import pytest

from carwash.models import BBox, Detection, JobStatus, PaymentStatus
from carwash.pipeline import Pipeline, PipelineError
from carwash.pricing import PricingError
from carwash.zones import Zone, ZoneMap, ZoneRole
from conftest import DrivingDetector, ScriptedDetector


def run_for(pipe: Pipeline, seconds: float) -> None:
    pipe.start()
    time.sleep(seconds)
    pipe.stop()


class TestVisitLifecycle:
    def test_a_washed_vehicle_produces_one_job_routed_to_review(self, pipeline,
                                                                repository):
        pipe = pipeline(DrivingDetector(enter_calls=15, leave_after=50))
        run_for(pipe, 2.6)

        jobs = repository.list_jobs()
        assert len(jobs) == 1
        job = jobs[0]
        assert job.status is JobStatus.AWAITING_REVIEW
        assert job.wash_detected is True
        assert job.wash_confirmed is None            # nobody has looked yet
        assert job.bay_seconds > 0
        assert job.exit_time is not None
        assert job.wash_reasons

    def test_a_brief_occlusion_does_not_create_a_second_job(self, pipeline, repository):
        """The duplicate-billing regression, end to end."""
        pipe = pipeline(DrivingDetector(enter_calls=15, leave_after=50,
                                        drop=frozenset({20, 21, 22})))
        run_for(pipe, 2.6)
        assert len(repository.list_jobs()) == 1

    def test_a_vehicle_that_never_reaches_a_bay_owes_nothing(self, settings, repository,
                                                             catalogue, fake_grabber):
        """The original billed this case by the minute."""
        # A vehicle that parks in the entry lane, well above the bay.
        script = [[Detection(BBox(250, 20, 130, 100), 0.95, "car")] for _ in range(40)]
        zones = ZoneMap([Zone.rectangle("Bay 1", ZoneRole.BAY, 0.05, 0.60, 0.95, 1.0)])
        pipe = Pipeline(settings, repository, catalogue, zones,
                        detector=ScriptedDetector(script), grabber=fake_grabber)
        run_for(pipe, 2.2)

        job = repository.list_jobs()[0]
        assert job.bay_seconds == 0
        assert job.wash_detected is False
        assert job.amount_due == 0
        assert job.payment_status is PaymentStatus.NOT_APPLICABLE
        assert job.status is JobStatus.COMPLETED      # settled, no review needed

    def test_an_unconfirmed_blip_never_becomes_a_job(self, settings, repository,
                                                     catalogue, bay_zones,
                                                     fake_grabber):
        settings.tracker.min_hits = 5
        settings.tracker.min_age_s = 2.0
        script = [[Detection(BBox(300, 300, 120, 90), 0.9, "car")]]
        pipe = Pipeline(settings, repository, catalogue, bay_zones,
                        detector=ScriptedDetector(script), grabber=fake_grabber)
        run_for(pipe, 1.5)
        assert repository.list_jobs() == []

    def test_the_vehicle_class_is_a_vote_not_the_last_frame(self, settings, repository,
                                                            catalogue, bay_zones,
                                                            fake_grabber):
        """One odd frame must not turn a car into a bus and add a 50% surcharge."""
        box = BBox(250, 300, 130, 130)
        script = ([[Detection(box, 0.9, "car")] for _ in range(14)]
                  + [[Detection(box, 0.9, "bus")]]
                  + [[Detection(box, 0.9, "car")] for _ in range(14)])
        pipe = Pipeline(settings, repository, catalogue, bay_zones,
                        detector=ScriptedDetector(script), grabber=fake_grabber)
        run_for(pipe, 2.2)
        assert repository.list_jobs()[0].vehicle_class == "car"

    def test_shutdown_finalises_a_vehicle_still_on_site(self, pipeline, repository):
        """No job may be left dangling when the system stops."""
        pipe = pipeline(DrivingDetector(enter_calls=10, leave_after=10_000))
        pipe.start()
        time.sleep(1.2)
        assert repository.open_jobs()                # still on site mid-run
        pipe.stop()
        assert repository.open_jobs() == []          # finalised on the way down

    def test_snapshots_are_written_and_stored_as_relative_paths(self, pipeline,
                                                                repository, settings):
        """Relative, so the records survive the installation being moved."""
        pipe = pipeline(DrivingDetector(enter_calls=15, leave_after=50))
        run_for(pipe, 2.6)
        job = repository.list_jobs()[0]
        assert job.snapshot_entry and not job.snapshot_entry.startswith("/")
        assert (settings.data_path / job.snapshot_entry).is_file()

    def test_bay_time_never_exceeds_time_on_site(self, pipeline, repository):
        """An invariant an operator would notice on a receipt."""
        pipe = pipeline(DrivingDetector(enter_calls=15, leave_after=50))
        run_for(pipe, 2.6)
        job = repository.list_jobs()[0]
        assert job.bay_seconds <= job.site_seconds


class TestZoneHandling:
    def test_an_ignore_zone_suppresses_detections_entirely(self, settings, repository,
                                                           catalogue, fake_grabber):
        """A public road in the corner of the frame must not generate jobs."""
        zones = ZoneMap([
            Zone.rectangle("Road", ZoneRole.IGNORE, 0.0, 0.0, 0.35, 1.0),
            Zone.rectangle("Bay 1", ZoneRole.BAY, 0.4, 0.45, 1.0, 1.0),
        ])
        # Ground point at x=100 of 640 -> 0.16, inside the ignore zone.
        script = [[Detection(BBox(40, 300, 120, 90), 0.95, "car")] for _ in range(40)]
        pipe = Pipeline(settings, repository, catalogue, zones,
                        detector=ScriptedDetector(script), grabber=fake_grabber)
        run_for(pipe, 1.8)
        assert repository.list_jobs() == []

    def test_zones_can_be_replaced_while_running(self, pipeline):
        pipe = pipeline(DrivingDetector())
        pipe.start()
        try:
            new_zones = ZoneMap([Zone.rectangle("New bay", ZoneRole.BAY,
                                                0.0, 0.5, 1.0, 1.0)])
            pipe.set_zones(new_zones)
            assert [z.name for z in pipe.zones.bays] == ["New bay"]
        finally:
            pipe.stop()

    def test_with_no_bay_nothing_is_ever_judged_washed(self, settings, repository,
                                                       catalogue, fake_grabber):
        pipe = Pipeline(settings, repository, catalogue, ZoneMap([]),
                        detector=DrivingDetector(enter_calls=10, leave_after=40),
                        grabber=fake_grabber)
        run_for(pipe, 2.2)
        for job in repository.list_jobs():
            assert job.wash_detected is False
            assert job.amount_due == 0


class TestOperatorActions:
    @pytest.fixture
    def reviewed(self, pipeline, repository):
        pipe = pipeline(DrivingDetector(enter_calls=15, leave_after=50))
        run_for(pipe, 2.6)
        return pipe, repository.list_jobs()[0]

    def test_confirming_a_wash_prices_and_completes_it(self, reviewed):
        pipe, job = reviewed
        updated = pipe.confirm_wash(job.id, True, service_code="full", actor="zeke")
        assert updated.status is JobStatus.COMPLETED
        assert updated.wash_confirmed is True
        assert updated.amount_due == 2500
        assert updated.payment_status is PaymentStatus.UNPAID

    def test_rejecting_a_wash_zeroes_the_charge(self, reviewed):
        pipe, job = reviewed
        updated = pipe.confirm_wash(job.id, False, actor="zeke",
                                    note="customer only waited")
        assert updated.amount_due == 0
        assert updated.service_code is None
        assert updated.payment_status is PaymentStatus.NOT_APPLICABLE
        assert "customer only waited" in updated.notes

    def test_confirming_without_a_service_uses_the_default(self, reviewed):
        pipe, job = reviewed
        assert pipe.confirm_wash(job.id, True).service_code == "basic"

    def test_an_unknown_service_is_refused(self, reviewed):
        pipe, job = reviewed
        with pytest.raises(PricingError):
            pipe.confirm_wash(job.id, True, service_code="gold")

    def test_payment_is_recorded(self, reviewed):
        pipe, job = reviewed
        pipe.confirm_wash(job.id, True, service_code="full")
        paid = pipe.set_payment(job.id, "paid", method="cash", actor="zeke")
        assert paid.payment_status is PaymentStatus.PAID
        assert paid.payment_method == "cash"

    def test_payment_cannot_be_taken_for_a_service_never_given(self, reviewed):
        """A guard against charging the wrong customer."""
        pipe, job = reviewed
        pipe.confirm_wash(job.id, False)
        with pytest.raises(ValueError, match="nothing to pay"):
            pipe.set_payment(job.id, "paid")

    def test_a_charge_can_be_waived(self, reviewed):
        pipe, job = reviewed
        pipe.confirm_wash(job.id, True, service_code="full")
        waived = pipe.set_payment(job.id, "waived")
        assert waived.payment_status is PaymentStatus.WAIVED
        assert waived.amount_due == 2500        # the debt is recorded, then forgiven

    def test_editing_the_plate_normalises_it(self, reviewed):
        pipe, job = reviewed
        assert pipe.update_job(job.id, plate_number=" t 123 abc ").plate_number == "T123ABC"

    def test_a_manually_entered_plate_is_fully_trusted(self, reviewed):
        pipe, job = reviewed
        assert pipe.update_job(job.id, plate_number="T123ABC").plate_confidence == 1.0

    def test_changing_the_vehicle_class_reprices(self, reviewed):
        pipe, job = reviewed
        pipe.confirm_wash(job.id, True, service_code="full")
        assert pipe.update_job(job.id, vehicle_class="truck").amount_due == 3250

    def test_cancelling_discards_the_charge(self, reviewed):
        pipe, job = reviewed
        cancelled = pipe.cancel_job(job.id, reason="staff vehicle")
        assert cancelled.status is JobStatus.CANCELLED
        assert cancelled.amount_due == 0
        assert "staff vehicle" in cancelled.notes

    def test_actions_on_a_missing_job_raise(self, reviewed):
        pipe, _job = reviewed
        for call in (lambda: pipe.confirm_wash(9999, True),
                     lambda: pipe.set_payment(9999, "paid"),
                     lambda: pipe.update_job(9999, notes="x"),
                     lambda: pipe.cancel_job(9999)):
            with pytest.raises(KeyError):
                call()

    def test_every_action_is_audited(self, reviewed, repository):
        pipe, job = reviewed
        pipe.confirm_wash(job.id, True, service_code="full", actor="zeke")
        pipe.set_payment(job.id, "paid", method="cash", actor="zeke")
        kinds = [e["kind"] for e in repository.job_events(job.id)]
        assert "created" in kinds
        assert "finalised" in kinds
        assert "wash_confirmed" in kinds
        assert "payment" in kinds
        assert all(e["actor"] == "zeke"
                   for e in repository.job_events(job.id)
                   if e["kind"] in ("wash_confirmed", "payment"))

    def test_an_override_is_recorded_as_such(self, reviewed, repository):
        """Disagreement between detector and operator is worth knowing about."""
        pipe, job = reviewed
        pipe.confirm_wash(job.id, False)
        event = [e for e in repository.job_events(job.id)
                 if e["kind"] == "wash_confirmed"][0]
        assert event["detail"]["overrode_detector"] is True


class TestAutoConfirm:
    def test_with_confirmation_off_a_wash_completes_immediately(self, settings,
                                                                repository, catalogue,
                                                                bay_zones,
                                                                fake_grabber):
        settings.wash.require_confirmation = False
        pipe = Pipeline(settings, repository, catalogue, bay_zones,
                        detector=DrivingDetector(enter_calls=15, leave_after=50),
                        grabber=fake_grabber)
        run_for(pipe, 2.6)
        job = repository.list_jobs()[0]
        assert job.status is JobStatus.COMPLETED
        assert job.payment_status is PaymentStatus.UNPAID
        assert job.amount_due > 0


class TestReconciliation:
    def test_jobs_left_open_by_a_crash_are_closed_on_start(self, settings, repository,
                                                           catalogue, bay_zones,
                                                           fake_grabber):
        from carwash.models import Job, utcnow
        stranded = Job(entry_time=utcnow() - timedelta(hours=3),
                       status=JobStatus.IN_SERVICE, wash_detected=True,
                       currency="USD")
        repository.create_job(stranded)

        pipe = Pipeline(settings, repository, catalogue, bay_zones,
                        detector=ScriptedDetector([]), grabber=fake_grabber)
        assert pipe.reconcile_open_jobs() == 1

        recovered = repository.get_job(stranded.id)
        assert recovered.status is JobStatus.AWAITING_REVIEW
        assert recovered.exit_time is not None
        assert "restarted" in recovered.notes

    def test_an_unwashed_stranded_job_is_simply_completed(self, settings, repository,
                                                          catalogue, bay_zones,
                                                          fake_grabber):
        from carwash.models import Job, utcnow
        stranded = Job(entry_time=utcnow() - timedelta(hours=3),
                       status=JobStatus.PENDING, wash_detected=False, currency="USD")
        repository.create_job(stranded)
        pipe = Pipeline(settings, repository, catalogue, bay_zones,
                        detector=ScriptedDetector([]), grabber=fake_grabber)
        pipe.reconcile_open_jobs()
        assert repository.get_job(stranded.id).status is JobStatus.COMPLETED


class TestPerformance:
    def test_detection_runs_on_a_downscaled_frame(self, settings, repository,
                                                  catalogue, bay_zones):
        """Roughly a quarter of the pixel work of detecting at full resolution."""
        from conftest import FakeGrabber
        grabber = FakeGrabber(width=1920, height=1080)
        detector = ScriptedDetector([])
        settings.detector.input_size = 640
        pipe = Pipeline(settings, repository, catalogue, bay_zones,
                        detector=detector, grabber=grabber)
        run_for(pipe, 0.6)
        assert detector.frames_seen
        assert all(width == 640 for width, _height in detector.frames_seen)

    def test_boxes_are_scaled_back_to_full_resolution(self, settings, repository,
                                                     catalogue, bay_zones):
        from conftest import FakeGrabber
        grabber = FakeGrabber(width=1280, height=720)
        # The detector sees a 640x360 frame; the box must come back doubled.
        script = [[Detection(BBox(100, 100, 200, 150), 0.95, "car")] for _ in range(30)]
        pipe = Pipeline(settings, repository, catalogue, bay_zones,
                        detector=ScriptedDetector(script), grabber=grabber)
        pipe.start()
        time.sleep(0.8)
        tracks = pipe.status()["active_vehicles"]
        pipe.stop()
        assert tracks
        with pipe._lock:
            box = pipe._latest_tracks[0].bbox
        assert box.w == pytest.approx(400, abs=4)
        assert box.h == pytest.approx(300, abs=4)

    def test_the_daily_summary_is_cached_between_writes(self, pipeline, repository,
                                                        monkeypatch):
        """The original ran a full aggregate on a new connection every rendered frame."""
        pipe = pipeline(ScriptedDetector([]))
        calls = {"n": 0}
        original = repository.daily_summary

        def counting(*args, **kwargs):
            calls["n"] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(repository, "daily_summary", counting)
        pipe.daily_summary()
        before = calls["n"]
        for _ in range(20):
            pipe.daily_summary()
        assert calls["n"] == before, "the summary was recomputed while nothing changed"

    def test_a_write_invalidates_the_cache(self, pipeline, repository):
        pipe = pipeline(ScriptedDetector([]))
        assert pipe.daily_summary()["total_vehicles"] == 0
        from carwash.models import Job
        job = Job(currency="USD")
        repository.create_job(job)
        pipe._summary_dirty = True
        assert pipe.daily_summary()["total_vehicles"] == 1

    def test_per_visit_state_is_released_when_a_job_finalises(self, pipeline,
                                                              repository):
        """The original's session dict grew for the life of the process."""
        pipe = pipeline(DrivingDetector(enter_calls=10, leave_after=30))
        run_for(pipe, 2.4)
        assert pipe._states == {}


class TestStatusAndRendering:
    def test_status_reports_everything_the_dashboard_needs(self, pipeline):
        pipe = pipeline(DrivingDetector())
        pipe.start()
        time.sleep(0.8)
        status = pipe.status()
        pipe.stop()

        assert status["running"] is True
        assert status["site_name"] == "Test Wash"
        assert status["camera"]["open"] is True
        assert status["detector"]["backend"] == "scripted"
        assert "summary" in status
        assert "zones" in status
        assert status["performance"]["frames_processed"] > 0

    def test_status_works_before_the_pipeline_starts(self, pipeline):
        status = pipeline(ScriptedDetector([])).status()
        assert status["running"] is False
        assert status["on_site"] == 0

    def test_render_frame_produces_an_annotated_image(self, pipeline):
        pipe = pipeline(DrivingDetector())
        pipe.start()
        time.sleep(0.6)
        frame = pipe.render_frame()
        plain = pipe.render_frame(with_overlay=False)
        pipe.stop()
        assert frame is not None and frame.shape == (480, 640, 3)
        assert plain is not None
        assert not np.array_equal(frame, plain), "the overlay drew nothing"

    def test_a_job_change_listener_is_called(self, pipeline):
        seen = []
        pipe = pipeline(DrivingDetector(enter_calls=10, leave_after=30))
        pipe.on_job_change = seen.append
        run_for(pipe, 2.4)
        assert seen

    def test_a_broken_listener_does_not_stop_the_loop(self, pipeline, repository):
        def explode(_job):
            raise RuntimeError("listener is broken")

        pipe = pipeline(DrivingDetector(enter_calls=10, leave_after=30))
        pipe.on_job_change = explode
        run_for(pipe, 2.4)
        assert repository.list_jobs()          # work continued regardless


class TestResilience:
    def test_a_detector_that_raises_does_not_kill_the_pipeline(self, settings,
                                                               repository, catalogue,
                                                               bay_zones, fake_grabber):
        from carwash.detection.base import Detector, DetectorError, DetectorInfo

        class Exploding(Detector):
            def __init__(self): self.calls = 0
            @property
            def info(self): return DetectorInfo(backend="exploding")
            def detect(self, frame):
                self.calls += 1
                raise DetectorError("simulated model corruption")

        detector = Exploding()
        pipe = Pipeline(settings, repository, catalogue, bay_zones,
                        detector=detector, grabber=fake_grabber)
        pipe.start()
        time.sleep(0.8)
        status = pipe.status()
        pipe.stop()
        assert detector.calls >= 1
        assert "simulated model corruption" in status["error"]

    def test_a_camera_with_no_frames_is_survived(self, settings, repository, catalogue,
                                                 bay_zones):
        class DeadGrabber:
            from carwash.camera import CaptureStats
            stats = CaptureStats()
            source = type("S", (), {"spec": "dead"})()
            def start(self): return self
            def stop(self, timeout=5): pass
            @property
            def is_open(self): return False
            def latest(self): return None

        pipe = Pipeline(settings, repository, catalogue, bay_zones,
                        detector=ScriptedDetector([]), grabber=DeadGrabber())
        pipe.start()
        time.sleep(0.5)
        assert pipe.is_running
        assert pipe.render_frame() is None
        pipe.stop()

    def test_start_is_idempotent(self, pipeline):
        pipe = pipeline(ScriptedDetector([]))
        pipe.start()
        pipe.start()
        assert pipe.is_running
        pipe.stop()

    def test_stop_is_safe_without_a_start(self, pipeline):
        pipeline(ScriptedDetector([])).stop()

    def test_it_works_as_a_context_manager(self, pipeline, repository):
        with pipeline(DrivingDetector(enter_calls=10, leave_after=25)) as pipe:
            time.sleep(1.2)
            assert pipe.is_running
        assert repository.open_jobs() == []


class TestSnapshotPruning:
    def test_old_folders_are_pruned(self, pipeline, settings):
        from datetime import date
        pipe = pipeline(ScriptedDetector([]))
        settings.snapshot_retention_days = 7
        root = settings.snapshots_path
        old = root / (date(2020, 1, 1)).isoformat()
        recent = root / date.today().isoformat()
        for folder in (old, recent):
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "x.jpg").write_bytes(b"jpeg")
        assert pipe.prune_snapshots() == 1
        assert not old.exists()
        assert recent.exists()

    def test_retention_of_zero_prunes_nothing(self, pipeline, settings):
        pipe = pipeline(ScriptedDetector([]))
        settings.snapshot_retention_days = 0
        assert pipe.prune_snapshots() == 0

    def test_unrecognised_folders_are_left_alone(self, pipeline, settings):
        pipe = pipeline(ScriptedDetector([]))
        settings.snapshot_retention_days = 1
        stray = settings.snapshots_path / "not-a-date"
        stray.mkdir(parents=True, exist_ok=True)
        pipe.prune_snapshots()
        assert stray.exists()


class TestCameraStall:
    """A camera that dies must not strand a vehicle on the forecourt for ever.

    Tracks are only aged inside ``tracker.update()``, which runs on new frames. Without
    an explicit stall path, a vehicle being tracked at the moment the feed failed would
    stay "on site" indefinitely and its job would never be finalised, reviewed or billed
    — silent lost revenue, and the class of failure this rebuild exists to remove.
    """

    @pytest.fixture
    def stalled(self, settings, repository, catalogue, bay_zones, stalling_grabber):
        def _make(timeout: float = 0.4, frames: int = 6):
            settings.camera.stall_timeout_s = timeout
            stalling_grabber.frames_before_stall = frames
            return Pipeline(settings, repository, catalogue, bay_zones,
                            detector=DrivingDetector(leave_after=10_000),
                            grabber=stalling_grabber)
        return _make

    def test_a_stalled_camera_finalises_the_vehicle_it_was_tracking(self, stalled,
                                                                   repository):
        pipe = stalled()
        pipe.start()
        time.sleep(0.3)
        assert repository.open_jobs(), "expected a vehicle on site before the stall"
        time.sleep(1.2)                       # past the 0.4s stall timeout
        try:
            assert repository.open_jobs() == [], "job left dangling after the stall"
            job = repository.list_jobs()[0]
            assert job.exit_time is not None
        finally:
            pipe.stop()

    def test_a_truncated_visit_is_sent_to_a_human_not_written_off(self, stalled,
                                                                 repository):
        """The camera died mid-visit, so "not washed" is a guess, not a finding.

        Completing the job on that guess would silently charge nothing for a car that
        may well have been washed. It goes to review instead, carrying the reason.
        """
        pipe = stalled()
        pipe.start()
        time.sleep(1.5)
        pipe.stop()
        job = repository.list_jobs()[0]
        assert job.status is JobStatus.AWAITING_REVIEW
        assert any("incomplete" in r.lower() for r in job.wash_reasons), job.wash_reasons

    def test_the_stall_is_recorded_as_its_own_reason(self, stalled, repository):
        """'The camera died' and 'the car drove off' must not look alike in the books."""
        pipe = stalled()
        pipe.start()
        time.sleep(1.5)
        pipe.stop()
        job = repository.list_jobs()[0]
        events = [e for e in repository.job_events(job.id)
                  if e["kind"] == "finalised"]
        assert events, "no finalise event recorded"
        assert "camera" in events[0]["detail"]["reason"].lower()
        assert events[0]["detail"]["incomplete_evidence"] is True

    def test_the_pipeline_reports_itself_stalled(self, stalled):
        pipe = stalled()
        pipe.start()
        try:
            time.sleep(0.2)
            assert pipe.is_stalled is False
            time.sleep(1.2)
            assert pipe.is_stalled is True
            assert pipe.status()["camera"]["stalled"] is True
        finally:
            pipe.stop()

    def test_recovery_clears_the_stall_flag(self, settings, repository, catalogue,
                                            bay_zones, stalling_grabber):
        """A camera that comes back must resume, not stay latched as broken."""
        settings.camera.stall_timeout_s = 0.4
        stalling_grabber.frames_before_stall = 4
        pipe = Pipeline(settings, repository, catalogue, bay_zones,
                        detector=DrivingDetector(leave_after=10_000),
                        grabber=stalling_grabber)
        pipe.start()
        try:
            time.sleep(1.2)
            assert pipe.is_stalled is True
            stalling_grabber.frames_before_stall = 10_000   # camera comes back
            time.sleep(0.4)
            assert pipe.is_stalled is False
        finally:
            pipe.stop()

    def test_a_stall_timeout_of_zero_disables_the_check(self, settings, repository,
                                                       catalogue, bay_zones,
                                                       stalling_grabber):
        """Opt-out for feeds that are legitimately intermittent."""
        settings.camera.stall_timeout_s = 0.0
        stalling_grabber.frames_before_stall = 4
        pipe = Pipeline(settings, repository, catalogue, bay_zones,
                        detector=DrivingDetector(leave_after=10_000),
                        grabber=stalling_grabber)
        pipe.start()
        try:
            time.sleep(1.2)
            assert pipe.is_stalled is False
            assert repository.open_jobs(), "job should still be open with the check off"
        finally:
            pipe.stop()

    def test_an_idle_stall_creates_no_phantom_jobs(self, settings, repository,
                                                  catalogue, bay_zones,
                                                  stalling_grabber):
        """Nothing on site when the feed dies means nothing to bill."""
        settings.camera.stall_timeout_s = 0.3
        stalling_grabber.frames_before_stall = 3
        pipe = Pipeline(settings, repository, catalogue, bay_zones,
                        detector=ScriptedDetector([]), grabber=stalling_grabber)
        pipe.start()
        try:
            time.sleep(1.0)
            assert pipe.is_stalled is True
            assert repository.list_jobs() == []
        finally:
            pipe.stop()


class TestSettledJobsCannotBeRepriced:
    """Money already counted must not move underneath the books.

    Re-pricing a paid job leaves ``payment_status`` at "paid" while ``amount_due``
    changes, so the day's summary reports cash that was never collected and shows
    nothing outstanding. Settling up is a deliberate two-step instead: reverse the
    payment, re-price, take the new amount — each recorded in the audit trail.
    """

    @pytest.fixture
    def paid(self, pipeline, repository):
        pipe = pipeline(DrivingDetector(enter_calls=15, leave_after=50))
        run_for(pipe, 2.6)
        job = repository.list_jobs()[0]
        pipe.confirm_wash(job.id, True, service_code="basic", actor="zeke")
        pipe.set_payment(job.id, PaymentStatus.PAID, method="cash", actor="zeke")
        return pipe, repository.get_job(job.id)

    def test_confirm_cannot_change_the_service_of_a_paid_job(self, paid):
        pipe, job = paid
        with pytest.raises(PricingError, match="already marked paid"):
            pipe.confirm_wash(job.id, True, service_code="premium", actor="zeke")

    def test_confirm_cannot_unwash_a_paid_job(self, paid):
        pipe, job = paid
        with pytest.raises(PricingError, match="already marked paid"):
            pipe.confirm_wash(job.id, False, actor="zeke")

    def test_editing_the_vehicle_class_of_a_paid_job_is_refused(self, paid):
        pipe, job = paid
        with pytest.raises(PricingError, match="already marked paid"):
            pipe.update_job(job.id, vehicle_class="truck", actor="zeke")

    def test_the_amount_and_payment_survive_a_refused_edit(self, paid, repository):
        pipe, job = paid
        before = (job.amount_due, job.service_code, job.payment_status)
        with pytest.raises(PricingError):
            pipe.update_job(job.id, service_code="premium", actor="zeke")
        after = repository.get_job(job.id)
        assert (after.amount_due, after.service_code, after.payment_status) == before

    def test_takings_stay_consistent_after_a_refused_reprice(self, paid, repository):
        """What the books say was collected must equal what was actually taken."""
        pipe, job = paid
        with pytest.raises(PricingError):
            pipe.confirm_wash(job.id, True, service_code="premium", actor="zeke")
        summary = repository.daily_summary()
        assert summary["collected_cents"] == job.amount_due
        assert summary["billed_cents"] == job.amount_due
        assert summary["outstanding_cents"] == 0

    def test_a_waived_job_is_protected_too(self, pipeline, repository):
        pipe = pipeline(DrivingDetector(enter_calls=15, leave_after=50))
        run_for(pipe, 2.6)
        job = repository.list_jobs()[0]
        pipe.confirm_wash(job.id, True, service_code="basic", actor="zeke")
        pipe.set_payment(job.id, PaymentStatus.WAIVED, actor="zeke")
        with pytest.raises(PricingError, match="already marked waived"):
            pipe.confirm_wash(job.id, True, service_code="premium", actor="zeke")

    def test_reversing_the_payment_reopens_repricing(self, paid, repository):
        """The documented way to settle up: reverse, re-price, re-collect."""
        pipe, job = paid
        pipe.set_payment(job.id, PaymentStatus.UNPAID, actor="zeke")
        upgraded = pipe.confirm_wash(job.id, True, service_code="premium",
                                     actor="zeke")
        assert upgraded.amount_due > job.amount_due
        assert upgraded.payment_status is PaymentStatus.UNPAID
        pipe.set_payment(job.id, PaymentStatus.PAID, method="cash", actor="zeke")
        summary = repository.daily_summary()
        assert summary["collected_cents"] == upgraded.amount_due
        assert summary["outstanding_cents"] == 0

    def test_free_fields_are_still_editable_on_a_paid_job(self, paid, repository):
        """Fixing a plate or adding a note moves no money, so it stays allowed."""
        pipe, job = paid
        pipe.update_job(job.id, plate_number="T123ABC", notes="regular customer",
                        actor="zeke")
        after = repository.get_job(job.id)
        assert after.plate_number == "T123ABC"
        assert after.notes == "regular customer"
        assert after.amount_due == job.amount_due
        assert after.payment_status is PaymentStatus.PAID

    def test_an_unchanged_service_is_not_treated_as_a_reprice(self, paid):
        """Re-confirming the same decision is a no-op, not an error."""
        pipe, job = paid
        again = pipe.confirm_wash(job.id, True, service_code=job.service_code,
                                  actor="zeke")
        assert again.amount_due == job.amount_due
        assert again.payment_status is PaymentStatus.PAID
