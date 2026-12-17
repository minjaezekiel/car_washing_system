"""The processing pipeline.

Owns the capture, detection, tracking, zone and job logic, and is the only object the
web layer talks to.

Threading: exactly two threads. A :class:`~carwash.camera.FrameGrabber` reads frames, and
one processor thread runs detection, tracking and the job state machine at
``detector.detect_fps`` — independently of the camera's frame rate. Annotation is **not**
done here; it happens on demand in the streaming endpoint, so a site with nobody watching
the browser pays nothing for drawing.

Performance notes, against the original:

* Detection runs on a **downscaled copy** and boxes are scaled back, roughly a quarter of
  the pixel work of detecting at 1280x720.
* The daily summary is **cached and invalidated on write**. The original ran a full
  unindexed aggregate, on a fresh connection, on every rendered frame.
* Per-job state is **released when the job finalises**. The original never removed
  anything from its session dict and iterated all of it every frame.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from .camera import FrameGrabber, Frame
from .config import Settings
from .detection import Detector, DetectorError, build_detector
from .models import (BBox, Detection, Job, JobStatus, PaymentStatus, Track,
                     WashVerdict, utcnow)
from .money import format_money
from .plates import PlateReader, NullPlateReader
from .pricing import PricingError, ServiceCatalogue, apply_pricing
from .render import annotate
from .storage import Repository
from .tracking import IoUTracker
from .wash import WashEvaluator, WashSignals
from .zones import ZoneMap, ZoneRole

log = logging.getLogger(__name__)

__all__ = ["Pipeline", "PipelineError"]


class PipelineError(RuntimeError):
    """Raised when the pipeline cannot start."""


class _JobState:
    """Per-visit working state, held only while the vehicle is on site.

    Released the moment the job finalises, which is what keeps memory flat across a
    long shift.
    """

    __slots__ = ("job", "signals", "entry_crop", "last_crop", "labels",
                 "entered_bay_at", "in_bay")

    def __init__(self, job: Job) -> None:
        self.job = job
        self.signals = WashSignals()
        self.entry_crop: np.ndarray | None = None
        self.last_crop: np.ndarray | None = None
        #: Vote over the detector's class per frame; one odd frame should not turn a car
        #: into a bus and add a 50% surcharge.
        self.labels: Counter[str] = Counter()
        self.entered_bay_at: datetime | None = None
        self.in_bay = False

    @property
    def vehicle_class(self) -> str:
        if not self.labels:
            return "car"
        return self.labels.most_common(1)[0][0]


class Pipeline:
    """Runs the whole detection-to-billing loop."""

    def __init__(
        self,
        settings: Settings,
        repository: Repository,
        catalogue: ServiceCatalogue,
        zones: ZoneMap,
        *,
        detector: Detector | None = None,
        plate_reader: PlateReader | None = None,
        grabber: FrameGrabber | None = None,
    ) -> None:
        self.settings = settings
        self.repository = repository
        self.catalogue = catalogue
        self.zones = zones
        self.plate_reader = plate_reader or NullPlateReader()

        self._detector = detector
        self._grabber = grabber
        self._owns_detector = detector is None
        self._owns_grabber = grabber is None

        self.tracker = IoUTracker(
            iou_threshold=settings.tracker.iou_threshold,
            min_hits=settings.tracker.min_hits,
            min_age_s=settings.tracker.min_age_s,
            max_age_s=settings.tracker.max_age_s,
            center_gate_fraction=settings.tracker.center_gate_fraction,
        )
        self.wash_evaluator = WashEvaluator(settings.wash)

        self._states: dict[int, _JobState] = {}
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._started_at: datetime | None = None
        self._last_error: str | None = None

        self._latest_frame: Frame | None = None
        self._latest_tracks: list[Track] = []
        self._in_bay_ids: frozenset[int] = frozenset()
        self._processed = 0
        self._detect_ms = 0.0
        self._loop_hz = 0.0
        self._stalled = False
        self._last_activity_sample = 0.0

        self._summary_cache: tuple[date, dict[str, Any]] | None = None
        self._summary_dirty = True

        #: Called with a job whenever one is created or changes. Lets the API push
        #: updates without the pipeline knowing a web layer exists.
        self.on_job_change: Callable[[Job], None] | None = None

    # -- lifecycle --------------------------------------------------------------
    @property
    def detector(self) -> Detector | None:
        return self._detector

    @property
    def grabber(self) -> FrameGrabber | None:
        return self._grabber

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def is_stalled(self) -> bool:
        """True when the camera has stopped delivering frames for longer than
        ``camera.stall_timeout_s``. Running but stalled means blind, not healthy."""
        return self._stalled

    def start(self) -> Pipeline:
        """Build what is missing, then start capture and processing."""
        if self.is_running:
            return self

        self.settings.ensure_dirs()

        if self._detector is None:
            try:
                self._detector = build_detector(
                    self.settings.detector, self.settings.models_path)
            except DetectorError as exc:
                self._last_error = str(exc)
                raise PipelineError(f"could not start detection: {exc}") from exc
        try:
            self._detector.warmup()
        except DetectorError as exc:
            self._last_error = str(exc)
            raise PipelineError(f"detector failed its warmup check: {exc}") from exc

        if self._grabber is None:
            self._grabber = FrameGrabber(self.settings.camera)
        self._grabber.start()

        self.reconcile_open_jobs()

        self._stop.clear()
        self._started_at = utcnow()
        self._last_error = None
        self._thread = threading.Thread(target=self._run, name="pipeline", daemon=True)
        self._thread.start()
        log.info("Pipeline started: detector=%s camera=%s",
                 self._detector.info.backend, self._grabber.source.spec)
        return self

    def stop(self, timeout: float = 10.0) -> None:
        """Stop processing and finalise every vehicle still on site."""
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

        with self._lock:
            retired = self.tracker.retire_all()
            for track in retired:
                self._finalise(track, reason="system stopped")

        if self._grabber is not None and self._owns_grabber:
            self._grabber.stop()
        if self._detector is not None and self._owns_detector:
            self._detector.close()
        log.info("Pipeline stopped")

    def __enter__(self) -> Pipeline:
        return self.start()

    def __exit__(self, *exc_info: object) -> None:
        self.stop()

    def reconcile_open_jobs(self) -> int:
        """Close jobs left open by a crash or an abrupt shutdown.

        Their vehicles are long gone and cannot be tracked again, so they are closed and
        routed to review rather than left to accumulate as phantom cars on site.
        """
        open_jobs = self.repository.open_jobs()
        for job in open_jobs:
            job.exit_time = job.exit_time or utcnow()
            job.status = (JobStatus.AWAITING_REVIEW if job.wash_detected
                          else JobStatus.COMPLETED)
            job.notes = "; ".join(filter(None, [
                job.notes, "Closed automatically: the system restarted while this "
                           "vehicle was still on site."]))
            apply_pricing(job, self.catalogue)
            self.repository.update_job(job, actor="system", event="reconciled",
                                       detail={"reason": "restart"})
        if open_jobs:
            log.warning("Closed %d job(s) left open by a previous run", len(open_jobs))
            self._summary_dirty = True
        return len(open_jobs)

    # -- the processing loop --------------------------------------------------------
    def _run(self) -> None:
        interval = 1.0 / max(0.5, self.settings.detector.detect_fps)
        last_tick = time.monotonic()
        last_frame_index = -1
        last_new_frame = time.monotonic()
        stall_timeout = max(0.0, self.settings.camera.stall_timeout_s)

        while not self._stop.is_set():
            tick_started = time.monotonic()
            try:
                frame = self._grabber.latest() if self._grabber else None
                if frame is None or frame.index == last_frame_index:
                    # No new frame. Sleep briefly rather than spinning — the defect that
                    # pinned a core in the original capture loop.
                    #
                    # A camera that stops for good is the dangerous case: tracks are only
                    # aged inside ``tracker.update()``, so without this branch a vehicle
                    # tracked at the moment the feed died would stay "on site" for ever
                    # and its job would never be finalised, reviewed or billed.
                    if stall_timeout and not self._stalled:
                        if tick_started - last_new_frame >= stall_timeout:
                            self._handle_stall()
                    if self._stop.wait(min(interval, 0.05)):
                        break
                    continue
                last_frame_index = frame.index
                last_new_frame = tick_started
                if self._stalled:
                    with self._lock:
                        self._stalled = False
                    log.info("Camera recovered; resuming detection")

                now = frame.timestamp
                elapsed = max(0.0, tick_started - last_tick)
                last_tick = tick_started

                detections, detect_ms = self._detect(frame.image)
                with self._lock:
                    self.tracker.set_frame_size(*frame.size)
                    tracks = self.tracker.update(detections, now)
                    self._advance(frame, tracks, elapsed, now)
                    for retired in self.tracker.take_retired():
                        self._finalise(retired, reason="left the site")

                    self._latest_frame = frame
                    self._latest_tracks = list(tracks)
                    self._processed += 1
                    self._detect_ms = detect_ms
                    if elapsed > 0:
                        self._loop_hz = 1.0 / elapsed
            except DetectorError as exc:
                self._last_error = str(exc)
                log.error("Detection failed: %s", exc)
                if self._stop.wait(2.0):
                    break
                continue
            except Exception as exc:  # pragma: no cover - last-resort guard
                self._last_error = str(exc)
                log.exception("Unexpected error in the processing loop")
                if self._stop.wait(1.0):
                    break
                continue

            remaining = interval - (time.monotonic() - tick_started)
            if remaining > 0 and self._stop.wait(remaining):
                break

    def _handle_stall(self) -> None:
        """Close out tracked vehicles after the camera has gone quiet for too long.

        The jobs are finalised exactly as they would be on a normal departure, so the
        evidence gathered up to the stall is preserved and staff still review them. The
        reason is recorded in the audit trail, because "the camera died" and "the car
        drove off" must not look alike to whoever checks the day's takings.
        """
        with self._lock:
            self._stalled = True
            stranded = self.tracker.retire_all()
            for track in stranded:
                self._finalise(track, reason="camera stopped responding",
                               force_review=True)
        log.warning(
            "No frames for %gs — camera appears to have stopped; closed %d open vehicle(s)",
            self.settings.camera.stall_timeout_s, len(stranded),
        )

    def _detect(self, image: np.ndarray) -> tuple[list[Detection], float]:
        """Detect on a downscaled copy, then map boxes back to full resolution."""
        assert self._detector is not None
        target_width = self.settings.detector.input_size
        height, width = image.shape[:2]

        if width > target_width:
            scale = target_width / width
            small = cv2.resize(image, (target_width, max(1, round(height * scale))),
                               interpolation=cv2.INTER_AREA)
        else:
            scale = 1.0
            small = image

        started = time.perf_counter()
        detections = self._detector.detect(small)
        elapsed_ms = (time.perf_counter() - started) * 1000

        if scale != 1.0:
            inverse = 1.0 / scale
            detections = [
                Detection(d.bbox.scaled(inverse).clipped(width, height),
                          d.confidence, d.label)
                for d in detections
            ]
        # A zone marked IGNORE masks out things like a public road in the corner of the
        # frame, so they never become tracks, let alone jobs.
        if self.zones:
            detections = [d for d in detections
                          if not self.zones.is_ignored(d.bbox, width, height)]
        return detections, elapsed_ms

    def _advance(self, frame: Frame, tracks: list[Track], elapsed: float,
                 now: datetime) -> None:
        """Open jobs, accumulate dwell and activity, and move jobs through their states."""
        width, height = frame.size
        in_bay: set[int] = set()

        for track in tracks:
            if not track.confirmed:
                continue

            zone_names = self.zones.zones_for(track.bbox, width, height) if self.zones \
                else ()
            track.current_zones = zone_names
            for name in zone_names:
                track.add_dwell(name, elapsed)

            state = self._states.get(track.track_id)
            if state is None:
                state = self._open_job(track, frame)
                self._states[track.track_id] = state

            state.labels[track.label] += 1
            state.job.site_seconds = track.age_seconds
            state.last_crop = self._crop(frame.image, track.bbox)

            bay_names = {z.name for z in self.zones.bays} if self.zones else set()
            currently_in_bay = bool(bay_names.intersection(zone_names))
            if currently_in_bay:
                in_bay.add(track.track_id)
                state.signals.bay_seconds += elapsed
                state.job.bay_seconds = state.signals.bay_seconds
                if not state.in_bay:
                    state.in_bay = True
                    state.entered_bay_at = now
                    if state.job.status is JobStatus.PENDING:
                        state.job.status = JobStatus.IN_SERVICE
                        self._save(state.job, event="entered_bay",
                                   detail={"zones": list(zone_names)})
            else:
                state.in_bay = False

        self._in_bay_ids = frozenset(in_bay)
        if in_bay:
            self._sample_bay_activity(frame, in_bay)

    def _sample_bay_activity(self, frame: Frame, in_bay: set[int]) -> None:
        """Measure how much is moving in each bay that holds a vehicle.

        Rate-limited: background subtraction over a bay region is the second most
        expensive thing in the loop after inference, and the signal is a slow average.
        """
        rate = max(0.1, self.settings.wash.activity_sample_fps)
        now = time.monotonic()
        if now - self._last_activity_sample < 1.0 / rate:
            return
        self._last_activity_sample = now

        width, height = frame.size
        for zone in self.zones.bays:
            region = zone.bounding_box(width, height)
            value = self.wash_evaluator.measure_activity(frame.image, region, zone.name)
            if value is None:
                continue  # model still warming up; a meaningless sample is not folded in
            for track_id in in_bay:
                state = self._states.get(track_id)
                if state is not None and zone.name in (
                        self.tracker.get(track_id).current_zones
                        if self.tracker.get(track_id) else ()):
                    state.signals.add_activity_sample(value)
                    state.job.activity_score = state.signals.activity_score

    # -- job lifecycle ----------------------------------------------------------
    def _open_job(self, track: Track, frame: Frame) -> _JobState:
        job = Job(
            vehicle_class=track.label if track.label != "vehicle" else "car",
            entry_time=track.first_seen,
            camera=self.settings.camera.name,
            currency=self.catalogue.currency,
            status=JobStatus.PENDING,
            payment_status=PaymentStatus.NOT_APPLICABLE,
        )
        state = _JobState(job)
        state.entry_crop = self._crop(frame.image, track.bbox)
        job.snapshot_entry = self._save_snapshot(state.entry_crop, "entry", track.track_id)

        reading = self.plate_reader.read(frame.image, track.bbox)
        if reading:
            job.plate_number = reading.text
            job.plate_confidence = reading.confidence

        self.repository.create_job(job)
        track.job_id = job.id
        self._summary_dirty = True
        self._notify(job)
        log.info("Vehicle #%s arrived (job %s, %s)", track.track_id, job.id,
                 job.vehicle_class)
        return state

    def _finalise(self, track: Track, *, reason: str,
                  force_review: bool = False) -> None:
        """Close out a vehicle's visit: judge the wash, price it, persist, release state.

        ``force_review`` routes the job to a human regardless of the verdict. It is used
        when the evidence is known to be incomplete — a camera that stopped mid-visit —
        because "not washed" inferred from a truncated recording is a guess, and letting
        that guess stand writes the wash off at zero without anyone noticing.
        """
        state = self._states.pop(track.track_id, None)
        if state is None:
            return  # never confirmed, so never billable
        job = state.job

        job.exit_time = track.last_seen
        job.site_seconds = track.age_seconds
        # Dwell accrues a whole processing tick the first time a vehicle is seen inside a
        # bay, so it can exceed the track's own age by up to one interval. Cap it: "in
        # the bay longer than on site" is nonsense on a receipt and invites doubt about
        # every other number next to it.
        job.bay_seconds = min(state.signals.bay_seconds, track.age_seconds)
        state.signals.bay_seconds = job.bay_seconds
        job.vehicle_class = state.vehicle_class if state.vehicle_class != "vehicle" \
            else "car"

        state.signals.appearance_delta = self.wash_evaluator.appearance_delta(
            state.entry_crop, state.last_crop)
        job.appearance_delta = state.signals.appearance_delta
        job.activity_score = state.signals.activity_score

        verdict: WashVerdict = self.wash_evaluator.evaluate(state.signals)
        job.wash_detected = verdict.washed
        job.wash_reasons = verdict.reasons

        if state.last_crop is not None:
            job.snapshot_exit = self._save_snapshot(state.last_crop, "exit",
                                                    track.track_id)

        if force_review or (verdict.washed
                            and self.settings.wash.require_confirmation):
            job.status = JobStatus.AWAITING_REVIEW
        else:
            job.status = JobStatus.COMPLETED
        if force_review:
            job.wash_reasons = (*job.wash_reasons,
                                "evidence incomplete — needs a human decision")

        apply_pricing(job, self.catalogue)
        self._save(job, event="finalised",
                   detail={"reason": reason, "washed": verdict.washed,
                           "score": verdict.score, "reasons": list(verdict.reasons),
                           "incomplete_evidence": force_review})
        log.info("Vehicle #%s %s (job %s): %s, %s", track.track_id, reason, job.id,
                 "washed" if verdict.washed else "not washed",
                 format_money(job.amount_due, job.currency))

    def _save(self, job: Job, *, event: str | None = None,
              detail: dict[str, Any] | None = None, actor: str = "system") -> None:
        self.repository.update_job(job, actor=actor, event=event, detail=detail)
        self._summary_dirty = True
        self._notify(job)

    def _notify(self, job: Job) -> None:
        if self.on_job_change is not None:
            try:
                self.on_job_change(job)
            except Exception:  # pragma: no cover - a listener must not break the loop
                log.exception("A job-change listener raised")

    # -- snapshots ------------------------------------------------------------
    @staticmethod
    def _crop(image: np.ndarray, bbox: BBox, pad: float = 0.06) -> np.ndarray | None:
        """Crop a vehicle with a little context around it."""
        height, width = image.shape[:2]
        pad_x, pad_y = int(bbox.w * pad), int(bbox.h * pad)
        box = BBox(bbox.x - pad_x, bbox.y - pad_y,
                   bbox.w + 2 * pad_x, bbox.h + 2 * pad_y).clipped(width, height)
        if box.w < 8 or box.h < 8:
            return None
        return image[box.y:box.y2, box.x:box.x2].copy()

    def _save_snapshot(self, crop: np.ndarray | None, kind: str,
                       track_id: int) -> str | None:
        """Write a snapshot and return its path relative to the data directory.

        Relative, so the database stays valid if the installation moves — the original
        stored absolute paths, which break on any relocation.
        """
        if crop is None or crop.size == 0:
            return None
        directory = self.settings.snapshots_path / utcnow().strftime("%Y-%m-%d")
        directory.mkdir(parents=True, exist_ok=True)
        name = f"{utcnow().strftime('%H%M%S')}_{track_id}_{kind}.jpg"
        path = directory / name
        try:
            cv2.imwrite(str(path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        except Exception as exc:  # pragma: no cover - disk full, permissions
            log.warning("Could not write snapshot %s: %s", path, exc)
            return None
        return str(path.relative_to(self.settings.data_path))

    def prune_snapshots(self) -> int:
        """Delete snapshot folders older than the retention window. Returns folders removed."""
        days = self.settings.snapshot_retention_days
        if days <= 0:
            return 0
        cutoff = (utcnow() - timedelta(days=days)).date()
        removed = 0
        root = self.settings.snapshots_path
        if not root.is_dir():
            return 0
        for child in root.iterdir():
            if not child.is_dir():
                continue
            try:
                folder_date = date.fromisoformat(child.name)
            except ValueError:
                continue  # not one of ours; leave it alone
            if folder_date < cutoff:
                for file in child.iterdir():
                    file.unlink(missing_ok=True)
                child.rmdir()
                removed += 1
        if removed:
            log.info("Pruned %d snapshot folder(s) older than %d days", removed, days)
        return removed

    # -- operator actions -----------------------------------------------------------
    def confirm_wash(self, job_id: int, washed: bool, *,
                     service_code: str | None = None, actor: str = "operator",
                     note: str | None = None) -> Job:
        """Record a human decision about whether a vehicle was washed, and re-price it.

        This is the step that makes automatic wash detection safe to bill from: the
        system proposes, a person disposes.
        """
        job = self.repository.get_job(job_id)
        if job is None:
            raise KeyError(f"job {job_id} does not exist")

        # Re-pricing a job whose money has already been taken would silently restate the
        # day's takings: the amount due moves while payment stays "paid", so the summary
        # reports cash that was never collected and shows nothing outstanding. Settling
        # up is a deliberate two-step — reverse the payment, re-price, take the new
        # amount — and every step of that is in the audit trail.
        if job.payment_status in (PaymentStatus.PAID, PaymentStatus.WAIVED):
            would_reprice = (bool(washed) != job.was_washed
                             or (service_code is not None
                                 and service_code != job.service_code))
            if would_reprice:
                raise PricingError(
                    f"job {job_id} is already marked {job.payment_status.value}; "
                    "set its payment back to unpaid before changing the price"
                )

        job.wash_confirmed = bool(washed)
        if service_code is not None:
            self.catalogue.require(service_code)
            job.service_code = service_code
        if washed and not job.service_code:
            job.service_code = self.catalogue.default_service
        if not washed:
            job.service_code = None
        if note:
            job.notes = "; ".join(filter(None, [job.notes, note]))

        job.status = JobStatus.COMPLETED
        apply_pricing(job, self.catalogue)
        self._save(job, event="wash_confirmed", actor=actor,
                   detail={"washed": washed, "service": job.service_code,
                           "amount_due": job.amount_due,
                           "overrode_detector": washed != job.wash_detected})
        return job

    def set_payment(self, job_id: int, status: PaymentStatus | str, *,
                    method: str | None = None, actor: str = "operator") -> Job:
        """Record payment, non-payment or a waiver."""
        job = self.repository.get_job(job_id)
        if job is None:
            raise KeyError(f"job {job_id} does not exist")
        payment_status = PaymentStatus(str(status))

        if payment_status in (PaymentStatus.PAID, PaymentStatus.UNPAID) \
                and not job.was_washed:
            raise ValueError(
                f"job {job_id} did not receive a service, so there is nothing to pay. "
                "Confirm the wash first if this is wrong.")

        job.payment_status = payment_status
        job.payment_method = method
        self._save(job, event="payment", actor=actor,
                   detail={"status": str(payment_status), "method": method,
                           "amount": job.amount_due})
        return job

    def update_job(self, job_id: int, *, plate_number: str | None = None,
                   vehicle_class: str | None = None, service_code: str | None = None,
                   notes: str | None = None, actor: str = "operator") -> Job:
        """Correct a job's details. Re-prices if anything price-bearing changed."""
        job = self.repository.get_job(job_id)
        if job is None:
            raise KeyError(f"job {job_id} does not exist")

        # Same protection as confirm_wash: price-bearing edits to a settled job would
        # restate takings that have already been counted. Plate and notes are free.
        if job.payment_status in (PaymentStatus.PAID, PaymentStatus.WAIVED) and (
                (vehicle_class is not None and vehicle_class != job.vehicle_class)
                or (service_code is not None and service_code != job.service_code)):
            raise PricingError(
                f"job {job_id} is already marked {job.payment_status.value}; "
                "set its payment back to unpaid before changing the price"
            )

        changes: dict[str, Any] = {}
        if plate_number is not None:
            from .plates import normalise_plate
            cleaned = normalise_plate(plate_number) or plate_number.strip().upper() or None
            changes["plate_number"] = cleaned
            job.plate_number = cleaned
            job.plate_confidence = 1.0 if cleaned else None  # a human typed it
        if vehicle_class is not None:
            changes["vehicle_class"] = vehicle_class
            job.vehicle_class = vehicle_class
        if service_code is not None:
            self.catalogue.require(service_code)
            changes["service_code"] = service_code
            job.service_code = service_code
        if notes is not None:
            changes["notes"] = notes
            job.notes = notes

        if {"vehicle_class", "service_code"} & changes.keys():
            apply_pricing(job, self.catalogue)
            changes["amount_due"] = job.amount_due
        self._save(job, event="edited", actor=actor, detail=changes)
        return job

    def cancel_job(self, job_id: int, *, reason: str = "",
                   actor: str = "operator") -> Job:
        """Discard a job — a false detection, a duplicate, a staff vehicle."""
        job = self.repository.get_job(job_id)
        if job is None:
            raise KeyError(f"job {job_id} does not exist")
        job.status = JobStatus.CANCELLED
        job.amount_due = 0
        job.payment_status = PaymentStatus.NOT_APPLICABLE
        job.wash_confirmed = False
        if reason:
            job.notes = "; ".join(filter(None, [job.notes, f"Cancelled: {reason}"]))
        self._save(job, event="cancelled", actor=actor, detail={"reason": reason})
        return job

    # -- views for the web layer ------------------------------------------------
    def daily_summary(self, day: date | None = None) -> dict[str, Any]:
        """Today's figures, cached until a write invalidates them.

        The original recomputed this on every rendered frame, on a new connection each
        time (docs/DIAGNOSIS.md section 4.1).
        """
        target = day or utcnow().date()
        cached = self._summary_cache
        if (cached is not None and cached[0] == target and not self._summary_dirty):
            return cached[1]
        summary = self.repository.daily_summary(target)
        summary["billed_display"] = format_money(summary["billed_cents"],
                                                 self.catalogue.currency)
        summary["collected_display"] = format_money(summary["collected_cents"],
                                                    self.catalogue.currency)
        summary["outstanding_display"] = format_money(summary["outstanding_cents"],
                                                      self.catalogue.currency)
        summary["currency"] = self.catalogue.currency
        self._summary_cache = (target, summary)
        self._summary_dirty = False
        return summary

    def status(self) -> dict[str, Any]:
        """Everything the dashboard needs in one call."""
        with self._lock:
            tracks = list(self._latest_tracks)
            frame = self._latest_frame
            in_bay = self._in_bay_ids
            processed = self._processed
            detect_ms = self._detect_ms
            loop_hz = self._loop_hz

        detector_info = self._detector.info.to_dict() if self._detector else None
        active = [
            {
                "track_id": t.track_id,
                "job_id": t.job_id,
                "label": t.label,
                "confidence": round(t.confidence, 3),
                "confirmed": t.confirmed,
                "seconds_on_site": round(t.age_seconds, 1),
                "zones": list(t.current_zones),
                "in_bay": t.track_id in in_bay,
                "bay_seconds": round(min(sum(t.dwell.values()), t.age_seconds), 1),
            }
            for t in tracks if t.confirmed
        ]
        return {
            "running": self.is_running,
            "site_name": self.settings.site_name,
            "started_at": self._started_at.isoformat() if self._started_at else None,
            "error": self._last_error,
            "camera": {
                "name": self.settings.camera.name,
                "source": self.settings.camera.source,
                "open": bool(self._grabber and self._grabber.is_open),
                **(self._grabber.stats.to_dict() if self._grabber else {}),
                "stalled": self._stalled,
            },
            "detector": detector_info,
            "performance": {
                "frames_processed": processed,
                "detect_ms": round(detect_ms, 1),
                "loop_hz": round(loop_hz, 1),
                "frame_size": list(frame.size) if frame else None,
            },
            "active_vehicles": active,
            "on_site": len(active),
            "in_bay": len(in_bay),
            "summary": self.daily_summary(),
            "zones": self.zones.to_list(),
            "plate_reader": getattr(self.plate_reader, "name", "none"),
        }

    def render_frame(self, *, with_overlay: bool = True) -> np.ndarray | None:
        """The current frame, annotated. Called by the streamer, not the loop.

        Annotation happens here so a site with nobody watching pays nothing for it, and
        so overlays appear on *every* streamed frame rather than one in thirty.
        """
        frame = self._grabber.latest() if self._grabber else None
        if frame is None:
            return None
        if not with_overlay:
            return frame.image
        with self._lock:
            tracks = list(self._latest_tracks)
            in_bay = self._in_bay_ids
        summary = self.daily_summary()
        status_lines = [
            f"{self.settings.site_name}  |  {len(in_bay)} in bay, "
            f"{sum(1 for t in tracks if t.confirmed)} on site",
            f"Today: {summary['total_vehicles']} vehicles, {summary['washed']} washed, "
            f"{summary['billed_display']} billed",
        ]
        if self._detector and not self._detector.info.classifies_vehicles:
            status_lines.append("! motion detection only - results need review")
        return annotate(frame.image, tracks=tracks, zones=self.zones,
                        status_lines=status_lines, in_bay_ids=in_bay)

    def set_zones(self, zones: ZoneMap) -> None:
        """Replace the zone layout at runtime."""
        with self._lock:
            self.zones = zones
            self.wash_evaluator.reset()  # the bay regions moved; old models are invalid
        log.info("Zones updated: %d zone(s)", len(zones))
