"""Multi-object tracking.

This module exists to fix the most expensive bug in the original system: a single
dropped detection frame created a second database row for a car that had never left,
and then billed both rows (docs/DIAGNOSIS.md section 2.1).

Two mechanisms prevent that:

* **Retire hysteresis** — a track survives ``max_age_s`` without any detection before it
  is considered gone. Staff walking in front of a vehicle no longer ends its visit.
* **Confirm hysteresis** — a track must be seen ``min_hits`` times over ``min_age_s``
  before it is allowed to open a billable job. A one-frame false positive cannot
  produce an invoice.

Matching is by IoU rather than by centre distance. The original used a fixed 100-pixel
gate on box centres, which merged adjacent cars in a queue and broke on any resolution
change. A gated centre-distance fallback handles the case where a vehicle moves far
enough between detections that its boxes no longer overlap at all.

Deliberately no Kalman filter and no appearance embedding: at 6 Hz on a fixed camera
watching vehicles that move slowly or not at all, IoU association is sufficient, and it
has no dependencies beyond the standard library and the domain types.
"""

from __future__ import annotations

from datetime import datetime
from typing import Iterable, Sequence

from .models import BBox, Detection, Track, utcnow

__all__ = ["IoUTracker"]


class IoUTracker:
    """Greedy IoU tracker with confirm and retire hysteresis.

    Association is greedy over IoU in descending order rather than optimal (Hungarian).
    For a handful of well-separated vehicles the two agree; greedy avoids a SciPy
    dependency and is O(n*m) with tiny constants.
    """

    def __init__(
        self,
        iou_threshold: float = 0.25,
        min_hits: int = 3,
        min_age_s: float = 1.0,
        max_age_s: float = 6.0,
        center_gate_fraction: float = 0.06,
        frame_size: tuple[int, int] = (1280, 720),
    ) -> None:
        if not 0.0 < iou_threshold < 1.0:
            raise ValueError("iou_threshold must be between 0 and 1 (exclusive)")
        if max_age_s <= 0:
            raise ValueError("max_age_s must be positive")
        self.iou_threshold = iou_threshold
        self.min_hits = max(1, int(min_hits))
        self.min_age_s = max(0.0, float(min_age_s))
        self.max_age_s = float(max_age_s)
        self.center_gate_fraction = max(0.0, float(center_gate_fraction))
        self._tracks: dict[int, Track] = {}
        self._next_id = 1
        self._retired: list[Track] = []
        self.set_frame_size(*frame_size)

    # -- state ------------------------------------------------------------------
    def set_frame_size(self, width: int, height: int) -> None:
        """Set the frame size the centre-distance gate is scaled against."""
        self._frame_size = (max(1, int(width)), max(1, int(height)))
        self._center_gate = self.center_gate_fraction * (
            self._frame_size[0] ** 2 + self._frame_size[1] ** 2) ** 0.5

    @property
    def tracks(self) -> list[Track]:
        """All live tracks, including unconfirmed ones."""
        return list(self._tracks.values())

    @property
    def confirmed_tracks(self) -> list[Track]:
        """Tracks that have cleared the confirm hysteresis and may open a job."""
        return [t for t in self._tracks.values() if t.confirmed]

    def get(self, track_id: int) -> Track | None:
        return self._tracks.get(track_id)

    def reset(self) -> None:
        self._tracks.clear()
        self._retired.clear()
        self._next_id = 1

    # -- the main step ------------------------------------------------------------
    def update(self, detections: Sequence[Detection],
               now: datetime | None = None) -> list[Track]:
        """Advance the tracker by one detection cycle.

        Returns the live tracks. Tracks retired by this call are available from
        :meth:`take_retired` — the pipeline uses them to finalise jobs.

        ``now`` is injectable so tests can drive ageing deterministically instead of
        sleeping.
        """
        now = utcnow() if now is None else now
        matches, unmatched_detections = self._associate(detections)

        for track_id, detection in matches.items():
            track = self._tracks[track_id]
            track.bbox = detection.bbox
            track.label = detection.label
            track.confidence = detection.confidence
            track.last_seen = now
            track.hits += 1
            track.misses = 0
            if not track.confirmed and self._may_confirm(track):
                track.confirmed = True

        for track_id, track in self._tracks.items():
            if track_id not in matches:
                track.misses += 1

        for detection in unmatched_detections:
            track = Track(
                track_id=self._next_id,
                bbox=detection.bbox,
                label=detection.label,
                confidence=detection.confidence,
                first_seen=now,
                last_seen=now,
            )
            # A single detection can confirm a track only if the policy allows it
            # (min_hits == 1 and min_age_s == 0). Otherwise it must survive and be
            # re-observed, so one spurious box cannot open a billable job.
            if self._may_confirm(track):
                track.confirmed = True
            self._tracks[self._next_id] = track
            self._next_id += 1

        self._retire_stale(now)
        return list(self._tracks.values())

    def take_retired(self) -> list[Track]:
        """Return and clear the tracks retired since the last call."""
        retired, self._retired = self._retired, []
        return retired

    def retire_all(self, now: datetime | None = None) -> list[Track]:
        """Retire every live track. Used on shutdown so no job is left dangling."""
        now = utcnow() if now is None else now
        for track in self._tracks.values():
            track.last_seen = min(track.last_seen, now)
            self._retired.append(track)
        self._tracks.clear()
        return self.take_retired()

    # -- internals ----------------------------------------------------------------
    def _may_confirm(self, track: Track) -> bool:
        return track.hits >= self.min_hits and track.age_seconds >= self.min_age_s

    def _associate(
        self, detections: Sequence[Detection]
    ) -> tuple[dict[int, Detection], list[Detection]]:
        """Greedily pair tracks with detections. Each side is used at most once."""
        if not self._tracks or not detections:
            return {}, list(detections)

        candidates: list[tuple[float, int, int]] = []
        for track_id, track in self._tracks.items():
            for det_index, detection in enumerate(detections):
                score = self._affinity(track.bbox, detection.bbox)
                if score > 0.0:
                    candidates.append((score, track_id, det_index))

        # Highest affinity first. Ties break on track id then detection index so the
        # result is deterministic and tests do not depend on dict ordering.
        candidates.sort(key=lambda c: (-c[0], c[1], c[2]))

        matches: dict[int, Detection] = {}
        used_detections: set[int] = set()
        for _score, track_id, det_index in candidates:
            if track_id in matches or det_index in used_detections:
                continue
            matches[track_id] = detections[det_index]
            used_detections.add(det_index)

        unmatched = [d for i, d in enumerate(detections) if i not in used_detections]
        return matches, unmatched

    def _affinity(self, track_box: BBox, detection_box: BBox) -> float:
        """Association score in (0, 1]; 0 means "not a candidate".

        IoU above the threshold is the primary signal. When boxes do not overlap at all
        — a vehicle that moved far between cycles, or a detection that jittered — fall
        back to centre proximity, scaled to the frame diagonal so it is
        resolution-independent. The fallback is capped below the IoU threshold so a
        genuine overlap always outranks a near miss.
        """
        iou = track_box.iou(detection_box)
        if iou >= self.iou_threshold:
            return iou
        if self._center_gate <= 0:
            return 0.0
        tx, ty = track_box.center
        dx, dy = detection_box.center
        distance = ((tx - dx) ** 2 + (ty - dy) ** 2) ** 0.5
        if distance >= self._center_gate:
            return 0.0
        proximity = 1.0 - distance / self._center_gate
        return min(proximity, self.iou_threshold * 0.99)

    def _retire_stale(self, now: datetime) -> None:
        """Remove tracks unseen for longer than ``max_age_s``.

        This is the duplicate-billing fix: a track is not retired because it was missed
        once, only because it has been absent for a sustained period.
        """
        stale = [tid for tid, t in self._tracks.items()
                 if (now - t.last_seen).total_seconds() > self.max_age_s]
        for track_id in stale:
            self._retired.append(self._tracks.pop(track_id))
