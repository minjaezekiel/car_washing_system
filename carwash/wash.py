"""Deciding whether a vehicle was actually washed.

The brief asks the system to "check whether the car is washed or not". The original
system did not attempt this at all; it billed for time on camera.

**What this module does not claim.** It does not classify a car as clean or dirty from
its appearance. That is unreliable in practice — lighting, paint colour, camera white
balance and viewing angle all swamp the signal, and a confidently wrong answer here
charges a real customer real money. Instead this module gathers *circumstantial
evidence* and reports it with its reasoning, so a human can make the call in one click.

Three independent signals, each cheap to compute:

1. **Bay dwell** — the vehicle's ground point stayed inside a bay zone long enough for a
   wash to have happened. Necessary but not sufficient: a car can park in a bay.
2. **Bay activity** — the share of the bay region showing motion while the vehicle was
   there. Staff, hoses and brushes moving around a stationary car. This is the signal
   that distinguishes "being washed" from "parked in the bay", and it is precisely the
   signal the original motion-only detector threw away by treating motion as the vehicle.
3. **Appearance change** — histogram distance between the vehicle's entry and exit crops.
   A washed car is wetter, darker and more specular than a dry dusty one. Weakest of the
   three; it is a tie-breaker, never decisive alone.

A wash is reported when at least ``min_signals`` of the three pass. By default that is
two of three, so no single signal can bill a customer on its own.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import WashSettings
from .models import BBox, WashVerdict

log = logging.getLogger(__name__)

__all__ = ["WashSignals", "WashEvaluator", "evaluate_wash"]


@dataclass(slots=True)
class WashSignals:
    """The accumulated evidence for one vehicle's visit."""

    bay_seconds: float = 0.0
    #: Running mean of per-sample bay motion, in 0.0-1.0.
    activity_score: float = 0.0
    #: Histogram distance between entry and exit crops, in 0.0-1.0.
    appearance_delta: float = 0.0
    _activity_samples: int = 0

    def add_activity_sample(self, value: float) -> None:
        """Fold one activity sample into the running mean.

        A mean rather than a peak: a single frame of someone walking past should not
        count as a wash, but sustained work around the vehicle should.
        """
        value = float(min(max(value, 0.0), 1.0))
        self._activity_samples += 1
        self.activity_score += (value - self.activity_score) / self._activity_samples

    @property
    def activity_samples(self) -> int:
        return self._activity_samples


def evaluate_wash(signals: WashSignals, settings: WashSettings) -> WashVerdict:
    """Turn evidence into a verdict plus the reasoning behind it.

    Pure function of its inputs — no frames, no clock, no I/O — so the policy is
    exhaustively testable without a camera.
    """
    reasons: list[str] = []
    passed = 0

    dwell_ok = signals.bay_seconds >= settings.min_bay_seconds
    if dwell_ok:
        passed += 1
        reasons.append(
            f"in wash bay {signals.bay_seconds:.0f}s "
            f"(threshold {settings.min_bay_seconds:.0f}s)")
    else:
        reasons.append(
            f"only {signals.bay_seconds:.0f}s in wash bay "
            f"(needs {settings.min_bay_seconds:.0f}s)")

    activity_ok = signals.activity_score >= settings.min_activity_score
    if activity_ok:
        passed += 1
        reasons.append(
            f"bay activity {signals.activity_score:.3f} "
            f"(threshold {settings.min_activity_score:.3f})")
    elif signals.activity_samples == 0:
        reasons.append("no bay activity measured")
    else:
        reasons.append(
            f"little bay activity {signals.activity_score:.3f} "
            f"(needs {settings.min_activity_score:.3f})")

    appearance_ok = signals.appearance_delta >= settings.min_appearance_delta
    if appearance_ok:
        passed += 1
        reasons.append(
            f"appearance changed {signals.appearance_delta:.3f} "
            f"(threshold {settings.min_appearance_delta:.3f})")
    else:
        reasons.append(
            f"appearance barely changed {signals.appearance_delta:.3f} "
            f"(needs {settings.min_appearance_delta:.3f})")

    required = max(1, min(int(settings.min_signals), 3))
    washed = passed >= required

    # Bay dwell is a hard prerequisite. Without it the vehicle was never in a position
    # to be washed, whatever the other two signals say — a car idling in the entry lane
    # beside a busy bay can pick up activity and lighting changes it did not earn.
    if washed and not dwell_ok:
        washed = False
        reasons.append("rejected: a vehicle that never dwelt in a bay cannot be washed")

    reasons.insert(0, f"{passed}/3 signals passed, {required} required "
                      f"→ {'washed' if washed else 'not washed'}")
    score = passed / 3.0
    return WashVerdict(washed=washed, score=score, reasons=tuple(reasons))


class WashEvaluator:
    """Measures the two frame-derived signals: bay activity and appearance change.

    Holds one background subtractor per bay zone. MOG2 is used here for what it is
    genuinely good at — measuring *how much is moving* in a fixed region — rather than
    for deciding *what* is moving, which is what the original system misused it for.
    """

    #: Frames a subtractor must see before its output means anything. MOG2 has no
    #: background model on its first frames and reports the entire region as moving;
    #: counting that as activity would hand every vehicle a free "washed" signal.
    WARMUP_FRAMES = 10

    def __init__(self, settings: WashSettings) -> None:
        self.settings = settings
        self._subtractors: dict[str, cv2.BackgroundSubtractorMOG2] = {}
        self._frames_seen: dict[str, int] = {}

    def reset(self) -> None:
        self._subtractors.clear()
        self._frames_seen.clear()

    def is_warm(self, zone_name: str) -> bool:
        """True once this zone's background model is usable.

        Strictly greater: the first ``WARMUP_FRAMES`` samples are discarded outright, so
        the count must pass the threshold rather than reach it.
        """
        return self._frames_seen.get(zone_name, 0) > self.WARMUP_FRAMES

    def _subtractor(self, zone_name: str) -> cv2.BackgroundSubtractorMOG2:
        subtractor = self._subtractors.get(zone_name)
        if subtractor is None:
            subtractor = cv2.createBackgroundSubtractorMOG2(
                history=500, varThreshold=32, detectShadows=False)
            self._subtractors[zone_name] = subtractor
        return subtractor

    def measure_activity(self, frame: np.ndarray, region: BBox,
                         zone_name: str = "bay") -> float | None:
        """Fraction of the region's pixels that are moving, in 0.0-1.0.

        Returns ``None`` while the zone's background model is still warming up, so the
        caller can skip the sample instead of folding a meaningless value into the mean.
        Returns ``None`` for a degenerate region too, rather than raising: a misdrawn
        zone should starve the signal, not crash the pipeline mid-shift.
        """
        if region.w <= 1 or region.h <= 1:
            return None
        height, width = frame.shape[:2]
        region = region.clipped(width, height)
        if region.w <= 1 or region.h <= 1:
            return None
        patch = frame[region.y:region.y2, region.x:region.x2]
        if patch.size == 0:
            return None
        # Downscale before subtraction: the signal is a ratio, so resolution adds cost
        # without adding information.
        if patch.shape[1] > 320:
            scale = 320 / patch.shape[1]
            patch = cv2.resize(patch, (320, max(1, int(patch.shape[0] * scale))),
                               interpolation=cv2.INTER_AREA)
        mask = self._subtractor(zone_name).apply(patch)
        self._frames_seen[zone_name] = self._frames_seen.get(zone_name, 0) + 1
        if not self.is_warm(zone_name):
            return None
        # Open to drop speckle from sensor noise and compression artefacts.
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        return float(np.count_nonzero(mask > 127)) / float(mask.size)

    @staticmethod
    def appearance_delta(entry_crop: np.ndarray | None,
                         exit_crop: np.ndarray | None) -> float:
        """Histogram distance between two crops of the same vehicle, in 0.0-1.0.

        Compares hue/saturation jointly plus value separately. A wash mostly moves
        *value* (wet paint is darker and glossier) while leaving hue alone, so weighting
        value more heavily than colour tracks the effect of interest and is less
        sensitive to the vehicle simply being at a different angle.
        """
        if entry_crop is None or exit_crop is None:
            return 0.0
        if entry_crop.size == 0 or exit_crop.size == 0:
            return 0.0
        try:
            size = (96, 96)
            a = cv2.cvtColor(cv2.resize(entry_crop, size, interpolation=cv2.INTER_AREA),
                             cv2.COLOR_BGR2HSV)
            b = cv2.cvtColor(cv2.resize(exit_crop, size, interpolation=cv2.INTER_AREA),
                             cv2.COLOR_BGR2HSV)
        except cv2.error:
            return 0.0

        hs_a = cv2.calcHist([a], [0, 1], None, [30, 32], [0, 180, 0, 256])
        hs_b = cv2.calcHist([b], [0, 1], None, [30, 32], [0, 180, 0, 256])
        cv2.normalize(hs_a, hs_a, 0, 1, cv2.NORM_MINMAX)
        cv2.normalize(hs_b, hs_b, 0, 1, cv2.NORM_MINMAX)
        colour_distance = 1.0 - float(
            cv2.compareHist(hs_a, hs_b, cv2.HISTCMP_CORREL))

        v_a = cv2.calcHist([a], [2], None, [32], [0, 256])
        v_b = cv2.calcHist([b], [2], None, [32], [0, 256])
        cv2.normalize(v_a, v_a, 0, 1, cv2.NORM_MINMAX)
        cv2.normalize(v_b, v_b, 0, 1, cv2.NORM_MINMAX)
        value_distance = 1.0 - float(cv2.compareHist(v_a, v_b, cv2.HISTCMP_CORREL))

        combined = 0.35 * colour_distance + 0.65 * value_distance
        # compareHist CORREL can return negative correlation, giving a distance above 1.
        return float(min(max(combined, 0.0), 1.0))

    def evaluate(self, signals: WashSignals) -> WashVerdict:
        return evaluate_wash(signals, self.settings)
