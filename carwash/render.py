"""Drawing the operator's view.

Kept separate from the pipeline so annotation can be tested on a synthetic frame, and so
the pipeline never pays for drawing when nobody is watching the stream.

The original drew overlays only on frames that ran detection — one in thirty — so the
operator saw twenty-nine bare frames then one with boxes, which read as a broken feed.
Here the pipeline caches its latest tracks and this module draws them on every frame.
"""

from __future__ import annotations

import cv2
import numpy as np

from .models import BBox, JobStatus, Track
from .zones import ZoneMap, ZoneRole

__all__ = ["annotate", "draw_zones", "draw_tracks", "encode_jpeg"]

# BGR. Chosen to stay distinguishable on a washed-out outdoor camera image.
_COLOUR_TRACK = (80, 220, 80)
_COLOUR_TRACK_UNCONFIRMED = (120, 180, 220)
_COLOUR_BAY = (60, 170, 255)
_COLOUR_ENTRY = (200, 180, 70)
_COLOUR_EXIT = (170, 120, 220)
_COLOUR_IGNORE = (110, 110, 110)
_COLOUR_TEXT = (255, 255, 255)
_COLOUR_PANEL = (28, 28, 30)

_ZONE_COLOURS = {
    ZoneRole.BAY: _COLOUR_BAY,
    ZoneRole.ENTRY: _COLOUR_ENTRY,
    ZoneRole.EXIT: _COLOUR_EXIT,
    ZoneRole.IGNORE: _COLOUR_IGNORE,
}

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _label(frame: np.ndarray, text: str, origin: tuple[int, int],
           colour: tuple[int, int, int], scale: float = 0.5,
           thickness: int = 1) -> None:
    """Draw text on a filled plate so it stays readable over any background."""
    (text_w, text_h), baseline = cv2.getTextSize(text, _FONT, scale, thickness)
    x, y = origin
    y = max(y, text_h + 4)
    cv2.rectangle(frame, (x, y - text_h - baseline - 2), (x + text_w + 6, y + 2),
                  _COLOUR_PANEL, -1)
    cv2.putText(frame, text, (x + 3, y - baseline + 1), _FONT, scale, colour,
                thickness, cv2.LINE_AA)


def draw_zones(frame: np.ndarray, zones: ZoneMap, *, fill: bool = True) -> np.ndarray:
    """Outline each zone and name it."""
    if not zones:
        return frame
    height, width = frame.shape[:2]
    overlay = frame.copy() if fill else frame
    for zone in zones:
        colour = _ZONE_COLOURS.get(zone.role, _COLOUR_BAY)
        points = np.array(zone.pixel_polygon(width, height), dtype=np.int32)
        if fill:
            cv2.fillPoly(overlay, [points], colour)
        cv2.polylines(frame, [points], True, colour, 2, cv2.LINE_AA)
    if fill:
        # A light wash rather than a solid fill: the operator must still see the vehicle.
        cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)
    for zone in zones:
        points = zone.pixel_polygon(width, height)
        anchor = min(points, key=lambda p: (p[1], p[0]))
        _label(frame, f"{zone.name} ({zone.role})", (anchor[0], anchor[1] - 4),
               _ZONE_COLOURS.get(zone.role, _COLOUR_BAY), 0.45)
    return frame


def draw_tracks(frame: np.ndarray, tracks: list[Track], *,
                in_bay_ids: frozenset[int] = frozenset()) -> np.ndarray:
    """Box every tracked vehicle and label it with what the system knows."""
    for track in tracks:
        box = track.bbox
        confirmed = track.confirmed
        colour = _COLOUR_TRACK if confirmed else _COLOUR_TRACK_UNCONFIRMED
        thickness = 2 if confirmed else 1
        cv2.rectangle(frame, (box.x, box.y), (box.x2, box.y2), colour, thickness)

        # The ground point zone membership is tested at, so a misdrawn zone is visible
        # rather than merely puzzling.
        ground_x, ground_y = (int(v) for v in box.bottom_center)
        cv2.circle(frame, (ground_x, ground_y), 4, colour, -1, cv2.LINE_AA)

        parts = [f"#{track.track_id}", track.label]
        if not confirmed:
            parts.append("(confirming)")
        elif track.track_id in in_bay_ids:
            bay_seconds = sum(track.dwell.values())
            parts.append(f"in bay {int(bay_seconds // 60)}:{int(bay_seconds % 60):02d}")
        if track.misses:
            parts.append(f"missed x{track.misses}")
        _label(frame, "  ".join(parts), (box.x, box.y - 4), colour)
    return frame


def annotate(frame: np.ndarray, *, tracks: list[Track] | None = None,
             zones: ZoneMap | None = None, status_lines: list[str] | None = None,
             in_bay_ids: frozenset[int] = frozenset(),
             copy: bool = True) -> np.ndarray:
    """Produce the operator's annotated view of a frame."""
    canvas = frame.copy() if copy else frame
    if zones is not None:
        draw_zones(canvas, zones)
    if tracks:
        draw_tracks(canvas, tracks, in_bay_ids=in_bay_ids)
    if status_lines:
        y = 24
        for line in status_lines:
            _label(canvas, line, (10, y), _COLOUR_TEXT, 0.55)
            y += 26
    return canvas


def encode_jpeg(frame: np.ndarray, quality: int = 70,
                max_width: int | None = None) -> bytes | None:
    """Encode a frame as JPEG for the MJPEG stream.

    Returns ``None`` rather than raising if encoding fails: a dropped stream frame must
    not take down the pipeline.
    """
    if frame is None or frame.size == 0:
        return None
    if max_width and frame.shape[1] > max_width:
        scale = max_width / frame.shape[1]
        frame = cv2.resize(frame, (max_width, max(1, int(frame.shape[0] * scale))),
                           interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".jpg", frame,
                              [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return buffer.tobytes() if ok else None
