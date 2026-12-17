"""Site zones.

A car wash has a physical layout: cars arrive in a lane, get washed in a bay, and leave.
Encoding that layout is what makes "was this car washed?" answerable. Without it the only
available signal is "how long was the car in shot", which is what the original system
billed on and why it billed cars that were never served.

Polygon vertices are stored **normalised to 0.0-1.0** rather than in pixels, so a layout
drawn against a 1280x720 preview keeps working if the camera is later replaced with a
1920x1080 one. The original code's fixed 100-pixel gate silently broke on any resolution
change.
"""

from __future__ import annotations

import enum
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from .models import BBox

__all__ = ["ZoneRole", "Zone", "ZoneMap", "load_zones", "save_zones"]

Point = tuple[float, float]


class ZoneRole(enum.StrEnum):
    """What a zone means to the job state machine."""

    ENTRY = "entry"    # arrival lane: a vehicle here opens a job
    BAY = "bay"        # wash bay: dwell here is the primary wash signal
    EXIT = "exit"      # departure lane: a vehicle here is leaving
    IGNORE = "ignore"  # masked out, e.g. a public road in the corner of the frame


@dataclass(frozen=True, slots=True)
class Zone:
    """A named polygon on the camera's view."""

    name: str
    role: ZoneRole
    #: At least three vertices, each (x, y) with both in 0.0-1.0.
    polygon: tuple[Point, ...]

    def __post_init__(self) -> None:
        if len(self.polygon) < 3:
            raise ValueError(
                f"zone {self.name!r} needs at least 3 points, got {len(self.polygon)}")
        for px, py in self.polygon:
            if not (0.0 <= px <= 1.0 and 0.0 <= py <= 1.0):
                raise ValueError(
                    f"zone {self.name!r} point ({px}, {py}) is outside 0.0-1.0; "
                    "polygons are stored normalised, not in pixels")

    def contains_normalised(self, point: Point) -> bool:
        """Ray-casting point-in-polygon on normalised coordinates.

        Uses the standard crossing-number test. A point exactly on an edge may fall
        either way, which is acceptable: zone boundaries are drawn by hand and a
        sub-pixel ambiguity on the boundary cannot change a billing outcome.
        """
        px, py = point
        inside = False
        poly = self.polygon
        n = len(poly)
        j = n - 1
        for i in range(n):
            xi, yi = poly[i]
            xj, yj = poly[j]
            if (yi > py) != (yj > py):
                # x coordinate where edge i-j crosses the horizontal line y = py
                x_cross = xi + (py - yi) * (xj - xi) / (yj - yi)
                if px < x_cross:
                    inside = not inside
            j = i
        return inside

    def contains_pixel(self, point: Point, width: int, height: int) -> bool:
        """As ``contains_normalised`` but taking a pixel point and the frame size."""
        if width <= 0 or height <= 0:
            return False
        return self.contains_normalised((point[0] / width, point[1] / height))

    def pixel_polygon(self, width: int, height: int) -> list[tuple[int, int]]:
        """Vertices in pixels, for drawing."""
        return [(round(px * width), round(py * height)) for px, py in self.polygon]

    def bounding_box(self, width: int, height: int) -> BBox:
        """Pixel bounding box of the polygon — used to crop a region of interest."""
        xs = [px * width for px, _ in self.polygon]
        ys = [py * height for _, py in self.polygon]
        return BBox.from_xyxy(min(xs), min(ys), max(xs), max(ys)).clipped(width, height)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "role": str(self.role),
                "polygon": [list(p) for p in self.polygon]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Zone:
        try:
            role = ZoneRole(str(data.get("role", "bay")).lower())
        except ValueError as exc:
            raise ValueError(
                f"unknown zone role {data.get('role')!r}; "
                f"expected one of {[str(r) for r in ZoneRole]}") from exc
        polygon = tuple((float(p[0]), float(p[1])) for p in data["polygon"])
        return cls(name=str(data["name"]), role=role, polygon=polygon)

    @classmethod
    def rectangle(cls, name: str, role: ZoneRole,
                  x1: float, y1: float, x2: float, y2: float) -> Zone:
        """Convenience builder for an axis-aligned rectangular zone."""
        return cls(name, role, ((x1, y1), (x2, y1), (x2, y2), (x1, y2)))


class ZoneMap:
    """The set of zones for one camera, with the lookups the pipeline needs."""

    def __init__(self, zones: Iterable[Zone] = ()) -> None:
        self._zones: tuple[Zone, ...] = tuple(zones)
        names = [z.name for z in self._zones]
        duplicates = {n for n in names if names.count(n) > 1}
        if duplicates:
            raise ValueError(f"duplicate zone names: {sorted(duplicates)}")

    def __iter__(self):
        return iter(self._zones)

    def __len__(self) -> int:
        return len(self._zones)

    def __bool__(self) -> bool:
        return bool(self._zones)

    @property
    def zones(self) -> tuple[Zone, ...]:
        return self._zones

    def by_role(self, role: ZoneRole) -> tuple[Zone, ...]:
        return tuple(z for z in self._zones if z.role is role)

    @property
    def bays(self) -> tuple[Zone, ...]:
        return self.by_role(ZoneRole.BAY)

    def get(self, name: str) -> Zone | None:
        return next((z for z in self._zones if z.name == name), None)

    def zones_for(self, bbox: BBox, width: int, height: int) -> tuple[str, ...]:
        """Names of the zones containing a vehicle's ground point.

        Tested at ``bbox.bottom_center`` — see ``BBox.bottom_center`` for why.
        """
        point = bbox.bottom_center
        return tuple(z.name for z in self._zones if z.contains_pixel(point, width, height))

    def is_ignored(self, bbox: BBox, width: int, height: int) -> bool:
        """True if the vehicle's ground point sits in an IGNORE zone."""
        point = bbox.bottom_center
        return any(z.contains_pixel(point, width, height)
                   for z in self.by_role(ZoneRole.IGNORE))

    def in_bay(self, bbox: BBox, width: int, height: int) -> bool:
        point = bbox.bottom_center
        return any(z.contains_pixel(point, width, height) for z in self.bays)

    def to_list(self) -> list[dict[str, Any]]:
        return [z.to_dict() for z in self._zones]

    @classmethod
    def from_list(cls, data: Sequence[dict[str, Any]]) -> ZoneMap:
        return cls(Zone.from_dict(d) for d in data)

    @classmethod
    def default(cls) -> ZoneMap:
        """A sane starting layout: the middle half of the frame is the wash bay.

        Deliberately crude. It exists so a first run does something sensible and the
        operator has a shape to drag, not so it fits anyone's actual forecourt.
        """
        return cls([
            Zone.rectangle("Wash bay", ZoneRole.BAY, 0.25, 0.30, 0.75, 0.95),
        ])


def load_zones(path: str | Path) -> ZoneMap:
    """Read zones from JSON, falling back to the default layout if absent.

    A malformed file raises rather than silently reverting to defaults: an operator who
    has drawn a layout needs to know it was rejected, not discover later that the
    system has been billing against a rectangle it invented.
    """
    file_path = Path(path)
    if not file_path.is_file():
        return ZoneMap.default()
    try:
        data = json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{file_path} is not valid JSON: {exc}") from exc
    if isinstance(data, dict):
        data = data.get("zones", [])
    return ZoneMap.from_list(data)


def save_zones(zone_map: ZoneMap, path: str | Path) -> Path:
    """Write zones as JSON, atomically."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = file_path.with_suffix(file_path.suffix + ".tmp")
    tmp.write_text(json.dumps({"zones": zone_map.to_list()}, indent=2) + "\n",
                   encoding="utf-8")
    tmp.replace(file_path)
    return file_path
