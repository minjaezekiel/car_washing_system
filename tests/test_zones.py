"""Zone geometry: point-in-polygon, roles, and resolution independence."""

from __future__ import annotations

import json

import pytest

from carwash.models import BBox
from carwash.zones import Zone, ZoneMap, ZoneRole, load_zones, save_zones


class TestZoneValidation:
    def test_needs_three_points(self):
        with pytest.raises(ValueError, match="at least 3 points"):
            Zone("z", ZoneRole.BAY, ((0.0, 0.0), (1.0, 1.0)))

    def test_rejects_pixel_coordinates(self):
        """Polygons are normalised; pixels here would silently mean the wrong area."""
        with pytest.raises(ValueError, match="outside 0.0-1.0"):
            Zone("z", ZoneRole.BAY, ((0, 0), (640, 0), (640, 480)))

    def test_rejects_an_unknown_role_and_lists_the_valid_ones(self):
        with pytest.raises(ValueError, match="unknown zone role"):
            Zone.from_dict({"name": "z", "role": "carpark",
                            "polygon": [[0, 0], [1, 0], [1, 1]]})

    def test_duplicate_names_are_rejected(self):
        zone = Zone.rectangle("Bay", ZoneRole.BAY, 0, 0, 1, 1)
        with pytest.raises(ValueError, match="duplicate zone names"):
            ZoneMap([zone, zone])


class TestPointInPolygon:
    @pytest.fixture
    def square(self) -> Zone:
        return Zone.rectangle("sq", ZoneRole.BAY, 0.2, 0.2, 0.8, 0.8)

    @pytest.mark.parametrize("point,inside", [
        ((0.5, 0.5), True),
        ((0.25, 0.25), True),
        ((0.75, 0.75), True),
        ((0.1, 0.5), False),
        ((0.9, 0.5), False),
        ((0.5, 0.1), False),
        ((0.5, 0.9), False),
        ((0.0, 0.0), False),
        ((1.0, 1.0), False),
    ])
    def test_square(self, square, point, inside):
        assert square.contains_normalised(point) is inside

    def test_triangle(self):
        triangle = Zone("tri", ZoneRole.BAY, ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)))
        assert triangle.contains_normalised((0.1, 0.1)) is True
        assert triangle.contains_normalised((0.9, 0.9)) is False
        assert triangle.contains_normalised((0.4, 0.4)) is True

    def test_concave_polygon(self):
        """An L shape: the notch must not be counted as inside."""
        l_shape = Zone("L", ZoneRole.BAY, (
            (0.1, 0.1), (0.9, 0.1), (0.9, 0.4), (0.4, 0.4), (0.4, 0.9), (0.1, 0.9)))
        assert l_shape.contains_normalised((0.2, 0.2)) is True   # in the foot
        assert l_shape.contains_normalised((0.8, 0.2)) is True   # in the arm
        assert l_shape.contains_normalised((0.7, 0.7)) is False  # in the notch

    def test_a_vertex_does_not_crash(self):
        """Boundary points may fall either way; they must not raise."""
        square = Zone.rectangle("sq", ZoneRole.BAY, 0.2, 0.2, 0.8, 0.8)
        for point in ((0.2, 0.2), (0.8, 0.8), (0.2, 0.5), (0.5, 0.8)):
            assert isinstance(square.contains_normalised(point), bool)


class TestResolutionIndependence:
    """The same layout must mean the same thing after a camera upgrade."""

    @pytest.fixture
    def zones(self) -> ZoneMap:
        return ZoneMap([Zone.rectangle("Bay", ZoneRole.BAY, 0.25, 0.30, 0.75, 0.95)])

    @pytest.mark.parametrize("width,height", [
        (640, 480), (1280, 720), (1920, 1080), (3840, 2160), (800, 600),
    ])
    def test_the_same_relative_position_resolves_the_same(self, zones, width, height):
        # A vehicle whose wheels sit at 50% across, 70% down: inside the bay.
        box = BBox(int(width * 0.40), int(height * 0.40),
                   int(width * 0.20), int(height * 0.30))
        assert zones.in_bay(box, width, height) is True

    @pytest.mark.parametrize("width,height", [(640, 480), (1920, 1080)])
    def test_a_vehicle_outside_resolves_the_same(self, zones, width, height):
        box = BBox(0, 0, int(width * 0.1), int(height * 0.1))
        assert zones.in_bay(box, width, height) is False

    def test_a_zero_size_frame_does_not_divide_by_zero(self, zones):
        assert zones.in_bay(BBox(0, 0, 10, 10), 0, 0) is False


class TestGroundPoint:
    """Zone membership is tested at the bottom edge, not the box centre."""

    def test_a_tall_box_is_judged_by_its_wheels(self):
        zones = ZoneMap([Zone.rectangle("Bay", ZoneRole.BAY, 0.0, 0.6, 1.0, 1.0)])
        # Centre at y=0.45 (outside the bay) but the bottom edge at y=0.8 (inside it).
        box = BBox(100, int(720 * 0.10), 200, int(720 * 0.70))
        assert box.center[1] / 720 == pytest.approx(0.45, abs=0.01)
        assert box.bottom_center[1] / 720 == pytest.approx(0.80, abs=0.01)
        assert zones.in_bay(box, 1280, 720) is True

    def test_bottom_center_is_the_midpoint_of_the_bottom_edge(self):
        assert BBox(10, 20, 100, 50).bottom_center == (60.0, 70.0)


class TestZoneMap:
    def test_roles_are_queryable(self, bay_zones):
        assert [z.name for z in bay_zones.bays] == ["Bay 1"]
        assert [z.name for z in bay_zones.by_role(ZoneRole.ENTRY)] == ["Entry"]
        assert bay_zones.by_role(ZoneRole.EXIT) == ()

    def test_zones_for_lists_every_containing_zone(self):
        zones = ZoneMap([
            Zone.rectangle("Outer", ZoneRole.ENTRY, 0.0, 0.0, 1.0, 1.0),
            Zone.rectangle("Inner", ZoneRole.BAY, 0.3, 0.3, 0.7, 0.7),
        ])
        box = BBox(600, 300, 80, 60)       # ground point at (640, 360) = (0.5, 0.5)
        assert set(zones.zones_for(box, 1280, 720)) == {"Outer", "Inner"}

    def test_ignore_zones_mask_vehicles_out(self):
        zones = ZoneMap([Zone.rectangle("Road", ZoneRole.IGNORE, 0.0, 0.0, 0.3, 1.0)])
        on_road = BBox(100, 300, 80, 60)
        on_site = BBox(900, 300, 80, 60)
        assert zones.is_ignored(on_road, 1280, 720) is True
        assert zones.is_ignored(on_site, 1280, 720) is False

    def test_empty_map_is_falsey(self):
        assert not ZoneMap([])
        assert ZoneMap.default()

    def test_default_layout_has_a_bay(self):
        assert ZoneMap.default().bays

    def test_bounding_box_is_clipped_to_the_frame(self):
        zone = Zone.rectangle("Bay", ZoneRole.BAY, 0.0, 0.5, 1.0, 1.0)
        box = zone.bounding_box(1280, 720)
        assert box.as_xyxy() == (0, 360, 1280, 720)


class TestPersistence:
    def test_round_trip(self, tmp_path, bay_zones):
        path = tmp_path / "zones.json"
        save_zones(bay_zones, path)
        loaded = load_zones(path)
        assert loaded.to_list() == bay_zones.to_list()

    def test_missing_file_gives_the_default_layout(self, tmp_path):
        loaded = load_zones(tmp_path / "absent.json")
        assert loaded.bays

    def test_malformed_json_raises_rather_than_silently_defaulting(self, tmp_path):
        """An operator must learn their layout was rejected, not bill against a guess."""
        path = tmp_path / "zones.json"
        path.write_text("{not json")
        with pytest.raises(ValueError, match="not valid JSON"):
            load_zones(path)

    def test_a_bare_list_is_accepted_as_well_as_an_object(self, tmp_path):
        path = tmp_path / "zones.json"
        path.write_text(json.dumps([
            {"name": "Bay", "role": "bay", "polygon": [[0, 0], [1, 0], [1, 1]]}]))
        assert len(load_zones(path)) == 1

    def test_saving_is_atomic(self, tmp_path, bay_zones):
        path = tmp_path / "zones.json"
        save_zones(bay_zones, path)
        save_zones(bay_zones, path)
        assert not list(tmp_path.glob("*.tmp"))
