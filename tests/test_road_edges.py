"""Carriageway edges measured on the photo (road_edges), and what the measuring and the lane reader stand on: shapes
drawn with their holes, greenery that was drawn over a street, and measured outlines taking the widened lines' place."""

import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import LineString, Point, Polygon, box

from archi.site import lane_detect as LD
from archi.site import road_edges, road_surface
from archi.site import roads as road_shapes

E0, N0, SIDE, PIXEL = 500000.0, 300000.0, 60.0, 0.1


def _road(y, width=4.0, **more):
    return {"id": "w1", "level": "road", "width_m": width, "line": [[E0, N0 + y], [E0 + SIDE, N0 + y]], **more}


def _photo(tmp_path, south, north):
    """Speckled asphalt between `south` and `north` metres, brown earth around it."""
    rng = np.random.default_rng(3)
    size = int(SIDE / PIXEL)
    rgb = np.empty((size, size, 3))
    rgb[:] = (168, 140, 105)
    rgb[int((SIDE - north) / PIXEL):int((SIDE - south) / PIXEL)] = (95, 95, 98)
    rgb += rng.normal(0, 4, rgb.shape)
    path = tmp_path / "photo.png"
    Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(path)
    return LD.Photo(path, {"bbox": [E0, N0, E0 + SIDE, N0 + SIDE], "pixel_m": PIXEL})


def _earth(y0, y1):
    return [[[E0, N0 + y0], [E0 + SIDE, N0 + y0], [E0 + SIDE, N0 + y1], [E0, N0 + y1]]]


LAND = {"squares": [_earth(0, 20), _earth(45, 60)]}  # ground the vote learns as not the road


def test_edges_follow_the_asphalt_when_the_line_is_off_centre_and_too_narrow(tmp_path):
    # ten metres of asphalt, the way's line 3 m from its south edge and said to be 4 m wide
    photo = _photo(tmp_path, 27.0, 37.0)
    found = road_edges.measure(photo, [_road(30.0)], [], LAND)
    assert len(found) == 1
    south, north = found[0]["polygon"].bounds[1] - N0, found[0]["polygon"].bounds[3] - N0
    assert abs(south - 27.0) < 0.6 and abs(north - 37.0) < 0.6
    assert abs(found[0]["width_m"] - 10.0) < 0.8


def _net(south, north):
    """A network's share of road, 1 between `south` and `north` metres."""
    size = int(SIDE / PIXEL)
    share = np.zeros((size, size), dtype=np.float32)
    share[int((SIDE - north) / PIXEL):int((SIDE - south) / PIXEL)] = 1.0
    return share


def test_a_network_sets_the_edges_where_the_asphalt_goes_on(tmp_path):
    # ten metres of the same asphalt, of which the network calls only the southern seven a road
    photo = _photo(tmp_path, 27.0, 37.0)
    found = road_edges.measure(photo, [_road(30.0)], [], LAND, road=_net(27.0, 34.0))
    south, north = found[0]["polygon"].bounds[1] - N0, found[0]["polygon"].bounds[3] - N0
    assert abs(south - 27.0) < 0.6 and abs(north - 34.0) < 0.6


def test_where_the_network_sees_no_road_the_photo_decides(tmp_path):
    photo = _photo(tmp_path, 27.0, 37.0)
    alone = road_edges.measure(photo, [_road(30.0)], [], LAND)
    blind = road_edges.measure(photo, [_road(30.0)], [], LAND, road=np.zeros((600, 600), dtype=np.float32))
    assert blind[0]["polygon"].equals(alone[0]["polygon"])


def _north_edge(tmp_path, other):
    """The north edge of a way at 30 m on asphalt from 27 to 43 m, with another line running beside it."""
    found = road_edges.measure(_photo(tmp_path, 27.0, 43.0), [_road(30.0), {**_road(0.0), "id": "w2", **other}], [],
                               road=_net(27.0, 43.0))
    return next(f for f in found if f["id"] == "w1")["polygon"].bounds[3] - N0


def _line(y):
    return [[E0, N0 + y], [E0 + SIDE, N0 + y]]


def test_an_edge_stops_at_the_next_road_and_at_a_track_beside_the_street(tmp_path):
    assert _north_edge(tmp_path, {"line": _line(40.0)}) < 38.3  # the other road's own near edge is at 38
    assert _north_edge(tmp_path, {"line": _line(38.0), "level": "rail"}) < 36.8
    assert _north_edge(tmp_path, {"line": _line(33.0), "level": "rail", "brunnel": "bridge", "layer": 1}) < 32.0


def test_a_fork_a_service_lane_and_a_track_in_the_street_stop_nothing(tmp_path):
    for other in ({"line": _line(33.0)}, {"line": _line(40.0), "subclass": "service"},
                  {"line": _line(31.5), "level": "rail"}):
        assert _north_edge(tmp_path, other) > 40.0


def test_service_ways_are_not_measured(tmp_path):
    assert road_edges.measure(_photo(tmp_path, 27.0, 33.0), [_road(30.0, subclass="service")], [], LAND) == []


def test_mask_leaves_holes_out_and_a_hole_wipes_out_no_other_shape():
    ring = box(0, 0, 10, 10).difference(box(3, 3, 7, 7))
    inside = box(4, 4, 5, 5)
    for shapes in ([ring, inside], [inside, ring]):
        m = LD._mask(shapes, (0, 0, 11, 11), lambda xy: [(x, y) for x, y in xy])
        assert m[1, 1] and m[4, 4] and not m[6, 6]


def test_greenery_drawn_over_a_street_is_no_barrier():
    over_street = [[[E0, N0], [E0 + 60, N0], [E0 + 60, N0 + 60], [E0, N0 + 60]]]
    lawn = [[[E0, N0 + 40], [E0 + 60, N0 + 40], [E0 + 60, N0 + 60], [E0, N0 + 60]]]
    kept = road_surface.greenery_of({"low": [over_street, lawn]}, [_road(30.0)])
    assert [round(a.area) for a in kept] == [1200]


def test_measured_outlines_take_the_place_of_the_widened_line():
    measured = [[[E0, N0 + 27], [E0 + 60, N0 + 27], [E0 + 60, N0 + 37], [E0, N0 + 37]]]
    aisle = {"id": "w2", "level": "road", "width_m": 4.0, "subclass": "service",
             "line": [[E0 + 30, N0 + 37], [E0 + 30, N0 + 55]]}
    shape = road_shapes.ground_carriageways([_road(30.0), aisle], {"measured": [measured]})
    assert shape.contains(Point(E0 + 10, N0 + 36))  # as measured, past the 4 m the way was given
    assert not shape.contains(Point(E0 + 10, N0 + 27 - 0.5))
    assert shape.contains(Point(E0 + 30, N0 + 50))  # the aisle that was not measured is still drawn
    assert shape.area < box(E0, N0 + 27, E0 + 60, N0 + 37).area + LineString(aisle["line"]).buffer(2.0).area + 1
