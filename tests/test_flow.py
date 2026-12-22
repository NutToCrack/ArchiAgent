"""The direction field (site/flow.py) on a bare grid: the way's prior by the right-hand rule, a stroke's course,
an arrow overruling the prior along its lane."""

from __future__ import annotations

import numpy as np
import pytest

from archi.site import flow


class _Photo:
    """A 200 x 100 m photo at 0.25 m pixels, its north-west corner at (0, 100)."""

    def __init__(self):
        self.e0, self.n0, self.e1, self.n1 = 0.0, 0.0, 200.0, 100.0
        self.pixel = 0.25
        self.w, self.h = 800, 400
        self.px_e = self.px_n = 0.25


ROAD = {"id": "osm-1", "level": "road", "kind": "secondary", "width_m": 8.0, "oneway": False,
        "line": [[0.0, 50.0], [200.0, 50.0]]}


def _bearing(v):
    return np.degrees(np.arctan2(v[0], v[1])) % 360.0


def _road(photo):
    road = np.zeros((photo.h, photo.w), dtype=bool)
    road[180:220] = True  # the carriageway, 46 to 54 m north
    return road


def test_a_two_way_road_travels_east_south_of_its_line_and_west_north_of_it():
    photo = _Photo()
    field = flow.build(photo, _road(photo), [], [], [ROAD])
    pts = np.array([[100.0, 47.5], [100.0, 52.5], [100.0, 50.0], [100.0, 80.0]])
    travel = field.travel_at(pts)
    assert _bearing(travel[0]) == pytest.approx(90.0, abs=2.0)  # south of the way: eastbound
    assert _bearing(travel[1]) == pytest.approx(270.0, abs=2.0)  # north of it: westbound
    assert not travel[2].any() and not travel[3].any()  # the middle cancels, off the road nothing is known
    assert field.coherence_at(pts[:1])[0] > 0.9
    assert field.summary()["travel_known"] > 0.5


def test_a_stroke_bends_the_orientation_and_an_arrow_overrules_the_right_hand_rule():
    photo = _Photo()
    stroke = {"pts": np.array([[60.0, 52.0], [100.0, 56.0], [140.0, 60.0]])}  # a line climbing 1 in 10
    arrow = {"centre": [100.0, 52.5], "direction": [0.995, 0.0995]}  # in the north lane, yet going east
    field = flow.build(photo, np.ones((photo.h, photo.w), dtype=bool), [stroke], [arrow], [ROAD])
    v = field.orientation_at(np.array([[100.0, 56.0]]), like=np.array([1.0, 0.0]))[0]
    assert _bearing(v) == pytest.approx(84.3, abs=2.0)  # the stroke's course, not the way's
    # the arrow carries its travel along the lane for tens of metres both ways
    for e in (70.0, 100.0, 130.0):
        tv = field.travel_at(np.array([[e, 52.5 + (e - 100.0) * 0.1]]))[0]
        assert tv.any() and _bearing(tv) == pytest.approx(84.3, abs=6.0), (e, tv)
    # and not across the road: the south lane still goes east by the rule, and the far end of the north lane west
    assert _bearing(field.travel_at(np.array([[100.0, 47.0]]))[0]) == pytest.approx(90.0, abs=5.0)
    assert _bearing(field.travel_at(np.array([[10.0, 52.5]]))[0]) == pytest.approx(270.0, abs=5.0)


def test_a_line_between_opposite_flows_is_a_centre_line():
    photo = _Photo()
    field = flow.build(photo, np.ones((photo.h, photo.w), dtype=bool), [], [], [ROAD])
    centre = flow.sides_of_line(field, np.array([[20.0, 50.0], [180.0, 50.0]]))
    assert centre == {"left": "against", "right": "with", "role": "centre"}
    lane = flow.sides_of_line(field, np.array([[180.0, 47.0], [20.0, 47.0]]))  # drawn westwards, traffic east
    assert lane == {"left": "against", "right": "against", "role": "lane"}
    field = flow.build(photo, _road(photo), [], [], [ROAD])  # beyond the carriageway nothing is road
    edge = flow.sides_of_line(field, np.array([[20.0, 46.3], [180.0, 46.3]]))
    assert edge["role"] == "edge" and edge["left"] == "with" and edge["right"] is None
