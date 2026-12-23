"""Solid stop lines (P-12) read by the regulation's drawing: half a metre of paint across the lanes that stop, and none
of what only looks like it."""

from __future__ import annotations

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Polygon

from archi.site import bars, lane_trace, rows, zebras
from fixtures.paint import E0, N0, PAINT, Street, blocks, box, zebra


def _read(street, arrows=(), roads=()):
    """(solid stop lines, lines of blocks, what speaks against each band), as lane_trace.read_paint asks for them."""
    seen = street.look()
    lines = seen["roads"] + list(roads)
    for r in roads:
        half = r["width_m"] / 2
        seen["road"] |= street.share(box(-half, -30, half, 0))[..., 0] > 0.5
    paint, looked = lane_trace.paint_mask(seen["photo"], lines, [])[:2]
    look = zebras.Look(seen["bright"], seen["road"], seen["unseen"], seen["photo"], lines)
    crossings = look.find()
    found = bars.bands(paint, looked, seen["bright"], seen["road"], crossings, look.lines, seen["photo"])
    cycle, blocked = rows.find(look, seen["road"], crossings, seen["photo"], lines, found)
    return bars.find(found, crossings + cycle, blocked, list(arrows), look.lines), blocked, [z["against"] for z in found]


def _side_street(width=6.0):
    """A street that comes from the south to the middle of the picture."""
    return {"id": "osm-side", "level": "road", "kind": "residential", "width_m": width,
            "line": [[E0, N0 - 30], [E0, N0]]}


@pytest.mark.parametrize("turned", [0.0, 28.0])
def test_a_solid_line_across_the_lanes_that_stop(turned):
    street = Street(turned=turned, height=32.0 if turned else 20.0).paint(box(-0.25, -7.4, 0.25, -0.4))
    (x,), blocked, _ = _read(street)
    assert blocked == [] and (x["sign"], x["type"], x["kind"], x["road"]) == ("P-12", "continuous", "stop_line", "osm-1")
    assert (x["source"], x["guessed"], x["traced"], x["width_m"]) == ("orthophoto", False, True, 0.5)
    drawn = LineString(street.at([[0.0, -7.4], [0.0, -0.4]]))
    assert LineString(x["line"]).hausdorff_distance(drawn) < 0.12
    assert x["span_m"] == pytest.approx([-7.4, -0.4], abs=0.12)  # left of the road's course positive


def test_a_worn_line_half_in_the_shade_with_lane_lines_that_meet_it():
    street = Street().paint(box(-0.25, -7.4, 0.25, -0.4), left=0.7)
    street.paint(*[box(0.25, y - 0.06, 16, y + 0.06) for y in (-3.9, -0.4)])
    street.shade(box(-4, -9, 4, -4.5), light=0.45)
    (x,), blocked, _ = _read(street)
    assert blocked == [] and LineString(x["line"]).length == pytest.approx(7.0, abs=0.3)


def test_in_open_shade_white_paint_is_blue():
    """As much as this only there: the sky lights it. In the sun it is something else."""
    street = Street().paint(box(-0.25, -7.4, 0.25, -0.4)).shade(box(-9, -9, 9, 9), light=0.5, tint=(0.7, 0.95, 1.2))
    (x,), _, _ = _read(street)
    assert LineString(x["line"]).length == pytest.approx(7.0, abs=0.3)
    solid, _, reasons = _read(Street().paint(box(-0.25, -7.4, 0.25, -0.4), colour=(180, 196, 212)))
    assert solid == [] and reasons == [["colour"]]


def test_at_the_mouth_of_a_side_street_it_lies_along_the_main_road():
    """The nearest road is the main one, which the line does not cross: the side street's does."""
    street = Street(half=5.0).paint(box(-2.8, -5.0, 2.8, -4.5))
    (x,), _, _ = _read(street, roads=[_side_street()])
    assert x["road"] == "osm-side" and LineString(x["line"]).length == pytest.approx(5.6, abs=0.15)
    # and in the middle of the main road the same paint is none, whatever else crosses there
    street = Street(half=5.0).paint(box(-2.8, -0.25, 2.8, 0.25))
    assert _read(street, roads=[_side_street()])[0] == []


def test_blocks_are_blocks_and_the_line_beside_them_is_solid():
    """Three rectangles of one lane run together into a band as thick as a solid line's; its gaps say what it is."""
    painted = blocks("P-14", 6.0, -6.6, 3)
    street = Street().paint(*painted, left=0.55).paint(box(-6.25, -7.4, -5.75, -0.4))
    (solid,), (x,), _ = _read(street)
    assert solid["sign"] == "P-12" and LineString(solid["line"]).centroid.x - E0 == pytest.approx(-6.0, abs=0.1)
    assert x["sign"] == "P-14" and len(x["shape"]) == 3
    drawn = shapely.union_all([Polygon(r[0]) for r in x["shape"]])
    true = shapely.union_all([Polygon(np.array(g.exterior.coords) + (E0, N0)) for g in painted])
    assert drawn.intersection(true).area / drawn.union(true).area > 0.7


@pytest.mark.parametrize("what", ["a wide line", "a double line", "a kerb", "a van's front", "between two shadows",
                                  "between thin shadows", "a parapet", "pink slabs", "a zebra's last stripe",
                                  "stripes side by side", "an arrow"])
def test_what_is_no_stop_line(what):
    street, arrows, roads = Street(), [], []
    if what == "a wide line":  # P-7b, drawn across the lanes
        street.paint(box(-0.12, -7.4, 0.12, -0.4))
    elif what == "a double line":  # P-4
        street.paint(*[box(e - 0.06, -7.4, e + 0.06, -0.4) for e in (-0.12, 0.12)])
    elif what == "a kerb":  # with other ground behind it
        street.paint(box(-16, -8, 0, 8), colour=(125, 125, 128)).paint(box(-0.25, -7.4, 0.25, -0.4))
    elif what == "a van's front":
        street.paint(box(-0.25, -5, 0.25, -3.2))
    elif what == "between two shadows":  # the sun on bare asphalt
        street.shade(box(-9, -8, -0.25, 8), light=0.22).shade(box(0.25, -8, 9, 8), light=0.22)
    elif what == "between thin shadows":  # no brighter than paint would be, but warmer than its ground
        street.shade(box(-9, -8, -0.25, 8), light=0.6).shade(box(0.25, -8, 9, 8), light=0.6)
    elif what == "a parapet":  # which goes on, narrower, past both ends of the piece half a metre wide
        street.paint(box(-0.25, -4, 0.25, 3)).paint(box(-0.12, -9, 0.12, 8))
    elif what == "pink slabs":
        street.paint(box(-0.25, -7.4, 0.25, -0.4), colour=(205, 190, 180))
    elif what == "a zebra's last stripe":  # painted anew, off the beat of the zebra across the side street
        roads = [_side_street(9.0)]
        street.paint(*[box(x, -8, x + 0.5, -4) for x in np.arange(-4.5, 2.0)], box(3.1, -8, 3.6, -4))
    elif what == "stripes side by side":  # of a zebra too worn to be read
        street.paint(box(-0.25, -4, 0.25, -0.5), box(0.75, -4, 1.25, -0.5))
    else:
        street.paint(box(-0.25, -7.4, 0.25, -0.4))
        arrows = [Polygon([(E0 - 0.5, N0 - 8), (E0 + 0.5, N0 - 8), (E0 + 0.5, N0), (E0 - 0.5, N0)])]
    solid, _, _ = _read(street, arrows, roads)
    assert solid == []


def test_white_paint_alone_is_a_band():
    """What the readers of blocks and of solid lines start from: nothing speaks against half a metre of paint, and what
    speaks against another mark is said."""
    _, _, reasons = _read(Street().paint(box(-0.25, -7.4, 0.25, -0.4), colour=PAINT))
    assert reasons == [[]]
    _, _, reasons = _read(Street().paint(box(-0.25, -7.4, 0.25, -0.4), colour=(205, 190, 180)))
    assert reasons == [["colour"]]
    street = Street().paint(*zebra())
    assert _read(street)[2] == []  # a zebra's stripes are its own
