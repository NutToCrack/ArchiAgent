"""Hatched areas (P-21) read by laying their stripes over the photo's paint. On a drawn street."""

from __future__ import annotations

import numpy as np
import pytest
import shapely
import shapely.affinity
from shapely.geometry import LineString, Polygon

from archi.site import hatched, lane_trace, words
from fixtures.paint import E0, N0, Street, box, lay, zebra

GORE = Polygon([(-9.0, -1.5), (6.0, -3.2), (6.0, 1.4)])  # between two lanes that part
LENS = Polygon([(-9.0, 0.0), (-4.0, 1.7), (0.0, 2.1), (4.0, 1.7), (9.0, 0.0), (4.0, -1.7), (0.0, -2.1), (-4.0, -1.7)])


def _stripes(outline, deg, pitch=0.63, wide=0.24, start=0.1):
    """Slanting stripes inside an outline, `pitch` from middle to middle across them."""
    u, n = (np.array([np.cos(a), np.sin(a)]) for a in np.radians([deg, deg + 90.0]))
    lines = [LineString([(start + k * pitch) * n - 40 * u, (start + k * pitch) * n + 40 * u]) for k in range(-60, 60)]
    return shapely.union_all([line.buffer(wide / 2, cap_style="flat") for line in lines]).intersection(outline)


def _border(outline, open_side=None):
    """The continuous line round it, inside the outline; none along `open_side`, where there is a kerb."""
    ring = outline.difference(outline.buffer(-0.24, join_style="mitre"))
    return ring if open_side is None else ring.difference(open_side.buffer(0.3))


def _chevrons(outline, deg=45.0):
    """Two halves that meet on the axis y = 0."""
    x0, y0, x1, y1 = outline.bounds
    # the same step along the axis for both, so that the stripes meet
    return shapely.union_all([_stripes(outline.intersection(box(x0, 0, x1, y1)), deg, start=0.0),
                              _stripes(outline.intersection(box(x0, y0, x1, 0)), -deg, start=0.0)])


def _polygons(g):
    return [p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon" and not p.is_empty]


def _find(street, taken=(), every=False):
    photo, roads = street.look()["photo"], street.roads()
    _, looked, _, raw, unseen, contrast, _, _, road = lane_trace.paint_mask(photo, roads, [], None, with_raw=True)
    return hatched.find(contrast, unseen, road, lane_trace._marks(raw, looked, photo), list(taken), photo, every)


def _shape(rings, turned=0.0):
    """An entry's polygons in the street's own frame."""
    g = shapely.affinity.translate(hatched._shape_of(rings), -E0, -N0)
    return shapely.affinity.rotate(g, -turned, origin=(0, 0))


def _alike(a, b):
    return a.intersection(b).area / a.union(b).area


# ------------------------------------------------------------------------------------------------- what is hatching


@pytest.mark.parametrize("outline, deg", [(GORE, 40.0), (GORE, -50.0), (LENS, 60.0)])
@pytest.mark.parametrize("turned", [0.0, 28.0])
def test_an_area_is_read_with_its_outline_and_its_stripes(outline, deg, turned):
    paint = shapely.union_all([_stripes(outline, deg), _border(outline)])
    street = Street(turned=turned, height=30.0 if turned else 20.0).paint(*_polygons(paint))
    (h,) = _find(street)
    assert (h["id"], h["type"], h["sign"], h["source"]) == ("hatching-0", "hatching", "P-21a", "orthophoto")
    assert (h["guessed"], h["traced"]) == (False, True)
    assert _alike(_shape(h["outline"], turned), outline) > 0.93
    assert _alike(_shape(h["shape"], turned), paint) > 0.75
    assert h["area_m2"] == pytest.approx(outline.area, rel=0.05)
    pieces = _polygons(_stripes(outline.buffer(-0.24), deg))
    assert abs(h["stripes"] - sum(p.area > 0.1 for p in pieces)) <= 2


def test_chevrons_are_one_area_and_meet_on_their_axis():
    paint = shapely.union_all([_chevrons(LENS), _border(LENS)])
    (h,) = _find(Street().paint(*_polygons(paint)))
    assert _alike(_shape(h["outline"]), LENS) > 0.93 and _alike(_shape(h["shape"]), paint) > 0.7
    on_axis = _shape(h["shape"]).intersection(LineString([(-5, 0), (5, 0)]))
    drawn = paint.intersection(LineString([(-5, 0), (5, 0)]))
    assert on_axis.length == pytest.approx(drawn.length, rel=0.3)


def test_worn_stripes_a_car_and_a_wire_leave_the_outline_as_it_is():
    paint = shapely.union_all([_stripes(GORE, 40.0), _border(GORE)])
    street = Street(asphalt=(122, 122, 126)).paint(*_polygons(paint), left=0.7).car(3.0, -0.8)
    street.paint(box(-3.1, -9, -3.0, 9), colour=(40, 42, 46))
    (h,) = _find(street)
    assert _alike(_shape(h["outline"]), GORE) > 0.85


@pytest.mark.parametrize("outline, deg", [
    (box(-7, -0.5, 7, 0.5), 45.0),  # a strip a metre wide: its stripes are as short as the gaps between them
    (Polygon([(-2.3, 0.0), (2.3, -1.03), (2.3, 1.03)]), 60.0)])  # three stripes, and a border all round them
def test_a_narrow_area_and_a_small_one(outline, deg):
    paint = shapely.union_all([_stripes(outline, deg, start=0.3), _border(outline)])
    (h,) = _find(Street().paint(*_polygons(paint)))
    assert _alike(_shape(h["outline"]), outline) > 0.85


def test_the_halves_of_a_small_area_may_have_three_stripes_each():
    small = shapely.affinity.scale(LENS, 0.35, 0.4, origin=(0, 0))
    (h,) = _find(Street().paint(*_polygons(shapely.union_all([_chevrons(small), _border(small)]))))
    assert h["stripes"] == 8 and _alike(_shape(h["outline"]), small) > 0.8


def test_areas_are_looked_for_beside_the_road_too_but_not_in_the_yard_behind_it():
    street = Street(height=44.0, half=5.0).pave(box(-16, 5, 16, 22)).pave(box(-16, -22, 16, -5))
    for n in (9.5, 17.0):
        area = shapely.affinity.translate(GORE, 0.0, n)
        street.paint(*_polygons(shapely.union_all([_stripes(area, 40.0), _border(area)])))
    (h,) = _find(street)
    assert _alike(_shape(h["outline"]), shapely.affinity.translate(GORE, 0.0, 9.5)) > 0.93


def test_along_a_kerb_the_border_is_left_out():
    """In front of an island: the kerb takes the border's place on one side, and the area ends there."""
    outline = Polygon([(-6.0, -0.2), (5.0, -1.8), (5.0, 1.8)])
    kerb = LineString([(5.0, -1.8), (5.0, 1.8)])
    paint = shapely.union_all([_stripes(outline, 50.0), _border(outline, kerb)])
    street = Street().paint(*_polygons(paint)).pave(box(5.0, -1.8, 12.0, 1.8))
    (h,) = _find(street)
    assert _alike(_shape(h["outline"]), outline) > 0.88
    assert _shape(h["shape"]).intersection(kerb.buffer(0.2)).area < 0.6 * kerb.buffer(0.2).intersection(outline).area


def test_the_paint_of_another_sign_is_no_part_of_an_area():
    """An arrow or a word painted beside an area, or in a gap of its stripes, is not a stripe of it."""
    paint = shapely.union_all([_stripes(GORE, 40.0), _border(GORE)])
    word = [shapely.affinity.translate(g, 0.0, 0.0) for g in lay(words.drawing("BUS"), 8.6, -0.9)]
    street = Street(width=40.0).paint(*_polygons(paint)).paint(*word)
    ground = shapely.affinity.translate(shapely.union_all(word).convex_hull, E0, N0)
    (h,) = _find(street, [ground])
    assert _alike(_shape(h["outline"]), GORE) > 0.93


def test_two_areas_side_by_side_are_two():
    left, right = (shapely.affinity.translate(Polygon([(-3, -1.2), (3, -1.8), (3, 1.8)]), dx, 0) for dx in (-6, 6))
    paint = shapely.union_all([_stripes(left, 45.0), _border(left), _stripes(right, -45.0), _border(right)])
    found = _find(Street().paint(*_polygons(paint)))
    assert [h["id"] for h in found] == ["hatching-0", "hatching-1"]
    assert sorted(round(_shape(h["outline"]).centroid.x) for h in found) \
        == [round(left.centroid.x), round(right.centroid.x)]


# --------------------------------------------------------------------------------------------------- what is not


@pytest.mark.parametrize("what", ["zebra", "sleepers", "word", "bays", "wide stripes", "uneven bars"])
def test_what_is_no_hatched_area(what):
    street = Street()
    if what == "zebra":
        street.paint(*zebra())
    elif what == "sleepers":  # concrete, pale, in step, with no line round them
        street.paint(*(box(x, -1.25, x + 0.24, 1.25) for x in np.arange(-12, 12, 0.6)))
    elif what == "word":
        street.paint(*(p for k, word in enumerate(("BUS", "TAXI", "BUS")) for p in lay(words.drawing(word), 2.0 * k)))
    elif what == "bays":
        street.paint(*(box(x, -2.5, x + 0.12, 2.5) for x in np.arange(-12, 12, 2.5)), box(-12, 2.4, 12, 2.52))
    elif what == "wide stripes":  # a crossing for cyclists, a speed table
        outline = box(-8, -2, 8, 2)
        street.paint(*_polygons(shapely.union_all([_stripes(outline, 45.0, 1.1, 0.5), _border(outline)])))
    else:  # a railing's posts or a fence's shadow: parallel, but not in step
        xs = np.cumsum(np.random.default_rng(4).choice([0.38, 0.63, 0.95, 1.3], 24)) - 9
        street.paint(*(box(x, -1.5, x + 0.2, 1.5) for x in xs), box(-9, 1.4, 9, 1.6), box(-9, -1.6, 9, -1.4))
    assert _find(street) == []


def _judged(**numbers):
    z = {"n": 9, "even": 0.05, "width": 0.24, "agree": 0.6, "clear": 0.7, "rim": 0.8, "road": 0.9}
    return hatched.against({**z, **numbers})


def test_what_speaks_against_a_hatched_area():
    assert _judged() == []
    assert _judged(n=3, rim=0.7) == ["few"] and _judged(even=0.17, rim=0.7) == ["uneven"]
    assert _judged(width=0.45) == ["width"] == _judged(width=0.1)
    assert _judged(agree=0.3, clear=0.4) == ["fit"]  # the paint agrees too little, whatever the border
    assert _judged(agree=0.4, clear=0.5) == [] and _judged(agree=0.4, clear=0.5, rim=0.4) == ["fit"]
    assert _judged(rim=0.4) == [] and _judged(rim=0.1) == ["fit"]  # a kerb takes the border's place, but not all of it


def test_a_small_hatched_area_is_one_with_a_border_all_round_on_the_road():
    assert _judged(n=2) == _judged(even=0.19) == []
    assert _judged(n=1) == ["few"] and _judged(even=0.22) == ["uneven"]
    assert _judged(n=2, road=0.8) == _judged(n=2, rim=0.7) == _judged(n=2, agree=0.4, clear=0.6) == ["few"]
    assert _judged(even=0.19, road=0.8) == _judged(even=0.19, rim=0.7) == ["uneven"]


def test_striped_ground_off_the_road_has_to_be_large_or_very_clear():
    """A car park's corner; or a railway, a glass roof, a stack of planks."""
    assert _judged(road=0.0) == _judged(road=0.0, n=5) == _judged(road=0.0, agree=0.5, clear=0.6) == []
    assert _judged(road=0.0, n=5, agree=0.5, clear=0.6) == ["road"]
    assert _judged(road=0.4, n=5, agree=0.5, clear=0.6) == []
    assert _judged(rim=0.4, road=0.0) == []  # with a kerb in the border's place it has to be both
    assert _judged(rim=0.4, road=0.0, n=7) == _judged(rim=0.4, road=0.0, agree=0.5, clear=0.6) == ["fit"]


# ------------------------------------------------------------------------------------------------------- its pieces


def test_areas_read_twice_over_are_one():
    """A row found for each half of an area gives two outlines on one ground: they are read again together."""
    paint = shapely.union_all([_stripes(GORE, 40.0), _border(GORE)])
    street = Street().paint(*_polygons(paint))
    photo, roads = street.look()["photo"], street.roads()
    _, looked, _, raw, unseen, contrast, *_ = lane_trace.paint_mask(photo, roads, [], None, with_raw=True)
    ground = hatched._Ground(contrast, photo)
    rows = hatched._rows(ground, hatched._pieces(lane_trace._marks(raw, looked, photo)))
    area = hatched._Area(ground, rows, unseen, [])
    drawn = hatched._drawn(area)
    both = hatched._apart(ground, [(area, drawn), (area, hatched._drawn(area))], unseen, [])
    assert len(both) == 1 and _alike(both[0][1]["outline"], drawn["outline"]) > 0.95


def test_the_ground_looked_at_grows_with_the_rows():
    """The other half of the chevrons reaches further than the ground first laid out about the first half."""
    wide = Polygon([(-9, 0), (9, -1.0), (9, 9.0)])
    paint = shapely.union_all([_stripes(wide.intersection(box(-9, 0, 9, 9)), 45.0, start=0.0),
                               _stripes(wide.intersection(box(-9, -2, 9, 0)), -45.0, start=0.0), _border(wide)])
    street = Street(height=30.0, half=12.0).paint(*_polygons(paint))
    photo, roads = street.look()["photo"], street.roads()
    _, looked, _, raw, unseen, contrast, *_ = lane_trace.paint_mask(photo, roads, [], None, with_raw=True)
    ground = hatched._Ground(contrast, photo)
    rows = hatched._rows(ground, hatched._pieces(lane_trace._marks(raw, looked, photo)))
    small = min(rows, key=lambda r: r.cover().area)
    area = hatched._Area(ground, [small], unseen, [])
    assert all(area.box.contains(r.cover()) for r in area.rows)
    assert area.v.shape == area.own.shape == area.held.shape == area.hidden.shape


# ------------------------------------------------------------------------------------------- with a person's work


def _entry(name, e, edited=False):
    ring = [[e, 0.0], [e + 4, 0.0], [e + 4, 3.0], [e, 3.0], [e, 0.0]]
    return {"id": name, "type": "hatching", "outline": [[ring]], "shape": [[ring]],
            **({"edited": True} if edited else {})}


def test_an_area_a_person_edited_stays():
    old = {"hatching": [_entry("hatching-0", 0.0, True), _entry("hatching-1", 50.0)]}
    found = [_entry("hatching-0", 20.0), _entry("hatching-1", 0.5), _entry("hatching-2", 40.0)]
    merged = hatched.merge(old, found)
    # the edited one, and of those found the one elsewhere: one has its name, one lies on its ground
    assert [h["id"] for h in merged] == ["hatching-0", "hatching-2"] and merged[0]["edited"]
    assert hatched.merge(None, found) == found and hatched.merge({}, found) == found
    assert hatched.merge({"hatching": [_entry("hatching-0", 0.0)]}, found) == found


# --------------------------------------------------------------------------------------- within the whole reading


def test_no_lane_line_is_drawn_in_an_area_or_on_its_border():
    paint = shapely.union_all([_stripes(GORE, 40.0), _border(GORE)])
    street = Street(width=44.0).paint(*_polygons(paint))
    street.paint(*(box(-21, y - 0.06, 21, y + 0.06) for y in (7.0, -7.0)))
    street.paint(*(box(x, y - 0.06, x + 2, y + 0.06) for x in range(-20, 20, 4) for y in (3.6, -5.0)))
    read = lane_trace.read_paint(street.look()["photo"], street.roads(), [])
    assert len(read["hatching"]) == 1 and _alike(_shape(read["hatching"][0]["outline"]), GORE) > 0.93
    lines = [LineString(np.asarray(x["line"]) - (E0, N0)) for x in read["lines"]]
    assert {round(float(np.median(shapely.get_coordinates(g)[:, 1])), 1) for g in lines} == {7.0, 3.6, -5.0, -7.0}
    assert all(g.intersection(GORE.buffer(0.2)).length < 0.5 for g in lines)
