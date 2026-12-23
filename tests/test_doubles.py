"""Double lane lines (P-3a, P-3b, P-4, P-5) taken apart into their two lines, and nothing else taken for one. On drawn
photos of a street."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage
from shapely.geometry import LineString

from archi.site import doubles, lane_trace
from fixtures.paint import ASPHALT, Street, box

END = 14.0  # the lines run from this far west of the middle to this far east
UP, DOWN = 0.12, -0.12  # where the two lines of a pair lie, north of its middle


def solid(n, a=-END, b=END, width=0.12):
    """A continuous line along the street, n metres north of its middle."""
    return [box(a, n - width / 2, b, n + width / 2)]


def row(n, dash, gap, a=-END, b=END, width=0.12):
    """A broken one."""
    return [box(e, n - width / 2, min(e + dash, b), n + width / 2) for e in np.arange(a, b - 0.2, dash + gap)]


def slanted(a, b, width=0.12):
    """A line from one place to another."""
    return [LineString([a, b]).buffer(width / 2, cap_style="flat")]


def traced(street, n=0.0, a=-END, b=END, runs=None, name="7", broken=False, course=None):
    """The line lane_trace makes of the paint there: `runs` are its painted runs, from the street's middle eastwards."""
    line = LineString(street.at(course or [[a, n], [b, n]])).segmentize(1.0)
    dashes = [[p - a, q - a] for p, q in runs] if runs else [[0.0, line.length]]
    x = {"id": name, "line": [list(p) for p in line.coords], "type": "dashed" if broken else "continuous",
         "length_m": line.length, "painted_m": sum(q - p for p, q in dashes), "strokes": len(dashes), "width_m": 0.4,
         "gaps_m": [q[0] - p[1] for p, q in zip(dashes, dashes[1:])], "dashes": dashes,
         "flow": {"left": "against", "right": "with", "role": "centre"}}
    return {**x, **lane_trace.sign_of(x)}


def split(street, *lines):
    return doubles.split(street.look()["photo"], list(lines))


def lies(street, x):
    """(from, to, north of the middle, how far it strays from that) of a line, in metres along the street."""
    e, n = np.linalg.solve(street.at([[1.0, 0.0], [0.0, 1.0]]).T - street.at([[0.0, 0.0]]).T,
                           (np.asarray(x["line"]) - street.at([[0.0, 0.0]])).T)
    return float(e.min()), float(e.max()), float(np.median(n)), float(np.ptp(n))


def paint_of(street, x):
    """Where along the street a line is painted."""
    first = lies(street, x)[0]
    return [[first + p, first + q] for p, q in x["dashes"]]


@pytest.mark.parametrize("turned, beside, light",
                         [(0.0, 0.0, 1.0), (28.0, DOWN, 1.0), (0.0, 0.1, 0.4), (90.0, UP, 1.0)])
def test_two_continuous_lines(turned, beside, light):
    """Wherever between them the traced line runs, in the sun and across the shadow of a house."""
    street = Street(height=32.0, turned=turned).paint(*solid(UP), *solid(DOWN)).shade(box(-5, -9, 5, 9), light=light)
    two = split(street, traced(street, beside))
    assert [x["id"] for x in two] == ["7-0", "7-1"]
    for x, n in zip(two, (UP, DOWN)):  # the left one first
        a, b, north, strays = lies(street, x)
        assert north == pytest.approx(n, abs=0.015) and strays < 0.03
        assert (a, b) == pytest.approx((-END, END), abs=0.15)
        assert (x["type"], x["sign"], x["width_m"], x["dash_m"], x["gap_m"]) == ("continuous", "P-4", 0.12, None, None)
        assert x["dashes"] == [[0.0, x["length_m"]]] and x["painted_m"] == x["length_m"] and x["strokes"] == 1
        assert x["flow"]["role"] == "centre"  # all else is as it was


@pytest.mark.parametrize("apart", [0.21, 0.28])
def test_two_lines_painted_closer_or_further_apart(apart):
    street = Street().paint(*solid(apart / 2), *solid(-apart / 2))
    two = [lies(street, x)[2] for x in split(street, traced(street))]
    assert two == pytest.approx([apart / 2, -apart / 2], abs=0.015)


@pytest.mark.parametrize("sign, dash, gap, both", [("P-3a", 4.0, 2.0, False), ("P-3b", 1.0, 1.0, False),
                                                   ("P-3b", 1.4, 0.6, False), ("P-5", 4.0, 2.0, True)])
def test_a_broken_line_beside_a_continuous_one_or_another_broken_one(sign, dash, gap, both):
    broken = row(DOWN, dash, gap, a=-END + 1)
    street = Street().paint(*(row(UP, dash, gap, a=-END + 1) if both else solid(UP)), *broken)
    runs = [[g.bounds[0], g.bounds[2]] for g in broken]
    old = traced(street, runs=runs if both else None, broken=both)
    first, second = split(street, old)
    assert [x["sign"] for x in (first, second)] == [sign] * 2
    assert [x["type"] for x in (first, second)] == ["dashed" if both else "continuous", "dashed"]
    for x, n in ((first, UP), (second, DOWN)):
        assert lies(street, x)[2] == pytest.approx(n, abs=0.015) and x["width_m"] == 0.12
    for x in (first, second) if both else (second,):
        assert np.array(paint_of(street, x)) == pytest.approx(np.array(runs), abs=0.12)
        assert (x["dash_m"], x["gap_m"]) == pytest.approx((dash, gap), abs=0.12) and x["strokes"] == len(runs)
        assert x["gaps_m"] == pytest.approx([gap] * (len(runs) - 1), abs=0.2)


@pytest.mark.parametrize("dash, gap, crumb", [(1.25, 0.4, 0.0), (1.1, 0.9, 0.3)])
def test_gaps_that_keep_a_beat(dash, gap, crumb):
    """Each of the short ones could be a nick in a continuous line: one every 1.65 metres is the gap of a P-3b. In the
    longer ones a crumb of paint here and there is no dash, and does not join the two beside it."""
    broken = row(DOWN, dash, gap)
    middles = [g.bounds[2] + gap / 2 for g in broken[2:9:3]]
    crumbs = [solid(DOWN, e - crumb / 2, e + crumb / 2)[0] for e in middles if crumb]
    street = Street().paint(*solid(UP), *broken, *crumbs)
    first, second = split(street, traced(street))
    assert [(x["sign"], x["type"]) for x in (first, second)] == [("P-3b", "continuous"), ("P-3b", "dashed")]
    runs = np.array([[g.bounds[0], g.bounds[2]] for g in broken])
    assert np.array(paint_of(street, second)) == pytest.approx(runs, abs=0.12)


def test_a_soft_photo_of_pale_ground():
    """No place says it strongly there. A row of dashes beside the line does."""
    street = Street(asphalt=(165, 165, 167)).paint(*solid(UP), *row(DOWN, 1.0, 1.0))
    street.rgb = ndimage.gaussian_filter(street.rgb, (1.2, 1.2, 0))
    assert [(x["sign"], x["strokes"]) for x in split(street, traced(street))] == [("P-3b", 1), ("P-3b", 14)]


@pytest.mark.parametrize("width", [0.12, 0.18, 0.24, 0.3, 0.36, 0.5])
def test_one_line_of_any_width_stays_one(width):
    street = Street().paint(*solid(0.0, width=width))
    old = traced(street)
    assert split(street, old) == [old]
    street = Street().paint(*row(0.0, 2.0, 2.0, width=width))
    old = traced(street, runs=[[g.bounds[0], g.bounds[2]] for g in row(0.0, 2.0, 2.0)], broken=True)
    assert split(street, old) == [old]


def _kerb(street):  # paler ground from just beside the line
    return street.paint(box(-16, 0.12, 16, 9), colour=(150, 146, 136)).paint(*solid(0.0))


ELSE = {
    "a kerb": _kerb,
    "a shadow's edge": lambda s: s.paint(*solid(0.0)).shade(box(-16, 0.0, 16, 9)),
    "bars further apart": lambda s: s.paint(*solid(0.17), *solid(-0.17)),
    "a wide line bare along its middle": lambda s: s.paint(*solid(0.08), *solid(-0.08)),
    "a wide line darker along its middle": lambda s: s.paint(*solid(0.0, width=0.36)).paint(*solid(0.0), left=0.2,
                                                                                            colour=ASPHALT),
    "a line and a pale trace beside it": lambda s: s.paint(*solid(UP)).paint(*solid(DOWN), left=0.4),
    "narrow dashes close beside a line": lambda s: s.paint(*solid(UP), *row(UP - 0.18, 1.0, 1.0, width=0.08)),
    "two rows of dashes out of step": lambda s: s.paint(*row(UP, 2.0, 2.0), *row(DOWN, 2.0, 2.0, a=2.0 - END)),
    "two lines that part": lambda s: s.paint(*slanted((-END, 0.04), (END, 0.5)), *slanted((-END, -0.04), (END, -0.5))),
    "a line another crosses at a small angle": lambda s: s.paint(*solid(0.0), *slanted((-6, -0.6), (6, 0.6))),
    "scraps beside a line": lambda s: s.paint(*solid(UP), *(solid(DOWN, e, e + 0.7)[0] for e in (-9.0, 3.0))),
}


@pytest.mark.parametrize("what", list(ELSE))
def test_what_only_looks_like_two(what):
    street = ELSE[what](Street())
    old = traced(street)
    assert split(street, old) == [old]


def test_a_metre_of_paint_beside_a_line_is_no_pair():
    street = Street().paint(*solid(UP), *solid(DOWN, -0.5, 0.5))
    old = traced(street, UP)
    assert split(street, old) == [old]


def test_two_short_ones_are_no_pair():
    street = Street().paint(*solid(UP, 0.0, 1.3), *solid(DOWN, 0.0, 1.3))
    old = traced(street, a=0.0, b=1.3)
    assert split(street, old) == [old]


def whole(street, parts, a=-END, b=END):
    """Whether the parts are the two lines of a P-4, both continuous from a to b."""
    return [(x["sign"], x["type"]) for x in parts] == [("P-4", "continuous")] * 2 and \
        all(lies(street, x)[:2] == pytest.approx((a, b), abs=0.2) for x in parts)


def test_a_worn_place_in_one_of_the_two():
    """It is no gap of a broken line: that would be longer beside dashes as long as these."""
    street = Street().paint(*solid(UP, -5.0, 5.0), *solid(DOWN, -5.0, -0.7), *solid(DOWN, 0.7, 5.0))
    assert whole(street, split(street, traced(street, a=-5.0, b=5.0)), -5.0, 5.0)


def test_one_of_the_two_worn_thin():
    """Less than half of its paint is left in places. The road is bare nowhere."""
    worn = [solid(DOWN, a, b, width=0.2)[0] for a, b in ((-9.0, -6.5), (-5.0, -3.4), (1.0, 4.5))]
    street = Street().paint(*solid(UP), *solid(DOWN)).paint(*worn, left=0.6, colour=ASPHALT)
    parts = doubles.split(street.look(noise=0.5)["photo"], [traced(street)])
    assert whole(street, parts) and [x["strokes"] for x in parts] == [1, 1]


def test_one_of_the_two_stained():
    """Here and there something covers a little of it. Gaps between dashes would follow each other more evenly."""
    stains = [box(e, -0.3, e + 0.3, 0.0) for e in (-9.0, -7.9, -3.8, -2.9, 0.1, 3.3, 4.3, 8.0)]
    street = Street().paint(*solid(UP), *solid(DOWN)).paint(*stains, colour=(60, 60, 64))
    parts = split(street, traced(street))
    assert whole(street, parts) and [x["strokes"] for x in parts] == [1, 1]


def test_a_pair_smeared_over_in_one_place():
    """There it looks like one wide line, on paler ground. It is two before and two after, so it is two there."""
    ends = [g for n in (UP, DOWN) for g in (*solid(n, b=-3.0), *solid(n, a=3.0))]
    street = Street().paint(box(-3.0, -9.0, 3.0, 9.0), colour=(170, 166, 158)).paint(*ends)
    street.paint(*solid(0.0, -3.0, 3.0, width=0.36), left=0.5)
    assert whole(street, split(street, traced(street)))


def test_a_pair_traced_only_in_part():
    street = Street().paint(*solid(UP), *solid(DOWN))
    assert whole(street, split(street, traced(street, runs=[[-END, -8.0], [-2.0, 4.0], [9.0, END]], broken=True)))


def test_two_pairs_traced_as_one_broken_line():
    """The pair is interrupted where a road joins. Two long dashes and a gap: that is no P-5."""
    street = Street().paint(*(g for n in (UP, DOWN) for g in (*solid(n, -6.5, -2.5), *solid(n, 2.5, 6.5))))
    parts = split(street, traced(street, a=-6.5, b=6.5, runs=[[-6.5, -2.5], [2.5, 6.5]], broken=True))
    assert len(parts) == 4 and whole(street, parts[:2], -6.5, -2.5) and whole(street, parts[2:], 2.5, 6.5)


def test_a_lone_dash_beside_a_short_continuous_line():
    street = Street().paint(*solid(UP, -1.5, 1.5), *solid(DOWN, -0.5, 0.5))
    parts = split(street, traced(street, a=-1.5, b=1.5))
    assert [(x["sign"], x["type"]) for x in parts] == [("P-3b", "continuous"), ("P-3b", "dashed")]


def test_gravel_where_one_of_the_two_ends():
    """Here and there its stones look like a second line. The pair ends where the second line does."""
    stones = [box(e, -3.0, e + 0.25, 3.0) for e in np.arange(2.3, 7.0, 0.6)]
    street = Street().paint(*stones).paint(*solid(UP, b=6.5), *solid(DOWN, b=2.0))
    *pair, rest = split(street, traced(street, b=6.5))
    assert whole(street, pair, b=2.0)
    assert rest["sign"] == "P-2a" and lies(street, rest)[:2] == pytest.approx((2.0, 6.5), abs=0.2)


def test_wide_dashes_between_two_stretches_of_a_pair():
    """The double line opens for a way in: there it is one row of wide dashes, and the lines beside it end."""
    dashes = [box(-3.0, -0.12, -1.0, 0.12), box(1.0, -0.12, 3.0, 0.12)]
    two = [g for n in (UP, DOWN) for g in (*solid(n, b=-5.0), *solid(n, a=5.0))]
    street = Street().paint(*two, *dashes)
    parts = split(street, traced(street, runs=[[-END, -5.0], [-3.0, -1.0], [1.0, 3.0], [5.0, END]]))
    assert [x["id"] for x in parts] == [f"7-{k}" for k in range(5)]
    pair, (rest,) = [x for x in parts if x["sign"] == "P-4"], [x for x in parts if x["sign"] != "P-4"]
    ends = sorted(lies(street, x)[:2] for x in pair)
    assert np.array(ends) == pytest.approx(np.array([[-END, -5.0]] * 2 + [[5.0, END]] * 2), abs=0.3)
    assert rest["type"] == "dashed" and rest["sign"] == "P-1c" and rest["width_m"] > 0.2
    assert np.array(paint_of(street, rest)) == pytest.approx(np.array([[-3.0, -1.0], [1.0, 3.0]]), abs=0.15)
    assert abs(lies(street, rest)[2]) < 0.03


def test_a_lone_wide_dash_between_two_stretches_of_a_pair():
    two = [g for n in (UP, DOWN) for g in (*solid(n, b=-2.2), *solid(n, a=2.2))]
    street = Street().paint(*two, box(-1.0, -0.12, 1.0, 0.12))
    parts = split(street, traced(street, runs=[[-END, -2.2], [-1.0, 1.0], [2.2, END]]))
    (rest,) = [x for x in parts if x["sign"] != "P-4"]
    assert rest["type"] == "dashed"
    assert np.array(paint_of(street, rest)) == pytest.approx(np.array([[-1.0, 1.0]]), abs=0.15)


@pytest.mark.parametrize("end", [1.0, 6.0])
def test_the_rest_of_a_line_follows_the_paint(end):
    """One of the two goes on alone. The traced line runs down the middle of the pair, the rest lies on the paint."""
    street = Street().paint(*solid(UP), *solid(DOWN, b=end))
    parts = split(street, traced(street, course=[[-END, 0.0], [end, 0.0], [end + 4.0, UP], [END, UP]]))
    pair, (rest,) = [x for x in parts if x["sign"] == "P-4"], [x for x in parts if x["sign"] != "P-4"]
    a, b, north, strays = lies(street, rest)
    assert lies(street, pair[1])[1] == pytest.approx(end, abs=0.2)
    assert lies(street, pair[0])[1] == pytest.approx(a, abs=0.01)  # it begins where the pair ends
    assert end - 0.1 < a < end + doubles.LEAD_M and b == pytest.approx(END, abs=0.1)
    assert north == pytest.approx(UP, abs=0.03) and strays < 0.07
    assert (rest["type"], rest["sign"]) == ("continuous", "P-2a") and rest["width_m"] < 0.2


def test_a_pair_whose_broken_line_turns_continuous():
    """P-3b becomes P-4 before a junction: the line that was continuous all along is cut there, for its sign changes."""
    street = Street().paint(*solid(UP), *row(DOWN, 1.0, 1.0, b=0.0), *solid(DOWN, a=0.0))
    parts = split(street, traced(street))
    found = sorted((x["sign"], x["type"], round(lies(street, x)[2], 1)) for x in parts)
    assert found == [("P-3b", "continuous", 0.1), ("P-3b", "dashed", -0.1), ("P-4", "continuous", -0.1),
                     ("P-4", "continuous", 0.1)]
    for x in parts:
        a, b = lies(street, x)[:2]
        assert (a, b) == pytest.approx((-END, 0.0) if x["sign"] == "P-3b" else (0.0, END), abs=1.2)
    up = sorted(lies(street, x)[:2] for x in parts if lies(street, x)[2] > 0)
    assert up[0][1] == pytest.approx(up[1][0], abs=0.01)  # nothing is missing between the two


def test_two_short_dashes_before_a_continuous_stretch():
    """Together their gaps are shorter than what a change of reading costs, but they keep the beat of such a row."""
    street = Street().paint(*solid(UP, -6.0, 6.0), *row(DOWN, 0.95, 0.7, -6.0, -2.7), *solid(DOWN, -2.7, 6.0))
    parts = split(street, traced(street, a=-6.0, b=6.0))
    down = sorted((x for x in parts if lies(street, x)[2] < 0), key=lambda x: lies(street, x)[0])
    assert [(x["sign"], x["type"], x["strokes"]) for x in down] == [("P-3b", "dashed", 2), ("P-4", "continuous", 1)]


@pytest.mark.parametrize("other", ["solid", "broken"])
def test_a_car_over_a_pair_hides_it_only(other):
    street = Street().paint(*solid(UP), *(solid(DOWN) if other == "solid" else row(DOWN, 1.0, 1.0))).car(1.0, 0.0)
    parts = split(street, traced(street, runs=[[-END, -1.2], [3.2, END]]))
    assert len(parts) == 2 and {x["sign"] for x in parts} == {"P-4" if other == "solid" else "P-3b"}
    assert parts[0]["type"] == "continuous" and lies(street, parts[0])[:2] == pytest.approx((-END, END), abs=0.2)
    if other == "broken":  # no dash is made up under the car, and none is lost beside it
        beside = [r for r in paint_of(street, parts[1]) if r[1] < -1.5 or r[0] > 3.5]
        painted = [[e, e + 1] for e in range(-14, 14, 2) if not -4 < e < 3.5]
        assert np.array(beside) == pytest.approx(np.array(painted), abs=0.15)


def test_two_lines_traced_one_by_one_are_the_same_two():
    street = Street().paint(*solid(UP), *solid(DOWN))
    parts = split(street, traced(street, UP), traced(street, DOWN, a=-9.0, b=9.0, name="8"))
    assert sorted(round(lies(street, x)[2], 2) for x in parts) == pytest.approx([DOWN, UP], abs=0.015)
    assert {x["id"] for x in parts} == {"7-0", "7-1"} and whole(street, parts)


def test_the_other_line_goes_on_past_the_pair():
    street = Street().paint(*solid(UP, b=2.0), *solid(DOWN))
    parts = split(street, traced(street, UP, b=2.0), traced(street, DOWN, name="8"))
    assert sum(x["length_m"] for x in parts) == pytest.approx(16.0 + 28.0, abs=0.8)
    (rest,) = [x for x in parts if x["sign"] != "P-4"]
    assert rest["id"].startswith("8") and lies(street, rest)[:2] == pytest.approx((2.5, END), abs=0.7)


def test_a_line_that_crosses_a_pair_stays():
    street = Street().paint(*solid(UP), *solid(DOWN), *slanted((-4, -5), (4, 5)))
    across = traced(street, course=[[-4, -5], [4, 5]], name="8")
    parts = split(street, traced(street), across)
    assert parts[-1] == across and [x["sign"] for x in parts[:2]] == ["P-4", "P-4"]
    assert all(lies(street, x)[3] < 0.05 for x in parts[:2])


def test_a_traced_line_that_strays():
    """Where another line crosses, and at a shadow's end, the traced line is pulled aside. The two run on straight."""
    street = Street().paint(*solid(UP), *solid(DOWN), *slanted((-6, -1.8), (2, 0.9)))
    parts = split(street, traced(street, course=[[-END, 0.0], [-3.2, 0.0], [-2.4, -0.12], [-1.4, 0.12], [-0.6, 0.0],
                                                 [12.8, 0.0], [END, 0.3]]))
    assert [x["sign"] for x in parts] == ["P-4", "P-4"]
    for x, n in zip(parts, (UP, DOWN)):
        way = np.diff(np.asarray(x["line"]), axis=0)
        assert lies(street, x)[2] == pytest.approx(n, abs=0.015)
        assert np.degrees(np.abs(np.arctan2(way[:, 1], way[:, 0]))).max() < 3.0


def test_a_pair_on_a_bend():
    middle = [(e, (e + 14) ** 2 / 120) for e in np.arange(-14.0, 14.1, 0.25)]
    curve = LineString(middle)
    street = Street(height=30.0).paint(*(curve.offset_curve(n).buffer(0.06, cap_style="flat") for n in (UP, DOWN)))
    parts = split(street, traced(street, course=[list(p) for p in curve.simplify(0.02).coords]))
    assert [x["sign"] for x in parts] == ["P-4", "P-4"]
    for x, n in zip(parts, (UP, DOWN)):
        assert LineString(x["line"]).hausdorff_distance(LineString(street.at(curve.offset_curve(n).coords))) < 0.05


def test_a_pair_that_turns_at_its_end():
    """The curve laid through it cuts the corner a little. The two are still found there, and no scrap is left over."""
    turn = [[13.0, 0.0], [13.0 + np.cos(np.radians(20.0)), np.sin(np.radians(20.0))]]
    middle = LineString([[-END, 0.0], *turn])
    street = Street().paint(*(middle.offset_curve(n, join_style="mitre").buffer(0.06, cap_style="flat")
                              for n in (UP, DOWN)))
    assert [x["sign"] for x in split(street, traced(street, course=[[-END, 0.0], *turn]))] == ["P-4", "P-4"]


def test_a_place_read_wrong_hardly_moves_the_course():
    at = np.arange(0.5, 20.0, 0.5)
    read = np.where(at == 10.0, -0.1, 0.1)  # how far beside the line the pair is
    course = doubles._course(LineString([(0, 0), (20, 0)]), at, at, read, np.ones(len(at)))
    assert np.abs(course - 0.1).max() < 0.02


def test_nothing_to_split():
    assert doubles.split(Street().look()["photo"], []) == []
    street = Street().paint(*solid(0.0))
    short = traced(street, a=0.0, b=0.3)
    assert split(street, short) == [short]
