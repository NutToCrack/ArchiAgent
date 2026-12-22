"""The lines the tracer makes of the paint: a smooth curve where the paint bends, continuous where it is continuous and
broken where it is broken, along one line, and nothing on the bars it runs across. On synthetic paint."""

from __future__ import annotations

import numpy as np
import pytest
import shapely
from PIL import Image, ImageDraw, ImageFilter
from shapely.geometry import LineString

from archi.site import lane_detect, lane_trace

E0, N0 = 500000.0, 400000.0
PIXEL, SIZE = 0.05, (120.0, 40.0)  # metres
BBOX = [E0, N0, E0 + SIZE[0], N0 + SIZE[1]]
ASPHALT, PAINT = 105, 225


def _bend(x):
    """The street's centre line: straight, then a bend of about 90 m radius."""
    return 12.0 + np.where(x > 40.0, (x - 40.0) ** 2 / 180.0, 0.0) * (x <= 100) + np.where(x > 100, 20.0, 0.0)


def _curve(offset, x0=2.0, x1=90.0):
    xs = np.arange(x0, x1, 0.25)
    return LineString(np.column_stack([E0 + xs, N0 + _bend(xs)])).offset_curve(offset)


def _band(a, b, x0=0.0, x1=92.0):
    """What lies between two offsets from the street's centre line."""
    return _curve((a + b) / 2, x0, x1).buffer(abs(b - a) / 2, cap_style="flat")


def _paint(tmp_path, lines, stripes=(), blur=1.0, asphalt=(ASPHALT,) * 3, ground=(), footways=()):
    """A photo of the street with each line painted: (curve, [[from, to], ...] in metres along it, width), on a
    carriageway of this colour, with any other ground laid over it: (polygon, colour)."""
    img = Image.new("RGB", (round(SIZE[0] / PIXEL), round(SIZE[1] / PIXEL)), (112, 145, 92))
    d = ImageDraw.Draw(img)

    def px(g):
        return [((e - E0) / PIXEL, (N0 + SIZE[1] - n) / PIXEL) for e, n in g.exterior.coords]

    for shape, colour in [(_band(-6.0, 6.0), asphalt), *ground]:
        d.polygon(px(shape), fill=colour)
    for curve, runs, width in lines:
        for a, b in runs:
            d.polygon(px(shapely.ops.substring(curve, a, b).buffer(width / 2, cap_style="flat")), fill=(PAINT,) * 3)
    for ring in stripes:
        d.polygon(px(shapely.Polygon(ring)), fill=(PAINT,) * 3)
    path = tmp_path / "street.png"
    img.filter(ImageFilter.GaussianBlur(blur)).save(path)
    photo = lane_detect.Photo(path, {"bbox": BBOX, "pixel_m": PIXEL, "year": 2025})
    way = lambda k, level, kind, width, curve: {
        "id": f"osm-{k}", "level": level, "kind": kind, "subclass": kind, "width_m": width, "oneway": False,
        "line": [list(p) for p in curve.simplify(0.05).coords]}
    return lane_trace.read_paint(photo, [way(1, "road", "secondary", 12.0, _curve(0.0, 0.0, 92.0)),
                                         *(way(k, "path", "footway", 2.0, c) for k, c in enumerate(footways, 2))], [])


def _dashes(length, dash, gap, start=0.5):
    return [[a, min(a + dash, length)] for a in np.arange(start, length - 0.3, dash + gap)]


def _on(read, curve, tol=0.3):
    """The traced pieces that lie on this painted line, in order along it."""
    found = [x for x in read["lines"] if curve.distance(LineString(x["line"]).interpolate(0.5, normalized=True)) < tol]
    return sorted(found, key=lambda x: curve.project(shapely.Point(x["line"][0])) + curve.project(shapely.Point(x["line"][-1])))


def test_a_line_that_turns_continuous_before_a_junction_is_cut_there(tmp_path):
    curve = _curve(0.0)
    turn = 60.5
    read = _paint(tmp_path, [(curve, _dashes(turn - 3, 2.0, 4.0) + [[turn, curve.length - 1]], 0.12)])
    pieces = _on(read, curve)
    assert [x["type"] for x in pieces] == ["dashed", "continuous"]
    broken, solid = pieces
    assert broken["sign"] == "P-1b" and (broken["dash_m"], broken["gap_m"]) == (pytest.approx(2.0, abs=0.25),
                                                                                pytest.approx(4.0, abs=0.25))
    assert solid["sign"] == "P-2a" and solid["length_m"] == pytest.approx(curve.length - 1 - turn, abs=0.5)
    ends = [curve.project(shapely.Point(p)) for x in pieces for p in (x["line"][0], x["line"][-1])]
    assert sorted(ends)[1] == pytest.approx(turn, abs=0.3) and np.diff(sorted(ends))[1] < 0.02  # they meet there


def test_the_curve_is_smooth_and_on_the_paint(tmp_path):
    curve = _curve(-3.0)
    line = LineString(_on(_paint(tmp_path, [(curve, _dashes(curve.length, 2.0, 4.0), 0.12)]), curve)[0]["line"])
    at = [line.interpolate(s) for s in np.arange(0.0, line.length, 0.25)]
    assert max(curve.distance(p) for p in at) < 0.08  # through the gaps too
    v = np.diff(shapely.get_coordinates(line), axis=0)
    turn = np.degrees(np.abs(np.diff(np.unwrap(np.arctan2(v[:, 1], v[:, 0])))))
    assert turn.max() < 4.0  # the bend itself turns by 0.6 degrees a metre


def test_short_gaps_in_a_rhythm_are_a_broken_line_and_worn_patches_are_not(tmp_path):
    rhythm, worn = _curve(2.0), _curve(-2.0)
    nicks = [7.0, 15.4, 18.1, 31.0, 44.7, 49.9, 63.2, 70.0]  # gaps of 0.6 m at no distance in particular
    solid = [[a + 0.6, b] for a, b in zip([0.4] + nicks, nicks + [worn.length - 1])]
    read = _paint(tmp_path, [(rhythm, _dashes(rhythm.length, 1.4, 0.6), 0.16), (worn, solid, 0.16)], blur=1.4)
    assert {x["type"] for x in _on(read, worn)} == {"continuous"}
    pieces = _on(read, rhythm)
    assert {x["type"] for x in pieces} == {"dashed"} and {x["sign"] for x in pieces} == {"P-1d"}
    assert sum(x["strokes"] for x in pieces) == pytest.approx(rhythm.length / 2, abs=3)


@pytest.mark.parametrize("dash, gap, width, sign", [(4.0, 8.0, 0.12, "P-1a"), (4.0, 2.0, 0.12, "P-6"),
                                                    (2.0, 2.0, 0.24, "P-1c"), (1.0, 1.0, 0.12, "P-1d")])
def test_a_broken_line_has_the_sign_of_its_pattern(tmp_path, dash, gap, width, sign):
    curve = _curve(0.0)
    pieces = _on(_paint(tmp_path, [(curve, _dashes(curve.length, dash, gap), width)]), curve)
    assert [(x["type"], x["sign"]) for x in pieces] == [("dashed", sign)], [(x["dash_m"], x["gap_m"]) for x in pieces]


def test_no_line_is_drawn_across_a_zebra(tmp_path):
    """A stripe of the zebra lies on the line's course, painted like a piece of it."""
    curve = _curve(0.0)
    stripes = []
    for k in range(-5, 6):
        a, b = E0 + 20.0, E0 + 24.0
        n = N0 + 12.0 + k
        stripes.append([(a, n - 0.25), (b, n - 0.25), (b, n + 0.25), (a, n + 0.25)])
    read = _paint(tmp_path, [(curve, [[0.5, 16.0], [24.0, 60.0]], 0.12)], stripes)
    assert len(read["zebras"]) == 1
    pieces = [x for x in _on(read, curve) if x["type"] == "continuous"]
    assert len(pieces) == 2
    across = shapely.box(E0 + 20.0, N0 + 6.0, E0 + 24.0, N0 + 18.0)
    drawn = [shapely.ops.substring(LineString(x["line"]), a, b) for x in _on(read, curve) for a, b in x["dashes"]]
    assert sum(g.intersection(across).length for g in drawn) < 0.3


def test_the_cheapest_reading_of_runs_and_gaps():
    read = lane_trace.stretches
    assert read([30.0], [], []) == [(0, 0, True)]
    assert read([2.0] * 6, [4.0] * 5, [True] * 5) == [(0, 5, False)]
    assert read([12.0, 9.0, 15.0], [0.6, 1.2], [False, True]) == [(0, 2, True)]  # worn patches in a continuous line
    assert read([2.0, 2.0, 2.0, 25.0], [4.0] * 3, [True] * 3) == [(0, 2, False), (3, 3, True)]
    assert read([2.0, 2.0, 8.0, 2.0, 2.0], [4.0] * 4, [True] * 4) == [(0, 1, False), (2, 2, True), (3, 4, False)]
    assert read([20.0, 20.0], [12.0], [True]) == [(0, 0, True), (1, 1, True)]  # an opening, left open
    assert read([20.0, 20.0], [0.0], [True]) == [(0, 1, True)]  # a gap the photo cannot see costs nothing


def _painted(read, curve, a=0.0, b=1000.0):
    """The metres of paint the traced lines have on this curve between these two distances along it."""
    part = shapely.ops.substring(curve, a, min(b, curve.length))
    on = curve.buffer(0.3).intersection(part.buffer(0.5, cap_style="flat"))
    runs = [shapely.ops.substring(LineString(x["line"]), p, q) for x in read["lines"] for p, q in x["dashes"]]
    return sum(g.intersection(on).length for g in runs)


@pytest.mark.parametrize("asphalt", [(80, 86, 108), (108, 99, 84)])
def test_lines_are_traced_whatever_the_cast_of_the_photo(tmp_path, asphalt):
    """Asphalt is grey underfoot, and blue or brown in many a photo: the whole of it, a small brighter patch too."""
    curve, on_patch = _curve(-2.0), _curve(3.0)
    patch = (_band(2.2, 3.8, 10.0, 32.0), tuple(v + 8 for v in asphalt))
    read = _paint(tmp_path, [(curve, [[0.5, curve.length - 0.5]], 0.12), (on_patch, [[10.0, 28.0]], 0.12)],
                  asphalt=asphalt, ground=[patch])
    assert _painted(read, curve) > 0.95 * (curve.length - 1) and _painted(read, on_patch) > 17.0


def test_the_colour_of_the_road_is_read_in_the_sun_and_in_the_shade(tmp_path):
    """The shade of a house is bluer than the street in the sun, and neither may stand for the other."""
    sun, shade = _curve(3.0), _curve(-3.0)
    read = _paint(tmp_path, [(sun, [[2.0, 42.0]], 0.12), (shade, [[60.0, 90.0]], 0.12)], asphalt=(150, 142, 130),
                  ground=[(_band(-6.0, 6.0, 55.0, 92.0), (78, 88, 106))])
    assert _painted(read, sun) > 38.0 and _painted(read, shade) > 28.0


def test_a_line_on_a_strip_of_paler_asphalt_is_traced(tmp_path):
    """Along a filled trench the road's brightness is that of the asphalt around it; the photo's own vote knows both."""
    line = _curve(-3.5)
    dashes = _dashes(line.length, 4.0, 2.0)
    read = _paint(tmp_path, [(line, dashes, 0.12)], footways=[_curve(-9.0)],
                  ground=[(_band(-4.3, -2.7), (142, 142, 142)), (_band(-11.0, -7.0), (186, 172, 154))])
    assert _painted(read, line) > 0.9 * sum(b - a for a, b in dashes)


def test_a_kerb_beside_paving_as_dark_as_the_road_is_no_line(tmp_path):
    """Only the colour of that paving says that it is no asphalt."""
    read = _paint(tmp_path, [(_curve(0.0), [[0.5, 80.0]], 0.12)],
                  ground=[(_band(-9.0, -6.0), (112, 96, 88)), (_band(-6.25, -6.05), (204, 191, 174))])
    assert _painted(read, _curve(0.0)) > 70 and _painted(read, _curve(-6.15)) < 1.0


def test_a_kerb_beside_a_parapet_is_no_line(tmp_path):
    """Both are pale and narrow, as paint is; but paint lies on the carriageway."""
    pale = (204, 191, 174)
    read = _paint(tmp_path, [(_curve(0.0), [[0.5, 80.0]], 0.12)], footways=[_curve(9.0)],
                  ground=[(_band(-6.4, -6.2), pale), (_band(-7.1, -6.65), pale), (_band(7.0, 11.0), (186, 172, 154))])
    assert _painted(read, _curve(0.0)) > 70 and _painted(read, _curve(-6.3)) < 1.0
