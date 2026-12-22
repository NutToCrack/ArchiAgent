"""The symbol library: the standard's drawings, their placement, and the matching of the traced symbols."""

import json

import numpy as np
import pytest
from PIL import Image, ImageDraw
from shapely.geometry import Polygon

from archi.site import bars, lane_detect, symbols

E0, N0 = 637000.0, 487000.0
PIXEL = 0.05


def test_arrow_drawings_have_the_figures_areas():
    # the regulation prints each arrow's area under its figure (rys. 3.2.1.2 to 3.2.1.9)
    printed = {("P-8a", "short"): 1.21, ("P-8a", "long"): 1.59, ("P-8b", "short"): 1.49, ("P-8e", "short"): 2.19,
               ("P-8e", "long"): 2.72, ("P-8h", "short"): 3.16, ("P-8h", "long"): 3.85}
    for (code, size), area in printed.items():
        got = symbols.drawing(code, size).area
        assert abs(got - area) / area < 0.12, (code, size, got, area)
    for code in symbols.ARROWS:
        for size in (symbols.SHORT, symbols.LONG):
            g = symbols.drawing(code, size)
            assert g.is_valid and g.bounds[1] == 0.0 and g.bounds[3] == (5.0 if size == symbols.SHORT else 7.5)


def test_right_turn_arrows_mirror_the_left_ones():
    left, right = symbols.drawing("P-8b"), symbols.drawing("P-8d")
    assert left.bounds[0] == pytest.approx(-right.bounds[2]) and left.area == pytest.approx(right.area)
    assert left.bounds[0] < -0.9 and right.bounds[2] > 0.9  # the chevron's tip points the way the arrow turns


def test_traced_symbols_are_the_standards_size():
    bike, chair = symbols.drawing("P-23"), symbols.drawing("P-24")
    assert bike.bounds[2] - bike.bounds[0] == pytest.approx(1.10, abs=0.03)
    assert bike.bounds[3] - bike.bounds[1] == pytest.approx(2.00, abs=0.05)
    assert chair.bounds[2] - chair.bounds[0] == pytest.approx(1.10, abs=0.03)
    assert chair.bounds[3] - chair.bounds[1] == pytest.approx(1.30, abs=0.05)
    assert sum(len(p.interiors) for p in bike.geoms) >= 2  # a bicycle has its wheels' hubs
    mini = symbols.drawing("P-23", scale=symbols.traced()["P-23"]["mini"])
    assert mini.bounds[2] - mini.bounds[0] == pytest.approx(0.715, abs=0.03)


def test_an_arrow_is_laid_where_its_paint_is_and_points_its_way():
    # a left-turn arrow read by arrows.find, painted heading north with its shaft 0.3 m east of the lane's axis
    tail = np.array([E0, N0])
    outline = [[E0 - 0.1, N0], [E0 + 0.1, N0], [E0 + 0.1, N0 + 4.9], [E0 - 1.0, N0 + 5.0], [E0 - 1.0, N0 + 3.6]]
    arrow = {"type": "left", "centre": (tail + [0.0, 2.5]).tolist(), "direction": [0.0, 1.0], "length_m": 5.0,
             "outline": outline}
    placed = symbols.place_arrow(arrow)
    assert placed["sign"] == "P-8b" and placed["size"] == "short"
    ring = np.asarray(placed["shape"][0][0])
    assert ring[:, 1].min() == pytest.approx(N0, abs=0.01) and ring[:, 1].max() == pytest.approx(N0 + 5.0, abs=0.01)
    assert ring[:, 0].min() == pytest.approx(E0 - 1.0, abs=0.05)  # the chevron's tip at the paint's west edge
    assert ring[:, 0].max() == pytest.approx(E0 + 0.1, abs=0.05)  # the shaft at the paint's east edge
    # the long size for a 7.5 m arrow, and a type the library does not draw gives nothing
    assert symbols.place_arrow({**arrow, "length_m": 7.4})["size"] == "long"
    assert symbols.place_arrow({**arrow, "type": "u_turn"}) == {}


def test_to_world_turns_the_drawing_with_the_traffic():
    g = symbols.drawing("P-8a")
    east = symbols.to_world(g, np.array([E0, N0]), np.array([1.0, 0.0]))
    assert east.bounds[2] == pytest.approx(E0 + 5.0) and east.bounds[1] == pytest.approx(N0 - 0.375)
    rings = symbols.rings_of(east)
    assert len(rings) == 1 and len(rings[0]) == 1 and rings[0][0][0] == rings[0][0][-1]


def _photo(path, draw):
    """A photo of dark asphalt, 40 x 40 m, with what `draw` paints on it in white."""
    size = int(40 / PIXEL)
    img = Image.new("RGB", (size, size), (70, 70, 72))
    d = ImageDraw.Draw(img)

    def px(e, n):
        return ((e - E0) / PIXEL, (N0 + 40 - n) / PIXEL)

    draw(d, px)
    img.save(path, quality=97)
    return lane_detect.Photo(path, {"bbox": [E0, N0, E0 + 40, N0 + 40], "pixel_m": PIXEL, "year": 2025})


def test_a_painted_bicycle_is_matched_and_a_dash_is_not(tmp_path):
    bike = symbols.to_world(symbols.drawing("P-23"), np.array([E0 + 10.0, N0 + 10.0]), np.array([0.0, 1.0]))
    chair = symbols.to_world(symbols.drawing("P-24"), np.array([E0 + 30.0, N0 + 30.0]), np.array([1.0, 0.0]))

    def draw(d, px):
        for g in (bike, chair):
            for p in g.geoms:
                d.polygon([px(*q) for q in p.exterior.coords], fill=(250, 250, 250))
                for r in p.interiors:
                    d.polygon([px(*q) for q in r.coords], fill=(70, 70, 72))
        # a dash 2 m by 0.3 m, slanted, of a bicycle's area, and a solid square of a wheelchair's
        d.polygon([px(E0 + 20, N0 + 20), px(E0 + 21.5, N0 + 21.3), px(E0 + 21.7, N0 + 21.1), px(E0 + 20.2, N0 + 19.8)],
                  fill=(250, 250, 250))
        d.rectangle([px(E0 + 30, N0 + 10.6), px(E0 + 30.6, N0 + 10)], fill=(250, 250, 250))

    photo = _photo(tmp_path / "o.jpg", draw)
    value = photo.rgb.max(axis=2)
    paint = value > 160
    looked = np.ones_like(paint)
    found = symbols.find(paint, looked, photo, None, [])
    by = {s["sign"]: s for s in found}
    assert set(by) == {"P-23", "P-24"}, [(s["sign"], s["centre"], s["fit_m"]) for s in found]
    assert by["P-23"]["centre"] == pytest.approx([E0 + 10.0, N0 + 10.0], abs=0.15) and by["P-23"]["size"] == "full"
    assert by["P-23"]["bearing_deg"] == pytest.approx(0.0, abs=12.0) or by["P-23"]["bearing_deg"] > 348.0
    assert by["P-24"]["bearing_deg"] == pytest.approx(90.0, abs=12.0)
    assert by["P-23"]["score"] > 0 and len(by["P-23"]["shape"][0]) >= 3  # the outer ring and its holes
    # a patch inside a shape already read (an arrow's outline) is not matched
    taken = [Polygon([[E0 + 8, N0 + 8], [E0 + 12, N0 + 8], [E0 + 12, N0 + 12], [E0 + 8, N0 + 12]])]
    assert {s["sign"] for s in symbols.find(paint, looked, photo, None, taken)} == {"P-24"}


def test_a_zebra_is_continued_over_a_car_and_a_worn_stripe_but_not_onto_the_pavement(tmp_path):
    # a road 12 m wide running east, a zebra of 0.5 m stripes every metre across it from n=14 to n=26; the
    # stripes at 17 and 22 are worn to flecks, the ones at 24 and 25 are under a dark car at the kerb (a 5 m bay
    # not seen as road), the pavement past the kerb is paving as light as the road, and the reader found the
    # stripes 14..16, 18..21 and 23
    def draw(d, px):
        d.rectangle([px(E0, N0 + 40), px(E0 + 40, N0)], fill=(70, 70, 72))
        d.rectangle([px(E0 + 17.5, N0 + 26), px(E0 + 22.5, N0 + 23.6)], fill=(12, 12, 14))
        for n in range(14, 26):
            if n in (17, 22):
                for k in range(4):
                    d.rectangle([px(E0 + 18.2 + k, N0 + n + 0.5), px(E0 + 18.4 + k, N0 + n + 0.1)], fill=(250, 250, 250))
            elif n in (24, 25):
                continue
            else:
                d.rectangle([px(E0 + 18, N0 + n + 0.5), px(E0 + 22, N0 + n)], fill=(250, 250, 250))

    photo = _photo(tmp_path / "o.jpg", draw)
    paint = photo.rgb.max(axis=2) > 160
    looked = np.zeros_like(paint)
    ii, jj = np.nonzero(np.ones_like(paint))
    world = photo.world(ii, jj)
    on_road = (world[:, 1] >= N0 + 14) & (world[:, 1] <= N0 + 26)
    car = (world[:, 1] >= N0 + 23.6) & (world[:, 1] <= N0 + 26) & (world[:, 0] >= E0 + 17.5) & (world[:, 0] <= E0 + 22.5)
    looked[ii[on_road & ~car], jj[on_road & ~car]] = True

    def ring(n):
        return [[E0 + 18, N0 + n], [E0 + 22, N0 + n], [E0 + 22, N0 + n + 0.5], [E0 + 18, N0 + n + 0.5], [E0 + 18, N0 + n]]

    stripes = [ring(n) for n in (14, 15, 16, 18, 19, 20, 21, 23)]
    zebra = {"id": "crossing-trace-0", "road": "osm-1", "centre": [E0 + 20.0, N0 + 18.9], "length_m": 4.0,
             "width_m": 9.5, "kind": "zebra", "stripes": stripes, "axis": [0.99999, 0.0044], "source": "orthophoto",
             "guessed": False, "traced": True}
    road = {"id": "osm-1", "level": "road", "width_m": 12.0, "line": [[E0, N0 + 20.0], [E0 + 40.0, N0 + 20.0]]}
    unseen = photo.rgb.max(axis=2) < 25
    bars.extend([zebra], paint, looked, unseen, photo, [road])
    rows = sorted(round(r[0][1] - N0, 1) for r in zebra["stripes"])
    assert rows == [float(n) for n in range(14, 26)], rows  # 17 and 22 filled, 24 and 25 added, nothing beyond
    assert zebra["added"] == 4 and len(zebra["filled"]) == 4
    assert zebra["width_m"] == pytest.approx(11.5, abs=0.1)
    filled_rows = sorted(round(zebra["stripes"][i][0][1] - N0, 1) for i in zebra["filled"])
    assert filled_rows == [17.0, 22.0, 24.0, 25.0]
    # the axis is stored rounded (here a quarter degree off and not quite unit): the added stripes still lie on
    # the painted ones, not metres along the axis as a frame built from absolute coordinates would put them
    for i in zebra["filled"]:
        assert np.asarray(zebra["stripes"][i][:4]).mean(axis=0)[0] == pytest.approx(E0 + 20.0, abs=0.1)


def test_the_symbol_data_file_is_sound():
    data = symbols.traced()
    for code in ("P-23", "P-24"):
        for rings in data[code]["polygons"]:
            poly = Polygon(rings[0], rings[1:])
            assert poly.is_valid and poly.area > 0.05
    assert json.dumps(data)  # plain JSON, nothing numpy left in it
