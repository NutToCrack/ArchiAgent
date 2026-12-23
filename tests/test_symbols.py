"""The symbol library: the standard's drawings, their placement, and the matching of the traced symbols."""

import json

import numpy as np
import pytest
from PIL import Image, ImageDraw
from shapely.geometry import Polygon

from archi.site import lane_detect, symbols

E0, N0 = 637000.0, 487000.0
PIXEL = 0.05


def test_arrow_drawings_have_the_figures_areas():
    # the regulation prints each arrow's area under its figure (rys. 3.2.1.2 to 3.2.2.2)
    printed = {("P-8a", "short"): 1.21, ("P-8a", "long"): 1.59, ("P-8b", "short"): 1.49, ("P-8b", "long"): 1.94,
               ("P-8c", "short"): 2.87, ("P-8e", "short"): 2.19, ("P-8e", "long"): 2.72, ("P-8h", "short"): 3.16,
               ("P-8h", "long"): 3.85, ("P-8i", "short"): 3.75, ("P-9a", "short"): 4.15}
    for (code, size), area in printed.items():
        assert symbols.drawing(code, size).area == pytest.approx(area, rel=0.011), (code, size)
    high = {("P-8i", "short"): 7.5, ("P-8b+c", "short"): 7.2, ("P-15", "short"): 3.3, ("P-15", "long"): 5.0}
    for code, sizes in symbols.ARROWS.items():
        assert symbols.TYPES[code] and symbols.NAMES[code]
        for size in sizes:
            g = symbols.drawing(code, size)
            assert g.is_valid and len(g.geoms) == 1 and g.bounds[1] == 0.0
            assert g.bounds[3] == pytest.approx(high.get((code, size), 5.0 if size == symbols.SHORT else 7.5))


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


def test_to_world_turns_the_drawing_with_the_traffic():
    g = symbols.drawing("P-8a")
    east = symbols.to_world(g, np.array([E0, N0]), np.array([1.0, 0.0]))
    assert east.bounds[2] == pytest.approx(E0 + 5.0) and east.bounds[1] == pytest.approx(N0 - 0.375)
    rings = symbols.rings_of(east)
    assert len(rings) == 1 and len(rings[0]) == 1 and rings[0][0][0] == rings[0][0][-1]
    # a right turn is on the right of the traffic whichever way it goes
    for d in ((0.0, 1.0), (1.0, 0.0), (0.0, -1.0), (-0.6, 0.8)):
        turned = symbols.to_world(symbols.drawing("P-8f"), np.array([E0, N0]), np.array(d))
        v = np.asarray(turned.geoms[0].exterior.coords) - [E0, N0]
        across = v @ np.array([d[1], -d[0]])
        assert across.max() == pytest.approx(0.975) and across.min() == pytest.approx(-0.375)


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


def test_the_symbol_data_file_is_sound():
    data = symbols.traced()
    for code in ("P-23", "P-24"):
        for rings in data[code]["polygons"]:
            poly = Polygon(rings[0], rings[1:])
            assert poly.is_valid and poly.area > 0.05
    assert json.dumps(data)  # plain JSON, nothing numpy left in it
