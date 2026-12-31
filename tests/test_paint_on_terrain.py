"""White paint laid on a road that is not flat: it follows the road's own triangles, on the ground and on a bridge."""

from __future__ import annotations

import json

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, box

from archi.site import symbols
from archi.site.cad import PAINT_LIFT_M, SiteGeometry, _plane_z, finer_grid, grid_triangles
from archi.site.tools import _load
from fixtures import paint
from fixtures.make_site import BRIDGE_E, E0, N0, write_bridge_site, write_site

PHOTO = {"source": "orthophoto", "guessed": False}


def _ring(shape):
    return np.asarray(shape.exterior.coords).tolist()


def _painted(e, n):
    """(lanes.json with every kind of white paint about a place on a road that runs north, its area by layer)."""
    def moved(shapes):
        return [shapely.affinity.translate(g, e, n) for g in shapes]

    triangles = moved(paint.blocks("P-13", 0.0, 0.0, 5))
    rectangles = moved(paint.blocks("P-14", 3.0, 4.0, 5))
    squares = moved(paint.blocks("P-11", -2.5, 5.0, 5))
    stripes = [box(e - 3 + k, n - 9, e - 2.5 + k, n - 5) for k in range(6)]
    border = box(e - 3, n + 12, e + 3, n + 24)
    hatched = border.difference(shapely.union_all([box(e - 2.8, n + 12.2 + 2 * k, e + 2.8, n + 13.2 + 2 * k)
                                                   for k in range(6)]))
    arrow = shapely.affinity.translate(symbols.drawing("P-24"), e - 1.0, n - 14.0)
    lines = [{"id": "solid", "type": "continuous", "sign": "P-2a", "line": [[e, n - 28], [e + 0.4, n], [e, n + 28]]},
             {"id": "broken", "type": "dashed", "sign": "P-1b", "line": [[e + 1, n - 28], [e + 1, n + 28]],
              "dashes": [[k, k + 2.0] for k in range(1, 54, 6)]},
             {"id": "bar", "type": "continuous", "kind": "stop_line", "sign": "P-12",
              "line": [[e - 3, n - 20], [e + 3, n - 20]]}]
    lines += [{"id": f"row-{k}", "type": "dashed", "kind": "stop_line", "sign": sign, "line": [[e, n], [e, n + 4]],
               "shape": [[_ring(g)] for g in rings]}
              for k, (sign, rings) in enumerate((("P-13", triangles), ("P-14", rectangles)))]
    data = {"lines": [{"road": "osm-x", **PHOTO, **x} for x in lines],
            "crossings": [{"id": "zebra", "road": "osm-x", "stripes": [_ring(g) for g in stripes], **PHOTO},
                          {"id": "cycle", "road": "osm-x", "kind": "cycle", "stripes": [_ring(g) for g in squares],
                           **PHOTO}],
            "hatching": [{"id": "hatching-0", "outline": symbols.rings_of(border), "shape": symbols.rings_of(hatched),
                          **PHOTO}],
            "orthophoto": {"symbols": [{"id": "symbol-0", "type": "wheelchair", "sign": "P-24",
                                        "shape": symbols.rings_of(arrow), **PHOTO}]}}

    def total(shapes):
        return sum(g.area for g in shapes)

    return data, {"marking_stop_line": 3.0 + total(triangles + rectangles),
                  "marking_crossing": total(stripes + squares), "marking_hatching": hatched.area,
                  "marking_symbol": arrow.area, "marking_dashed": 9 * 2.0 * 0.12,
                  "marking_continuous": 0.12 * LineString(lines[0]["line"]).length}


def _made(jobs, name, write, data, resolution=1.0, bumps=0.0):
    gis = write(jobs / name)
    kept = dict(np.load(gis / "terrain.npz"))
    k = int(resolution)
    e, n = np.meshgrid(kept["es"], kept["ns"])
    h = kept["heights"] + bumps * np.sin(e / 5.0) * np.cos(n / 4.0)
    np.savez_compressed(gis / "terrain.npz", es=kept["es"][::k], ns=kept["ns"][::k],
                        heights=h[::k, ::k].astype(np.float32))
    (gis / "lanes.json").write_text(json.dumps(data), encoding="utf-8")
    return SiteGeometry(_load(gis)[1])


def _triangles(pieces):
    return np.concatenate([np.asarray(p["vertices"])[np.asarray(p["faces"])] for p in pieces])


def _area(tri):
    a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    return (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2


def _inside(tri, each=9):
    """Places inside every triangle, not on its corners."""
    share = np.random.default_rng(3).dirichlet([1.0, 1.0, 1.0], (len(tri), each))
    return np.einsum("tsk,tkd->tsd", share, tri).reshape(-1, 3)


def _above(at, ground):
    """How far places stand above a surface of triangles."""
    ground = ground[_area(ground) > 1e-6]
    which, t = shapely.STRtree(shapely.polygons(ground[:, :, :2])).query(shapely.points(at[:, :2]), predicate="intersects")
    assert set(which) == set(range(len(at)))
    return at[which, 2] - _plane_z(ground[t], at[which, None, :2])[:, 0]


def test_no_paint_sinks_into_a_road_on_uneven_ground(jobs):
    data, areas = _painted(E0 + 6.3, N0 + 2.1)
    made = _made(jobs, "site-synthetic-paint-uneven-0000", write_site, data, resolution=4.0, bumps=0.6)
    assert made.resolution == 4.0
    ground = made.terrain_vertices[np.vstack([made.terrain_faces, *made.surfaces.values()])]
    assert {k for k, v in made.markings.items() if v} == set(areas)
    for kind, painted in areas.items():
        tri = _triangles(made.markings[kind])
        above = _above(_inside(tri), ground)
        assert above.min() > PAINT_LIFT_M - 0.005 and above.max() < PAINT_LIFT_M + 0.005, kind
        assert (_area(tri) >= 0).all() and _area(tri).sum() == pytest.approx(painted, rel=0.005), kind


def test_the_rings_of_the_plan_keep_only_the_paints_own_corners(jobs):
    data, _ = _painted(E0 + 6.3, N0 + 2.1)
    made = _made(jobs, "site-synthetic-paint-rings-0000", write_site, data, resolution=4.0, bumps=0.6)
    assert sorted(len(m["ring"]) for m in made.markings["marking_stop_line"])[:10] == [4] * 5 + [5] * 5  # and one bar
    assert sum(len(m["holes"]) for m in made.markings["marking_hatching"]) == 6


def test_paint_on_a_bridge_lies_on_the_deck(jobs):
    """The road runs 6 m over a cutting there."""
    data, areas = _painted(BRIDGE_E, N0)
    made = _made(jobs, "site-synthetic-paint-bridge-0000", write_bridge_site, data, resolution=4.0)
    ((outline, top, _),) = made.deck_tops
    well_in = outline.buffer(-1.0)
    for kind, painted in areas.items():
        tri = _triangles(made.markings[kind])
        at = _inside(tri)
        over = shapely.contains_xy(well_in, at[:, 0], at[:, 1])
        assert over.any() and np.abs(at[over, 2] - top(at[over, :2]) - PAINT_LIFT_M).max() < 0.005, kind
        assert _area(tri).sum() == pytest.approx(painted, rel=0.005), kind


def test_paint_on_a_deck_that_bends_has_corners_where_it_does(jobs):
    """The terrain's grid lines lie too far apart for that, and the deck does not follow them."""
    made = _made(jobs, "site-synthetic-paint-arch-0000", write_site, {"lines": []}, resolution=4.0)
    top = lambda p: 130.0 - p[:, 1] ** 2 / 200.0  # noqa: E731
    line = box(-1.0, -20.0, -0.88, 20.0)
    vertices, faces = made._sheet(line, [(box(-5, -30, 5, 30), top, set())])
    at = _inside(vertices[faces])
    assert np.abs(at[:, 2] - top(at[:, :2]) - PAINT_LIFT_M).max() < 0.005
    assert _area(vertices[faces]).sum() == pytest.approx(line.area, rel=0.005)


def test_a_finer_grid_is_the_same_surface():
    rng = np.random.default_rng(1)
    xs, ys, h = np.arange(0.0, 21.0, 4.0), np.arange(0.0, 17.0, 4.0), rng.normal(0, 1, (5, 6))
    fine_xs, fine_ys, fine_h, turned = finer_grid(xs, ys, h, 4)
    corners = [np.column_stack([v.ravel() for v in (*np.meshgrid(x, y), z)])
               for x, y, z in ((xs, ys, h), (fine_xs, fine_ys, fine_h))]
    coarse, fine = corners[0][grid_triangles(h)], corners[1][grid_triangles(fine_h, turned)]
    assert len(fine) == 16 * len(coarse) and np.abs(_above(_inside(fine), coarse)).max() < 1e-9
