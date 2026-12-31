"""Kerbs moved out to the paint traced on the photo: a wider corner, a street widened a little, or a warning."""

from __future__ import annotations

import json

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Polygon, box

from archi.site import kerb_fit, roads, sitemap
from archi.site.cad import SiteGeometry
from archi.site.join import _roads
from archi.site.tools import _load, export_site_model
from fixtures.make_site import E0, N0, write_site

CROSSROADS = [
    {"id": "osm-1", "source": "osm", "level": "road", "kind": "minor", "name": "ul. Długa", "width_m": 6.0,
     "line": [[E0 - 40, N0], [E0, N0], [E0 + 40, N0]]},
    {"id": "osm-2", "source": "osm", "level": "road", "kind": "minor", "name": "ul. Krótka", "width_m": 6.0,
     "line": [[E0, N0 - 40], [E0, N0], [E0, N0 + 40]]}]


def _row(*blocks, road="osm-1", **more):
    """A stop line of these blocks, traced on the photo."""
    rings = [np.asarray(b.exterior.coords).tolist() for b in blocks]
    return {"id": "stop-row-0", "road": road, "type": "dashed", "kind": "stop_line", "sign": "P-14",
            "line": [rings[0][0], rings[-1][2]], "shape": [[r] for r in rings], "source": "orthophoto",
            "guessed": False, "traced": True, **more}


def _block(e, n, half=0.2):
    return box(E0 + e - half, N0 + n - half, E0 + e + half, N0 + n + half)


def _fit(*lines, ways=CROSSROADS, land=None, **lanes):
    out, off = kerb_fit.fitted(ways, {"lines": list(lines), "crossings": [], **lanes}, land)
    return roads.ground_carriageways(out, land), off


BEFORE = roads.carriageways(CROSSROADS)
CORNER = _block(4.35, 4.35)  # 0.5 m past the kerb of 4 m: one of 6 m takes it in


def test_a_corner_is_rounded_as_wide_as_the_paint_needs():
    after, off = _fit(_row(CORNER))
    added = after.difference(BEFORE)
    assert off == [] and not BEFORE.buffer(0.3).covers(CORNER) and after.buffer(0.01).covers(CORNER)
    assert BEFORE.difference(after).area < 1e-6
    assert after.geom_type == "Polygon" and len(after.interiors) == 0  # no slivers left between old and new
    # at that corner alone, and by less than the widest kerb would
    assert added.difference(box(E0 + 3, N0 + 3, E0 + 11, N0 + 11).buffer(0.01)).area < 1e-3
    assert 1.0 < added.area < 0.215 * (8.0 ** 2 - 4.0 ** 2)


def test_without_such_paint_the_roads_are_as_they_were():
    inside, guessed = _row(_block(2.0, 2.0)), _row(CORNER, guessed=True)
    untraced = {k: v for k, v in _row(CORNER).items() if k != "traced"}
    for lines in ([], [inside], [guessed], [untraced]):
        out, off = kerb_fit.fitted(CROSSROADS, {"lines": lines, "crossings": []}, None)
        assert off == [] and out == CROSSROADS
    assert kerb_fit.fitted(CROSSROADS, None, None) == (CROSSROADS, [])
    assert roads.carriageways(CROSSROADS).equals(BEFORE)


def test_a_street_is_widened_beside_the_paint_and_narrows_again():
    after, off = _fit(_row(_block(-24.0, 2.2, 0.25), _block(-24.0, 3.2, 0.25)))  # reaches 3.45 m from the middle
    e0, n0, e1, n1 = after.difference(BEFORE).buffer(0).bounds
    assert off == [] and after.buffer(0.01).covers(_block(-24.0, 3.2, 0.25))
    assert n1 - N0 == pytest.approx(3.5, abs=0.02) and n0 >= N0 + 2.99  # on the paint's side only
    assert (e0 - E0, e1 - E0) == (pytest.approx(-29.3, abs=0.3), pytest.approx(-18.7, abs=0.3))
    for e, half in ((-24.0, 3.5), (-21.2, 3.25), (-15.0, 3.0)):  # the middle, half way back, past it
        up = after.intersection(LineString([(E0 + e, N0), (E0 + e, N0 + 9)])).length
        assert up == pytest.approx(half, abs=0.05)


def test_the_width_is_the_one_the_street_has_there():
    ways = [{**CROSSROADS[0], "line": [[E0 - 40, N0], [E0, N0]]},
            {**CROSSROADS[0], "id": "osm-3", "width_m": 5.0, "line": [[E0, N0], [E0 + 40, N0]]}]
    for e, half in ((-20.0, 3.0), (20.0, 2.5)):
        paint = _block(e, half + 0.1)
        after, off = _fit(_row(paint, road="osm-1"), ways=ways)
        assert off == [] and after.buffer(0.01).covers(paint)


def test_paint_too_far_out_moves_nothing_and_is_reported():
    far = _row(_block(-24.0, 2.5), _block(-24.0, 3.9))
    out, off = kerb_fit.fitted(CROSSROADS, {"lines": [far], "crossings": []}, None)
    assert out == CROSSROADS
    assert off == [{"street": "ul. Długa", "id": "stop-row-0", "distance_m": pytest.approx(1.1, abs=0.01)}]
    (note,) = kerb_fit.notes(off)
    assert "ul. Długa" in note and "1.10 m" in note
    assert kerb_fit.notes([]) == []


def test_an_island_is_not_paved_for_a_wider_corner():
    """Two carriageways 7 m apart meet a street: a kerb of 8 m would close the strip between them."""
    ways = [CROSSROADS[0], *({**CROSSROADS[1], "id": f"osm-{k}", "line": [[E0 + e, N0], [E0 + e, N0 + 60]]}
                             for k, e in ((4, -8.0), (5, 8.0)))]
    after, off = _fit(_row(_block(0.0, 12.0), road="osm-4"), ways=ways)
    assert after.equals(roads.carriageways(ways)) and len(off) == 1


def test_crossings_count_as_well_but_not_what_was_filled_in():
    stripes = [np.asarray(_block(-24.0, n, 0.25).exterior.coords).tolist() for n in (2.2, 3.2)]
    zebra = {"id": "crossing-0", "road": "osm-1", "stripes": stripes, "source": "orthophoto", "guessed": False,
             "traced": True}
    assert _fit(crossings=[zebra])[0].area > BEFORE.area + 1
    assert _fit(crossings=[{**zebra, "filled": [1]}])[0].equals(BEFORE)


def test_surveyed_outlines_stay():
    land = {"carriageways": [[np.asarray(Polygon(BEFORE.exterior).exterior.coords).tolist()]]}
    out, off = kerb_fit.fitted(CROSSROADS, {"lines": [_row(CORNER)], "crossings": []}, land)
    assert out == CROSSROADS and off == []


def test_jobs_joined_keep_what_each_of_them_added():
    a, b = [{**CROSSROADS[0], "widened": [[[[k, 0], [k + 1, 0], [k + 1, 1], [k, 0]]]]} for k in (0, 5)]
    (r,) = _roads([a, b])
    assert len(r["widened"]) == 2


def test_the_models_the_map_and_the_sidewalks_have_the_same_kerb(jobs):
    name = "site-synthetic-kerbs-0000"
    write_site(jobs / name)
    gis = jobs / name / "00-gis"
    (gis / "roads.json").write_text(json.dumps(CROSSROADS), encoding="utf-8")
    (gis / "lanes.json").write_text(json.dumps({"lines": [_row(CORNER), _row(_block(-24.0, 3.9), id="far")],
                                                "crossings": []}), encoding="utf-8")
    _, site = _load(gis)
    drawn = roads.ground_carriageways(site.roads, site.street_land)
    assert drawn.area > BEFORE.area + 1
    assert roads.ground_carriageways(sitemap.load(gis).roads, site.street_land).equals(drawn)
    geo = SiteGeometry(site)
    xy = geo.terrain_vertices[:, :2]
    road = shapely.union_all([Polygon(xy[f]) for f in geo.road_faces])
    assert road.buffer(0.06).covers(shapely.affinity.translate(CORNER, -E0, -N0))
    walks = roads.sidewalks(site.roads, site.land_parcels, site.street_land)
    assert walks.intersection(CORNER).area < 1e-6
    assert json.loads((gis / "roads.json").read_text(encoding="utf-8")) == CROSSROADS  # the data stays as fetched
    issues = export_site_model(name, formats=["dxf"]).data["issues"]
    assert any("ul. Długa" in i and "1.10 m" in i for i in issues)
