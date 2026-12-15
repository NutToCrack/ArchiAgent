"""Lane lines and zebra crossings from OpenStreetMap lane tags, offline."""

from __future__ import annotations

import json

import numpy as np
import pytest
from shapely.geometry import LineString, Polygon

from archi_print_prep.config import ArchiError, Deadline
from archi_print_prep.site import geo, lanes
from fixtures.make_site import E0, N0


def _road(rid="osm-1", width=14.0, oneway=False, x=(-60.0, 60.0)):
    return {"id": rid, "level": "road", "kind": "secondary", "width_m": width, "oneway": oneway,
            "line": [[E0 + x[0], N0], [E0 + x[1], N0]]}


def test_four_lanes_two_each_way_give_three_lines():
    out = lanes.lane_lines(_road(), {"lanes": "4", "lanes:forward": "2", "lanes:backward": "2"})
    assert [x["type"] for x in out] == ["dashed", "continuous", "dashed"]
    ys = [np.mean([p[1] for p in x["line"]]) - N0 for x in out]
    assert ys == pytest.approx([-3.5, 0.0, 3.5], abs=1e-6)  # evenly across 14 m: 4 lanes of 3.5 m
    assert all(x["source"] == "osm" and x["guessed"] is True for x in out)
    assert all(x["line"][0][0] == pytest.approx(E0 - 60) and x["line"][-1][0] == pytest.approx(E0 + 60) for x in out)


def test_one_way_lines_are_all_dashed_and_untagged_roads_have_none():
    out = lanes.lane_lines(_road(width=7.0, oneway=True), {"lanes": "2", "oneway": "yes"})
    assert [x["type"] for x in out] == ["dashed"]
    assert lanes.lane_lines(_road(), {"highway": "secondary"}) == []
    assert lanes.lane_lines(_road(width=4.0), {"lanes": "4"}) == []  # the tags and the width disagree


def test_turn_lane_line_runs_only_before_the_junction():
    tags = {"lanes": "3", "oneway": "yes", "turn:lanes": "left|through|through"}
    out = lanes.lane_lines(_road(width=10.5, oneway=True), tags)
    assert len(out) == 2
    short, full = sorted(out, key=lambda x: len(x["line"]))[0], max(out, key=lambda x: x["line"][-1][0] - x["line"][0][0])
    # the line beside the left turn lane runs the last 30 m of the way (it ends at its junction, at +60)
    lengths = sorted(abs(x["line"][-1][0] - x["line"][0][0]) for x in out)
    assert lengths == pytest.approx([lanes.TURN_RUN_M, 120.0], abs=1e-6)
    turn = next(x for x in out if abs(x["line"][-1][0] - x["line"][0][0]) < 100)
    assert turn["line"][-1][0] == pytest.approx(E0 + 60)


def test_zebra_crossing_is_stripes_across_the_carriageway():
    road = _road()
    c = lanes.zebra(road, E0, N0 + 1.0, "node-1", "zebra")
    assert c["source"] == "osm" and c["guessed"] is True and c["length_m"] == 4.0
    assert len(c["stripes"]) == 4  # 0.5 m bars and 0.5 m gaps over 4 m
    for ring in c["stripes"]:
        poly = Polygon(ring)
        assert poly.is_valid and poly.area == pytest.approx(14.0 * 0.5, rel=1e-6)  # across the full width
        assert abs(poly.bounds[3] - poly.bounds[1] - 14.0) < 1e-6  # bar runs across the road (north-south)


def _element_way(way_id, line_2180, tags):
    e, n = np.array([p[0] for p in line_2180]), np.array([p[1] for p in line_2180])
    lat, lon = geo.from_2180(e, n)
    return {"type": "way", "id": way_id, "tags": tags,
            "geometry": [{"lat": float(a), "lon": float(b)} for a, b in zip(lat, lon)]}


def test_ways_are_matched_to_roads_and_built():
    road = _road()
    other = {**_road("osm-2"), "line": [[E0 - 60, N0 + 200], [E0 + 60, N0 + 200]]}
    elements = [_element_way(77, [(E0 - 70, N0 + 0.5), (E0 + 70, N0 + 0.5)],
                             {"highway": "secondary", "lanes": "4", "lanes:forward": "2", "surface": "asphalt"}),
                _element_way(78, [(E0 - 70, N0 + 400), (E0 + 70, N0 + 400)], {"highway": "primary", "lanes": "2"})]
    lat, lon = geo.from_2180(np.array([E0]), np.array([N0 + 1.0]))
    elements.append({"type": "node", "id": 5, "lat": float(lat[0]), "lon": float(lon[0]),
                     "tags": {"highway": "crossing", "crossing": "zebra"}})
    ways = lanes.match_ways(elements, [road, other])
    assert list(ways) == ["osm-1"] and ways["osm-1"]["osm_way"] == 77 and "surface" not in ways["osm-1"]["tags"]
    found, stripes = lanes.build([road, other], ways, lanes.crossings_of(elements))
    assert [x["type"] for x in found] == ["dashed", "continuous", "dashed"]
    assert len(stripes) == 1 and stripes[0]["road"] == "osm-1"


def test_edits_survive_a_new_fetch():
    old = {"lines": [{"id": "lane-osm-1-2", "edited": True, "type": "dashed", "line": [[0, 0], [1, 1]]},
                     {"id": "lane-osm-1-1", "type": "dashed", "line": [[0, 0], [2, 2]]}],
           "crossings": []}
    new = [{"id": "lane-osm-1-2", "type": "continuous", "line": []}, {"id": "lane-osm-1-3", "type": "dashed", "line": []}]
    lines, _ = lanes.merge(old, new, [])
    assert [(x["id"], x["type"]) for x in lines] == [("lane-osm-1-2", "dashed"), ("lane-osm-1-3", "dashed")]


def test_overpass_gives_up_with_a_clear_message(monkeypatch):
    monkeypatch.setattr(lanes.time, "sleep", lambda s: None)
    calls = []

    def post(url, body, timeout, retries):
        calls.append(url)
        raise ArchiError("busy")

    with pytest.raises(ArchiError, match="Overpass"):
        lanes.fetch((E0 - 50, N0 - 50, E0 + 50, N0 + 50), Deadline(60, "x"), post)
    assert len(calls) == lanes.ATTEMPTS * len(lanes.OVERPASS)
    ok = lambda url, body, t, r: json.dumps({"elements": [{"type": "node", "id": 1}]}).encode()  # noqa: E731
    assert lanes.fetch((E0 - 50, N0 - 50, E0 + 50, N0 + 50), Deadline(60, "x"), ok) == [{"type": "node", "id": 1}]
    assert "out geom" in lanes.query((E0 - 50, N0 - 50, E0 + 50, N0 + 50))


# ----------------------------------------------------------------------------- outputs


def _lanes_job(jobs, name):
    from fixtures.make_site import write_site

    gis = write_site(jobs / name)
    line_a = [[E0 - 30, N0 - 12], [E0 + 30, N0 - 12]]
    line_b = [[E0 - 30, N0 - 8], [E0 + 30, N0 - 8]]
    zebra = lanes.zebra(_road(width=8.0), E0 + 10, N0 - 10, "node-9", "zebra")
    zebra["centre"][1] = N0 - 10
    for ring in zebra["stripes"]:  # the road of the test runs along y = N0; put the crossing on the lane lines
        for p in ring:
            p[1] -= 10.0
    (gis / "lanes.json").write_text(json.dumps({
        "lines": [{"id": "l1", "type": "dashed", "line": line_a, "source": "osm", "guessed": True},
                  {"id": "l2", "type": "continuous", "line": line_b, "source": "osm", "guessed": True}],
        "crossings": [zebra]}), encoding="utf-8")
    return name, gis


def test_lane_lines_in_the_cad_files(jobs):
    from archi_print_prep.site.tools import export_site_model

    name, _ = _lanes_job(jobs, "site-synthetic-lanes-0000")
    data = export_site_model(name, formats=["dxf", "obj", "ifc"]).data
    folder = jobs / name / "cad"
    assert "LANE_LINES" in data["layers"]["model"] and "CROSSINGS" in data["layers"]["model"]
    assert data["layers"]["plan"]["LANE_LINES"] == 0.13 and data["layers"]["plan"]["CROSSINGS"] == 0.13
    for f in ("site-plan.dxf", "site.dxf"):
        lines = (folder / f).read_text(encoding="ascii").splitlines()
        pairs = list(zip(lines[0::2], lines[1::2]))
        assert ("6", "ARCHI_LANE") in pairs and ("6", "Continuous") in pairs  # dashed and continuous lines
        assert ("2", "ARCHI_LANE") in pairs  # the linetype is declared
    obj = (folder / "site.obj").read_text(encoding="ascii")
    assert obj.count("g lane_line_") == 2 and obj.count("g crossing_stripe_") == 4
    # 2 cm above the road, which here is the ground
    zs = [float(x.split()[3]) for x in obj.splitlines() if x.startswith("v ")]
    assert min(zs) > 0.0
    import ifcopenshell

    ifc = ifcopenshell.open(str(folder / "site.ifc"))
    assert {a.Name for a in ifc.by_type("IfcAnnotation")} >= {"Lane lines", "Zebra crossings"}


def test_lane_lines_show_on_the_map_at_1_to_500_and_not_at_1_to_2000(jobs):
    import numpy as np
    from PIL import Image

    from archi_print_prep.site import sitemap

    name, gis = _lanes_job(jobs, "site-synthetic-lanes-map-0000")
    with_lanes = sitemap.make_site_map(name, scale=500, pages=["plan"]).data
    a = np.asarray(Image.open(jobs / with_lanes["pages"][0]["preview"]).convert("RGB")).astype(int)
    (gis / "lanes.json").rename(gis / "lanes.off")
    without = sitemap.make_site_map(name, scale=500, pages=["plan"]).data
    b = np.asarray(Image.open(jobs / without["pages"][0]["preview"]).convert("RGB")).astype(int)
    assert np.abs(a - b).sum() > 0  # the lines and stripes are there
    (gis / "lanes.off").rename(gis / "lanes.json")
    small = sitemap.make_site_map(name, scale=2000, pages=["plan"]).data
    (gis / "lanes.json").rename(gis / "lanes.off")
    small_without = sitemap.make_site_map(name, scale=2000, pages=["plan"]).data
    c = np.asarray(Image.open(jobs / small["pages"][0]["preview"]).convert("RGB")).astype(int)
    d = np.asarray(Image.open(jobs / small_without["pages"][0]["preview"]).convert("RGB")).astype(int)
    assert np.abs(c - d).sum() == 0
