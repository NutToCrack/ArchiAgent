"""Bridges and viaducts: decks over the gaps the bare-ground elevation model leaves, in the printed model, the
map and the CAD export. Offline, on a synthetic motorway cutting crossed by a road on a bridge."""

import json

import numpy as np
import pytest
import trimesh
from PIL import Image

from archi import config, core
from archi.site import bridges, sitemap
from archi.site.tools import build_site, export_site_model
from fixtures.make_site import BRIDGE_E, CUT_DEPTH_M, CUT_HALF_M, CUT_SLOPE_M, E0, GROUND_M, N0, write_bridge_site

PRINTER = "creality-k2-0.4"


@pytest.fixture(scope="module")
def bridge_job(jobs):
    job = "site-bridge-00000000"
    write_bridge_site(jobs / job)
    return job


def _ground(jobs, job):
    t = np.load(jobs / job / "00-gis" / "terrain.npz")
    from scipy.interpolate import RegularGridInterpolator

    at = RegularGridInterpolator((t["ns"], t["es"]), t["heights"].astype(float), bounds_error=False,
                                 fill_value=np.nan)
    return lambda p: at(np.column_stack([p[:, 1], p[:, 0]]))


def _model(jobs, job) -> trimesh.Trimesh:
    manifest = core.read_manifest(job)
    return trimesh.util.concatenate([trimesh.load_mesh(jobs / job / "02-prep" / p["file"])
                                     for p in manifest["parts"]])


def _first_hit(mesh: trimesh.Trimesh, x: float, y: float) -> float:
    hits, _, _ = mesh.ray.intersects_location([[x, y, 500.0]], [[0.0, 0.0, -1.0]])
    return float(hits[:, 2].max())


def test_split_bridge_lines_are_one_deck_resting_on_both_embankments(jobs, bridge_job):
    roads = json.loads((jobs / bridge_job / "00-gis" / "roads.json").read_text(encoding="utf-8"))
    decks = bridges.find_decks(roads, ("road",), lambda p: np.asarray(p, dtype=float), 1.0, _ground(jobs, bridge_job))
    assert len(decks) == 1
    d = decks[0]
    assert sorted(roads[i]["id"] for i in d.roads) == ["osm-b1", "osm-b2"]
    assert len(d.chains) == 1 and len(d.ends) == 2  # where the two lines meet is no abutment
    assert sorted(d.ends[:, 1].round(1)) == [N0 - CUT_HALF_M - CUT_SLOPE_M, N0 + CUT_HALF_M + CUT_SLOPE_M]
    assert np.allclose(d.end_h, GROUND_M)  # the top of the embankment, not the cutting
    assert d.top(np.array([[BRIDGE_E, N0]]))[0] == pytest.approx(GROUND_M)


def test_a_branch_meeting_a_bridge_mid_span_is_no_abutment(jobs, bridge_job):
    roads = json.loads((jobs / bridge_job / "00-gis" / "roads.json").read_text(encoding="utf-8"))
    roads.append({"id": "osm-b3", "source": "osm", "kind": "minor", "level": "road", "brunnel": "bridge",
                  "width_m": 5.0, "line": [[BRIDGE_E, N0], [BRIDGE_E + 30, N0 + 10]]})
    d = bridges.find_decks(roads, ("road",), lambda p: np.asarray(p, dtype=float), 1.0, _ground(jobs, bridge_job))[0]
    assert len(d.ends) == 3 and not any(np.allclose(e, [BRIDGE_E, N0]) for e in d.ends)


def test_piers_split_long_spans_off_the_roads_and_hold_cut_ends():
    s = np.arange(101.0)
    up = (s >= 5) & (s <= 95)
    free = ~((s >= 30) & (s <= 45))
    plan = bridges.pier_plan(s, up, np.zeros(101, int), free, 40.0, 1.0)
    assert [(k, why) for k, why, _ in plan] == [(29, "span"), (65, "span")]  # 90 long: three spans, one moved off
    piece = (s >= 50).astype(int)  # a seam between samples 49 and 50
    plan = bridges.pier_plan(s, (s >= 10) & (s <= 90), piece, np.ones(101, bool), 40.0, 1.0)
    assert plan == [(49, "seam", 50), (50, "seam", 49)]
    plan = bridges.pier_plan(s[:31], np.ones(31, bool), np.zeros(31, int), np.ones(31, bool), 40.0, 1.0)
    assert [(k, why) for k, why, _ in plan] == [(1, "end"), (29, "end")]  # a deck ending in the air


def test_the_model_bridges_the_cutting(jobs, bridge_job):
    data = build_site(bridge_job, 1000, PRINTER, terrain="contour").data
    manifest = core.read_manifest(bridge_job)
    counts = manifest["site"]["counts"]
    assert data["bridges"] == 1 and counts["bridges"] == 1 and len(data["parts"]) == 1
    assert any("bridge" in i for i in data["issues"])
    mesh = _model(jobs, bridge_job)
    k = manifest["mm_per_m"]
    x = (BRIDGE_E - E0) * k
    floor = _first_hit(mesh, x + 15, 20)  # beside the bridge: the cutting's floor
    deck = _first_hit(mesh, x, 0.0)  # over the motorway: the deck, at the road's height on the embankments
    ground = _first_hit(mesh, x + 15, 60)  # beside the bridge, above the cutting
    assert deck == pytest.approx(ground - 0.6 + 0.1, abs=0.05)
    assert deck - floor > 3.0
    # the 67 mm span gets a pier, off the motorway's 22 m carriageway
    under = mesh.section(plane_normal=[0, 0, 1], plane_origin=[0, 0, floor + 1.0])
    pts = np.asarray(under.vertices)
    piers = pts[np.abs(pts[:, 0] - x) < 6.0]
    assert counts["bridge_piers"] >= 1 and len(piers) and np.abs(piers[:, 1]).min() >= 11.0 * k
    check = core.check_printability(bridge_job).data["parts"][0]
    assert check["watertight"] and check["bodies"] == 1 and check["floating_bodies"] == 0


def test_the_opening_under_a_deck_is_never_too_low_to_print(jobs, bridge_job):
    # on exact terrain the cutting's side rises smoothly to the deck: where the opening under it gets lower than
    # two gaps, a fill closes it
    build_site(bridge_job, 1000, PRINTER, terrain="exact")
    mesh = _model(jobs, bridge_job)
    x = (BRIDGE_E - E0) * core.read_manifest(bridge_job)["mm_per_m"]
    low = 2 * config.printer_profile(PRINTER)["min_gap_mm"]
    openings = []
    for y in np.r_[np.arange(-37.0, -29.0, 0.25), np.arange(29.0, 37.0, 0.25)]:
        hits, _, _ = mesh.ray.intersects_location([[x, y, 500.0]], [[0.0, 0.0, -1.0]])
        z = np.sort(hits[:, 2])[::-1]
        if len(z) == 4:  # deck top, deck underside, ground, bottom
            openings.append(z[1] - z[2])
    assert openings and min(openings) >= low - 0.05


def test_without_bridges_the_gap_stays(jobs, bridge_job):
    data = build_site(bridge_job, 1000, PRINTER, terrain="contour", bridges=False).data
    assert data["bridges"] == 0 and core.read_manifest(bridge_job)["options"]["bridges"] is False
    mesh = _model(jobs, bridge_job)
    x = (BRIDGE_E - E0) * core.read_manifest(bridge_job)["mm_per_m"]
    assert _first_hit(mesh, x, 0.0) < _first_hit(mesh, x + 15, 20) + 0.1  # down in the cutting


def test_a_deck_cut_by_a_seam_stands_on_piers_in_every_tile(jobs, bridge_job):
    data = build_site(bridge_job, 500, PRINTER, terrain="contour").data
    assert len(data["parts"]) == 4 and data["bridges"] == 1
    for part in core.check_printability(bridge_job).data["parts"]:
        assert part["watertight"] and part["bodies"] == 1 and part["floating_bodies"] == 0, part
    # every tile that holds part of the deck holds it up: nothing hangs over more than the longest span
    assert core.read_manifest(bridge_job)["site"]["counts"]["bridge_piers"] >= 4


def test_the_map_draws_the_bridge_over_the_motorway(jobs, bridge_job):
    d = sitemap.load(jobs / bridge_job / "00-gis")
    sheet = sitemap.choose_sheet(tuple(d.meta["bbox"]), "A3", 1000, (E0, N0))
    img, legend, _ = sitemap.plan_page(d, sheet)
    assert ("bridge", None, "Bridges and viaducts") in legend
    canvas = sitemap.Canvas(sheet, (0, 0, 0))
    (cx, cy), = canvas.px([[BRIDGE_E, N0]])
    row = np.asarray(img.convert("RGB"))[int(round(cy)), int(cx - 8 * canvas.ppm):int(cx + 8 * canvas.ppm)]
    dark = np.abs(row.astype(int) - sitemap.BRIDGE_LINE).sum(axis=1) < 40
    assert dark.sum() >= 2  # the deck's edges cross the motorway
    assert (np.abs(row.astype(int) - sitemap.CARRIAGEWAY).sum(axis=1) < 10)[len(row) // 2]  # its road on top


def test_cad_export_has_the_deck_at_real_size(jobs, bridge_job):
    data = export_site_model(bridge_job, ["obj", "dxf"]).data
    assert data["bridge_decks"] == 1
    out = jobs / bridge_job / "cad"
    assert "BRIDGES" in (out / "site.dxf").read_text(encoding="ascii")
    verts, group = [], None
    for line in (out / "site.obj").read_text(encoding="ascii").splitlines():
        if line.startswith("g "):
            group = line[2:]
        elif line.startswith("v ") and group == "bridge_1":
            verts.append([float(v) for v in line.split()[1:]])
    z = np.asarray(verts)[:, 2]
    assert z.max() == pytest.approx(GROUND_M, abs=0.05) and z.min() == pytest.approx(GROUND_M - bridges.DECK_M, abs=0.05)
    assert "Bridge decks: 1" in (out / "README.txt").read_text(encoding="utf-8")


def test_paint_on_a_bridge_lies_on_its_deck(jobs, bridge_job):
    """The photo looks from above: what it shows within the deck's outline is on the deck, and a line it shows on both
    sides of the bridge but not on it passes beneath. A calculated line is on its own road."""
    from archi.site import cad
    from archi.site.tools import _load

    def box(x, y, w, h):  # as a zebra's stripe: the first two corners along a long side
        return [[x, y], [x, y + h], [x + w, y + h], [x + w, y], [x, y]]

    seen, tags = {"source": "orthophoto", "type": "continuous"}, {"source": "osm", "type": "continuous"}
    along = [[BRIDGE_E, N0 - 70], [BRIDGE_E, N0 + 70]]
    beneath = [[E0 - 70, N0 - 5], [E0 + 70, N0 - 5]]  # the deck is 85.5 to 94.5 m along it
    site = _load(jobs / bridge_job / "00-gis")[1]
    geo = {}
    for name, lanes in {
            "over": {"lines": [{**seen, "id": "a", "road": "osm-m", "line": along, "dashes": [[0, 60], [62, 140]]}]},
            "rim": {"lines": [{**seen, "id": "a", "road": "osm-b1", "line": [[BRIDGE_E + 4.4, N0 - 20],
                                                                              [BRIDGE_E + 4.6, N0 + 20]]}]},
            "dashed": {"lines": [{**seen, "id": "a", "type": "dashed", "line": along,
                                  "dashes": [[s, s + 2] for s in range(0, 140, 6)]}]},
            "under": {"lines": [{**seen, "id": "a", "road": "osm-m", "line": beneath, "dashes": [[0, 86], [94, 140]]}]},
            "tags_over": {"lines": [{**tags, "id": "a", "road": "osm-b1", "line": along}]},
            "tags_under": {"lines": [{**tags, "id": "a", "road": "osm-m", "line": beneath}]},
            "zebra": {"crossings": [{"id": "z", "source": "orthophoto", "road": "osm-b1",
                                     "stripes": [box(BRIDGE_E - 1, N0, 0.5, 4), box(BRIDGE_E, N0, 0.5, 4)]}]},
            "arrow": {"orthophoto": {"symbols": [{"shape": [[box(BRIDGE_E - 1, N0, 1, 3)]]}]}}}.items():
        site.lanes = lanes
        made = cad.SiteGeometry(site)
        v = np.vstack([m["vertices"] for items in made.markings.values() for m in items])
        ring = np.vstack([m["ring"] for items in made.markings.values() for m in items])
        assert ring[:, 2].max() == pytest.approx(v[:, 2].max(), abs=0.02)
        geo[name] = v[(np.abs(v[:, 0] - (BRIDGE_E - E0)) < 5.5) & (np.abs(v[:, 1]) < CUT_HALF_M)]
        assert len(geo[name])
    for name in ("over", "rim", "dashed", "tags_over", "zebra", "arrow"):
        assert np.allclose(geo[name][:, 2], GROUND_M + cad.PAINT_LIFT_M, atol=0.03), name
    for name in ("under", "tags_under"):
        assert np.allclose(geo[name][:, 2], GROUND_M - CUT_DEPTH_M + cad.PAINT_LIFT_M, atol=0.03), name


def _way(i, line, level="road", brunnel="", width=7.0, **tags):
    return dict(id=i, source="osm", kind="minor", level=level, brunnel=brunnel, width_m=width, line=line, **tags)


def _flat(p):
    return np.full(len(p), 100.0)


def _same(p):
    return np.asarray(p, dtype=float)


def _top(d, *xy):
    return d.top(np.array(xy, dtype=float))


def test_a_deck_rises_over_a_way_beneath_and_ramps_down_to_its_ends():
    # a bridge whose OpenStreetMap line comes down to the ground at both ends, over a road on flat ground
    roads = [_way("b", [[0, 0], [200, 0]], brunnel="bridge"), _way("u", [[100, -50], [100, 50]])]
    d, = bridges.find_decks(roads, ("road",), _same, 1.0, _flat)
    need = 100 + bridges.CLEAR_M["road"] + bridges.DECK_M
    assert _top(d, [100, 0])[0] == pytest.approx(need)
    assert _top(d, [60, 0])[0] == pytest.approx(need - bridges.GRADE * 40)  # falling from the crest
    assert _top(d, [10, 0])[0] == pytest.approx(100 + bridges.MAX_GRADE * 10)  # no ramp steeper than 10 %
    assert _top(d, [0, 0])[0] == pytest.approx(100)
    # the deck reaches END_REACH_M past its line onto the ground, square
    assert d.outline.bounds[0] == pytest.approx(-bridges.END_REACH_M) and d.outline.bounds[2] == pytest.approx(201)


def test_ways_sharing_a_node_meet_at_grade():
    roads = [_way("b", [[0, 0], [100, 0], [200, 0]], brunnel="bridge"), _way("u", [[100, -50], [100, 0], [100, 50]])]
    d, = bridges.find_decks(roads, ("road",), _same, 1.0, _flat)
    assert len(d.cross) == 0 and _top(d, [100, 0])[0] == pytest.approx(100)


def test_a_bridge_with_both_ends_outside_the_area_is_a_flat_placeholder():
    def inside(p):
        return np.where((p[:, 0] > 50) & (p[:, 0] < 150), 100.0, np.nan)

    roads = [_way("b", [[0, 0], [200, 0]], brunnel="bridge"), _way("u", [[100, -50], [100, 50]])]
    d, = bridges.find_decks(roads, ("road",), _same, 1.0, inside)
    need = 100 + bridges.CLEAR_M["road"] + bridges.DECK_M
    assert d.estimated and d.flat_h == pytest.approx(need)
    assert np.allclose(_top(d, [60, 0], [100, 0], [140, 0]), need)
    d, = bridges.find_decks(roads[:1], ("road",), _same, 1.0, inside)  # nothing beneath: a road's headroom
    assert d.estimated and d.flat_h == pytest.approx(need)


def test_a_footway_beside_the_road_on_one_bridge_rises_with_it():
    # the way beneath passes under the road's half only: the footway beside it is still one surface with it
    roads = [_way("b", [[0, 0], [200, 0]], brunnel="bridge"),
             _way("f", [[0, 6], [200, 6]], level="path", brunnel="bridge", width=2.0),
             _way("u", [[100, -50], [100, 2]])]
    d, = bridges.find_decks(roads, ("road", "path"), _same, 1.0, _flat)
    road, between, footway = _top(d, [100, 0], [100, 3], [100, 6])
    assert road - footway < 0.5 and road >= between >= footway


def test_steps_on_a_footbridge_climb_steeper_than_its_ramps():
    roads = [_way("s1", [[0, 0], [5, 0]], level="path", brunnel="bridge", width=3.0, subclass="steps"),
             _way("p", [[5, 0], [60, 0]], level="path", brunnel="bridge", width=3.0),
             _way("s2", [[60, 0], [65, 0]], level="path", brunnel="bridge", width=3.0, subclass="steps"),
             _way("u", [[32.5, -50], [32.5, 50]])]
    d, = bridges.find_decks(roads, ("path",), _same, 1.0, _flat)
    assert _top(d, [32.5, 0])[0] == pytest.approx(100 + bridges.CLEAR_M["road"] + bridges.DECK_M, abs=0.05)
    assert _top(d, [2.5, 0])[0] == pytest.approx(102.5)  # up the steps at 45 degrees
    assert _top(d, [10, 0])[0] < 100 + 5 + bridges.MAX_GRADE * 5 + 1e-6  # then no steeper than a ramp


def test_headroom_is_worked_out_on_the_real_ground_not_the_contour_steps():
    # a cutting 6.5 m deep: a deck level with its sides clears the motorway; contour steps make it 5.5 m
    def real(p):
        return np.where(np.abs(p[:, 1]) < 30, 103.5, 110.0)

    def stepped(p):
        return np.where(np.abs(p[:, 1]) < 30, 104.5, 110.0)

    roads = [_way("b", [[0, -40], [0, 40]], brunnel="bridge"), _way("u", [[-50, 0], [50, 0]], width=22.0)]
    d, = bridges.find_decks(roads, ("road",), _same, 1.0, stepped, 1.0, real)
    assert _top(d, [0, 0])[0] == pytest.approx(110.0)
    d, = bridges.find_decks(roads, ("road",), _same, 1.0, stepped)
    assert _top(d, [0, 0])[0] > 110.5  # on the steps alone it would need a crest


# ----------------------------------------------------------------------------- water, rail, measured decks


def _line(i, x0, y0, x1, y1, level="road", width=7.0, brunnel="bridge"):
    return {"id": i, "source": "osm", "kind": "minor", "level": level, "brunnel": brunnel, "width_m": width,
            "width_source": "class default", "line": [[x0, y0], [x1, y1]]}


def _decks(roads, ground, **kw):
    return bridges.find_decks(roads, ("road", "rail", "path"), lambda p: np.asarray(p, dtype=float), 1.0, ground, **kw)


def _river_ground(p):
    """Banks at 100 m, a river 80 m wide whose edge stands at 97 m: the model's ground across it is the water's."""
    x = np.abs(p[:, 0])
    return np.where(x > 45, 100.0, np.where(x > 40, 97.0 + 3.0 * (x - 40) / 5.0, 97.0))


RIVER = {"areas": [{"layer": "water", "class": "river", "subclass": "", "brunnel": "",
                    "rings": [[[-40, -100], [40, -100], [40, 100], [-40, 100], [-40, -100]]]}], "waterways": []}


def test_a_deck_over_a_river_clears_the_water():
    roads = [_line("a", -70, 0, 70, 0)]
    plain = _decks(roads, _river_ground)[0]
    wet = _decks(roads, _river_ground, water=bridges.water_shapes(RIVER, lambda p: np.asarray(p, dtype=float)))[0]
    mid = np.array([[0.0, 0.0]])
    clear = min(bridges.WATER_MAX_M["river"], bridges.WATER_BASE_M + bridges.WATER_PER_M * 80.0)
    assert plain.top(mid)[0] == pytest.approx(100.0, abs=0.01)  # level between the banks, as before
    assert wet.top(mid)[0] == pytest.approx(97.0 + clear + bridges.DECK_M, abs=0.01)  # the crest clears the water
    assert wet.top(np.array([[-65.0, 0.0]]))[0] < wet.top(mid)[0]  # and the deck falls to the abutments


def test_a_stream_line_gives_its_class_clearance():
    roads = [_line("a", -60, 0, 60, 0)]  # long enough for the ramps to climb to the crest
    stream = {"areas": [], "waterways": [{"class": "stream", "brunnel": "", "line": [[0, -50], [0, 50]]}]}
    ground = lambda p: np.full(len(p), 100.0)  # noqa: E731
    d = _decks(roads, ground, water=bridges.water_shapes(stream, lambda p: np.asarray(p, dtype=float)))[0]
    assert d.top(np.array([[0.0, 0.0]]))[0] == pytest.approx(100.0 + bridges.WATERWAY_M["stream"] + bridges.DECK_M,
                                                             abs=0.01)


def test_a_rail_deck_is_level_within_its_grade():
    ground = lambda p: 100.0 + 0.1 * p[:, 0] + 1.5 * np.sin(p[:, 0] / 7.0)  # a noisy 10 % slope under the line
    for kind, limit in (("rail", bridges.RAIL_GRADE), ("road", None)):
        d = _decks([_line("a", -60, 0, 60, 0, level=kind, width=4.0)], ground)[0]
        x = np.arange(-60.0, 60.1, 1.0)
        top = d.top(np.column_stack([x, np.zeros_like(x)]))
        grade = float(np.max(np.abs(np.diff(top))))
        if limit:
            assert grade <= limit + 1e-6
        else:
            assert grade > 0.05  # a road follows the ground's ramps


def test_a_measured_deck_takes_the_surface_models_top():
    ground = lambda p: np.full(len(p), 100.0)  # noqa: E731
    x = np.arange(-60.0, 60.1, 1.0)
    crest = 108.0 - 0.002 * x * x  # a crest the ends don't give
    samples = np.column_stack([x, np.zeros_like(x), crest])
    d = _decks([_line("a", -60, 0, 60, 0)], ground, measured=samples)[0]
    assert d.measured_by == "surface model"
    assert d.top(np.array([[0.0, 0.0]]))[0] == pytest.approx(108.0, abs=0.01)
    # a measurement below the abutments (a model with the deck missing) is not used
    low = np.column_stack([x, np.zeros_like(x), np.full_like(x, 90.0)])
    d = _decks([_line("a", -60, 0, 60, 0)], ground, measured=low)[0]
    assert not d.measured_by and d.top(np.array([[0.0, 0.0]]))[0] == pytest.approx(100.0, abs=0.01)
    # one that covers too little of the deck is not used either
    few = samples[:10]
    assert not _decks([_line("a", -60, 0, 60, 0)], ground, measured=few)[0].measured_by


def test_the_surface_model_is_read_from_the_services_ascii_grid(monkeypatch):
    from archi.config import Deadline
    from archi.site import services

    grid = "\r\n".join(" ".join(["103.0" if 2 <= r <= 5 else "100.0"] * 20) for r in range(8))
    answer = (b"--wcs\r\nContent-Type: image/x-aaigrid\r\n\r\nncols 20\r\nnrows 8\r\nxllcorner 100.0\r\nyllcorner 0.0\r\n"
              b"cellsize 0.5\r\nNODATA_value -9999\r\n" + grid.encode() + b"\r\n--wcs--\r\n")
    monkeypatch.setattr(services, "_request", lambda url, *a, **k: answer)
    # the service writes dx and dy for a window that is not a whole number of cells
    assert services._ascii_grid(answer.replace(b"cellsize 0.5", b"dx 0.5\r\ndy 0.5"))[3] == 0.5
    out = services.deck_surface([_line("a", 102, 2, 108, 2, width=4.0)], Deadline(60, "test"))
    assert out and all(abs(h - 103.0) < 1e-6 for _, _, h in out)  # the median of the strip across the deck
