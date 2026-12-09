"""Bridges and viaducts: decks over the gaps the bare-ground elevation model leaves, in the printed model, the
map and the CAD export. Offline, on a synthetic motorway cutting crossed by a road on a bridge."""

import json

import numpy as np
import pytest
import trimesh
from PIL import Image

from archi_print_prep import core
from archi_print_prep.site import bridges, sitemap
from archi_print_prep.site.tools import build_site, export_site_model
from fixtures.make_site import BRIDGE_E, CUT_HALF_M, CUT_SLOPE_M, E0, GROUND_M, N0, write_bridge_site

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
    data = build_site(bridge_job, 1000, PRINTER).data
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


def test_without_bridges_the_gap_stays(jobs, bridge_job):
    data = build_site(bridge_job, 1000, PRINTER, bridges=False).data
    assert data["bridges"] == 0 and core.read_manifest(bridge_job)["options"]["bridges"] is False
    mesh = _model(jobs, bridge_job)
    x = (BRIDGE_E - E0) * core.read_manifest(bridge_job)["mm_per_m"]
    assert _first_hit(mesh, x, 0.0) < _first_hit(mesh, x + 15, 20) + 0.1  # down in the cutting


def test_a_deck_cut_by_a_seam_stands_on_piers_in_every_tile(jobs, bridge_job):
    data = build_site(bridge_job, 500, PRINTER).data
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
