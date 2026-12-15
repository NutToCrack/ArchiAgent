"""Terrain at river banks and bridge ends in the CAD export: flat water, a clean bank edge, no sawtooth on slopes,
and abutments under the ends of a deck."""

from __future__ import annotations

import json

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon

from archi_print_prep.site.cad import SiteGeometry
from archi_print_prep.site.tools import _gis, _load
from fixtures.make_site import E0, N0, write_site

HALF_W = 18.5  # the river's outline, either side of its axis, in metres


def _perp(e, n):
    """Distance across a river that runs north-west (45 degrees to the grid, against the grid's own diagonal) through
    the site's centre."""
    return ((e - E0) + (n - N0)) / np.sqrt(2)


@pytest.fixture(scope="module")
def river(jobs):
    job = "site-synthetic-river-0000"
    gis = write_site(jobs / job)
    t = np.load(gis / "terrain.npz")
    ee, nn = np.meshgrid(t["es"], t["ns"])
    d = np.abs(_perp(ee, nn))
    # banks fall 4 m between 17 and 20 m from the axis: steep, and the outline lies half way down; the model's
    # noise ripples the river bed
    ground = 100.0 - 4.0 * np.clip((20.0 - d) / 3.0, 0.0, 1.0) + 0.15 * np.sin(ee / 3.1) * np.cos(nn / 2.3) * (d < 17)
    np.savez_compressed(gis / "terrain.npz", es=t["es"], ns=t["ns"], heights=ground.astype(np.float32))
    (gis / "buildings.json").write_text("[]", encoding="utf-8")
    (gis / "roads.json").write_text("[]", encoding="utf-8")
    s = np.sqrt(2) / 2
    along = np.array([-s, s])  # the axis runs north-west
    across = np.array([s, s])
    centre = np.array([E0, N0])
    ring = [centre + along * a + across * b for a, b in ((-90, -HALF_W), (90, -HALF_W), (90, HALF_W), (-90, HALF_W),
                                                         (-90, -HALF_W))]
    cover = {"areas": [{"layer": "water", "class": "river", "subclass": "", "brunnel": "",
                        "rings": [np.asarray(ring).tolist()]}], "waterways": []}
    (gis / "osm.json").write_text(json.dumps(cover), encoding="utf-8")
    return SiteGeometry(_load(gis)[1]), Polygon(np.asarray(ring) - [E0, N0])


def test_water_is_one_level(river):
    geo, outline = river
    faces = geo.surfaces["water"]
    assert len(faces)
    z = geo.terrain_vertices[np.unique(faces)][:, 2]
    assert np.ptp(z) < 1e-9
    inside = shapely.contains_xy(outline.buffer(-0.5), geo.grid_points[:, 0], geo.grid_points[:, 1])
    assert inside.any() and np.ptp(geo.grid_points[inside, 2]) < 1e-9
    assert 95.5 < z[0] < 96.3  # a low percentile of the river bed, not the bank


def test_the_bank_edge_follows_the_outline_at_the_banks_height(river):
    geo, outline = river
    v = geo.terrain_vertices
    water_xy = v[np.unique(geo.surfaces["water"])][:, :2]
    on_edge = water_xy[np.abs(shapely.distance(shapely.points(water_xy), outline.boundary)) < 0.1]
    assert len(on_edge) > 20
    cell = float(geo.xs[1] - geo.xs[0])
    assert shapely.distance(shapely.points(water_xy), outline).max() < 0.1 * cell  # nothing past the outline
    # the bank just outside the edge has the elevation model's height there (about 98 m half way down the slope),
    # not the water's: the ground faces keep their own vertices along the edge
    ground = v[np.unique(geo.terrain_faces)]
    near = ground[shapely.distance(shapely.points(ground[:, :2]), outline.boundary) < 0.1]
    assert len(near) > 20 and 97.4 < near[:, 2].mean() < 98.6


def test_a_slope_at_an_angle_to_the_grid_has_no_teeth(river):
    geo, outline = river
    v, f = geo.terrain_vertices, geo.terrain_faces
    tri = v[f]
    c = tri.mean(axis=1)
    band = (shapely.distance(shapely.points(c[:, :2]), outline.boundary) < 2.5) & (np.abs(_perp(c[:, 0] + E0, c[:, 1] + N0)) > HALF_W)
    n = np.cross(tri[band, 1] - tri[band, 0], tri[band, 2] - tri[band, 0])
    n = n[np.abs(n[:, 2]) > 1e-9]
    n /= np.where(n[:, 2:3] < 0, -1, 1)  # pointing up
    grad = -n[:, :2] / n[:, 2:3]  # the direction the ground rises in
    # a bank rises straight away from the river: the horizontal gradient points across the bank, never along it
    away = np.sign(_perp(c[band, 0] + E0, c[band, 1] + N0))[np.abs(n[:, 2]) > 1e-9]
    s = np.sqrt(2) / 2
    across = np.array([s, s])  # the direction _perp grows in
    along_part = np.abs(grad @ np.array([-s, s]))
    across_part = (grad @ across) * away
    steep = np.hypot(*grad.T) > 0.2
    assert steep.sum() > 30
    assert (across_part[steep] > 0).all()  # every triangle slopes the same way: up, away from the water
    assert (along_part[steep] < 0.35 * np.hypot(*grad[steep].T)).mean() > 0.9


# ----------------------------------------------------------------------------- abutments


def _obj_groups(path):
    """Group name -> (vertices, triangles) of an OBJ the export wrote (faces refer to the whole file's vertices)."""
    verts, groups, name = [], {}, None
    for line in path.read_text(encoding="ascii").splitlines():
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:]])
            if name is not None:
                groups[name]["v"].append(len(verts) - 1)
        elif line.startswith("g "):
            name = line[2:]
            groups[name] = {"v": [], "f": []}
        elif line.startswith("f ") and name is not None:
            groups[name]["f"].append([int(x) - 1 for x in line.split()[1:]])
    verts = np.asarray(verts)
    return {k: (verts[g["v"]], np.asarray(g["f"]) - (g["v"][0] if g["v"] else 0)) for k, g in groups.items() if g["f"]}


@pytest.fixture(scope="module")
def overpass(jobs):
    from archi_print_prep.site.tools import export_site_model
    from fixtures.make_site import write_bridge_site

    job = "site-overpass-abutments-0"
    gis = write_bridge_site(jobs / job)
    t = np.load(gis / "terrain.npz")
    nn = np.meshgrid(t["es"], t["ns"])[1]
    # the embankments fall away under the deck's ends: 3 m over the last 6 m
    fall = np.clip((np.abs(nn - N0) - 34.0) / 6.0, 0.0, 1.0) * 3.0 * (np.abs(nn - N0) < 40.0)
    np.savez_compressed(gis / "terrain.npz", es=t["es"], ns=t["ns"], heights=(t["heights"] - fall).astype(np.float32))
    export_site_model(job, ["obj", "ifc", "dxf"])
    return _obj_groups(jobs / job / "cad" / "site.obj"), jobs / job / "cad"


def test_each_deck_end_stands_on_an_abutment(overpass):
    import trimesh
    from archi_print_prep.site import bridges

    groups, _ = overpass
    decks = [k for k in groups if k.startswith("bridge_")]
    abut = sorted(k for k in groups if k.startswith("abutment_"))
    assert len(decks) == 1 and len(abut) == 2
    v, f = groups[decks[0]]
    deck = trimesh.Trimesh(v, f, process=False)
    for k in abut:
        av, af = groups[k]
        top = av[:, 2] > av[:, 2].max() - 0.02
        xy = av[top][:, :2]
        checked = 0
        for p in xy[:: max(1, len(xy) // 6)]:
            hits, _, _ = deck.ray.intersects_location([[p[0], p[1], 500.0]], [[0.0, 0.0, -1.0]])
            if not len(hits):
                continue
            underside = hits[:, 2].max() - bridges.DECK_M
            assert -0.001 <= underside - av[:, 2].max() <= 0.05  # no gap under the deck, at most 5 cm
            checked += 1
        assert checked >= 3
        # the foot goes below the lowest ground
        assert av[:, 2].min() < av[top][:, 2].min() - 0.3


def test_abutments_are_a_layer_of_their_own(overpass):
    import ifcopenshell

    _, cad = overpass
    f = ifcopenshell.open(str(cad / "site.ifc"))
    kinds = {e.ObjectType for e in f.by_type("IfcCivilElement")}
    assert {"BridgeDeck", "Abutment"} <= kinds
    layers = {l.Name for l in f.by_type("IfcPresentationLayerAssignment")}
    assert "ABUTMENTS" in layers
    dxf = (cad / "site.dxf").read_text(encoding="ascii").splitlines()
    assert "ABUTMENTS" in dxf


def test_two_parallel_bridge_lines_close_together_are_one_deck():
    from archi_print_prep.site import bridges

    def way(i, y):
        return {"id": i, "level": "road", "brunnel": "bridge", "width_m": 3.5, "line": [[-40, y], [40, y]]}

    cutting = lambda p: np.where(np.abs(p[:, 0]) < 20, 94.0, 100.0)  # noqa: E731
    decks = bridges.find_decks([way("a", 0.0), way("b", 0.8)], ("road",), lambda p: np.asarray(p, float), 1.0, cutting)
    assert len(decks) == 1
    across = np.array([[x, y] for x in (-10.0, 0.0, 10.0) for y in (-1.0, 0.0, 0.4, 0.8, 1.8)])
    top = decks[0].top(across).reshape(3, 5)
    assert np.ptp(top, axis=1).max() < 1e-6  # level across both lines: no step, no seam


def test_the_print_model_has_no_gap_under_a_deck_end(jobs):
    import trimesh

    from archi_print_prep import core
    from archi_print_prep.site.tools import build_site
    from fixtures.make_site import BRIDGE_E, write_bridge_site

    job = "site-overpass-print-0000"
    gis = write_bridge_site(jobs / job)
    t = np.load(gis / "terrain.npz")
    nn = np.meshgrid(t["es"], t["ns"])[1]
    # the embankments end in a cliff at the deck's ends: the ground is 15 m lower just inside them
    cliff = 15.0 * (np.abs(nn - N0) < 36.0)
    np.savez_compressed(gis / "terrain.npz", es=t["es"], ns=t["ns"], heights=(np.full_like(nn, 110.4) - cliff).astype(np.float32))
    build_site(job, 500, "creality-k2-0.4", terrain="exact")
    manifest = core.read_manifest(job)
    mesh = trimesh.util.concatenate([trimesh.load_mesh(jobs / job / "02-prep" / p["file"])
                                     for p in manifest["parts"]])
    k = manifest["mm_per_m"]
    for side in (-1, 1):
        x, y = (BRIDGE_E - E0) * k, side * 34.8 * k  # under the deck, 1.2 m in from its end, over the cliff
        hits, _, _ = mesh.ray.intersects_location([[x, y, 500.0]], [[0.0, 0.0, -1.0]])
        assert len(hits) == 2, f"open gap under the deck end at {side * 34.8} m: hits at {sorted(hits[:, 2])}"
