"""Greenery, trees and sidewalks: GUGiK's tree models, BDOT10k's green areas and street land, the printed trees,
the cheated levels, and how the CAD export and the map carry them."""

from __future__ import annotations

import json
import math
import re

import numpy as np
import pytest
from shapely.geometry import Point, Polygon, box

from archi_print_prep import core, mfx
from archi_print_prep.site import cad, dxf, greenery, sitemap
from archi_print_prep.site import roads as road_shapes
from archi_print_prep.site.geo import from_2180
from archi_print_prep.render import mesh_to_manifold
from archi_print_prep.site.tools import build_site, export_site_model
from fixtures.make_site import E0, N0, _box, write_site

TREE_H, TREE_R, TREE_BASE = 12.0, 3.0, 3.0  # metres: height, crown radius, crown base above the ground
OPEN = (E0 - 30.0, N0 + 40.0)  # open ground
ON_ROAD = (E0 + 20.0, N0 - 10.0)  # in ul. Testowa's carriageway
AT_EDGE = (E0 + 59.7, N0 + 40.0)  # 30 cm from the area's east edge
SHRUBS = _box(E0 - 55, N0 + 5, 10, 10)


def _crown(e: float, n: float, ground: float) -> tuple[np.ndarray, np.ndarray]:
    import trimesh

    ball = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    v = ball.vertices * [TREE_R, TREE_R, (TREE_H - TREE_BASE) / 2]
    v += [e, n, ground + (TREE_H + TREE_BASE) / 2]
    return v, np.asarray(ball.faces, dtype=np.int32)


def write_green_site(job_dir):
    """The synthetic site with three scanned trees, a patch of shrubs and BDOT10k street land."""
    gis = write_site(job_dir)
    t = np.load(gis / "terrain.npz")
    records, verts, faces = [], [], []
    for k, (e, n) in enumerate((OPEN, ON_ROAD, AT_EDGE)):
        i, j = np.argmin(abs(t["ns"] - n)), np.argmin(abs(t["es"] - e))
        ground = float(t["heights"][i, j])
        v, f = _crown(e, n, ground)
        verts.append(v)
        faces.append(f)
        records.append({"id": f"1465-N-34-139-A-c-1-3-2-{k}", "e": e, "n": n, "ground": ground, "height": TREE_H,
                        "trunk_d": 0.3, "crown_e": e, "crown_n": n, "crown_r": TREE_R,
                        "crown_base": ground + TREE_BASE, "crown_top": ground + TREE_H, "scanned": "2023-05-01"})
    np.savez_compressed(gis / "trees.npz", crown_at=np.r_[0, np.cumsum([len(v) for v in verts])],
                        face_at=np.r_[0, np.cumsum([len(f) for f in faces])], crown_v=np.vstack(verts),
                        crown_f=np.vstack(faces))
    (gis / "trees.json").write_text(json.dumps(records), encoding="utf-8")
    (gis / "greenery.json").write_text(json.dumps({"high": [], "medium": [[SHRUBS + [SHRUBS[0]]]], "low": []}),
                                       encoding="utf-8")
    site = json.loads((gis / "site.json").read_text(encoding="utf-8"))
    site["layers"] += ["greenery", "trees"]
    (gis / "site.json").write_text(json.dumps(site), encoding="utf-8")
    return gis


@pytest.fixture(scope="module")
def green_job(jobs):
    job = "site-synthetic-green-0000"
    write_green_site(jobs / job)
    return job


# ----------------------------------------------------------------------------- GUGiK's tree models


def test_map_sheet_of_a_point():
    """GUGiK keeps the tree models of Warsaw's Mokotowska street on sheet N-34-139-A-c-1-3-2."""
    lat, lon = from_2180(638061.0, 486313.0)
    assert greenery.sheet_name(float(lat), float(lon)) == "N-34-139-A-c-1-3-2"
    sheets = greenery.sheets_for((638000.0, 486200.0, 638100.0, 486300.0))
    assert sheets == ["N-34-139-A-c-1-3-2"]


def _gml(trees: list[tuple[int, float, float, float]]) -> bytes:
    """CityGML as GUGiK writes it: a trunk prism (number_N) and a crown hull of triangles (number_N-1)."""
    import trimesh

    out = [b"<core:CityModel>"]
    for number, e, n, ground in trees:
        ring = [(e + 0.2 * math.cos(a), n + 0.2 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 6)]
        walls = []
        for (x0, y0), (x1, y1) in zip(ring[:-1], ring[1:]):
            pts = [(x0, y0, ground), (x1, y1, ground), (x1, y1, ground + 4), (x0, y0, ground + 4), (x0, y0, ground)]
            walls.append(" ".join(f"{v:.3f}" for p in pts for v in p))
        out.append(f'<veg:SolitaryVegetationObject gml:id="PL.PZGiK.994.DRZEWA_{number}">'
                   f'<gen:stringAttribute name="h_nmt"><gen:value>{ground}</gen:value></gen:stringAttribute>'
                   f'<gen:dateAttribute name="aktZrodla"><gen:value>2023-04-17</gen:value></gen:dateAttribute>'
                   f'<veg:height uom="m">10.5</veg:height>'.encode()
                   + b"".join(f"<gml:posList>{w}</gml:posList>".encode() for w in walls)
                   + b"</veg:SolitaryVegetationObject>")
        hull = trimesh.creation.icosphere(subdivisions=1, radius=2.0)
        tri = hull.vertices[hull.faces] + [e, n, ground + 7]
        rings = [" ".join(f"{v:.3f}" for p in [*t, t[0]] for v in p) for t in tri]
        out.append(f'<veg:SolitaryVegetationObject gml:id="PL.PZGiK.994.DRZEWA_{number}-1">'.encode()
                   + b"".join(f"<gml:posList>{r}</gml:posList>".encode() for r in rings)
                   + b"</veg:SolitaryVegetationObject>")
    out.append(b"</core:CityModel>")
    return b"\n".join(out)


def test_parse_sheet_pairs_trunks_and_crowns():
    text = _gml([(7, 638000.0, 486000.0, 110.0), (8, 638010.0, 486005.0, 111.0)])
    # fed in small pieces, as it streams in: no tree may be cut at a chunk boundary
    data = greenery.parse_sheet(text[i:i + 700] for i in range(0, len(text), 700))
    assert data["number"].tolist() == [7, 8]
    assert data["e"] == pytest.approx([638000.0, 638010.0], abs=0.01)
    assert data["height"].tolist() == [10.5, 10.5] and data["ground"].tolist() == [110.0, 111.0]
    assert data["date"].tolist() == [20230417, 20230417]
    v = data["crown_v"][data["crown_at"][0]:data["crown_at"][1]]
    assert len(v) == 42 and v[:, 2].max() == pytest.approx(119.0, abs=0.01)  # an icosphere's 42 points


# ----------------------------------------------------------------------------- the printed tree


def test_model_tree_prints_without_supports():
    from archi_print_prep import prep

    for crown_r, top, base, seed in ((1.2, 6.0, 2.0, 3), (2.5, 8.0, 2.0, 0), (4.0, 20.0, 6.0, 3), (6.0, 26.0, 4.0, 3)):
        man = greenery.model_tree(crown_r, top, base, 0.6, seed)
        tm = prep.manifold_to_trimesh(man)
        assert tm.is_watertight and len(mfx.shells(man)) == 1  # every ball held up, no pocket closed in
        assert tm.bounds[1][2] == pytest.approx(top, abs=0.05)
        assert max(tm.bounds[1][:2]) <= crown_r + 0.05
        above = tm.triangles_center[:, 2] > -0.3 + 1e-3  # all but the trunk's foot, in the ground
        steep = tm.face_normals[:, 2] < -math.cos(math.radians(45)) - 1e-6
        assert tm.area_faces[above & steep].sum() < 1e-4  # no overhang past 45 degrees, bar slivers
        # the trunk is never thinner than asked: a slice just above the ground
        trunk = [Polygon(r) for r in man.slice(0.2).to_polygons()]
        assert len(trunk) == 1 and trunk[0].area == pytest.approx(math.pi * 0.6 ** 2, rel=0.1)


def test_trees_in_the_print(green_job, jobs):
    """The tree in the open stands at its height on a trunk the target wall thick; the one in the carriageway and
    the one at the edge are left out and reported."""
    import trimesh

    from archi_print_prep.jobs import prep_dir

    data = build_site(green_job, 500, "creality-k2-0.4", terrain="flat").data
    assert data["trees"] == 1
    assert any("2 trees left out" in i for i in data["issues"])
    mesh = trimesh.load_mesh(prep_dir(green_job) / "part-01-site.stl")
    k = 1000 / 500  # mm per m; the model's frame is centred on the area
    x, y = (OPEN[0] - E0) * k, (OPEN[1] - N0) * k

    def down(x: float, y: float) -> float:
        hit, _, _ = mesh.ray.intersects_location(np.array([[x, y, 200.0]]), np.array([[0.0, 0.0, -1.0]]),
                                                 multiple_hits=False)
        return float(hit[0][2])

    ground = down(x + 10 * k, y)
    assert down(x, y) - ground == pytest.approx(TREE_H * k, abs=0.15)  # its scanned height, to scale
    around = np.hypot(mesh.vertices[:, 0] - x, mesh.vertices[:, 1] - y) < TREE_R * k + 0.05
    assert mesh.vertices[around, 2].max() == pytest.approx(ground + TREE_H * k, abs=0.15)
    cut = mesh_to_manifold(mesh).slice(ground + 0.5).to_polygons()
    trunk = [Polygon(r) for r in cut if Polygon(r).contains(Point(x, y))]
    assert len(trunk) == 1 and trunk[0].area == pytest.approx(math.pi * 0.6 ** 2, rel=0.1)  # the target wall
    check = core.check_printability(green_job).data["parts"][0]
    assert check["watertight"] and check["bodies"] == 1 and check["floating_bodies"] == 0
    data = build_site(green_job, 500, "creality-k2-0.4", terrain="flat", trees=False).data
    assert data["trees"] == 0


# ----------------------------------------------------------------------------- areas and sidewalks


def test_green_levels_never_overlap():
    cover = {"areas": [{"layer": "landcover", "class": "wood", "subclass": "", "rings": [_box(0, 0, 20, 20)]},
                       {"layer": "landcover", "class": "grass", "subclass": "scrub", "rings": [_box(10, 0, 20, 20)]},
                       {"layer": "landcover", "class": "grass", "subclass": "park", "rings": [_box(0, 10, 40, 20)]}]}
    levels = greenery.green_areas({"high": [], "medium": [], "low": [[_box(35, 0, 10, 5)]]}, cover)
    assert levels["high"].area == pytest.approx(400)
    assert levels["medium"].area == pytest.approx(200)  # the scrub less the wood
    assert levels["low"].area == pytest.approx(40 * 20 + 50 - 30 * 10)  # the park and BDOT's grass, less both
    assert not levels["high"].intersects(levels["medium"].buffer(-0.01))


def test_sidewalks_are_the_street_less_carriageways_and_green():
    road = {"level": "road", "kind": "minor", "width_m": 7.0, "line": [[0, 0], [100, 0]]}
    motorway = {"level": "road", "kind": "motorway", "width_m": 20.0, "line": [[0, 200], [100, 200]]}
    footway = {"level": "path", "kind": "path", "subclass": "footway", "width_m": 2.0, "line": [[50, 20], [50, 60]]}
    trail = {"level": "path", "kind": "track", "subclass": "track", "width_m": 3.0, "line": [[70, 20], [70, 60]]}
    land = {"roads": [[_box(0, -10, 100, 20)], [_box(0, 185, 100, 30)]], "squares": [[_box(80, 30, 10, 10)]]}
    green = box(20, 4, 30, 10)
    walks = road_shapes.sidewalks([road, motorway, footway, trail], [], land, green)
    # both sides of the street, less the 7 m carriageway and the green strip; no verge of the motorway
    assert walks.intersection(box(0, -10, 100, 10)).area == pytest.approx(100 * 13 - 10 * 6, rel=0.02)
    assert walks.intersection(box(0, 185, 100, 215)).area == 0
    assert walks.contains(Point(85, 35)) and walks.contains(Point(50, 40))  # the square, the paved footway
    assert not walks.contains(Point(70, 40))  # a track is no pavement
    assert road_shapes.sidewalks([road], [], land, green, paths=False).intersection(box(45, 20, 55, 60)).area == 0
    # where the land register gives land use, road parcels are the street
    parcels = [{"uses": ["dr"], "polygons": [[_box(0, -6, 100, 12)]]}]
    assert road_shapes.sidewalks([road], parcels, land).area == pytest.approx(100 * 5 + 100, rel=0.02)  # + square


# ----------------------------------------------------------------------------- the CAD export


def _dxf_pairs(path):
    lines = path.read_text(encoding="ascii").splitlines()
    return list(zip(lines[0::2], lines[1::2]))


def test_feature_edges_hide_the_diagonals():
    import trimesh

    cube = trimesh.creation.box(extents=(2, 2, 2))
    show = dxf.feature_edges(np.asarray(cube.vertices), np.asarray(cube.faces))
    assert show.sum() == 24 and (~show).sum() == 12  # 12 edges, each in two faces; 6 diagonals, hidden


def test_contour_lines_of_a_cone():
    xs = ys = np.linspace(-20, 20, 81)
    X, Y = np.meshgrid(xs, ys)
    h = 10.0 - np.hypot(X, Y) / 2  # a cone 10 m high, 1 m down every 2 m out
    lines = cad.contour_lines(xs, ys, h, 5.0)
    assert len(lines) == 1 and np.allclose(lines[0][0], lines[0][-1])  # one closed ring
    assert np.hypot(lines[0][:, 0], lines[0][:, 1]) == pytest.approx(10.0, abs=0.1)
    assert cad.contour_lines(xs, ys, h, 20.0) == []


def test_cad_export_has_real_trees_greenery_and_line_weights(green_job, jobs):
    import ifcopenshell

    data = export_site_model(green_job).data
    assert data["trees"] == 3  # at real size, every scanned tree, the ones a print leaves out too
    out = jobs / green_job / "cad"
    ifc = ifcopenshell.open(str(out / "site.ifc"))
    trees = [e for e in ifc.by_type("IfcGeographicElement") if e.ObjectType == "Tree"]
    assert len(trees) == 3
    props = {p.Name: p.NominalValue.wrappedValue for r in trees[0].IsDefinedBy
             for p in r.RelatingPropertyDefinition.HasProperties}
    assert props["Height"] == TREE_H and props["CrownDiameter"] == 2 * TREE_R and props["TrunkEstimated"]
    assert {e.ObjectType for e in ifc.by_type("IfcGeographicElement")} >= {"Tree", "Shrubs", "Lawns"}
    building = ifc.by_type("IfcBuildingElementProxy")[0]
    assert building.Representation.Representations[0].Items[0].is_a("IfcExtrudedAreaSolid")

    model = (out / "site.dxf").read_text(encoding="ascii")
    assert "\nTREES\n" in model and "\nGREEN_MEDIUM\n" in model
    # face records with a negative index: an edge hidden, such as a wall's diagonal
    assert re.search(r"\n7[123]\n-\d+\n", model)

    pairs = _dxf_pairs(out / "site-plan.dxf")
    layers, i = {}, 0
    while i < len(pairs):
        if pairs[i] == ("0", "LAYER"):
            rec = {}
            i += 1
            while pairs[i][0] != "0":
                rec[pairs[i][0]] = pairs[i][1]
                i += 1
            layers[rec["2"]] = int(rec["370"])
        else:
            i += 1
    assert layers["PLOT"] == 50 and layers["BUILDINGS"] == 35 and layers["RAILWAYS"] == 35
    assert layers["KERBS"] == 25 and layers["SIDEWALK_EDGES"] == 18 and layers["TREES"] == 18
    assert layers["CONTOURS_INDEX"] == 18 and layers["PARCELS"] == 13 and layers["GREEN_MEDIUM"] == 13
    assert layers["CONTOURS"] == 13
    kinds = {v for c, v in pairs if c == "0"}
    assert {"LWPOLYLINE", "CIRCLE", "HATCH", "TEXT"} <= kinds
    hatch_at = pairs.index(("0", "HATCH"))
    assert ("8", "GREEN_MEDIUM") in pairs[hatch_at:hatch_at + 8]
    circles = [i for i, p in enumerate(pairs) if p == ("0", "CIRCLE") and ("8", "TREES") in pairs[i:i + 8]]
    radii = sorted(float(dict(pairs[i:i + 12])["40"]) for i in circles)
    assert radii.count(TREE_R) == 3 and radii.count(0.15) == 3  # crowns, and trunks at their estimated width
    # a building's walls are single straight lines: a 10 x 12 m house is four segments, not a run of short ones
    plan = (out / "site-plan.dxf").read_text(encoding="ascii")
    assert "\nBUILDINGS\n100\nAcDbPolyline\n90\n4\n" in plan


def test_map_draws_trees_sidewalks_and_hatched_shrubs(green_job, jobs):
    from archi_print_prep.site.tools import _gis

    d = sitemap.load(_gis(green_job))
    sheet = sitemap.choose_sheet(tuple(d.meta["bbox"]), "A3", 500, sitemap._focus(d))
    img, legend, _ = sitemap.plan_page(d, sheet)
    kinds = {k for k, _, _ in legend}
    assert {"tree", "sidewalk", "hatch", "building", "road"} <= kinds
    a = np.asarray(img).astype(int)
    c = sitemap.Canvas(sheet, (0, 0, 0))
    (u, v), = c.px([[OPEN[0] + TREE_R, OPEN[1]]])  # the crown's edge
    patch = a[int(v) - 3:int(v) + 4, int(u) - 3:int(u) + 4]
    assert (np.abs(patch - sitemap.TREE_LINE).sum(axis=2) < 60).any()
    (u, v), = c.px([[SHRUBS[0][0] + 5, SHRUBS[0][1] + 5]])  # inside the shrubs: hatch lines and the fill
    patch = a[int(v) - 15:int(v) + 15, int(u) - 15:int(u) + 15]
    assert (np.abs(patch - sitemap.MEDIUM_LINE).sum(axis=2) < 80).any()
    (u, v), = c.px([[E0 + 20, N0 - 5]])  # the sidewalk beside ul. Testowa
    assert np.abs(a[int(v), int(u)] - sitemap.SIDEWALK).sum() < 40
