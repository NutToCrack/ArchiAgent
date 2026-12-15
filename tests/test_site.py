"""Site models: projection, data parsing and model building, all offline.

A live test against GUGiK runs only with ARCHI_NETWORK_TESTS=1.
"""

import io
import os
import zipfile

import numpy as np
import pytest

from archi_print_prep import core
from archi_print_prep.config import ArchiError, Deadline
from archi_print_prep.site import services
from archi_print_prep.site.geo import from_2180, in_poland, parse_wkt_polygons, to_2180
from archi_print_prep.site.tools import build_site, fetch_site_data
from fixtures.make_site import write_site


def test_projection():
    e, n = to_2180(52.0, 19.0)
    assert float(e) == pytest.approx(500000.0, abs=1e-6)  # central meridian
    lat, lon = from_2180(*to_2180(52.231667, 21.006389))
    # 1e-7 degrees is about a centimetre on the ground
    assert float(lat) == pytest.approx(52.231667, abs=1e-7) and float(lon) == pytest.approx(21.006389, abs=1e-7)
    # Palace of Culture: GUGiK's geocoder puts Plac Defilad 1 at E 637005, N 486993
    e, n = to_2180(52.231667, 21.006389)
    assert abs(float(e) - 637005) < 60 and abs(float(n) - 486993) < 60
    assert in_poland(637000, 487000) and not in_poland(50000, 487000)


def test_wkt_with_holes():
    polys = parse_wkt_polygons("SRID=2180;POLYGON((0 0,10 0,10 10,0 10,0 0),(2 2,3 2,3 3,2 2))")
    assert len(polys) == 1 and len(polys[0]) == 2


CITYGML = b"""<?xml version="1.0" encoding="UTF-8"?>
<core:CityModel xmlns:core="http://www.opengis.net/citygml/2.0" xmlns:bldg="http://www.opengis.net/citygml/building/2.0"
 xmlns:gml="http://www.opengis.net/gml">
<gml:boundedBy><gml:Envelope srsDimension="3"><gml:lowerCorner>0 0 100</gml:lowerCorner>
<gml:upperCorner>100 100 130</gml:upperCorner></gml:Envelope></gml:boundedBy>
<core:cityObjectMember><bldg:Building gml:id="B1"><bldg:lod1Solid><gml:Solid><gml:exterior><gml:CompositeSurface>
<gml:surfaceMember><gml:Polygon><gml:exterior><gml:LinearRing>
<gml:posList>10 10 100 40 10 100 40 40 100 10 40 100 10 10 100</gml:posList></gml:LinearRing></gml:exterior>
<gml:interior><gml:LinearRing><gml:posList>20 20 100 30 20 100 30 30 100 20 30 100 20 20 100</gml:posList>
</gml:LinearRing></gml:interior></gml:Polygon></gml:surfaceMember>
<gml:surfaceMember><gml:Polygon><gml:exterior><gml:LinearRing>
<gml:posList>10 10 100 40 10 100 40 10 118 10 10 118 10 10 100</gml:posList></gml:LinearRing></gml:exterior>
</gml:Polygon></gml:surfaceMember>
</gml:CompositeSurface></gml:exterior></gml:Solid></bldg:lod1Solid></bldg:Building></core:cityObjectMember>
</core:CityModel>"""


def test_parse_lod1_building_with_courtyard():
    found = services._parse_buildings(io.BytesIO(CITYGML), (0, 0, 100, 100), "test")
    assert len(found) == 1
    b = found[0]
    assert (b.base_h, b.top_h) == (100.0, 118.0)
    assert len(b.footprint) == 4 and len(b.holes) == 1
    assert services._parse_buildings(io.BytesIO(CITYGML), (500, 500, 600, 600), "test") == []


BDOT = """<?xml version="1.0" encoding="UTF-8"?>
<gml:FeatureCollection xmlns:gml="http://www.opengis.net/gml/3.2" xmlns:ot="urn:gugik:specyfikacje:gmlas:bazaDanychObiektowTopograficznych10k:2.0">
<gml:featureMember><ot:OT_SKJZ_L gml:id="R1"><ot:klasaDrogi>droga lokalna</ot:klasaDrogi>
<ot:polozenie>na powierzchni gruntu</ot:polozenie><ot:szerokoscNawierzchni uom="m">6.5</ot:szerokoscNawierzchni>
<ot:ulicaCecha>ul.</ot:ulicaCecha><ot:ulicaNazwa1>Testowa</ot:ulicaNazwa1>
<ot:geometria><gml:Curve><gml:segments><gml:LineStringSegment><gml:posList>10 50 90 50</gml:posList>
</gml:LineStringSegment></gml:segments></gml:Curve></ot:geometria></ot:OT_SKJZ_L></gml:featureMember>
<gml:featureMember><ot:OT_SKJZ_L gml:id="R2"><ot:klasaDrogi>droga główna</ot:klasaDrogi>
<ot:polozenie>w tunelu</ot:polozenie>
<ot:geometria><gml:Curve><gml:segments><gml:LineStringSegment><gml:posList>50 10 50 90</gml:posList>
</gml:LineStringSegment></gml:segments></gml:Curve></ot:geometria></ot:OT_SKJZ_L></gml:featureMember>
<gml:featureMember><ot:OT_SKJZ_L gml:id="R3"><ot:klasaDrogi>droga dojazdowa</ot:klasaDrogi>
<ot:polozenie>na powierzchni gruntu</ot:polozenie>
<ot:geometria><gml:Curve><gml:segments><gml:LineStringSegment><gml:posList>20 20 20 80</gml:posList>
</gml:LineStringSegment></gml:segments></gml:Curve></ot:geometria></ot:OT_SKJZ_L></gml:featureMember>
</gml:FeatureCollection>"""


def test_parse_bdot10k_roads(tmp_path):
    with zipfile.ZipFile(tmp_path / "9999_OT_SKJZ_L.zip", "w") as z:
        z.writestr("9999_OT_SKJZ_L.xml", BDOT)
    roads = services.roads_in((0, 0, 100, 100), ["9999"], tmp_path, Deadline(30, "test"))
    by_id = {r.id: r for r in roads}
    assert set(by_id) == {"R1", "R3"}  # the tunnel is left out
    assert by_id["R1"].width_m == 6.5 and by_id["R1"].width_source == "measured" and by_id["R1"].name == "ul. Testowa"
    assert by_id["R3"].width_source == "class default"


@pytest.mark.parametrize("limit", [1000, 300])
def test_every_terrain_point_gets_its_own_height(monkeypatch, limit):
    """The height service lists points past its limit without a height; none may be filled from a neighbour."""

    def service(url, data=None, **_):
        pts = [p.split() for p in data["list"].split(",")]
        return ",".join(f"{n} {e} {100 + float(n) % 1000 + float(e) % 1000 / 1000:.3f}" if i < limit else f"{n} {e}"
                        for i, (n, e) in enumerate(pts)).encode()

    monkeypatch.setattr(services, "_request", service)
    es, ns, grid = services.terrain_grid((1000.0, 2000.0, 1060.5, 2050.5), 1.0, Deadline(30, "test"))
    assert grid.shape == (51, 61)  # 3,111 points: four requests, each answered at most `limit` heights
    expected = 100 + (ns[:, None] % 1000) + (es[None, :] % 1000) / 1000
    assert np.allclose(grid, expected, atol=1e-3)


def test_terrain_from_the_old_fetch_asks_for_a_refetch(jobs):
    """Terrain fetched before the 1000-point requests was mostly copied from neighbours: the build, the map and
    the CAD export say so, and a job fetched since says nothing."""
    import json

    from archi_print_prep.site.sitemap import make_site_map
    from archi_print_prep.site.tools import export_site_model

    job = "site-synthetic-stale000"
    gis = write_site(jobs / job)
    data = build_site(job, 1000, "creality-k2-0.4", terrain="flat").data
    assert not any('layers ["terrain"]' in i for i in data["issues"])
    sources = json.loads((gis / "sources.json").read_text(encoding="utf-8"))
    del sources["terrain"]["points_per_request"]
    (gis / "sources.json").write_text(json.dumps(sources), encoding="utf-8")
    stale = build_site(job, 1000, "creality-k2-0.4", terrain="flat").data["issues"][0]
    assert 'layers ["terrain"]' in stale
    assert stale in make_site_map(job, pages=["plan"]).data["issues"]
    out = export_site_model(job, ["csv"])
    assert out.data["issues"] == [stale] and stale in out.summary


@pytest.fixture(scope="module")
def site_job(jobs):
    job = "site-synthetic-00000000"
    write_site(jobs / job)
    return job


@pytest.mark.parametrize("terrain", ["contour", "exact", "flat", "minimal"])
def test_build_site_is_one_closed_solid(site_job, terrain):
    data = build_site(site_job, 500, "creality-k2-0.4", terrain=terrain).data
    assert len(data["parts"]) == 1 and data["buildings"] == 6 and data["roads"] == 2 and data["parcel_marked"]
    check = core.check_printability(site_job).data["parts"][0]
    assert check["watertight"] and check["is_volume"] and check["bodies"] == 1 and check["floating_bodies"] == 0
    assert check["thin_area_mm2"] < 2.0, check
    assert check["status"] in ("pass", "warn")


def test_contour_steps_are_whole_layers(site_job):
    t = build_site(site_job, 500, "creality-k2-0.4", terrain="contour").data["terrain"]
    assert t["step_mm"] / 0.2 == pytest.approx(round(t["step_mm"] / 0.2))
    assert t["levels"] >= 2


def test_courtyard_and_party_walls(site_job):
    """The courtyard stays open; the terrace of three houses becomes one block."""
    import trimesh

    from archi_print_prep.jobs import prep_dir

    build_site(site_job, 500, "creality-k2-0.4", terrain="flat", roads="none", mark_parcel=False)
    mesh = trimesh.load_mesh(prep_dir(site_job) / "part-01-site.stl")
    k = 2.0  # mm per m at 1:500
    # a vertical ray down the middle of the courtyard (E0+25, N0+20) meets the ground, not a roof
    origin = np.array([[25 * k, 20 * k, 100.0]])
    hit, _, _ = mesh.ray.intersects_location(origin, np.array([[0.0, 0.0, -1.0]]), multiple_hits=False)
    assert len(hit) and hit[0][2] < 5.0
    # the middle house is 12 m, its neighbours 9 m: the roof at its centre is higher
    def roof(e):
        h, _, _ = mesh.ray.intersects_location(np.array([[e * k, -34 * k, 100.0]]), np.array([[0, 0, -1.0]]),
                                               multiple_hits=False)
        return h[0][2]
    assert roof(-25) - roof(-35) == pytest.approx(3 * k, abs=0.05)


def _square(x: float, y: float, side: float = 4.0):
    import manifold3d as mf

    return mf.CrossSection([np.array([[x, y], [x + side, y], [x + side, y + side], [x, y + side]], float)])


def test_buildings_closer_than_the_gap_form_a_group():
    from archi_print_prep.site.build import _groups

    party_wall = [_square(0, 0), _square(4, 0)]
    near = _square(8.3, 0)  # 0.3 mm away: closer than the 0.5 mm gap, so the gap fills
    alone = _square(14, 0)  # 1.7 mm away: free-standing
    groups = sorted(sorted(g) for g in _groups([*party_wall, near, alone], 0.5))
    assert groups == [[0, 1, 2], [3]]


def test_free_standing_buildings_are_one_prism_each():
    """Nesting stays inside groups, so geometry grows with the number of buildings, not with its square."""
    from archi_print_prep.site.build import _building_prisms

    area = _square(-1000, -1000, 2000)
    # 300 houses 6 mm apart, every roof at a different height, as on sloping ground
    placed = [(_square(10.0 * (i % 20), 10.0 * (i // 20)), 5.0 + 0.0137 * i) for i in range(300)]
    prisms, _ = _building_prisms(placed, area, 0.5, 1.0, Deadline(60, "test"))
    assert len(prisms) == 300
    # nesting every house into every lower roof would need about 45,000 footprints: some 2 million triangles
    assert sum(p.num_tri() for p in prisms) < 300 * 100
    tops = [p.bounding_box()[5] for p in prisms]
    assert all(abs(t / 0.2 - round(t / 0.2)) < 1e-6 for t in tops)  # roofs on whole 0.2 mm layers


def test_buildings_barely_crossing_a_seam_are_trimmed_back():
    from archi_print_prep.site.build import SEAM_CLEARANCE_MM, _trim_at_seams

    seam = np.array([10.0])
    none = np.array([])
    # 0.3 mm over the seam: that strip goes, and the building stops just short of the seam
    b = _trim_at_seams(_square(0, 0, 10.3), seam, none, 0.8).bounds()
    assert b[2] == pytest.approx(10.0 - SEAM_CLEARANCE_MM) and b[0] == 0
    # the same across a horizontal seam, from the other side
    b = _trim_at_seams(_square(0, 9.7, 5), none, seam, 0.8).bounds()
    assert b[1] == pytest.approx(10.0 + SEAM_CLEARANCE_MM) and b[3] == pytest.approx(14.7)
    # well across: both pieces print; the hair between them closes again with the other narrow gaps
    across = _trim_at_seams(_square(5, 0, 10), seam, none, 0.8)
    assert across.area() == pytest.approx(100.0 - 10 * 2 * SEAM_CLEARANCE_MM, abs=0.02)
    assert len(across.decompose()) == 2
    # narrower than a wall on both sides: left as it was, for the printability check to report
    assert _trim_at_seams(_square(9.7, 0, 0.6), seam, none, 0.8).area() == pytest.approx(0.36)
    # a block whose wing is deep on the left tile, but whose main part reaches only 0.4 mm over the seam:
    # the wing stays, the strip along the seam goes
    block = _square(9.6, 0, 6) + _square(5, 0, 5)  # main part 9.6..15.6 x 0..6, wing 5..10 x 0..5
    left = _trim_at_seams(block, seam, none, 0.8) ^ _square(0, -1, 10)
    assert left.bounds()[3] == pytest.approx(5.0, abs=0.01)  # only the wing, nothing of y 5..6 along the seam
    assert left.area() == pytest.approx(5 * (5 - SEAM_CLEARANCE_MM), abs=0.01)
    # a building entirely outside the area arrives empty, and stays so
    empty = _square(0, 0) ^ _square(50, 50)
    assert _trim_at_seams(empty, seam, seam, 0.8).is_empty()


def test_a_wall_crossing_a_seam_at_an_angle_ends_square():
    """The wedge a slanting wall leaves at a seam would taper below a wall; its tip goes."""
    import manifold3d as mf

    from archi_print_prep.site.build import _rect, _square_off

    t = np.tan(np.radians(15))
    wedge = mf.CrossSection([np.array([[0, 0], [0, 10], [-10 * t, 10]])])  # left of a seam side at x = 0
    out = _square_off(wedge, (-20.0, -20.0, 0.0, 20.0), (False, False, True, False), 0.8)
    for y in np.arange(0.05, 10, 0.1):  # every straight line in from the seam reaches a wall deep, or nothing
        row = out ^ _rect(-20, y, 0, y + 1e-3)
        assert row.is_empty() or -row.bounds()[0] >= 0.79, y
    assert out.bounds()[1] == pytest.approx(0.8 / t, abs=0.05)  # the tip ends where the wedge is a wall wide
    rect = _rect(-5, 0, 0, 4)  # a building square to the seam keeps its shape
    assert _square_off(rect, (-20.0, -20.0, 0.0, 20.0), (False, False, True, False), 0.8).area() == pytest.approx(20, abs=0.01)


def test_a_wall_cut_at_an_angle_by_the_model_edge_ends_square():
    """The area's outer edge cuts buildings as a seam does: no wedge tapering below a wall along it."""
    import manifold3d as mf

    from archi_print_prep.site.build import SEAM_CLEARANCE_MM, _rect, _trim_at_seams

    none = np.array([])
    outer = (0.0, 0.0, 20.0, 20.0)
    edge = 20.0 - SEAM_CLEARANCE_MM  # buildings arrive clipped this far inside the area
    t = np.tan(np.radians(15))
    wedge = mf.CrossSection([np.array([[edge, 2], [edge, 12], [edge - 10 * t, 12]])])
    out = _trim_at_seams(wedge, none, none, 0.8, outer)
    assert not out.is_empty()
    for y in np.arange(2.05, 12, 0.1):  # every straight line in from the edge reaches a wall deep, or nothing
        row = out ^ _rect(0, y, edge, y + 1e-3)
        assert row.is_empty() or edge - row.bounds()[0] >= 0.79, y
    # a building square to the edge keeps its shape, and one away from every edge is left alone
    square = _rect(edge - 5, 5, edge, 9)
    assert _trim_at_seams(square, none, none, 0.8, outer).area() == pytest.approx(20, abs=0.01)
    inside = _rect(5, 5, 7, 6)
    assert _trim_at_seams(inside, none, none, 0.8, outer).area() == pytest.approx(2, abs=1e-6)


def test_check_advice_for_site_tiles_names_site_options():
    """prepare_model's thin_policy means nothing to a site tile: the advice names what build_site can change."""
    import trimesh

    from archi_print_prep import checks

    fin = trimesh.creation.box(extents=[10.0, 0.5, 10.0])
    fin.apply_translation([0, 0, 5.0])
    prof = {"min_wall_mm": 0.8, "target_wall_mm": 1.2, "min_gap_mm": 0.5}
    building, _ = checks.check_part(fin, prof, True)
    site, _ = checks.check_part(fin, prof, True, site=True)
    assert building["status"] == site["status"] == "fail"
    assert any("thin_policy" in n for n in building["notes"])
    assert not any("thin_policy" in n for n in site["notes"]) and any("larger scale" in n for n in site["notes"])


def test_a_tiles_cut_sides_are_not_walls_to_the_check():
    """A slanted wall close to a seam sends its probe out through the cut side after a fraction of a millimetre.
    On the glued model the wall goes on in the next tile, so a site tile must not read it as thin; a real thin
    wall away from the cut still fails, and a building (not a tile) keeps its sides."""
    import trimesh

    from archi_print_prep import checks

    prof = {"min_wall_mm": 0.8, "target_wall_mm": 1.2, "min_gap_mm": 0.5}
    # a 0.5 mm wall turned 12 degrees off the seam at x = 0, cut by the seam: its faces' probes leave through x = 0
    import manifold3d as mf

    cut = (mf.Manifold.cube((0.5, 6.0, 10.0), center=True).rotate((0, 0, 12.0)).translate((0.0, 0.0, 5.0))
           ^ mf.Manifold.cube((20.0, 20.0, 20.0)).translate((-20.0, -10.0, 0.0)))  # keep x < 0
    m = cut.to_mesh()
    wall = trimesh.Trimesh(m.vert_properties[:, :3], m.tri_verts, process=True)
    tile, _ = checks.check_part(wall, prof, True, site=True)
    whole, _ = checks.check_part(wall, prof, True)
    assert tile["thin_area_mm2"] < whole["thin_area_mm2"]
    fin = trimesh.creation.box(extents=[10.0, 0.5, 10.0])
    fin.apply_translation([0, 0, 5.0])
    assert checks.check_part(fin, prof, True, site=True)[0]["status"] == "fail"  # thin in the middle: still thin


def test_terrain_filters_treat_seams_as_edges():
    from archi_print_prep.site.build import _open_at_edges, _per_tile

    z = np.full((21, 41), 3.0)
    z[:, 18:] = 5.0  # high ground that reaches 3 pixels into the left tile, across the seam at column 20
    edges = lambda b: _open_at_edges(b, 5)  # noqa: E731 - a wall is 5 pixels here
    one_tile = _per_tile(edges, z, [0, 40], [0, 20])
    assert (one_tile == z).all()  # in one piece the strip is part of a wide plateau, and every corner stays
    tiled = _per_tile(edges, z, [0, 20, 40], [0, 20])
    assert (tiled[:, 18:21] == 3.0).all()  # cut at column 20 it is a 3-pixel ridge on the left tile's edge: gone
    assert (tiled[:, 21:] == 5.0).all()  # the plateau keeps its edges and corners
    assert (tiled[:, :18] == 3.0).all()  # nothing ever goes below the ground beside it


def test_no_thin_strips_where_tiles_are_cut(jobs):
    """A building that crosses a tile seam by 0.5 mm used to leave a strip that thin on the next tile."""
    import json

    from fixtures.make_site import E0, N0, _box

    job = "site-synthetic-seam0000"
    gis = write_site(jobs / job)
    buildings = json.loads((gis / "buildings.json").read_text(encoding="utf-8"))
    # at 1:200 the 120 m site is three tiles across, with seams 20 m either side of the centre
    buildings.append({"id": "b7", "footprint": _box(E0 + 10, N0 - 58, 10.1, 8), "holes": [], "base_h": 110.0,
                      "top_h": 120.0, "source": "synthetic"})
    # and a 12 x 6 m block turned 20 degrees, across the same seam: its walls cross it at an angle
    a = np.radians(20)
    corners = np.array([[-6, -3], [6, -3], [6, 3], [-6, 3]]) @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    buildings.append({"id": "b8", "footprint": (corners + [E0 + 21, N0 - 40]).tolist(), "holes": [], "base_h": 110.0,
                      "top_h": 120.0, "source": "synthetic"})
    (gis / "buildings.json").write_text(json.dumps(buildings), encoding="utf-8")
    data = build_site(job, 200, "creality-k2-0.4", terrain="flat", roads="none", mark_parcel=False).data
    assert len(data["parts"]) == 9 and data["buildings"] == 8
    parts = core.check_printability(job).data["parts"]
    assert sum(p["thin_area_mm2"] for p in parts) < 1.0, [(p["name"], p["thin_area_mm2"]) for p in parts]
    # the check measures from the middle of each triangle and can miss a thin tip on a big one, so measure the
    # tiles themselves: halfway up the buildings, every straight line in from the seam at x = 100 mm reaches
    # a wall's width into a building, or doesn't meet one
    import trimesh

    from archi_print_prep.jobs import prep_dir
    from archi_print_prep.render import mesh_to_manifold
    from archi_print_prep.site.build import _rect

    short = []
    for name, inward in (("part-02-site-r1c2", -1), ("part-03-site-r1c3", 1)):  # left and right of the seam
        section = mesh_to_manifold(trimesh.load_mesh(prep_dir(job) / f"{name}.stl")).slice(28.0)
        for y in np.arange(-295.0, -160.0, 0.05):
            strip = _rect(100.0 + min(0, 5 * inward), y, 100.0 + max(0, 5 * inward), y + 0.01)
            for run in (section ^ strip).decompose():
                b = run.bounds()
                if min(abs(b[0] - 100.0), abs(b[2] - 100.0)) < 0.1:  # starts at the seam
                    reach = b[2] - b[0]
                    if reach < 0.76:
                        short.append((name, round(float(y), 2), round(reach, 3)))
    assert not short, short[:10]


def test_no_filter_undoes_the_edge_rule():
    """On rough ground, the printable ground already meets the tile-edge rule: nothing after it raised a strip
    along a seam again (filling grooves once did, at the dips the edge rule leaves at seams)."""
    from scipy import ndimage

    from archi_print_prep.site.build import _open_at_edges, _per_tile, _printable_ground

    rng = np.random.default_rng(7)
    cols, rows = [0, 60, 120, 180], [0, 60, 119]
    for _ in range(5):
        z = ndimage.gaussian_filter(rng.normal(size=(120, 181)), 1.5) * 8 + 10
        out, _, _ = _printable_ground(z, 2.0, 1.25, cols, rows)
        again = _per_tile(lambda b: _open_at_edges(b, 5), out, cols, rows)
        assert np.abs(again - out).max() < 1e-9
        assert (out <= z + 1e-9).sum() > 0.5 * z.size  # still the same ground, not flattened


def test_tiles_survive_the_stl_round_trip(tmp_path):
    """A plot groove crossing a seam at a shallow angle once left vertices on the cut plane a few nanometres apart.
    STL stores 32-bit floats, so reading the tile back merged them into a pinch: not watertight, five bodies."""
    import trimesh

    from archi_print_prep.prep import manifold_to_trimesh
    from archi_print_prep.site.build import SiteInput, SiteOptions, build_site_solid, tiles

    half_e, half_n = 183.36, 88.8  # a real long plot in Marki, relative to the area centre
    ring = [[-138.84, -48.79], [-143.35, -32.22], [-108.64, -22.28], [-84.7, -15.41], [-60.85, -8.58],
            [-36.96, -1.73], [-13.0, 5.14], [11.01, 12.02], [35.07, 18.91], [59.2, 25.83], [83.37, 32.76],
            [107.61, 39.71], [132.03, 46.71], [139.32, 48.79], [143.36, 32.3], [-138.84, -48.79]]
    e, n = 642075.0, 495863.0
    es, ns = np.arange(e - half_e, e + half_e + 0.5, 1.0), np.arange(n - half_n, n + half_n + 0.5, 1.0)
    site = SiteInput(bbox=(e - half_e, n - half_n, e + half_e, n + half_n), es=es, ns=ns,
                     heights=np.full((len(ns), len(es)), 100.0), buildings=[], roads=[],
                     parcels=[[[[e + x, n + y] for x, y in ring]]])
    opts = SiteOptions(scale=1000, terrain="flat", buildings=False, roads="none", tile_mm=(250.0, 250.0))
    solid, *_, edges = build_site_solid(site, opts, Deadline(120, "test"))
    pieces = tiles(solid, edges)
    assert len(pieces) == 2
    for name, man in pieces:
        path = tmp_path / f"{name}.stl"
        manifold_to_trimesh(man).export(path)
        back = trimesh.load(path)
        assert back.is_watertight and len(back.split(only_watertight=False)) == 1, name


def test_build_site_refuses_a_union_too_big(site_job, monkeypatch):
    monkeypatch.setenv("ARCHI_MAX_TRIANGLES", "50")
    with pytest.raises(ArchiError, match="ARCHI_MAX_TRIANGLES"):
        build_site(site_job, 500, "creality-k2-0.4", terrain="flat")


def test_deadline_stops_a_cancelled_call():
    import threading

    from archi_print_prep import config

    cancelled = threading.Event()
    config.set_cancel_event(cancelled)
    try:
        deadline = Deadline(60, "build_site")
    finally:
        config.set_cancel_event(None)
    deadline.check()
    cancelled.set()
    with pytest.raises(ArchiError, match="cancelled"):
        deadline.check()
    assert Deadline(60, "other thread").cancel is None


def test_tiles_when_bigger_than_bed(site_job):
    data = build_site(site_job, 200, "creality-k2-0.4", terrain="flat").data
    assert len(data["parts"]) == 9  # 120 m at 1:200 is 600 mm; 250 mm of usable bed needs 3 x 3 tiles
    assert all(p["size_mm"][0] <= 250 and p["size_mm"][1] <= 250 for p in data["parts"])
    assert any("tiles" in i for i in data["issues"])


def test_dual_carriageways_keep_their_median_and_round_only_junction_corners():
    from shapely.geometry import LineString, Point

    from archi_print_prep.site import roads as road_shapes

    def way(line):
        return {"level": "road", "width_m": 7.0, "line": line}

    # two carriageways with a 3 m median, crossed by a road; the first goes on past a split of its line
    ways = [way([[0, 0], [150, 0]]), way([[150, 0], [300, 0]]), way([[0, 10], [300, 10]]), way([[100, -50], [100, 60]])]
    lines = [LineString(w["line"]) for w in ways]
    meet = road_shapes.junctions(lines, [7.0] * len(lines))
    assert sorted(tuple(np.round(np.asarray(p.coords[0]))) for p, _ in meet) == [(100.0, 0.0), (100.0, 10.0)]
    shape = road_shapes.carriageways(ways)
    assert not shape.contains(Point(30, 5)) and not shape.contains(Point(200, 5))  # the median stays
    assert shape.contains(Point(96, 4))  # the junction's corners are rounded
    assert shape.contains(Point(150, 0)) and not shape.contains(Point(150, 5))  # no junction where a line is split


def test_cad_terrain_is_cut_exactly_along_the_road_edges():
    from shapely.geometry import LineString, box

    from archi_print_prep.site.cad import cut_along

    xs, ys = np.arange(0.0, 21.0), np.arange(0.0, 16.0)
    X, Y = np.meshgrid(xs, ys)
    points = np.column_stack([X.ravel(), Y.ravel(), (100 + 0.1 * X + 0.05 * Y).ravel()])  # a sloping plane
    ny, nx = X.shape
    idx = np.arange(nx * ny).reshape(ny, nx)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    tris = np.vstack([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
    road = LineString([[-1, 2.3], [21, 12.7]]).buffer(2.6)  # at an angle to the grid
    verts, out, inside = cut_along(points, tris, (nx - 1) * (ny - 1), (xs, ys), road)

    def area(faces):
        u, v = verts[faces[:, 1], :2] - verts[faces[:, 0], :2], verts[faces[:, 2], :2] - verts[faces[:, 0], :2]
        return float(np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum() / 2)

    assert area(inside) == pytest.approx(road.intersection(box(0, 0, 20, 15)).area, rel=1e-4)
    assert area(out) + area(inside) == pytest.approx(20 * 15, rel=1e-6)
    assert np.allclose(verts[:, 2], 100 + 0.1 * verts[:, 0] + 0.05 * verts[:, 1])  # on the surface
    # one surface: the only open edges are the grid's border, none along the road's edge
    faces = np.vstack([out, inside])
    e = np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    edges, count = np.unique(e, axis=0, return_counts=True)
    open_ends = verts[edges[count == 1]].reshape(-1, 3)
    on_border = np.isclose(open_ends[:, 0], 0) | np.isclose(open_ends[:, 0], 20) | np.isclose(open_ends[:, 1], 0) \
        | np.isclose(open_ends[:, 1], 15)
    assert on_border.all() and set(count) <= {1, 2}


def test_export_for_design_software(site_job, jobs):
    """Real size, metres, georeferenced; every file reads back."""
    import ifcopenshell
    import trimesh

    from archi_print_prep.config import Deadline, env_limits
    from archi_print_prep.ifc_reader import load_model
    from archi_print_prep.site.tools import export_site_model

    data = export_site_model(site_job).data
    assert data["origin_2180"] == [637000.0, 487000.0] and data["buildings"] == 6 and data["plot_outlines"] == 1
    cad = jobs / site_job / "cad"
    model = load_model(cad / "site.ifc", env_limits(), Deadline(60, "test"))
    # terrain, the pond and the lawn; carriageways, the track bed and sidewalks; the plot, parcels, their
    # numbers, spot heights and the study area
    assert model.counts_by_class == {"IfcAnnotation": 5, "IfcBuildingElementProxy": 6, "IfcCivilElement": 3,
                                     "IfcGeographicElement": 3}
    lo, hi = model.bounds()
    assert hi[2] == pytest.approx(150.0, abs=0.01)  # the 40 m tower on 110 m ground, true heights
    ifc = ifcopenshell.open(str(cad / "site.ifc"))
    conv = ifc.by_type("IfcMapConversion")[0]
    assert (conv.Eastings, conv.Northings) == (637000.0, 487000.0)
    assert ifc.by_type("IfcProjectedCRS")[0].Name == "EPSG:2180"
    obj = trimesh.load(cad / "site.obj", force="mesh")
    assert obj.bounds[0][0] == pytest.approx(-60.0) and obj.bounds[1][2] == pytest.approx(150.0, abs=0.01)
    dxf = (cad / "site.dxf").read_text()
    assert "\nAC1015\n" in dxf and "3DFACE" not in dxf
    faces = dxf.count("\nAcDbFaceRecord\n")  # polyface meshes, one face record per triangle
    assert faces >= data["terrain_triangles"] + data["road_triangles"] + data["sidewalk_triangles"]
    assert "\nPLOT\n" in dxf and "\nSIDEWALKS\n" in dxf and "\nGREEN_LOW\n" in dxf
    assert (cad / "terrain-points.csv").read_text().count("\n") == len(np.arange(-60, 61)) ** 2 + 1


def test_fetch_checks_its_input(jobs):
    with pytest.raises(ArchiError, match="exactly one"):
        fetch_site_data()
    with pytest.raises(ArchiError, match="outside Poland"):
        fetch_site_data(point=[50000, 487000])
    with pytest.raises(ArchiError, match="between"):
        fetch_site_data(bbox=[637000, 487000, 640000, 490000])
    with pytest.raises(ArchiError, match="Unknown layer"):
        fetch_site_data(point=[637000, 487000], layers=["shrubbery"])


def test_build_checks_its_input(site_job):
    with pytest.raises(ArchiError, match=r"out of range\. Use 1:100 to 1:5000"):
        build_site(site_job, 50, "creality-k2-0.4")
    with pytest.raises(ArchiError, match="No job|no site data"):
        build_site("house-00000000", 500, "creality-k2-0.4")


def test_site_scale_fit():
    from archi_print_prep.site.tools import _at_scales, _site_fit

    bed = [260, 260, 260]  # 250 mm usable per tile
    fit = _site_fit(120, 120, bed)
    assert fit["largest_scale_one_tile"] == 480 and fit["largest_standard_scale_one_tile"] == 500
    assert fit["largest_scale_allowed"] == 100  # 36 tiles would allow 1:80; the range stops at 1:100
    table = _at_scales(120, 120, 10.0, bed)
    assert table["1:480"]["tiles"] == 1 and table["1:200"]["tiles"] == 9


def test_build_site_at_a_free_scale(site_job):
    data = build_site(site_job, 750, "creality-k2-0.4", terrain="flat").data
    assert len(data["parts"]) == 1
    assert data["parts"][0]["size_mm"][0] == pytest.approx(120 * 1000 / 750, abs=2)  # 160 mm plus base edge


def test_build_site_refuses_too_many_tiles(site_job, monkeypatch):
    monkeypatch.setenv("ARCHI_MAX_TILES", "4")
    # 120 m in 2 x 2 tiles of 250 mm needs 1:240 or smaller
    with pytest.raises(ArchiError, match=r"needs 9 tiles.*ARCHI_MAX_TILES.*Use 1:240"):
        build_site(site_job, 200, "creality-k2-0.4")


def test_tile_and_area_limits_are_settings(jobs, monkeypatch):
    from archi_print_prep.config import env_limits
    from archi_print_prep.site.tools import _site_fit

    assert (env_limits().max_tiles, env_limits().max_side_m) == (36, 1500.0)
    monkeypatch.setenv("ARCHI_MAX_TILES", "81")
    monkeypatch.setenv("ARCHI_MAX_SIDE_M", "2000")
    assert _site_fit(1260, 1260, [220, 220, 300])["max_tiles"] == 81
    with pytest.raises(ArchiError, match=r"between 20 and 2000 m.*datum_h"):  # refused before going online
        fetch_site_data(bbox=[637000, 487000, 639500, 489500])
    monkeypatch.setenv("ARCHI_MAX_TILES", "${user_config.max_tiles}")  # a plugin setting left empty
    assert env_limits().max_tiles == 36


class _Countdown:
    """A deadline that runs out after a number of checks, and counts them."""

    def __init__(self, checks: int = 10 ** 9):
        self.left, self.checks = checks, 0

    def check(self):
        self.checks += 1
        self.left -= 1
        if self.left < 0:
            raise ArchiError("build_site took longer than 1 s and was stopped.")


def test_the_deadline_reaches_into_one_big_group_of_buildings():
    """A whole district closer than the gap is one group; the deadline used to be checked once for all of it."""
    from archi_print_prep.site.build import _building_prisms

    area = _square(-1000, -1000, 2000)
    placed = [(_square(4.0 * (i % 30), 4.0 * (i // 30)), 5.0 + 0.2 * (i % 60)) for i in range(900)]  # one block
    counted = _Countdown()
    prisms, _ = _building_prisms(placed, area, 0.5, 1.0, counted)
    assert len(prisms) == 60 and counted.checks > 2 * 60  # twice for every roof height
    with pytest.raises(ArchiError, match="took longer"):
        _building_prisms(placed, area, 0.5, 1.0, _Countdown(20))


def test_roof_tiers_joined_from_the_top_match_joining_each_from_scratch():
    """Each roof height covers every footprint of the group at least that tall. Joined once per tier from the top
    down, the prisms are the ones joining all those footprints anew for every roof height gave."""
    import manifold3d as mf

    from archi_print_prep.site.build import LAYER_MM, _building_prisms, _unpinch

    rng = np.random.default_rng(5)
    area = _square(-1000, -1000, 2000)
    placed = [(_square(4.0 * (i % 12), 4.0 * (i // 12)), 5.0 + LAYER_MM * int(rng.integers(0, 15)))
              for i in range(144)]
    prisms, _ = _building_prisms(placed, area, 0.5, 1.0, Deadline(60, "test"))
    tops = sorted({round(top, 3) for _, top in placed})
    assert len(prisms) == len(tops) == 15
    inset = min(0.001, 0.05 / len(tops))
    for i, (t, prism) in enumerate(zip(tops, prisms)):
        region = mf.CrossSection.batch_boolean([cs for cs, top in placed if top >= t - 1e-6], mf.OpType.Add)
        region = _unpinch(region.offset(0.25, mf.JoinType.Miter).offset(-0.25, mf.JoinType.Miter))
        region = region.offset(-inset * i, mf.JoinType.Miter) if i else region
        assert prism.bounding_box()[5] == pytest.approx(t)
        assert prism.volume() == pytest.approx((region ^ area).area() * (t - 1.0), rel=1e-6), t


def test_the_deadline_reaches_into_the_long_loops_of_a_build(site_job):
    """Buildings, their footprints on the raster, contour levels, roof heights, tiles: all check the deadline."""
    from archi_print_prep.site.build import SiteOptions, build_site_solid, tiles
    from archi_print_prep.site.tools import _gis, _load

    _, site = _load(_gis(site_job))
    opts = SiteOptions(scale=200, terrain="contour", contour_interval_m=0.25, tile_mm=(250.0, 250.0))
    counted = _Countdown()
    solid, _, info, counts, edges = build_site_solid(site, opts, counted)
    tiles(solid, edges, counted)
    assert counts["buildings"] == 6 and info.levels >= 8
    assert counted.checks >= 2 * 6 + info.levels // 2 + 9
    with pytest.raises(ArchiError, match="took longer"):
        build_site_solid(site, opts, _Countdown(4))  # out of time among the buildings


def test_bodies_without_volume_are_left_out_of_the_tiles():
    """Rounded to the 32-bit floats of STL, a sliver could become two coincident, opposite triangles: a body with
    no volume, which check_printability counted as one more body, floating (20 of 81 tiles of one grid)."""
    import manifold3d as mf
    import trimesh

    from archi_print_prep import mfx
    from archi_print_prep.site.build import without_empty_bodies
    from archi_print_prep.site.tools import stl_ready, without_membranes

    box = trimesh.creation.box((10, 10, 5))
    v = len(box.vertices)
    membrane = np.array([[1.0, 1.0, 2.5], [2.0, 1.0, 2.5], [1.0, 2.0, 2.5]])  # lying on the roof, apart from it
    mesh = trimesh.Trimesh(np.vstack([box.vertices, membrane, membrane + [3, 0, 0]]),
                           np.vstack([box.faces, [[v, v + 1, v + 2], [v, v + 2, v + 1]],
                                      [[v + 3, v + 4, v + 5], [v + 3, v + 5, v + 4]]]), process=False)
    assert len(mesh.split(only_watertight=False)) == 3
    clean, removed = without_membranes(mesh)
    assert removed == 2 and clean.is_watertight and len(clean.split(only_watertight=False)) == 1
    assert len(clean.faces) == 12
    assert clean.volume == pytest.approx(500.0)
    assert without_membranes(trimesh.creation.box((10, 10, 5)))[1] == 0  # a closed solid stays as it was
    # the same for solids: a crumb a cut leaves behind goes, the tile stays
    tile = mf.Manifold.cube((10, 10, 5)) + mf.Manifold.cube((0.05, 0.05, 0.05)).translate((20, 0, 0))
    assert len(mfx.shells(tile)) == 2
    assert len(mfx.shells(without_empty_bodies(tile))) == 1
    stl, removed = stl_ready(mf.Manifold.cube((10, 10, 5)))
    assert removed == 0 and stl.is_watertight


def test_surfaces_that_touch_along_an_edge_stay_watertight_in_an_stl():
    """Two solids touching along an edge are one valid solid with a vertex for each; an STL would join them into
    an edge of four faces. A tree's crown grazing the ground left 1-13 such edges in tiles of Marki."""
    import manifold3d as mf

    from archi_print_prep.site.tools import stl_ready

    kiss = mf.Manifold.cube((10, 10, 5)) + mf.Manifold.cube((10, 10, 5)).translate((10, 10, 0))
    stl, _ = stl_ready(kiss)
    assert stl.is_watertight and stl.volume == pytest.approx(1000.0, rel=1e-3)
    assert np.abs(stl.vertices - np.round(stl.vertices)).max() < 2e-3  # moved by a micrometre, no more


def test_small_closed_pockets_are_filled():
    """A pocket a tree's crown and the ground close in is a body of negative volume: a floating body to the
    check, though a slicer fills it anyway."""
    import manifold3d as mf

    from archi_print_prep import mfx
    from archi_print_prep.site.build import without_empty_bodies
    from archi_print_prep.site.tools import stl_ready

    pocket = mf.Manifold.cube((10, 10, 5)) - mf.Manifold.cube((0.5, 0.5, 0.5)).translate((4, 4, 2))
    assert len(mfx.shells(pocket)) == 2
    assert len(mfx.shells(without_empty_bodies(pocket))) == 1
    stl, removed = stl_ready(pocket)
    assert removed == 1 and len(stl.split(only_watertight=False)) == 1 and stl.is_watertight
    big = mf.Manifold.cube((10, 10, 5)) - mf.Manifold.cube((2, 2, 2)).translate((4, 4, 1))
    assert len(mfx.shells(without_empty_bodies(big))) == 2  # a real hollow stays


def test_build_site_leaves_membranes_out(site_job, monkeypatch):
    """Even when the mesh of a tile comes with a membrane, the part on disk is one closed body."""
    import trimesh

    from archi_print_prep import prep
    from archi_print_prep.jobs import prep_dir

    plain = prep.manifold_to_trimesh

    def with_membrane(man):
        tm = plain(man)
        top = tm.vertices[np.argmax(tm.vertices[:, 2])]
        tri = np.array([top + [0, 0, 1], top + [1, 0, 1], top + [0, 1, 1]])
        v = len(tm.vertices)
        return trimesh.Trimesh(np.vstack([tm.vertices, tri]),
                               np.vstack([tm.faces, [[v, v + 1, v + 2], [v, v + 2, v + 1]]]), process=False)

    monkeypatch.setattr(prep, "manifold_to_trimesh", with_membrane)
    build_site(site_job, 500, "creality-k2-0.4", terrain="flat", roads="none", mark_parcel=False)
    check = core.check_printability(site_job).data["parts"][0]
    assert check["watertight"] and check["bodies"] == 1 and check["floating_bodies"] == 0
    manifest = (prep_dir(site_job) / "manifest.json").read_text(encoding="utf-8")
    assert '"membranes_removed": 1' in manifest


def test_exact_terrain_tiles_are_closed(site_job):
    """Exact terrain in tiles: every tile one closed body, nothing floating, and a mesh a slicer can take."""
    data = build_site(site_job, 200, "creality-k2-0.4", terrain="exact").data
    assert len(data["parts"]) == 9
    for p in core.check_printability(site_job).data["parts"]:
        assert p["watertight"] and p["is_volume"] and p["bodies"] == 1 and p["floating_bodies"] == 0, p["name"]
        assert p["faces_total"] < 400_000, (p["name"], p["faces_total"])


def _overlapping_sites():
    """Two jobs on one slope that overlap by 60 m: the west one reaches 3 m lower than the east one."""
    from archi_print_prep.site.build import SiteInput

    def site(e0):
        es, ns = np.arange(e0, e0 + 121.0), np.arange(0.0, 121.0)
        ee, nn = np.meshgrid(es, ns)
        heights = 100.0 + 0.05 * ee + 1.5 * np.sin(nn / 9.0)
        return SiteInput(bbox=(e0, 0.0, e0 + 120.0, 120.0), es=es, ns=ns, heights=heights, buildings=[], roads=[],
                         parcels=[])

    return site(0.0), site(60.0)


def _ground(solid, x, y):
    """The top of the model straight above each (x, y), in mm."""
    from archi_print_prep import prep

    mesh = prep.manifold_to_trimesh(solid)
    origins = np.column_stack([x, y, np.full(len(x), 200.0)])
    hits, rays, _ = mesh.ray.intersects_location(origins, np.tile([0.0, 0.0, -1.0], (len(x), 1)),
                                                 multiple_hits=False)
    z = np.full(len(x), np.nan)
    z[rays] = hits[:, 2]
    return z


@pytest.mark.parametrize("terrain", ["contour", "exact"])
def test_jobs_with_one_datum_meet_flush(terrain):
    """Neighbouring jobs of a grid share one height frame and one set of contour levels when built with the same
    datum_h. Each counted from its own lowest point, they don't: the ground of one stands 6 mm above the other."""
    from archi_print_prep.site.build import SiteOptions, build_site_solid

    west, east = _overlapping_sites()
    datum = float(min(west.heights.min(), east.heights.min()))
    ns = np.linspace(20.0, 100.0, 41)
    es = np.full(len(ns), 90.0)  # in the middle of the overlap, far from either job's edges

    def ground_at(site, datum_h):
        opts = SiteOptions(scale=500, terrain=terrain, contour_interval_m=1.0, buildings=False, roads="none",
                           mark_parcel=False, datum_h=datum_h)
        solid, frame, info, *_ = build_site_solid(site, opts, Deadline(60, "test"))
        return _ground(solid, (es - frame.E0) * frame.k, (ns - frame.N0) * frame.k), info

    (zw, info_w), (ze, info_e) = ground_at(west, datum), ground_at(east, datum)
    assert not np.isnan(zw).any() and not np.isnan(ze).any()
    dz = np.abs(zw - ze)
    # a sample can land on a contour step's wall, which the two rasters place a fraction of a pixel apart
    assert np.median(dz) < 0.03 and (dz < 0.05).mean() > 0.9, dz
    assert info_w.datum_h == info_e.datum_h == datum
    (zw, _), (ze, _) = ground_at(west, None), ground_at(east, None)  # each from its own lowest point
    assert np.median(np.abs(zw - ze)) > 5.0


def test_datum_h_is_checked_and_lowers_the_base(site_job):
    from archi_print_prep.site.tools import _gis, _load

    with pytest.raises(ArchiError, match="above this site's lowest ground"):
        build_site(site_job, 500, "creality-k2-0.4", terrain="exact", datum_h=200.0)
    with pytest.raises(ArchiError, match="give contour_interval_m too"):
        build_site(site_job, 500, "creality-k2-0.4", terrain="contour", datum_h=100.0)
    lowest = float(_load(_gis(site_job))[1].heights.min())
    own = build_site(site_job, 500, "creality-k2-0.4", terrain="exact").data
    data = build_site(site_job, 500, "creality-k2-0.4", terrain="exact", datum_h=100.0).data
    assert own["terrain"]["datum_h"] is None and data["terrain"]["datum_h"] == 100.0
    # the ground stands (lowest - 100) m higher above the base: 2 mm per metre at 1:500
    rise = data["parts"][0]["size_mm"][2] - own["parts"][0]["size_mm"][2]
    assert rise == pytest.approx((lowest - 100.0) * 2.0, abs=0.15)
    # min_h as fetch_site_data reports it, to the centimetre, even when that rounds up
    build_site(site_job, 500, "creality-k2-0.4", terrain="flat", datum_h=lowest + 0.005)


@pytest.mark.skipif(os.environ.get("ARCHI_NETWORK_TESTS") != "1", reason="set ARCHI_NETWORK_TESTS=1 to run")
def test_live_fetch_and_build(jobs):
    data = fetch_site_data(address="Warszawa, Mokotowska 50", size_m=60).data
    assert data["buildings"]["count"] > 0 and data["terrain"]["max_h"] > 100
    built = build_site(data["job_id"], 1000, "creality-k2-0.4", terrain="flat").data
    check = core.check_printability(data["job_id"]).data["parts"][0]
    assert built["parts"] and check["watertight"] and check["bodies"] == 1
