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
    assert model.counts_by_class == {"IfcAnnotation": 1, "IfcBuildingElementProxy": 6, "IfcCivilElement": 1,
                                     "IfcGeographicElement": 1}
    lo, hi = model.bounds()
    assert hi[2] == pytest.approx(150.0, abs=0.01)  # the 40 m tower on 110 m ground, true heights
    ifc = ifcopenshell.open(str(cad / "site.ifc"))
    conv = ifc.by_type("IfcMapConversion")[0]
    assert (conv.Eastings, conv.Northings) == (637000.0, 487000.0)
    assert ifc.by_type("IfcProjectedCRS")[0].Name == "EPSG:2180"
    obj = trimesh.load(cad / "site.obj", force="mesh")
    assert obj.bounds[0][0] == pytest.approx(-60.0) and obj.bounds[1][2] == pytest.approx(150.0, abs=0.01)
    dxf = (cad / "site.dxf").read_text()
    building_faces = dxf.count("\nBUILDINGS\n")  # one layer tag per building face
    assert dxf.count("3DFACE") == data["terrain_triangles"] + data["road_triangles"] + building_faces
    assert "\nPLOT\n" in dxf
    assert (cad / "terrain-points.csv").read_text().count("\n") == len(np.arange(-60, 61)) ** 2 + 1


def test_fetch_checks_its_input(jobs):
    with pytest.raises(ArchiError, match="exactly one"):
        fetch_site_data()
    with pytest.raises(ArchiError, match="outside Poland"):
        fetch_site_data(point=[50000, 487000])
    with pytest.raises(ArchiError, match="between"):
        fetch_site_data(bbox=[637000, 487000, 640000, 490000])
    with pytest.raises(ArchiError, match="Unknown layer"):
        fetch_site_data(point=[637000, 487000], layers=["trees"])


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
    from archi_print_prep.site import tools

    monkeypatch.setattr(tools, "MAX_TILES", 4)
    # 120 m in 2 x 2 tiles of 250 mm needs 1:240 or smaller
    with pytest.raises(ArchiError, match=r"needs 9 tiles.*Use 1:240"):
        build_site(site_job, 200, "creality-k2-0.4")


@pytest.mark.skipif(os.environ.get("ARCHI_NETWORK_TESTS") != "1", reason="set ARCHI_NETWORK_TESTS=1 to run")
def test_live_fetch_and_build(jobs):
    data = fetch_site_data(address="Warszawa, Mokotowska 50", size_m=60).data
    assert data["buildings"]["count"] > 0 and data["terrain"]["max_h"] > 100
    built = build_site(data["job_id"], 1000, "creality-k2-0.4", terrain="flat").data
    check = core.check_printability(data["job_id"]).data["parts"][0]
    assert built["parts"] and check["watertight"] and check["bodies"] == 1
