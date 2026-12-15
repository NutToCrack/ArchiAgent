"""Buildings GUGiK's 3D models lack, added from the land register (EGiB) or OpenStreetMap, all offline."""

import json

import numpy as np
import pytest

from archi_print_prep.config import ArchiError, Deadline
from archi_print_prep.site import osm, services
from archi_print_prep.site.geo import from_2180
from archi_print_prep.site.tools import GIS_DIR, fetch_site_data
from fixtures.make_site import E0, N0
from test_site_map import _cmds, _tile


def _square(e: float, n: float, side: float) -> list[tuple[float, float]]:
    return [(e, n), (e + side, n), (e + side, n + side), (e, n + side), (e, n)]


def _egib(buildings: list[tuple[str, str, list[list[list[tuple[float, float]]]]]]) -> bytes:
    """A WFS answer of ms:budynki: (id, floors above ground, polygons of rings of (e, n))."""
    members = ""
    for bid, floors, polygons in buildings:
        surfaces = ""
        for rings in polygons:
            parts = "".join(
                f"<gml:{'exterior' if i == 0 else 'interior'}><gml:LinearRing><gml:posList srsDimension=\"2\">"
                + " ".join(f"{n} {e}" for e, n in ring)  # northing first in this CRS
                + f"</gml:posList></gml:LinearRing></gml:{'exterior' if i == 0 else 'interior'}>"
                for i, ring in enumerate(rings))
            surfaces += f"<gml:surfaceMember><gml:Polygon>{parts}</gml:Polygon></gml:surfaceMember>"
        members += f"""<wfs:member><ms:budynki gml:id="budynki.{bid}"><ms:geom><gml:MultiSurface>{surfaces}
</gml:MultiSurface></ms:geom><ms:ID_BUDYNKU>{bid}</ms:ID_BUDYNKU><ms:RODZAJ>m</ms:RODZAJ>
<ms:KONDYGNACJE_NADZIEMNE>{floors}</ms:KONDYGNACJE_NADZIEMNE><ms:KONDYGNACJE_PODZIEMNE>0</ms:KONDYGNACJE_PODZIEMNE>
</ms:budynki></wfs:member>"""
    return (f"""<?xml version='1.0' encoding="UTF-8" ?><wfs:FeatureCollection xmlns:ms="http://mapserver.gis.umn.edu/mapserver"
 xmlns:gml="http://www.opengis.net/gml/3.2" xmlns:wfs="http://www.opengis.net/wfs/2.0">{members}</wfs:FeatureCollection>"""
            ).encode("utf-8")


def test_register_buildings_come_easting_first_with_their_floors(monkeypatch):
    xml = _egib([("B.1", "3", [[_square(E0, N0, 10), _square(E0 + 4, N0 + 4, 2)[::-1]]]),
                 ("B.2", "brak_uprawnień", [[_square(E0 + 20, N0, 5)], [_square(E0 + 30, N0, 5)]])])
    monkeypatch.setattr(services, "_request", lambda url, timeout=60, **_: xml)
    got = services.registered_buildings_in((E0 - 50, N0 - 50, E0 + 50, N0 + 50), Deadline(30, "test"))
    assert [b.id for b in got] == ["B.1", "B.2"]
    assert got[0].floors == 3 and got[0].kind == "m" and len(got[0].polygons[0]) == 2  # outline and courtyard
    assert got[0].polygons[0][0][1].tolist() == [E0 + 10, N0]
    assert got[1].floors is None and len(got[1].polygons) == 2  # the county withholds floors; two parts


def test_register_refusal_is_an_error(monkeypatch):
    refusal = b"""<?xml version="1.0"?><ows:ExceptionReport xmlns:ows="http://www.opengis.net/ows/1.1">
<ows:Exception><ows:ExceptionText>busy</ows:ExceptionText></ows:Exception></ows:ExceptionReport>"""
    monkeypatch.setattr(services, "_request", lambda url, timeout=60, **_: refusal)
    with pytest.raises(ArchiError, match="busy"):
        services.registered_buildings_in((E0, N0, E0 + 50, N0 + 50), Deadline(30, "test"))


def _known(e: float, n: float, height: float) -> dict:
    return {"id": f"lod1-{e:.0f}", "footprint": [list(p) for p in _square(e, n, 10)[:-1]], "holes": [],
            "base_h": 100.0, "top_h": 100.0 + height, "source": "test"}


def _ground(pts: np.ndarray) -> np.ndarray:
    return 100.0 + (pts[:, 0] - E0) * 0.1  # rising to the east


def test_fill_adds_only_what_the_models_lack():
    known = [_known(E0, N0, 9.0), _known(E0 + 40, N0, 12.0), _known(E0 + 60, N0, 15.0)]
    cands = [
        {"id": "covered", "polygons": [[np.array(_square(E0 + 1, N0, 10))]], "floors": 2, "height": None},
        {"id": "beside", "polygons": [[np.array(_square(E0 + 7, N0, 10))]], "floors": 4, "height": None},
        {"id": "unknown", "polygons": [[np.array(_square(E0, N0 + 30, 8))]], "floors": None, "height": None},
        {"id": "garage", "polygons": [[np.array(_square(E0, N0 + 50, 8))]], "floors": 0, "height": None},
        {"id": "shed", "polygons": [[np.array(_square(E0, N0 + 70, 1.5))]], "floors": 1, "height": None},
        {"id": "tagged", "polygons": [[np.array(_square(E0 + 20, N0 + 30, 6))]], "floors": None, "height": 7.0},
    ]
    got = {b["id"]: b for b in services.fill_missing(known, cands, _ground, "EGiB")}
    # the 3D models hold most of one; a garage underground and a 2 m² shed are not buildings to model
    assert set(got) == {"beside", "unknown", "tagged"}
    beside = got["beside"]
    # only the part the 3D models lack: 7 of the 10 m beyond the known building's east wall
    xs = [p[0] for p in beside["footprint"]]
    assert min(xs) == pytest.approx(E0 + 10) and max(xs) == pytest.approx(E0 + 17)
    assert beside["top_h"] - beside["base_h"] == pytest.approx(4 * services.FLOOR_M + services.ROOF_M)
    assert beside["base_h"] == pytest.approx(101.0)  # the lowest ground under it
    assert beside["estimated"] is True and beside["floors"] == 4 and "4 floors" in beside["source"]
    # no floors: the median of the 3D models' buildings around it
    assert got["unknown"]["top_h"] - got["unknown"]["base_h"] == pytest.approx(12.0)
    assert "around it" in got["unknown"]["source"]
    assert got["tagged"]["top_h"] - got["tagged"]["base_h"] == pytest.approx(7.0)
    assert len(got["beside"]["footprint"]) == 4 and got["beside"]["footprint"][0] != got["beside"]["footprint"][-1]


def test_fill_without_models_around_assumes_two_floors():
    cands = [{"id": "alone", "polygons": [[np.array(_square(E0, N0, 10))], [np.array(_square(E0 + 20, N0, 10))]],
              "floors": None, "height": None}]
    got = services.fill_missing([], cands, _ground, "OpenStreetMap")
    assert [b["id"] for b in got] == ["alone-1", "alone-2"]  # one entry for each part
    assert got[0]["top_h"] - got[0]["base_h"] == pytest.approx(2 * services.FLOOR_M + services.ROOF_M)
    assert got[0]["source"].startswith("OpenStreetMap, height estimated")


def test_osm_buildings_cut_to_their_tile():
    lat, lon = from_2180(E0, N0)
    fx, fy = osm.tile_of(float(lat), float(lon))
    tx, ty = int(fx), int(fy)
    px, py = int((fx - tx) * 4096), int((fy - ty) * 4096)
    # MVT rings run clockwise in tile units (y down) for outlines
    house = [(px, py), (px + 30, py), (px + 30, py + 30), (px, py + 30)]
    plain = [(px + 60, py), (px + 90, py), (px + 90, py + 30), (px + 60, py + 30)]
    edge = [(4000, py), (4200, py), (4200, py + 30), (4000, py + 30)]  # crosses into the next tile
    data = _tile({"building": [(3, {"render_height": "12"}, _cmds([house], True)),
                               (3, {}, _cmds([plain], True)), (3, {}, _cmds([edge], True))]})
    got = osm.read_tiles([(tx, ty, data)], (E0 - 2000, N0 - 2000, E0 + 2000, N0 + 2000)).buildings
    assert len(got) == 3
    from shapely.geometry import Polygon

    areas = [Polygon(b["rings"][0]).area for b in got]
    # the third is cut at the tile's edge: 96 of its 200 units wide
    assert areas[2] / areas[1] == pytest.approx(96 / 30, rel=0.02)
    assert [b["height"] for b in got] == [None, None, None]  # the test tile carries strings, not numbers


def test_osm_building_heights():
    """render_height 5 is what OpenMapTiles gives a building without height or levels: no height at all."""
    lat, lon = from_2180(E0, N0)
    fx, fy = osm.tile_of(float(lat), float(lon))
    tx, ty = int(fx), int(fy)
    ring = [(100, 100), (130, 100), (130, 130), (100, 130)]
    real = osm._buildings(tx, ty, (4096, [(3, {"render_height": 12}, [ring]), (3, {"render_height": 5}, [ring])]),
                          (0.0, 0.0, 1e7, 1e7))
    assert [b["height"] for b in real] == [12.0, None]


def _fetch_fakes(monkeypatch, registered):
    ring = np.array(_square(E0, N0, 20), dtype=float)
    monkeypatch.setattr(services, "parcel_at", lambda e, n: services.Parcel("1.0001.7", [[ring]], "c", "Test", "r", "7"))
    monkeypatch.setattr(services, "building_packages", lambda bbox: [{"teryt": "1465", "county": "test"}])
    lod1 = services.Building("L1", np.array(_square(E0, N0, 10)[:-1], dtype=float), 100.0, 109.0, "lod1")
    monkeypatch.setattr(services, "buildings_in", lambda *a, **k: ([lod1], []))

    def terrain(bbox, res, dl):
        es, ns = np.arange(bbox[0], bbox[2] + res / 2, res), np.arange(bbox[1], bbox[3] + res / 2, res)
        return es, ns, np.full((len(ns), len(es)), 100.0)

    monkeypatch.setattr(services, "terrain_grid", terrain)
    monkeypatch.setattr(services, "slopes_in", lambda *a, **k: [])
    monkeypatch.setattr(services, "registered_buildings_in", registered)
    monkeypatch.setattr(osm, "osm_in", lambda *a, **k: osm.OsmData(
        buildings=[{"rings": [np.array(_square(E0 + 30, N0, 10), dtype=float)], "height": None}], version="test"))


def test_fetch_adds_register_buildings(jobs, monkeypatch):
    _fetch_fakes(monkeypatch, lambda *a, **k: [
        services.RegisteredBuilding("E1", "m", 2, [[np.array(_square(E0, N0, 10), dtype=float)]]),
        services.RegisteredBuilding("E2", "m", 3, [[np.array(_square(E0 + 20, N0 + 20, 12), dtype=float)]])])
    out = fetch_site_data(point=[E0 + 10, N0 + 10], size_m=100, layers=["terrain", "buildings"])
    d = out.data
    assert d["buildings"]["count"] == 2
    assert d["buildings"]["added"] == {"count": 1, "from": "egib", "heights": "estimated"}
    assert "added from the land register" in out.summary and not d["warnings"]
    gis = jobs / d["job_id"] / GIS_DIR
    saved = {b["id"]: b for b in json.loads((gis / "buildings.json").read_text(encoding="utf-8"))}
    assert set(saved) == {"L1", "egib-E2"} and saved["egib-E2"]["top_h"] == pytest.approx(110.5)
    sources = json.loads((gis / "sources.json").read_text(encoding="utf-8"))
    assert sources["buildings_egib"]["added"] == 1 and "buildings_osm" not in sources


def test_fetch_falls_back_to_osm_buildings(jobs, monkeypatch):
    def refused(*a, **k):
        raise ArchiError("The land register service refused the request (busy).")

    _fetch_fakes(monkeypatch, refused)
    out = fetch_site_data(point=[E0 + 10, N0 + 10], size_m=100, layers=["terrain", "buildings"])
    d = out.data
    assert d["buildings"]["added"]["from"] == "osm" and d["buildings"]["count"] == 2
    assert any("land register" in w for w in d["warnings"])
    assert "added from OpenStreetMap" in out.summary
    gis = jobs / d["job_id"] / GIS_DIR
    sources = json.loads((gis / "sources.json").read_text(encoding="utf-8"))
    assert "buildings_osm" in sources and "buildings_egib" not in sources


def test_osm_render_height_beats_floor_count():
    cands = [{"id": "egib-stadium", "polygons": [[np.array(_square(E0, N0, 100))]], "floors": 2, "height": None},
             {"id": "egib-house", "polygons": [[np.array(_square(E0 + 300, N0, 10))]], "floors": 2, "height": None}]
    osm_buildings = [{"rings": [np.array(_square(E0 - 2, N0 - 2, 104))], "height": 31.0},
                     {"rings": [np.array(_square(E0 + 300, N0, 10))], "height": None}]
    assert services.heights_from_osm(cands, osm_buildings) == 1
    got = {b["id"]: b for b in services.fill_missing([], cands, _ground, "EGiB")}
    stadium = got["egib-stadium"]
    assert stadium["top_h"] - stadium["base_h"] == pytest.approx(31.0)
    assert "OpenStreetMap (render_height)" in stadium["source"]
    house = got["egib-house"]  # OpenStreetMap has no height there: the floors decide
    assert house["top_h"] - house["base_h"] == pytest.approx(2 * services.FLOOR_M + services.ROOF_M)


def test_big_guessed_buildings_are_listed():
    cands = [{"id": "hall", "polygons": [[np.array(_square(E0, N0, 80))]], "floors": 1, "height": None},
             {"id": "house", "polygons": [[np.array(_square(E0 + 200, N0, 10))]], "floors": 2, "height": None}]
    got = services.big_guessed(services.fill_missing([], cands, _ground, "EGiB"))
    assert [b["id"] for b in got] == ["hall"] and got[0]["area_m2"] == 6400
