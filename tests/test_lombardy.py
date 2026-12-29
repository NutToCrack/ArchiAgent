"""Lombardy: the region's database, the cadastre and the zoning read offline, and a fetch through to the exports."""

from __future__ import annotations

import json
import sqlite3
import struct
from pathlib import Path

import numpy as np
import pytest
from shapely import wkb
from shapely.geometry import LineString, Point, Polygon, box

from archi import i18n
from archi.config import ArchiError, Deadline
from archi.site import cad, geo, lanes, lombardy, osm, roads, services, tools

# a square in Varedo, in EPSG:7791
E0, N0 = 511800.0, 5049100.0
AREA = (E0, N0, E0 + 100.0, N0 + 100.0)
GROUND = 180.0
COMUNE = lombardy.Comune("VAREDO", "L677", "2022", "https://www.geoportale.regione.lombardia.it/x")


@pytest.fixture(autouse=True)
def _poland_afterwards():
    yield
    geo.use_site("EPSG:2180")


def _square(e: float, n: float, side: float, z: float | None = None) -> Polygon:
    corners = [(e, n), (e + side, n), (e + side, n + side), (e, n + side)]
    return Polygon(corners if z is None else [(x, y, z) for x, y in corners])


def _database(path: Path, tables: dict[str, tuple[list[str], list[tuple]]]) -> Path:
    """A GeoPackage as the region's: {table: (columns, [(geometry, value, ...)])}, each with its R-tree."""
    db = sqlite3.connect(path)
    db.execute("create table gpkg_geometry_columns (table_name text, column_name text)")
    for table, (columns, rows) in tables.items():
        db.execute(f'create table "{table}" (OBJECTID integer primary key, Shape blob'
                   + "".join(f', "{c}"' for c in columns) + ")")
        db.execute(f'create virtual table "rtree_{table}_Shape" using rtree(id, minx, maxx, miny, maxy)')
        db.execute("insert into gpkg_geometry_columns values (?, 'Shape')", (table,))
        for i, (shape, *values) in enumerate(rows, 1):
            blob = b"GP\x00\x01" + struct.pack("<i", 7791) + wkb.dumps(shape, output_dimension=3 if shape.has_z else 2)
            db.execute(f'insert into "{table}" values ({", ".join("?" * (len(values) + 2))})', (i, blob, *values))
            minx, miny, maxx, maxy = shape.bounds
            db.execute(f'insert into "rtree_{table}_Shape" values (?, ?, ?, ?, ?)', (i, minx, maxx, miny, maxy))
    db.commit()
    db.close()
    return path


@pytest.fixture
def database(tmp_path) -> Path:
    road = box(E0, N0 + 40, E0 + 100, N0 + 47)  # 7 m of carriageway
    return _database(tmp_path / "L677.gpkg", {
        "UN_VOL": (["UN_VOL_AV", "CEDIUV"], [
            (_square(E0 + 10, N0 + 10, 10, GROUND), 9.0, "a"),
            (_square(E0 + 20, N0 + 10, 10, GROUND), 9.0, "a"),  # the same building, the same height: joined
            (_square(E0 + 30, N0 + 10, 10, GROUND), 4.0, "a"),  # a lower wing of it
            (_square(E0 + 60, N0 + 60, 10, GROUND - 4), 3.0, "garage"),  # under the ground
        ]),
        "EL_STR": ([], [(LineString([(E0, N0 + 43.5, GROUND), (E0 + 100, N0 + 43.5, GROUND)]),)]),
        "AC_VEI_AC_VEI_SUP_SR": (["AC_VEI_ZON", "AC_VEI_SED", "AC_VEI_LIV"], [(road, "0101", "01", "02")]),
        "AR_VRD_AR_VRD_SUP": ([], [(_square(E0 + 50, N0 + 10, 20),)]),
        "ALBERO": ([], [(Point(E0 + 55, N0 + 25, GROUND),), (Point(E0 + 500, N0, GROUND),)]),
    })


def _ground(pts: np.ndarray) -> np.ndarray:
    return np.full(len(pts), GROUND)


def test_the_utm_grid_round_trips_and_meets_a_known_point():
    geo.use_site(geo.UTM32)
    e, n = geo.to_site(45.4642, 9.1900)  # Milan cathedral
    assert abs(float(e) - 514_850) < 100 and abs(float(n) - 5_034_600) < 100
    lat, lon = geo.from_site(e, n)
    assert (float(lat), float(lon)) == pytest.approx((45.4642, 9.1900), abs=1e-7)


def test_the_country_is_told_from_the_coordinates():
    assert tools._region_of(None, [637000, 487000], None) == "poland"
    assert tools._region_of(None, [45.46, 9.19], None) == "lombardy"
    assert tools._region_of(None, [514000, 5035000], None) == "lombardy"
    assert tools._region_of(None, None, list(AREA)) == "lombardy"
    assert tools._region_of("IT.AGE.PLA.F205_034700.14", None, None) == "lombardy"
    assert tools._region_of("146510_8.0503.139/1", None, None) == "poland"


def test_volumes_become_buildings(database):
    found = lombardy.buildings([(COMUNE, database)], AREA, _ground, Deadline(60, "test"))
    heights = sorted(round(b["top_h"] - b["base_h"], 1) for b in found)
    assert heights == [4.0, 9.0]  # two units of one height are one, the garage under the ground is none
    tall = next(b for b in found if b["top_h"] - b["base_h"] == 9.0)
    assert Polygon(tall["footprint"]).area == pytest.approx(200.0)
    assert "Varedo" in tall["source"] and "2022" in tall["source"]


def test_road_widths_are_measured_across_the_carriageway(database):
    [road] = lombardy.road_widths([database], AREA, Deadline(60, "test"))
    assert (road.width_source, road.width_m) == ("measured", 7.0)


def test_the_surveyed_carriageway_is_drawn_as_it_is(database):
    land = lombardy.street_land([database], AREA)
    along = {"level": "road", "width_m": 20.0, "line": [[E0, N0 + 43.5], [E0 + 100, N0 + 43.5]]}
    drawn = roads.ground_carriageways([along], land)
    assert drawn.bounds == pytest.approx((E0, N0 + 40, E0 + 100, N0 + 47))  # not the 20 m its line would be widened to
    since = {"level": "road", "width_m": 6.0, "line": [[E0, N0 + 80], [E0 + 100, N0 + 80]]}
    assert roads.ground_carriageways([along, since], land).area > drawn.area + 500  # a road newer than the survey
    assert roads.ground_carriageways([along], None).area > 1900  # Poland: the lines, widened


def test_calculated_paint_stays_on_the_surveyed_carriageway(database):
    land = lombardy.street_land([database], AREA)  # a carriageway from N0 + 40 to N0 + 47
    on = {"id": "a", "line": [[E0, N0 + 43.5], [E0 + 100, N0 + 43.5]]}
    off = {"id": "b", "line": [[E0, N0 + 52], [E0 + 100, N0 + 52]]}
    crossing = {"stripes": [list(_square(E0 + 50, y, 0.5).exterior.coords) for y in (N0 + 42, N0 + 46, N0 + 49)]}
    lines, painted = lanes.on_surface([on, off], [crossing], land)
    assert [x["id"] for x in lines] == ["a"] and len(painted[0]["stripes"]) == 2


def test_a_table_a_comune_lacks_is_nothing(database):
    assert lombardy.slopes([database], AREA) == []


def test_trees_stand_where_the_database_has_them(database):
    records, meshes = lombardy.trees([database], AREA, _ground)
    assert len(records) == 1 and records[0]["height"] == lombardy.TREE_HEIGHT_M
    assert meshes["crown_v"][:, 2].min() == pytest.approx(GROUND + lombardy.TREE_CLEAR_M)
    assert meshes["crown_at"].tolist() == [0, len(meshes["crown_v"])]


def test_a_database_is_only_downloaded_from_the_region(tmp_path):
    with pytest.raises(ArchiError, match="no database download"):
        lombardy.database(lombardy.Comune("X", "X000", "", "https://example.com/x.zip"), tmp_path, Deadline(60, "t"))


def _parcel_xml(ref: str, e: float, n: float, side: float) -> str:
    geo.use_site(geo.UTM32)
    corners = np.array(_square(e, n, side).exterior.coords)
    lat, lon = geo.from_site(corners[:, 0], corners[:, 1])
    listed = " ".join(f"{a:.8f} {b:.8f}" for a, b in zip(lat, lon))
    return (f"<CP:CadastralParcel><CP:msGeometry><gml:Polygon><gml:exterior><gml:LinearRing><gml:posList>{listed}"
            "</gml:posList></gml:LinearRing></gml:exterior></gml:Polygon></CP:msGeometry>"
            f"<CP:INSPIREID_LOCALID>{ref}</CP:INSPIREID_LOCALID></CP:CadastralParcel>")


def _answer(*members: str) -> bytes:
    return ('<wfs:FeatureCollection xmlns:wfs="http://www.opengis.net/wfs/2.0" xmlns:gml="http://www.opengis.net/gml/3.2"'
            ' xmlns:CP="x">' + "".join(f"<wfs:member>{m}</wfs:member>" for m in members)
            + "</wfs:FeatureCollection>").encode()


def test_parcels_are_read_and_a_refused_page_is_asked_again(monkeypatch):
    answer = _answer(_parcel_xml("IT.AGE.PLA.L677_000400.89", E0, N0, 20),
                     _parcel_xml("IT.AGE.PLA.L677_000400.STRADA001", E0, N0 + 30, 10))
    asked = []

    def request(url, *a, **k):
        asked.append(url)
        if "COUNT=500&" in url:
            return b'<ServiceExceptionReport><ServiceException>Richiesta non valida</ServiceException></ServiceExceptionReport>'
        return answer

    monkeypatch.setattr(services, "_request", request)
    geo.use_site(geo.UTM32)
    plot, street = lombardy.parcels_in(AREA, Deadline(60, "test"))
    assert len(asked) == 2 and "COUNT=499&" in asked[1]
    assert (plot.number, plot.precinct, plot.commune, plot.uses) == ("89", "4", "L677", [])
    assert plot.area_m2 == pytest.approx(400.0, abs=0.5)
    assert street.uses == ["dr"]
    assert plot.polygons[0][0].min(axis=0) == pytest.approx((E0, N0), abs=0.01)


def test_zoning_is_drawn_and_read_at_the_plot(monkeypatch, tmp_path):
    def features(layer, bbox, deadline):
        if layer == 20:
            return [({"DCOD_DEST1": "RESIDENZIALE", "NOME_COM": "VAREDO", "SCHEDA_NEW": "https://x/a.pdf"},
                     box(E0, N0, E0 + 100, N0 + 100))]
        return [({"NOME_COM": "VAREDO"}, box(E0, N0, E0 + 30, N0 + 100))] if layer == 13 else []

    monkeypatch.setattr(lombardy, "_plan_features", features)
    plot = [[list(map(list, _square(E0 + 50, N0 + 50, 10).exterior.coords))]]
    meta = lombardy.zoning_in(AREA, plot, tmp_path, Deadline(60, "test"))
    zones = meta["layers"]["pgt"]["zones"]  # shares of the pixels; a designation over a use zone hides none of it
    assert meta["layers"]["pgt"]["hatched"] == ["Ambiti di trasformazione"]
    assert zones == pytest.approx({"Tessuto urbano consolidato: residenziale": 1.0,
                                   "Ambiti di trasformazione": 0.3}, abs=0.01)
    [zone] = meta["plot"]["pgt"]
    assert zone["designation"].endswith("residenziale") and zone["share_of_plot"] == 1.0
    assert (tmp_path / "pgt.png").is_file()
    summary = tools.zoning_summary(meta)
    assert summary["general_plan"] == "adopted" and summary["plot_zones"] == [zone] and not summary["local_plans"]


@pytest.fixture
def offline(monkeypatch, database):
    """Every service a Lombardy fetch asks, answered here."""
    def terrain(bbox, resolution, deadline):
        es = np.arange(bbox[0], bbox[2] + resolution / 2, resolution)
        ns = np.arange(bbox[1], bbox[3] + resolution / 2, resolution)
        return es, ns, np.full((len(ns), len(es)), GROUND)

    def osm_in(*a, **k):
        far = [np.array(_square(E0 - 80, N0 + 10, 30).exterior.coords)]  # past the area: not asked of the database
        new = [np.array(_square(E0 + 80, N0 + 70, 12).exterior.coords)]
        return osm.OsmData(roads=[{"class": "minor", "line": np.array([[E0, N0 + 43.5], [E0 + 100, N0 + 43.5]])}],
                           buildings=[{"rings": far, "height": 6.0}, {"rings": new, "height": 6.0}])

    monkeypatch.setattr(lombardy, "terrain_grid", terrain)
    monkeypatch.setattr(lombardy, "comuni_in", lambda bbox: [COMUNE])
    monkeypatch.setattr(lombardy, "database", lambda *a: database)
    monkeypatch.setattr(lombardy, "parcels_in", lambda bbox, deadline: [])
    monkeypatch.setattr(lombardy, "_plan_features", lambda *a: [])
    monkeypatch.setattr(osm, "osm_in", osm_in)
    monkeypatch.setattr(lanes, "fetch", lambda *a, **k: [])


def test_a_fetch_and_its_exports(offline, jobs):
    out = tools.fetch_site_data(bbox=list(AREA), layers=["terrain", "buildings", "roads", "parcels", "greenery",
                                                        "trees", "zoning", "lanes", "surface"])
    d = out.data
    assert d["buildings"]["count"] == 3 and d["buildings"]["added"] == {"count": 1, "from": "osm",
                                                                       "heights": "estimated"}
    assert d["roads"]["width_measured"] == 1 and d["trees"]["count"] == 1
    assert any("calculated from OpenStreetMap's lane counts" in w for w in d["warnings"])
    gis = jobs / d["job_id"] / "00-gis"
    site = json.loads((gis / "site.json").read_text(encoding="utf-8"))
    assert site["crs"] == "EPSG:7791" and "Genova" in site["height_datum"]
    assert json.loads((gis / "lanes.json").read_text(encoding="utf-8"))["lines"] == []  # one lane: nothing to part

    geo.use_site("EPSG:2180")  # the export takes the grid from the job, not from what ran before it
    data = tools.export_site_model(d["job_id"], formats=["ifc", "dxf", "csv"]).data
    assert data["crs"] == "EPSG:7791" and data["origin"] == [E0 + 50, N0 + 50]
    readme = (jobs / d["job_id"] / "cad" / "README.txt").read_text(encoding="utf-8")
    assert "Italian national heights" in readme and "GUGiK" not in readme and "PL-KRON86" not in readme
    with pytest.raises(ArchiError, match="EPSG:7791"):
        tools.export_site_model(d["job_id"], formats=["csv"], crs="EPSG:2180")


def test_polish_wording_comes_back_after_a_lombardy_site():
    geo.use_site(geo.UTM32)
    assert "EPSG:7791" in i18n.t("map.crs_line", date="x")
    geo.use_site("EPSG:2180")
    assert "EPSG:2180" in i18n.t("map.crs_line", date="x")
    with pytest.raises(ArchiError):
        cad.OutputFrame("EPSG:7791")
