"""Site data beyond terrain and buildings, all offline: OpenStreetMap tiles, parcels, zoning, streets, the map.

Live calls to OpenFreeMap and GUGiK run only with ARCHI_NETWORK_TESTS=1.
"""

import json
import os
import re

import numpy as np
import pytest
from PIL import Image
from shapely.geometry import box

from archi.config import ArchiError, Deadline
from archi.site import build, greenery, osm, roads, services, sitemap, zoning
from archi.site.geo import from_2180
from archi.site.tools import build_site, fetch_site_data
from fixtures.make_site import E0, N0, OPEN, write_green_site, write_site


# ----------------------------------------------------------------------------- vector tiles


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b, n = n & 0x7F, n >> 7
        out.append(b | 0x80 if n else b)
        if not n:
            return bytes(out)


def _field(num: int, payload) -> bytes:
    if isinstance(payload, int):
        return _varint(num << 3) + _varint(payload)
    return _varint(num << 3 | 2) + _varint(len(payload)) + payload


def _zz(v: int) -> int:
    return (v << 1) ^ (v >> 31)


def _cmds(rings: list[list[tuple[int, int]]], close: bool) -> list[int]:
    out, x, y = [], 0, 0
    for ring in rings:
        out += [1 | (1 << 3), _zz(ring[0][0] - x), _zz(ring[0][1] - y)]
        x, y = ring[0]
        out.append(2 | ((len(ring) - 1) << 3))
        for px, py in ring[1:]:
            out += [_zz(px - x), _zz(py - y)]
            x, y = px, py
        if close:
            out.append(7 | (1 << 3))
    return out


def _tile(layers: dict[str, list[tuple[int, dict[str, str], list[int]]]]) -> bytes:
    data = b""
    for name, feats in layers.items():
        keys = sorted({k for _, props, _ in feats for k in props})
        values = sorted({v for _, props, _ in feats for v in props.values()})
        body = _field(15, 2) + _field(1, name.encode())
        for gtype, props, cmds in feats:
            tags = []
            for k, v in props.items():
                tags += [keys.index(k), values.index(v)]
            packed = b"".join(_varint(t) for t in tags)
            body += _field(2, _field(2, packed) + _field(3, gtype) + _field(4, b"".join(_varint(c) for c in cmds)))
        body += b"".join(_field(3, k.encode()) for k in keys)
        body += b"".join(_field(4, _field(1, v.encode())) for v in values)
        body += _field(5, 4096)
        data += _field(3, body)
    return data


def test_vector_tile_roads_and_areas_in_2180():
    lat, lon = from_2180(E0, N0)
    fx, fy = osm.tile_of(float(lat), float(lon))
    tx, ty = int(fx), int(fy)
    px, py = int((fx - tx) * 4096), int((fy - ty) * 4096)
    square = [(px - 100, py - 100), (px + 100, py - 100), (px + 100, py + 100), (px - 100, py + 100)]
    hole = [(px - 20, py - 20), (px - 20, py + 20), (px + 20, py + 20), (px + 20, py - 20)]
    data = _tile({
        "transportation": [(2, {"class": "minor", "surface": "paved"}, _cmds([[(px - 300, py), (px + 300, py)]], False))],
        "landcover": [(3, {"class": "grass"}, _cmds([square, hole], True))],
    })
    layers = osm.decode_tile(data)
    assert layers["transportation"][1][0][1] == {"class": "minor", "surface": "paved"}
    got = osm.read_tiles([(tx, ty, data)], (E0 - 100, N0 - 100, E0 + 100, N0 + 100))
    assert len(got.roads) == 1 and got.roads[0]["class"] == "minor"
    line = got.roads[0]["line"]
    # 600 tile units at zoom 14 near Warsaw is about 220 m; the line passes through the point
    assert np.hypot(*(line[-1] - line[0])) == pytest.approx(600 / 4096 * 1494, rel=0.02)
    from shapely.geometry import LineString, Point

    assert LineString(line).distance(Point(E0, N0)) < 1.0
    assert len(got.areas) == 1 and len(got.areas[0]["rings"]) == 2  # outer ring and its hole


def test_a_street_near_a_tile_edge_is_taken_from_one_tile_only():
    """Tiles repeat what lies near their edges. Taken from both, a street is engraved twice and every marking
    on it is built twice, a little apart."""
    lat, lon = from_2180(E0, N0)
    fx, fy = osm.tile_of(float(lat), float(lon))
    tx, ty = int(fx), int(fy)
    px, py = int((fx - tx) * 4096), int((fy - ty) * 4096)
    # a street just inside this tile's eastern edge, which the tile to the east repeats in its own buffer
    here = [(4000, py), (4090, py)]
    from_east = [(4000 - 4096, py), (4090 - 4096, py)]
    props = {"class": "secondary"}
    mine = _tile({"transportation": [(2, props, _cmds([here], False))]})
    neighbour = _tile({"transportation": [(2, props, _cmds([from_east], False))]})
    box = (E0 - 4000, N0 - 4000, E0 + 4000, N0 + 4000)
    both = osm.read_tiles([(tx, ty, mine), (tx + 1, ty, neighbour)], box)
    alone = osm.read_tiles([(tx, ty, mine)], box)
    assert len(alone.roads) == 1
    assert len(both.roads) == 1  # one street, not one copy from each tile
    assert np.allclose(both.roads[0]["line"], alone.roads[0]["line"], atol=0.5)


def test_a_street_across_a_tile_edge_comes_as_pieces_that_meet():
    """Not as two copies that overlap: each tile answers for its own square, and junctions() already treats
    one way continuing as the next as no junction at all."""
    lat, lon = from_2180(E0, N0)
    fx, fy = osm.tile_of(float(lat), float(lon))
    tx, ty = int(fx), int(fy)
    py = int((fy - ty) * 4096)
    across = [(3900, py), (4300, py)]  # 200 units each side of the edge
    props = {"class": "secondary"}
    mine = _tile({"transportation": [(2, props, _cmds([across], False))]})
    neighbour = _tile({"transportation": [(2, props, _cmds([[(a - 4096, b) for a, b in across]], False))]})
    box = (E0 - 4000, N0 - 4000, E0 + 4000, N0 + 4000)
    got = osm.read_tiles([(tx, ty, mine), (tx + 1, ty, neighbour)], box).roads
    assert len(got) == 2
    ends = sorted(sorted([r["line"][0][0], r["line"][-1][0]]) for r in got)
    assert ends[0][1] == pytest.approx(ends[1][0], abs=0.5)  # they meet, and do not overlap
    total = sum(abs(r["line"][-1][0] - r["line"][0][0]) for r in got)
    assert total == pytest.approx(400 / 4096 * 1494, rel=0.03)  # the street's own length, counted once


def test_what_lies_beyond_every_tile_fetched_is_still_read():
    """The square each tile answers for must not swallow the margin around the area: a road just outside the
    tiles that were fetched reaches the site and has to come from one of their edge buffers."""
    lat, lon = from_2180(E0, N0)
    fx, fy = osm.tile_of(float(lat), float(lon))
    tx, ty = int(fx), int(fy)
    py = int((fy - ty) * 4096)
    beyond = [(4100, py), (4300, py)]  # east of this tile's own square, in its buffer
    data = _tile({"transportation": [(2, {"class": "minor"}, _cmds([beyond], False))]})
    got = osm.read_tiles([(tx, ty, data)], (E0 - 2000, N0 - 2000, E0 + 2000, N0 + 2000))
    assert len(got.roads) == 1 and len(got.roads[0]["line"]) >= 2


# ----------------------------------------------------------------------------- parcels


def _wfs(parcels: list[tuple[str, str, list[tuple[float, float]]]]) -> bytes:
    members = ""
    for pid, uses, ring in parcels:
        pos = " ".join(f"{n} {e}" for e, n in ring)  # this CRS lists northing first
        members += f"""<wfs:member><ms:dzialki gml:id="dzialki.{pid}"><ms:geom><gml:Polygon><gml:exterior>
<gml:LinearRing><gml:posList srsDimension="2">{pos}</gml:posList></gml:LinearRing></gml:exterior>
</gml:Polygon></ms:geom><ms:ID_DZIALKI>{pid}</ms:ID_DZIALKI><ms:NUMER_DZIALKI>{pid.split('.')[-1]}</ms:NUMER_DZIALKI>
<ms:NAZWA_OBREBU>0001</ms:NAZWA_OBREBU><ms:NAZWA_GMINY>Test</ms:NAZWA_GMINY><ms:POLE_EWIDENYJNE>0.0600</ms:POLE_EWIDENYJNE>
<ms:KLASOUZYTKI_EGIB>{uses}</ms:KLASOUZYTKI_EGIB></ms:dzialki></wfs:member>"""
    return (f"""<?xml version='1.0' encoding="UTF-8" ?><wfs:FeatureCollection xmlns:ms="http://mapserver.gis.umn.edu/mapserver"
 xmlns:gml="http://www.opengis.net/gml/3.2" xmlns:wfs="http://www.opengis.net/wfs/2.0">{members}</wfs:FeatureCollection>"""
            ).encode("utf-8")


def test_parcels_come_easting_first_and_page_through(monkeypatch):
    ring = [(E0, N0), (E0 + 20, N0), (E0 + 20, N0 + 30), (E0, N0)]
    pages = [_wfs([("1.0001.1", "B", ring), ("1.0001.2", "dr", ring)]), _wfs([("1.0001.3", "LsVI, B", ring)])]
    asked = []

    def fake(url, timeout=60, **_):
        asked.append(url)
        return pages[len(asked) - 1]

    monkeypatch.setattr(services, "_request", fake)
    monkeypatch.setattr(services, "WFS_PAGE", 2)
    got = services.parcels_in((E0 - 50, N0 - 50, E0 + 50, N0 + 50), Deadline(30, "test"))
    assert [p.number for p in got] == ["1", "2", "3"] and len(asked) == 2
    assert "STARTINDEX=2" in asked[1] and f"BBOX={N0 - 50}" in asked[0]  # northing first in the request too
    assert got[0].polygons[0][0][1].tolist() == [E0 + 20, N0]
    assert got[2].uses == ["LsVI", "B"] and got[0].area_m2 == pytest.approx(600.0)
    assert roads.is_road_parcel(got[1].uses) and not roads.is_road_parcel(got[2].uses)


# ----------------------------------------------------------------------------- zoning


POG_GML = """<?xml version="1.0" encoding="UTF-8"?>
<msGMLOutput xmlns:gml="http://www.opengis.net/gml"><strefaPlanistyczna_layer><gml:name>POG</gml:name>
<strefaPlanistyczna_feature><gml:boundedBy><gml:Box srsName="EPSG:2180"><gml:coordinates>0,0 1,1</gml:coordinates>
</gml:Box></gml:boundedBy><nazwa>strefa wielofunkcyjna z zabudową mieszkaniową jednorodzinną</nazwa><symbol>SJ</symbol>
<oznaczenie>23SJ</oznaczenie><maksNadziemnaIntensywnoscZabudowy>0.6</maksNadziemnaIntensywnoscZabudowy>
<maksWysokoscZabudowy>10.0</maksWysokoscZabudowy><maksUdzialPowierzchniZabudowy>20.0</maksUdzialPowierzchniZabudowy>
<minUdzialPowierzchniBiologicznieCzynnej>80.0</minUdzialPowierzchniBiologicznieCzynnej><status>w opracowaniu</status>
<obowiazujeDo>-</obowiazujeDo></strefaPlanistyczna_feature></strefaPlanistyczna_layer></msGMLOutput>""".encode("utf-8")
MPZP_HTML = """<html><body><table><tr class='row'><th class='cell'>Uchwała</th><td class='cell'>XXXIX/174/97</td></tr>
<tr class='row'><th class='cell'>Nazwa planu</th><td class='cell'>Plan &quot;Szkolna&quot;</td></tr>
<tr class='row'><th class='cell'>Treść uchwały</th><td class='cell'><a href="https://x.invalid/08.pdf">https://x.invalid/08.pdf</a>
</td></tr></table></body></html><hr/>m. Marki: brak wyniku dla wskazanego obszaru""".encode("utf-8")
LIST_HTML = """<ul><li><span class="list-item-value">Symbol</span> SU </li>
<li><span class="list-item-value">Maksymalna wysokość zabudowy</span> 12.0 </li></ul>""".encode("utf-8")


def test_feature_info_in_each_format():
    pog = zoning.parse_feature_info(POG_GML)
    assert pog[0]["symbol"] == "SJ" and pog[0]["maksWysokoscZabudowy"] == "10.0"
    rec = zoning._pog_record(pog[0])
    assert rec["max_height_m"] == 10.0 and rec["min_biologically_active_pct"] == 80.0 and "valid_to" not in rec
    plan = zoning._plan_record(zoning.parse_feature_info(MPZP_HTML)[0])
    assert plan == {"resolution": "XXXIX/174/97", "name": 'Plan "Szkolna"', "text_url": "https://x.invalid/08.pdf"}
    assert zoning.parse_feature_info(LIST_HTML) == [{"Symbol": "SU", "Maksymalna wysokość zabudowy": "12.0"}]
    assert zoning.parse_feature_info("m. Marki: brak wyniku dla wskazanego obszaru".encode("utf-8")) == []


def test_general_plan_zones_are_read_from_their_colours():
    img = np.zeros((4, 6, 4), dtype=np.uint8)
    img[:, :3] = (*zoning.POG_ZONES["SJ"][0], 255)
    img[:, 3:] = (*zoning.POG_ZONES["SN"][0], 255)
    img[0, 0] = (0, 0, 0, 255)  # a label pixel
    img[3, 5, 3] = 0  # outside any plan
    cls = zoning.classify_pog(img)
    assert zoning.symbol(int(cls[1, 1])) == "SJ" and zoning.symbol(int(cls[1, 4])) == "SN"
    assert cls[0, 0] == -1 and cls[3, 5] == -1


def test_zoning_for_a_plot(tmp_path, monkeypatch):
    bbox = (E0 - 50, N0 - 50, E0 + 50, N0 + 50)
    monkeypatch.setattr(zoning, "resolution_for", lambda b: 1.0)

    def image(url, layers, b, res, deadline=None):
        img = np.zeros((100, 100, 4), dtype=np.uint8)
        if url == zoning.POG_DRAFT:
            img[:, :70] = (*zoning.POG_ZONES["SJ"][0], 255)
            img[:, 70:] = (*zoning.POG_ZONES["SU"][0], 255)
        elif url == zoning.MPZP:
            img[50:] = (200, 0, 0, 255)
        return img

    def info(url, layer, e, n):
        if layer == "plany_granice":
            return [{"Identyfikator": "p1", "Nazwa planu": "Plan A", "Uchwała": "I/1/2020"}]
        if url == zoning.POG_DRAFT:
            return [{"symbol": "SJ" if e < E0 + 20 else "SU", "maksWysokoscZabudowy": "10.0"}]
        return []

    monkeypatch.setattr(zoning, "wms_image", image)
    monkeypatch.setattr(zoning, "feature_info", info)
    plot = [[[[E0 - 10, N0 - 10], [E0 + 40, N0 - 10], [E0 + 40, N0 + 10], [E0 - 10, N0 + 10], [E0 - 10, N0 - 10]]]]
    meta = zoning.zoning_in(bbox, plot, tmp_path, Deadline(30, "test"))
    assert set(meta["layers"]) == {"mpzp", "pog_draft"}  # no adopted general plan: nothing drawn, nothing kept
    assert meta["layers"]["mpzp"]["coverage"] == pytest.approx(0.5)
    assert meta["layers"]["pog_draft"]["zones"] == {"SJ": 0.7, "SU": 0.3}
    assert [p["name"] for p in meta["plans"]] == ["Plan A"]  # sampled ten times, kept once
    zones = meta["plot"]["pog_draft"]
    assert [z["symbol"] for z in zones] == ["SJ", "SU"] and zones[0]["share_of_plot"] == pytest.approx(0.6, abs=0.03)
    assert (tmp_path / "pog_draft.png").is_file() and not (tmp_path / "pog.png").exists()


# ----------------------------------------------------------------------------- roads


class _Bdot:
    def __init__(self, line, width, name):
        self.line, self.width_m, self.width_source, self.name = np.array(line, float), width, "measured", name


def test_osm_roads_take_measured_widths_and_names():
    osm_roads = [
        {"class": "minor", "line": np.array([[0.0, 0.0], [100.0, 0.0]])},
        {"class": "primary", "oneway": 1, "line": np.array([[0.0, 200.0], [100.0, 200.0]])},
        {"class": "minor", "line": np.array([[50.0, -50.0], [50.0, -150.0]])},  # runs across it, far away
        {"class": "service", "service": "driveway", "line": np.array([[0.0, 50.0], [10.0, 50.0]])},
        {"class": "path", "subclass": "footway", "brunnel": "bridge", "line": np.array([[0.0, 80.0], [9.0, 80.0]])},
        {"class": "minor_construction", "line": np.array([[0.0, 90.0], [9.0, 90.0]])},
    ]
    got = roads.from_osm(osm_roads, [_Bdot([[0, 1.5], [100, 1.5]], 7.5, "ul. Testowa")])
    assert len(got) == 5  # roads under construction are left out
    assert (got[0]["width_m"], got[0]["width_source"], got[0]["name"]) == (7.5, "measured", "ul. Testowa")
    assert got[1]["width_m"] == 6.0 and got[1]["width_source"] == "class default"  # one direction of a split road
    assert got[2]["width_source"] == "class default"  # runs across, not along
    assert got[4]["level"] == "path" and got[4]["brunnel"] == "bridge"


def test_carriageways_round_their_corners_and_skip_private_ways():
    cross = [{"level": "road", "width_m": 6.0, "line": [[-50, 0], [50, 0]]},
             {"level": "road", "width_m": 6.0, "line": [[0, 0], [0, 50]]}]
    sharp = roads.carriageways(cross, fillet_m=0)
    round_ = roads.carriageways(cross)
    corner = box(3.2, 3.2, 4.5, 4.5)  # inside the corner of the junction, just off both carriageways
    assert not sharp.intersects(corner) and round_.intersects(corner)
    drive = cross + [{"level": "road", "service": "driveway", "width_m": 3.0, "line": [[30, 0], [30, -40]]},
                     {"level": "road", "brunnel": "bridge", "width_m": 6.0, "line": [[-50, 30], [-10, 30]]}]
    assert roads.carriageways(drive).area == pytest.approx(round_.area)
    assert roads.carriageways(drive, private=True, bridges=True).area > round_.area + 200
    space = roads.street_space([{"uses": ["dr"], "polygons": [[[[0, 0], [10, 0], [10, 10], [0, 0]]]]},
                                {"uses": ["B", "dr"], "polygons": [[[[20, 0], [30, 0], [30, 10], [20, 0]]]]}])
    assert space.area == pytest.approx(50.0)


@pytest.fixture(scope="module")
def site_job(jobs):
    job = "site-synthetic-map-00000000"
    write_site(jobs / job)
    return job


def _ground(site, opts):
    captured = {}
    orig = build._heightfield

    def grab(xs, ys, z):
        captured.update(xs=xs, ys=ys, z=z)
        return orig(xs, ys, z)

    build._heightfield = grab
    try:
        build.build_site_solid(site, opts, Deadline(120, "test"))
    finally:
        build._heightfield = orig
    f = build.Frame(site, opts)

    def at(e, n):
        x, y = (e - f.E0) * f.k, (n - f.N0) * f.k
        return float(captured["z"][np.argmin(abs(captured["ys"] - y)), np.argmin(abs(captured["xs"] - x))])

    return at, f.base


def test_levels_read_like_a_model_makers(jobs, site_job):
    """Green +0.4 mm, plots 0, sidewalks -0.2 mm, carriageways -0.6 mm."""
    from archi.site.tools import _load

    _, site = _load(jobs / site_job / "00-gis")
    at, base = _ground(site, build.SiteOptions(scale=500, terrain="flat"))
    assert at(E0 + 20, N0 - 10) == pytest.approx(base - 0.6, abs=0.02)  # carriageway
    assert at(E0 + 20, N0 - 5) == pytest.approx(base - 0.2, abs=0.02)  # sidewalk: the street beside it
    assert at(E0 + 20, N0 + 2) == pytest.approx(base, abs=0.02)  # a plot
    assert at(E0 + 52, N0 + 30) == pytest.approx(base + 0.4, abs=0.02)  # the lawn
    assert at(E0 + 48, N0 + 12) == pytest.approx(base, abs=0.02)  # the hole in the lawn
    assert at(E0 + 45, N0 + 25) == pytest.approx(base - 0.2, abs=0.02)  # the footpath across it, at 1:500
    at, base = _ground(site, build.SiteOptions(scale=500, terrain="flat", roads="engraved"))
    assert at(E0 + 20, N0 - 5) == pytest.approx(base, abs=0.02)
    assert at(E0 + 45, N0 + 25) == pytest.approx(base + 0.4, abs=0.02)  # no footpath: lawn
    at, base = _ground(site, build.SiteOptions(scale=2000, terrain="flat"))
    assert at(E0 + 45, N0 + 25) == pytest.approx(base + 0.4, abs=0.05)  # footpaths are left out at small scales
    at, base = _ground(site, build.SiteOptions(scale=500, terrain="flat", greenery=False))
    assert at(E0 + 52, N0 + 30) == pytest.approx(base, abs=0.02)


def test_build_site_reports_street_parcels(site_job):
    data = build_site(site_job, 500, "creality-k2-0.4", terrain="flat").data
    assert data["roads"] == 2 and len(data["parts"]) == 1


# ----------------------------------------------------------------------------- the map


def test_sheet_picks_the_largest_scale_that_fits():
    s = sitemap.choose_sheet((0, 0, 120, 120), "A3", None, (60, 60))
    assert (s.scale, s.orientation, s.cropped) == (500, "portrait", False)
    s = sitemap.choose_sheet((0, 0, 400, 150), "A3", None, (200, 75))
    assert (s.scale, s.orientation) == (1000, "landscape")
    s = sitemap.choose_sheet((0, 0, 120, 120), "A4", 200, (10, 10))
    assert s.cropped and s.world[0] == 0 and s.world[1] == 0  # the crop stays inside the area
    assert (s.world[2] - s.world[0]) * 1000 / 200 == pytest.approx(s.frame[2])
    assert sitemap.contour_interval(500, 3.0) == 0.5 and sitemap.contour_interval(5000, 8.0) == 2.5


def test_site_map_pages_pdf_and_previews(jobs, site_job):
    out = sitemap.make_site_map(site_job)
    d = out.data
    assert [p["name"] for p in d["pages"]] == ["plan", "mpzp", "pog_draft"]
    assert (d["scale"], d["paper"], d["orientation"], d["cropped"]) == (500, "A3", "portrait", False)
    pdf = (jobs / d["pdf"]).read_bytes()
    assert pdf.startswith(b"%PDF-1.4") and pdf.rstrip().endswith(b"%%EOF")
    assert pdf.count(b"/Type /Page ") == 3
    w, h = map(float, re.search(rb"/MediaBox \[0 0 ([\d.]+) ([\d.]+)\]", pdf).groups())
    assert (w, h) == (pytest.approx(297 / 25.4 * 72, abs=0.5), pytest.approx(420 / 25.4 * 72, abs=0.5))  # A3
    for page in d["pages"]:
        img = Image.open(jobs / page["preview"])
        assert max(img.size) == sitemap.PREVIEW_PX
    assert d["zoning"]["plot_zones"][0]["designation"] == "3SJ"
    plan = np.asarray(Image.open(jobs / d["pages"][0]["preview"]).convert("RGB"))
    assert (np.abs(plan.astype(int) - sitemap.PLOT).sum(axis=2) < 40).any()  # the plot is drawn
    assert "1:500" in out.summary


def test_site_map_in_polish(jobs, site_job, monkeypatch):
    monkeypatch.setenv("ARCHI_LANGUAGE", "pl")
    out = sitemap.make_site_map(site_job, scale=1000, paper="A4", pages=["zoning"])
    assert out.summary.startswith("Mapa") and [p["name"] for p in out.data["pages"]] == ["mpzp", "pog_draft"]


def test_each_sheet_keeps_its_own_files(jobs, site_job):
    """Another paper or scale never overwrites a sheet drawn before; the same sheet again replaces its pages."""
    a3 = sitemap.make_site_map(site_job, scale=1000, paper="A3").data
    a2 = sitemap.make_site_map(site_job, scale=500, paper="A2", pages=["plan"]).data
    assert a3["pdf"].endswith("map/site-map-A3-1-1000.pdf") and a2["pdf"].endswith("map/site-map-A2-1-500.pdf")
    for d in (a3, a2):
        assert (jobs / d["pdf"]).is_file() and all((jobs / p["preview"]).is_file() for p in d["pages"])
    again = sitemap.make_site_map(site_job, scale=1000, paper="A3", pages=["plan"]).data
    folder = jobs / site_job / sitemap.MAP_DIR
    assert sorted(f.name for f in folder.glob("site-map-A3-1-1000*")) == [
        "site-map-A3-1-1000-1-plan.png", "site-map-A3-1-1000.pdf"]
    assert again["pages"][0]["preview"].endswith("site-map-A3-1-1000-1-plan.png")
    assert (folder / "site-map-A2-1-500.pdf").is_file()


def test_site_map_without_zoning(jobs):
    job = "site-synthetic-nozoning-00000000"
    gis = write_site(jobs / job)
    for f in (gis / "zoning").iterdir():
        f.unlink()
    (gis / "zoning").rmdir()
    out = sitemap.make_site_map(job)
    assert [p["name"] for p in out.data["pages"]] == ["plan"] and out.data["issues"]



# ----------------------------------------------------------------------------- the diagram style


@pytest.fixture(scope="module")
def diagram_job(jobs):
    job = "site-synthetic-diagram-0000"
    write_green_site(jobs / job)
    return job


def _plan_image(jobs, job, style):
    d = sitemap.load(jobs / job / "00-gis")
    sheet = sitemap.choose_sheet(tuple(d.meta["bbox"]), "A3", 500, sitemap._focus(d))
    img, legend, info = sitemap.plan_page(d, sheet, sitemap.STYLES[style])
    return np.asarray(img).astype(int), sitemap.Canvas(sheet, (0, 0, 0)), legend, info


def _around(a, canvas, e, n, r=0):
    """The pixels within r of a point, as rows of RGB."""
    (u, v), = canvas.px([[e, n]])
    return a[int(v) - r:int(v) + r + 1, int(u) - r:int(u) + r + 1].reshape(-1, 3)


SLOPES = ((E0 - 35, N0 + 5), (E0 - 5, N0 + 5), (E0 - 25, N0 + 35), (E0 + 2, N0 + 45))  # bare ground on the hill


def test_diagram_style_is_light_and_flat(jobs, diagram_job):
    a, c, legend, info = _plan_image(jobs, diagram_job, "diagram")
    assert np.abs(_around(a, c, E0 - 9, N0 + 26, 3) - (243, 243, 237)).max() <= 2  # inside the tower
    assert np.abs(_around(a, c, *OPEN, 3) - (153, 159, 117)).max() <= 2  # a tree's crown, a solid fill
    for e, n in SLOPES:  # one colour: no hill shading, no contours
        assert (_around(a, c, e, n, 4) == (252, 252, 250)).all(), (e, n)
    kinds = {k for k, _, _ in legend}
    assert "hatch" not in kinds and "line" not in kinds  # shrubs a plain fill, no contours in the legend
    assert {"tree", "building", "fill"} <= kinds
    assert info["contour_interval_m"] > 0
    p, c, legend, _ = _plan_image(jobs, diagram_job, "plan")  # the plan shades the same slopes
    assert any((_around(p, c, e, n, 4) != sitemap.GROUND).any() for e, n in SLOPES)
    assert {"hatch", "line"} <= {k for k, _, _ in legend}


def test_each_style_keeps_its_own_files(jobs, diagram_job):
    plan = sitemap.make_site_map(diagram_job, scale=1000, paper="A4", pages=["plan"]).data
    diagram = sitemap.make_site_map(diagram_job, scale=1000, paper="A4", pages=["plan"], style="diagram").data
    assert plan["pdf"].endswith("map/site-map-A4-1-1000.pdf") and plan["style"] == "plan"
    assert diagram["pdf"].endswith("map/site-map-A4-1-1000-diagram.pdf") and diagram["style"] == "diagram"
    sitemap.make_site_map(diagram_job, scale=1000, paper="A4", pages=["plan"])  # the plan again keeps the diagram
    assert sorted(f.name for f in (jobs / diagram_job / sitemap.MAP_DIR).iterdir()) == [
        "site-map-A4-1-1000-1-plan.png", "site-map-A4-1-1000-diagram-1-plan.png", "site-map-A4-1-1000-diagram.pdf",
        "site-map-A4-1-1000.pdf"]


def test_an_unknown_style_is_refused(diagram_job):
    with pytest.raises(ArchiError, match="plan, diagram"):
        sitemap.make_site_map(diagram_job, style="sketch")


# ----------------------------------------------------------------------------- fetch


def test_fetch_saves_every_layer(jobs, monkeypatch):
    from archi.site import tools

    ring = np.array([[E0, N0], [E0 + 20, N0], [E0 + 20, N0 + 20], [E0, N0 + 20], [E0, N0]])
    monkeypatch.setattr(services, "parcel_at", lambda e, n: services.Parcel("1.0001.7", [[ring]], "c", "Test", "r", "7"))
    monkeypatch.setattr(services, "building_packages", lambda bbox: [{"teryt": "1465", "county": "test"}])
    monkeypatch.setattr(services, "buildings_in", lambda *a, **k: ([], []))
    monkeypatch.setattr(services, "registered_buildings_in", lambda *a, **k: [])
    # the county layers of BDOT10k and the tree models: none of them online
    monkeypatch.setattr(services, "slopes_in", lambda *a, **k: [])
    monkeypatch.setattr(services, "street_land_in", lambda *a, **k: {"roads": [], "squares": [], "parking": []})
    monkeypatch.setattr(greenery, "areas_in", lambda *a, **k: {"high": [], "medium": [], "low": []})
    monkeypatch.setattr(greenery, "trees_in", lambda *a, **k: ([], {}, []))

    def terrain(bbox, res, dl):
        es, ns = np.arange(bbox[0], bbox[2] + res / 2, res), np.arange(bbox[1], bbox[3] + res / 2, res)
        return es, ns, np.full((len(ns), len(es)), 100.0)

    monkeypatch.setattr(services, "terrain_grid", terrain)
    monkeypatch.setattr(services, "roads_in", lambda *a, **k: [services.Road("b1", "droga lokalna", "ul. Prosta", "",
                                                                             8.0, "measured", ring[:2] + [0, 1])])
    monkeypatch.setattr(osm, "osm_in", lambda *a, **k: osm.OsmData(
        roads=[{"class": "minor", "line": ring[:2].astype(float)}],
        areas=[{"layer": "water", "class": "pond", "subclass": "", "brunnel": "", "rings": [ring.astype(float)]}],
        version="test"))
    monkeypatch.setattr(services, "parcels_in", lambda *a, **k: [
        services.LandParcel("1.0001.7", "7", "0001", "Test", ["B"], 400.0, [[ring.astype(float)]])])
    monkeypatch.setattr(zoning, "zoning_in", lambda *a, **k: {
        "bbox": list(a[0]), "resolution_m": 1.0, "layers": {"pog": {"file": "pog.png", "coverage": 1.0}},
        "plans": [], "plot": {"pog": [{"symbol": "SU", "designation": "2SU", "share_of_plot": 1.0}]}})
    out = fetch_site_data(point=[E0 + 10, N0 + 10], size_m=100)
    d = out.data
    assert d["roads"] == {"count": 1, "width_measured": 1, "paths": 0}
    assert d["parcels"] == {"count": 1, "road_parcels": 0}
    assert d["zoning"]["general_plan"] == "adopted" and d["zoning"]["plot_zones"][0]["designation"] == "2SU"
    gis = jobs / d["job_id"] / tools.GIS_DIR
    saved = json.loads((gis / "roads.json").read_text(encoding="utf-8"))
    assert saved[0]["source"] == "osm" and saved[0]["name"] == "ul. Prosta" and saved[0]["width_m"] == 8.0
    assert json.loads((gis / "osm.json").read_text(encoding="utf-8"))["areas"][0]["layer"] == "water"
    assert (gis / "zoning" / "zoning.json").is_file()
    assert set(json.loads((gis / "sources.json").read_text(encoding="utf-8"))) >= {"roads", "parcels", "zoning",
                                                                                   "landcover"}
    assert "2SU" in out.summary and not d["warnings"]
    assert "parcel 7, precinct r" in out.summary  # a parcel number means something only with its precinct
    monkeypatch.setattr(services, "parcels_in", lambda *a, **k: [
        services.LandParcel("1.0001.7", "7", "0001", "Test", [], None, [[ring.astype(float)]])])
    again = fetch_site_data(point=[E0 + 10, N0 + 10], size_m=100, layers=["parcels"]).data
    assert any("land use" in w for w in again["warnings"])  # Warsaw publishes none: carriageways only
    # a refetch of some layers still reports the plot an earlier fetch saved, and the layers it holds
    assert again["parcel"] == {"id": "1.0001.7", "number": "7", "area_m2": 400.0}
    assert "parcel 7" in fetch_site_data(point=[E0 + 10, N0 + 10], size_m=100, layers=["zoning"]).summary
    assert set(json.loads((gis / "site.json").read_text(encoding="utf-8"))["layers"]) >= {"terrain", "parcel",
                                                                                          "zoning"}


def test_local_plans_drawn_without_names():
    """Warsaw draws its local plans but answers no queries: say they are there, with no made-up share."""
    from archi.site.tools import zoning_sentence, zoning_summary

    meta = {"layers": {"mpzp": {"file": "mpzp.png", "coverage": 0.015}}, "plans": [], "plot": {}}
    z = zoning_summary(meta)
    assert z["local_plans"] == [] and z["local_plans_drawn"] is True and "local_plan_coverage" not in z
    assert "no plan names" in zoning_sentence(z)
    assert "No local or general plan" in zoning_sentence(zoning_summary({"layers": {}, "plans": [], "plot": {}}))


@pytest.mark.skipif(os.environ.get("ARCHI_NETWORK_TESTS") != "1", reason="set ARCHI_NETWORK_TESTS=1 to run")
def test_live_parcels_zoning_and_map(jobs):
    data = fetch_site_data(address="Warszawa, Mokotowska 50", size_m=80).data
    assert data["parcels"]["count"] > 0 and data["roads"]["count"] > 0
    assert data["zoning"] is not None
    m = sitemap.make_site_map(data["job_id"]).data
    assert m["pages"][0]["name"] == "plan" and (jobs / m["pdf"]).stat().st_size > 10_000
