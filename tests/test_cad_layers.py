"""Layers in the CAD export: every kind of thing on its own layer, with the same names in the IFC (presentation
layers, for Archicad), site.dxf, site-plan.dxf and the OBJ groups; the paved areas split by use; and the BDOT10k
car parks and slopes they draw on."""

from __future__ import annotations

import json
import zipfile
from itertools import combinations

import numpy as np
import pytest
from shapely.geometry import Point, box

from archi_print_prep.site import roads as road_shapes
from archi_print_prep.site import services
from archi_print_prep.site.tools import export_site_model
from fixtures.make_site import E0, N0, _box
from test_greenery import _dxf_pairs, write_green_site

PARKING = _box(E0 + 15, N0 - 40, 25, 15)
SQUARE = _box(E0 - 30, N0, 10, 8)
PLOT_CORNERS = {(-45.0, -45.0), (-5.0, -45.0), (-5.0, -23.0), (-45.0, -23.0)}


@pytest.fixture(scope="module")
def layered_job(jobs):
    """The green site with a car park and a square from BDOT10k, a cycleway beside ul. Testowa, a footway away
    from the street and a slope."""
    job = "site-synthetic-layers-0000"
    gis = write_green_site(jobs / job)
    (gis / "street_land.json").write_text(json.dumps({"roads": [], "squares": [[SQUARE + [SQUARE[0]]]],
                                                      "parking": [[PARKING + [PARKING[0]]]]}), encoding="utf-8")
    roads = json.loads((gis / "roads.json").read_text(encoding="utf-8"))
    roads += [
        {"id": "osm-3", "source": "osm", "kind": "path", "level": "path", "subclass": "cycleway", "width_m": 2.0,
         "width_source": "class default", "line": [[E0 - 50, N0 - 5.2], [E0 - 20, N0 - 5.2]]},
        {"id": "osm-4", "source": "osm", "kind": "path", "level": "path", "subclass": "footway", "width_m": 2.0,
         "width_source": "class default", "line": [[E0 - 30, N0 + 18], [E0 - 30, N0 + 35]]},
    ]
    (gis / "roads.json").write_text(json.dumps(roads), encoding="utf-8")
    (gis / "slopes.json").write_text(json.dumps([{"kind": "slope", "line": [[E0 - 55, N0 + 20], [E0 - 42, N0 + 32]]}]),
                                     encoding="utf-8")
    return job


def _plan_layers(pairs: list[tuple[str, str]]) -> dict[str, dict[str, str]]:
    """The layer table of a DXF: name -> its group codes."""
    out, i = {}, 0
    while i < len(pairs):
        if pairs[i] == ("0", "LAYER"):
            rec = {}
            i += 1
            while pairs[i][0] != "0":
                rec[pairs[i][0]] = pairs[i][1]
                i += 1
            out[rec["2"]] = rec
        else:
            i += 1
    return out


def _used(pairs: list[tuple[str, str]]) -> set[str]:
    """The layers entities are on (group 8 of the ENTITIES section)."""
    start = pairs.index(("2", "ENTITIES"))
    return {v for c, v in pairs[start:] if c == "8"}


def test_ifc_elements_are_on_layers(layered_job, jobs):
    import ifcopenshell

    data = export_site_model(layered_job).data
    ifc = ifcopenshell.open(str(jobs / layered_job / "cad" / "site.ifc"))
    on: dict[int, list[str]] = {}
    for lay in ifc.by_type("IfcPresentationLayerAssignment"):
        for item in lay.AssignedItems:
            on.setdefault(item.id(), []).append(lay.Name)
    assert set(sum(on.values(), [])) == {
        "TERRAIN", "ROADS", "RAILWAYS", "CYCLEWAYS", "PARKING", "SQUARES", "FOOTPATHS", "SIDEWALKS", "WATER",
        "GREEN_MEDIUM", "GREEN_LOW", "TREES", "BUILDINGS", "PLOT_BUILDINGS", "PLOT", "PARCELS", "PARCEL_NUMBERS",
        "SPOT_HEIGHTS", "STUDY_AREA"}
    # every element is on exactly one layer
    products = [p for p in ifc.by_type("IfcProduct") if p.Representation and not p.is_a("IfcSite")]
    for p in products:
        layers = [name for rep in p.Representation.Representations for name in on.get(rep.id(), [])]
        assert len(layers) == 1, (p.is_a(), p.Name, layers)

    def layer_of(p):
        return on[p.Representation.Representations[0].id()][0]

    kinds = {(p.ObjectType, layer_of(p)) for p in products if p.ObjectType}
    assert {("Carriageway", "ROADS"), ("Railway", "RAILWAYS"), ("Cycleway", "CYCLEWAYS"), ("Parking", "PARKING"),
            ("Square", "SQUARES"), ("Footway", "FOOTPATHS"), ("Sidewalk", "SIDEWALKS"), ("Water", "WATER"),
            ("Lawns", "GREEN_LOW"), ("Shrubs", "GREEN_MEDIUM"), ("Tree", "TREES"),
            ("ContextBuilding", "BUILDINGS"), ("ExistingOnPlot", "PLOT_BUILDINGS")} <= kinds
    # the terrace of three houses stands on the plot; the courtyard block, the tower and the edge building don't
    buildings = ifc.by_type("IfcBuildingElementProxy")
    assert sorted(b.ObjectType for b in buildings) == ["ContextBuilding"] * 3 + ["ExistingOnPlot"] * 3
    assert data["buildings_on_plot"] == 3
    assert "PLOT_BUILDINGS" in data["layers"]["model"] and data["layers"]["plan"]["PLOT_BUILDINGS"] == 0.35
    # spot heights: the plot's corners (the grid inside it falls under the terrace)
    assert data["spot_heights"] == 4


def test_dxf_and_obj_carry_the_same_layers(layered_job, jobs):
    import trimesh

    data = export_site_model(layered_job).data
    cad = jobs / layered_job / "cad"
    model = _dxf_pairs(cad / "site.dxf")
    assert set(_plan_layers(model)) - {"0"} == _used(model) == set(data["layers"]["model"])
    assert {"TERRAIN", "CYCLEWAYS", "PARKING", "SQUARES", "FOOTPATHS", "WATER", "RAILWAYS", "PLOT_BUILDINGS",
            "PARCELS", "STUDY_AREA"} <= _used(model)

    plan = _dxf_pairs(cad / "site-plan.dxf")
    table = _plan_layers(plan)
    assert set(table) - {"0"} == _used(plan)  # no empty layers
    weights = {name: int(rec["370"]) for name, rec in table.items() if name != "0"}
    assert weights == {k: round(w * 100) for k, w in data["layers"]["plan"].items()}
    assert weights["PLOT_BUILDINGS"] == 35 and weights["SQUARES"] == 18 and weights["WATER"] == 18
    for name in ("CYCLEWAYS", "PARKING", "FOOTPATHS", "WATERWAYS", "SLOPES", "SPOT_HEIGHTS", "STUDY_AREA"):
        assert weights[name] == 13, name
    assert table["STUDY_AREA"]["6"] == "ARCHI_DASH" and table["PATHS"]["6"] == "ARCHI_DASH"
    # spot heights: a dot at each corner of the plot, with the ground's height as text
    at = [i for i, p in enumerate(plan) if p == ("0", "CIRCLE") and ("8", "SPOT_HEIGHTS") in plan[i:i + 8]]
    centres = {(float(dict(plan[i:i + 14])["10"]), float(dict(plan[i:i + 14])["20"])) for i in at}
    assert centres == PLOT_CORNERS
    texts = [float(dict(plan[i:i + 16])["1"]) for i, p in enumerate(plan)
             if p == ("0", "TEXT") and ("8", "SPOT_HEIGHTS") in plan[i:i + 8]]
    assert len(texts) == 4 and all(110.0 <= t <= 113.0 for t in texts)

    obj = (cad / "site.obj").read_text(encoding="ascii")
    for group in ("g cycleways", "g parking", "g squares", "g footpaths", "g water", "g plot_building_1",
                  "g study_area", "usemtl plot_buildings"):
        assert f"\n{group}\n" in obj, group
    assert len(trimesh.load(cad / "site.obj", force="mesh").faces) > 0


def test_layer_names_follow_the_language(layered_job, jobs, monkeypatch):
    import ifcopenshell

    monkeypatch.setenv("ARCHI_LANGUAGE", "pl")
    data = export_site_model(layered_job).data
    ifc = ifcopenshell.open(str(jobs / layered_job / "cad" / "site.ifc"))
    names = {lay.Name for lay in ifc.by_type("IfcPresentationLayerAssignment")}
    assert {"TEREN", "JEZDNIE", "TORY", "DROGI_ROWEROWE", "PARKINGI", "PLACE", "CIAGI_PIESZE", "CHODNIKI", "WODY",
            "ZIELEN_NISKA", "ZIELEN_WYSOKA", "BUDYNKI", "BUDYNKI_NA_DZIALCE", "DZIALKA_PROJEKTOWANA", "DZIALKI",
            "NUMERY_DZIALEK", "RZEDNE", "OBSZAR_OPRACOWANIA"} <= names
    assert {"SKARPY", "CIEKI", "RZEDNE"} <= set(data["layers"]["plan"])
    readme = (jobs / layered_job / "cad" / "README.txt").read_text(encoding="utf-8")
    assert "BUDYNKI_NA_DZIALCE" in readme and "SKARPY 0.13" in readme


# ----------------------------------------------------------------------------- paved areas


def test_paved_areas_split_by_use():
    road = {"level": "road", "kind": "minor", "width_m": 7.0, "line": [[0, 0], [100, 0]]}

    def path(subclass: str, line, width: float = 2.0, kind: str = "path") -> dict:
        return {"level": "path", "kind": kind, "subclass": subclass, "width_m": width, "line": line}

    roads = [road,
             path("cycleway", [[0, 5.5], [40, 5.5]]),  # a bike path beside the sidewalk
             path("footway", [[50, 7], [90, 7]]),  # a sidewalk mapped on its own: stays sidewalk
             path("footway", [[30, 20], [30, 60]]),  # a footpath away from the street
             path("", [[60, 20], [60, 40]], width=5.0, kind="pedestrian")]  # a pedestrian street
    land = {"roads": [[_box(0, -10, 100, 20)]], "squares": [[_box(80, 30, 10, 10)]],
            "parking": [[_box(0, 30, 20, 10)]]}
    green = box(5, 33, 8, 36)  # an island of green in the car park
    parts = road_shapes.paved_areas(roads, [], land, green)
    assert set(parts) == set(road_shapes.PAVED_KINDS)
    for a, b in combinations(parts.values(), 2):
        assert a.intersection(b).area < 1e-6
    walks = road_shapes.sidewalks(roads, [], land, green)
    walking = [parts[k] for k in ("cycleways", "squares", "footpaths", "sidewalks")]
    assert sum(p.area for p in walking) == pytest.approx(walks.area, rel=1e-6)
    assert parts["cycleways"].contains(Point(20, 5.5)) and not parts["sidewalks"].contains(Point(20, 5.5))
    assert parts["sidewalks"].contains(Point(20, -8)) and parts["sidewalks"].contains(Point(70, 7))
    assert parts["footpaths"].contains(Point(30, 40)) and not parts["footpaths"].intersects(box(0, -10, 100, 10))
    assert parts["squares"].contains(Point(85, 35)) and parts["squares"].contains(Point(60, 30))
    assert parts["parking"].area == pytest.approx(200 - 9, rel=0.02)
    assert not parts["parking"].contains(Point(6.5, 34.5))
    # old jobs have no car parks
    assert road_shapes.paved_areas(roads, [], {"roads": land["roads"]}, green)["parking"].is_empty


# ----------------------------------------------------------------------------- BDOT10k car parks and slopes


def _gml(layer: str, features: list[tuple[dict[str, str], str, list[list[float]]]]) -> str:
    """A BDOT10k layer as GML: each feature its attributes, its kind (line or polygon) and its points."""
    out = ['<gml:FeatureCollection xmlns:gml="http://www.opengis.net/gml/3.2" xmlns:ot="urn:test">']
    for k, (props, kind, pts) in enumerate(features):
        pos = " ".join(f"{e} {n}" for e, n in pts)
        if kind == "line":
            geom = (f"<gml:Curve><gml:segments><gml:LineStringSegment><gml:posList>{pos}</gml:posList>"
                    "</gml:LineStringSegment></gml:segments></gml:Curve>")
        else:
            geom = (f"<gml:Polygon><gml:exterior><gml:LinearRing><gml:posList>{pos}</gml:posList></gml:LinearRing>"
                    "</gml:exterior></gml:Polygon>")
        attrs = "".join(f"<ot:{k2}>{v}</ot:{k2}>" for k2, v in props.items())
        out.append(f'<gml:featureMember><ot:{layer} gml:id="f{k}">{attrs}<ot:geometria>{geom}</ot:geometria>'
                   f"</ot:{layer}></gml:featureMember>")
    out.append("</gml:FeatureCollection>")
    return "\n".join(out)


def _cache(folder, teryt: str, layers: dict[str, str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for layer, text in layers.items():
        with zipfile.ZipFile(folder / f"{teryt}_{layer}.zip", "w") as z:
            z.writestr(f"{teryt}_{layer}.xml", text.encode("utf-8"))


def test_bdot_slopes_and_car_parks(tmp_path):
    from archi_print_prep.config import Deadline

    bbox = (1000.0, 2000.0, 1100.0, 2100.0)
    square = [[1010, 2010], [1030, 2010], [1030, 2030], [1010, 2030], [1010, 2010]]
    station = [[1050, 2050], [1060, 2050], [1060, 2060], [1050, 2060], [1050, 2050]]
    _cache(tmp_path, "9999", {
        "OT_RTLW_L": _gml("OT_RTLW_L", [({"rodzaj": "skarpa"}, "line", [[1000, 2050], [1100, 2050]]),
                                        ({"rodzaj": "poziomica"}, "line", [[1000, 2060], [1100, 2060]])]),
        "OT_BUZM_L": _gml("OT_BUZM_L", [
            ({"rodzaj": "nasyp", "szerokoscKorony": "4", "szerokoscPodstawy": "10"}, "line",
             [[1000, 2020], [1100, 2020]]),
            ({"rodzaj": "fosa sucha lub wykop"}, "line", [[1050, 1900], [1050, 2300]])]),  # clipped to the area
        "OT_PTKM_A": _gml("OT_PTKM_A", []),
        "OT_PTPL_A": _gml("OT_PTPL_A", []),
        "OT_KUKO_A": _gml("OT_KUKO_A", [({"rodzaj": "parking"}, "polygon", square),
                                        ({"rodzaj": "stacja paliw"}, "polygon", station)]),
    })
    dl = Deadline(60, "test")
    slopes = services.slopes_in(bbox, ["9999"], tmp_path, dl)
    kinds = sorted(s["kind"] for s in slopes)
    assert kinds == ["cutting", "embankment", "embankment", "embankment", "embankment", "slope"]
    edges = sorted(np.asarray(s["line"])[0, 1] for s in slopes if s["kind"] == "embankment")
    assert edges == pytest.approx([2015.0, 2018.0, 2022.0, 2025.0])  # base and crown, both sides
    cut = next(np.asarray(s["line"]) for s in slopes if s["kind"] == "cutting")
    assert cut[:, 1].min() == pytest.approx(2000 - services.CLIP_MARGIN_M)
    land = services.street_land_in(bbox, ["9999"], tmp_path, dl)
    assert len(land["parking"]) == 1 and land["roads"] == [] and land["squares"] == []
