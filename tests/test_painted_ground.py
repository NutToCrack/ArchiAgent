"""Ground painted as a whole - red for bicycles (red_ground.py), blue on the bays for the disabled (blue_bays.py) - on
its way from the photo into lanes.json, the CAD files and the map."""

from __future__ import annotations

import json

import numpy as np
import pytest
import shapely
from PIL import Image
from shapely.geometry import LineString, Polygon

from archi.config import ArchiError, Deadline
from archi.site import hatched, lane_detect, parking, symbols
from fixtures import paint
from fixtures.make_site import BRIDGE_E, E0, GROUND_M, N0, write_bridge_site, write_site

RED, BLUE = (142, 92, 94), (62, 90, 130)
LAYERS = {"marking_cycleway": "red", "marking_disabled": "blue"}


# --------------------------------------------------------------------------------------------- from the photo


BAY = paint.box(10.0, 6.4, 13.6, 11.4)  # beside the carriageway, which is 12 m wide
CROSSING = paint.box(-8.5, -6.0, -5.5, 6.0)


def _street():
    """A street with broken lane lines, a crossing of a cycle way on red ground and a blue bay beside it."""
    street = paint.Street(width=60.0, height=28.0, half=6.0)
    street.paint(*(paint.box(e, -0.06, e + 2.0, 0.06) for e in np.arange(-4.0, 28.0, 6.0)))
    squares = paint.blocks("P-11", -8.25, -5.75, 12) + paint.blocks("P-11", -5.75, -5.75, 12)
    street.paint(CROSSING, colour=RED).paint(*squares)
    c = np.asarray(BAY.exterior.coords)
    sides = [LineString(c[k:k + 2]).buffer(0.06, cap_style="square") for k in range(4)]
    return street.paint(BAY, colour=BLUE).paint(*sides, *paint.lay(symbols.drawing("P-24"), 11.8, 7.8, 90.0))


def _alike(entry, shape):
    g = shapely.union_all([Polygon(rings[0], rings[1:]) for rings in entry["outline"]])
    g = shapely.affinity.translate(g, -paint.E0, -paint.N0)
    return g.intersection(shape).area / g.union(shape).area


@pytest.fixture
def fetch(tmp_path, monkeypatch):
    """_fetch_lanes on that street, offline: lanes.json as it leaves it."""
    from archi.site import lanes, services
    from archi.site.tools import ORTHOPHOTO_FILE, ORTHOPHOTO_INFO, _fetch_lanes

    def offline(*args, **kwargs):
        raise ArchiError("offline")

    street, gis = _street(), tmp_path / "00-gis"
    photo = street.look()["photo"]
    bbox = [photo.e0, photo.n0, photo.e1, photo.n1]
    gis.mkdir()
    Image.fromarray(photo.rgb).save(gis / ORTHOPHOTO_FILE, format="PNG")
    (gis / ORTHOPHOTO_INFO).write_text(json.dumps({"bbox": bbox, "pixel_m": paint.PIXEL, "year": 2025,
                                                   "size_px": [photo.w, photo.h]}), encoding="utf-8")
    monkeypatch.setattr(lanes, "fetch", lambda area, dl: [])
    monkeypatch.setattr(services, "_request", offline)

    def run():
        _fetch_lanes(tuple(bbox), street.roads(), [], gis, Deadline(600, "x"), {}, [], "now")
        return json.loads((gis / "lanes.json").read_text(encoding="utf-8"))

    return run, gis / "lanes.json"


def test_a_fetch_writes_both_colours_beside_the_lines(fetch):
    run, path = fetch
    data = run()
    ground = {c["colour"]: c for c in data["coloured"]}
    assert len(data["coloured"]) == 2 and (ground["red"]["of"], ground["blue"]["of"]) == ("cycle_crossing", "bays")
    assert _alike(ground["red"], CROSSING) > 0.92 and _alike(ground["blue"], BAY) > 0.92
    (bay,) = [p for p in data["parking"] if p.get("for") == ["disabled"]]
    assert (bay["bays"], bay["source"], bay["guessed"], len(bay["lines"])) == (1, "orthophoto", False, 4)
    (chair,) = [s for s in data["orthophoto"]["symbols"] if s["sign"] == "P-24"]
    assert np.allclose(chair["centre"], [paint.E0 + 11.8, paint.N0 + 7.8], rtol=0, atol=0.15)
    assert any(c.get("sign") == "P-11" for c in data["crossings"]) and data["lines"]
    # what a person has changed stays, and the photo's reading of the same ground gives way to it
    mine = dict(ground["red"], id="mine", edited=True, source="me")
    path.write_text(json.dumps({**data, "coloured": [mine, ground["blue"]]}), encoding="utf-8")
    again = run()["coloured"]
    assert sorted(c["id"] for c in again) == sorted(["mine", ground["blue"]["id"]])


def test_wheelchairs_only_the_blue_shows_are_numbered_on_from_the_other_symbols():
    """On a light blue the brightest channel shows no white; what is read in the red one joins what was read before."""
    street = paint.Street(width=40.0, asphalt=(158, 156, 152))
    white = (224, 226, 227)
    street.paint(paint.box(-1.8, -2.5, 1.8, 2.5), colour=(122, 200, 224))
    street.paint(*paint.lay(symbols.drawing("P-24"), 0.0, -1.2, 90.0), colour=white)
    street.paint(*paint.lay(symbols.drawing("P-23"), 12.0, 0.0, 0.0), colour=white)
    look = street.look()
    with pytest.MonkeyPatch.context() as m:
        m.setattr(lane_detect, "Photo", lambda path, info: look["photo"])
        report = lane_detect.detect("photo", {"pixel_m": paint.PIXEL}, street.roads(), [])
    assert [(s["id"], s["sign"]) for s in report["symbols"]] == [("symbol-0", "P-23"), ("symbol-1", "P-24")]
    assert [c["colour"] for c in report["coloured"]] == ["blue"]


def test_blue_bays_join_the_parking_of_the_photo_and_share_its_lines():
    """Two of them stand in a row that is read by its lines, a wide one and one with a cross: what both have is drawn
    once, and nothing of the row within them. A third is one that OpenStreetMap has as well, and is not drawn again as
    the map has it."""
    street = paint.Street(width=60.0, height=40.0, half=5.0)
    xs, foot, head = -14.0 + 2.5 * np.arange(9), 8.0, 13.0
    street.paint(paint.box(-20, 5, 26, 19), colour=paint.ASPHALT)
    street.paint(*(paint.box(x - 0.06, foot, x + 0.06, head) for x in xs))
    street.paint(paint.box(xs[0], head - 0.06, xs[-1], head + 0.06))
    street.paint(*(LineString([(xs[6], a), (xs[7], b)]).buffer(0.06) for a, b in ((foot, head), (head, foot))))

    def entry(name, e0, e1):
        ring = [[paint.E0 + e, paint.N0 + n] for e, n in ((e0, foot), (e1, foot), (e1, head), (e0, head), (e0, foot))]
        lines = [(ring[0], ring[3], "side"), (ring[1], ring[2], "side"), (ring[0], ring[2], "cross")]
        return {"id": name, "sign": "P-20", "source": "orthophoto", "guessed": False, "bays": 1, "for": ["disabled"],
                "lines": [{"line": [a, b], "part": part, "guessed": False} for a, b, part in lines]}, ring

    def read(*bays):
        blue = {"parking": [p for p, _ in bays], "coloured": [{"outline": [[ring]]} for _, ring in bays], "symbols": []}
        return {p["id"]: p for p in parking.read(photo, street.roads(), [], mapped, blue=blue if bays else None)}

    def parts(p):
        return [sum(x["part"] == part for x in p["lines"]) for part in ("side", "cross")]

    wide, crossed, apart = entry("wide", xs[3], xs[5]), entry("crossed", xs[6], xs[7]), entry("apart", 18.0, 21.6)
    photo, mapped = street.look()["photo"], [{"id": "way-1", "kind": "bay", "ring": apart[1]}]
    alone = read()
    ((name, row),) = ((k, p) for k, p in alone.items() if p["source"] == "orthophoto")
    assert (row["bays"], row["reserved"], *parts(row)) == (8, 1, 9, 2) and len(alone) == 2
    out = read(wide, crossed, apart)
    assert parts(out.pop("wide")) == parts(out.pop("crossed")) == [0, 1] and out.pop("apart") == apart[0]
    row = out.pop(name)
    assert (row["bays"], *parts(row)) == (5, 8, 0) and "reserved" not in row and not out
    whole = entry("whole", xs[0], xs[-1])
    assert read(whole, apart) == {"whole": whole[0], "apart": apart[0]}


def test_edited_ground_stays_under_its_own_key():
    ground = {"id": "red-1", "outline": [[[[0, 0], [4, 0], [4, 4], [0, 4], [0, 0]]]], "edited": True}
    found = [{"id": "red-2", "outline": [[[[0, 0], [4, 0], [4, 3], [0, 3], [0, 0]]]]},
             {"id": "red-3", "outline": [[[[9, 0], [12, 0], [12, 3], [9, 3], [9, 0]]]]}]
    assert [h["id"] for h in hatched.merge({"coloured": [ground]}, found, "coloured")] == ["red-1", "red-3"]
    assert hatched.merge({"hatching": [ground]}, found, "coloured") == found


# --------------------------------------------------------------------------------------------- into the CAD files


def _rings(shape):
    return symbols.rings_of(shape)


def _job(jobs, name, write=write_site, at=(-20.0, 15.0)):
    """Red ground on top of the synthetic hill with squares on it, and a blue bay beside it with its lines and its
    wheelchair; (the job, {layer: its ground}, what is painted on them)."""
    gis = write(jobs / name)
    e, n = E0 + at[0], N0 + at[1]
    here = lambda *b: paint.box(*(v + o for v, o in zip(b, (e, n, e, n))))  # noqa: E731
    red, blue = here(-9.0, -2.0, 9.0, 1.0), here(4.0, 2.0, 7.6, 7.0)
    squares = [here(-8.5 + k, y, -8.0 + k, y + 0.5) for k in range(17) for y in (-1.9, 0.4)]
    c = np.asarray(blue.exterior.coords)
    chair = shapely.affinity.translate(symbols.drawing("P-24"), e + 5.8, n + 3.4)
    entry = {"source": "orthophoto", "guessed": False}
    (gis / "lanes.json").write_text(json.dumps({
        "lines": [], "crossings": [{"id": "cycle-0", "road": "r1", "kind": "cycle", "sign": "P-11", "centre": [e, n],
                                    "stripes": [np.asarray(s.exterior.coords).tolist() for s in squares],
                                    "traced": True, **entry}],
        "parking": [{"id": "bays-blue-0", "sign": "P-18", "bays": 1, "for": ["disabled"], "lines": [
            {"line": c[k:k + 2].tolist(), "part": "side" if k % 2 else "along", "guessed": False}
            for k in range(4)], **entry}],
        "coloured": [{"id": "red-0", "colour": "red", "of": "cycle_crossing", "outline": _rings(red), **entry},
                     {"id": "blue-0", "colour": "blue", "of": "bays", "outline": _rings(blue), **entry},
                     {"id": "green-0", "colour": "green", "outline": _rings(here(-9, 5, -5, 9)), **entry}],
        "orthophoto": {"symbols": [{"id": "symbol-0", "type": "wheelchair", "sign": "P-24", "shape": _rings(chair),
                                    **entry}]}}), encoding="utf-8")
    lines = [LineString(c[k:k + 2]).buffer(0.06, cap_style="flat") for k in range(4)]
    return name, {"marking_cycleway": red, "marking_disabled": blue}, shapely.union_all([*squares, *lines, chair])


def _model(jobs, name):
    from archi.site.cad import SiteGeometry
    from archi.site.tools import _load

    return SiteGeometry(_load(jobs / name / "00-gis")[1])


def _spots(piece, each=7):
    """Places all over a surface: (points, the height of the surface there)."""
    tri = np.asarray(piece["vertices"])[np.asarray(piece["faces"])]
    share = np.random.default_rng(3).dirichlet([1.0, 1.0, 1.0], (len(tri), each))
    at = np.einsum("tsk,tkd->tsd", share, tri).reshape(-1, 3)
    return at[:, :2], at[:, 2]


def test_the_ground_follows_the_terrain_and_what_is_painted_on_it_is_cut_out(jobs):
    from archi.site.cad import PAINT_LIFT_M

    name, grounds, white = _job(jobs, "site-synthetic-painted-0000")
    made = _model(jobs, name)
    there = {k for k, v in made.markings.items() if v}
    assert there == set(LAYERS) | {"marking_crossing", "marking_parking", "marking_symbol"}
    for kind, ground in grounds.items():
        (piece,) = made.markings[kind]
        at, z = _spots(piece)
        terrain = made.ground(at[:, ::-1])
        assert np.abs(z - terrain - PAINT_LIFT_M).max() < 0.003 and np.ptp(terrain) > 0.02
        bare = shapely.affinity.translate(ground.difference(white), -made.E0, -made.N0)
        assert shapely.contains_xy(bare.buffer(0.002), at[:, 0], at[:, 1]).all()
        v = np.asarray(piece["vertices"])[np.asarray(piece["faces"])][:, :, :2]
        a, b = v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]
        assert np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / 2 == pytest.approx(bare.area, abs=0.03)
        assert (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] > 0).all()  # it is seen from above
        ring = Polygon(np.asarray(piece["ring"])[:, :2])  # drawn on the plan as a whole
        assert ring.symmetric_difference(shapely.affinity.translate(ground, -made.E0, -made.N0)).area < 0.01


def test_ground_all_covered_by_white_paint_is_not_drawn(jobs):
    """Nor is a speck of it that shows through."""
    name, grounds, _ = _job(jobs, "site-synthetic-painted-covered-0000")
    red = grounds["marking_cycleway"]
    speck = red.representative_point().buffer(0.03)
    path = jobs / name / "00-gis" / "lanes.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["hatching"] = [{"id": "hatching-0", "outline": _rings(red.buffer(0.5)),
                         "shape": _rings(red.buffer(0.5).difference(speck))}]
    path.write_text(json.dumps(data), encoding="utf-8")
    made = _model(jobs, name).markings
    assert made["marking_cycleway"] == [] and len(made["marking_disabled"]) == 1


def test_both_grounds_are_layers_of_their_own_in_every_format(jobs, monkeypatch):
    from archi.site.tools import export_site_model

    name, grounds, white = _job(jobs, "site-synthetic-painted-cad-0000")
    data = export_site_model(name, formats=["dxf", "obj", "ifc", "gltf"]).data
    names = {"MARKING_CYCLEWAY", "MARKING_DISABLED_PARKING"}
    assert names <= set(data["layers"]["model"]) and all(data["layers"]["plan"][x] == 0.13 for x in names)
    import ifcopenshell
    import trimesh

    folder = jobs / name / "cad"
    ifc = ifcopenshell.open(str(folder / "site.ifc"))
    assert {"Red ground of cycle lanes and crossings", "Blue ground of bays for the disabled"} \
        < {x.Name for x in ifc.by_type("IfcCivilElement") if x.ObjectType == "RoadMarking"}
    glb, obj = trimesh.load(str(folder / "site.glb")), (folder / "site.obj").read_text(encoding="ascii")
    colour = {}
    for kind, ground in grounds.items():
        assert glb.geometry[kind].area == pytest.approx(ground.difference(white).area, rel=0.01)
        colour[kind] = glb.geometry[kind].visual.material.main_color[:3].astype(int)
        assert obj.count(f"g {kind}\n") == 1
    r, g, b = colour["marking_cycleway"]
    assert r > 1.5 * g and r > 1.5 * b
    r, g, b = colour["marking_disabled"]
    assert b > 1.5 * r and b > 1.3 * g
    monkeypatch.setenv("ARCHI_LANGUAGE", "pl")
    data = export_site_model(name, formats=["dxf"]).data
    assert {"OZNAKOWANIE_DROGI_ROWEROWE", "OZNAKOWANIE_MIEJSCA_DLA_NIEPELNOSPRAWNYCH"} <= set(data["layers"]["model"])


def test_the_red_of_a_cycle_lane_goes_over_a_bridge(jobs):
    """Beside the deck's middle it lies on the deck, and not in the cutting beneath."""
    name = "site-synthetic-painted-bridge-0000"
    gis = write_bridge_site(jobs / name)
    band = paint.box(BRIDGE_E + 1.2, N0 - 40.0, BRIDGE_E + 2.7, N0 + 40.0)
    (gis / "lanes.json").write_text(json.dumps({"lines": [], "crossings": [], "coloured": [
        {"id": "red-0", "colour": "red", "of": "cycle_lane", "outline": _rings(band)}]}), encoding="utf-8")
    made = _model(jobs, name)
    pieces = made.markings["marking_cycleway"]
    z = np.concatenate([_spots(p)[1] for p in pieces])
    assert z.min() > GROUND_M - 0.5  # the cutting is 6.3 m deep
    assert sum(len(p["faces"]) for p in pieces) > 50


# --------------------------------------------------------------------------------------------- on the map


@pytest.mark.parametrize("style", ["plan", "diagram"])
def test_the_ground_is_filled_on_the_map_under_what_is_painted_on_it(jobs, style):
    from archi.site import sitemap

    name, grounds, white = _job(jobs, f"site-synthetic-painted-map-{style}", at=(20.0, -10.0))
    d = sitemap.load(jobs / name / "00-gis")

    bare = {kind: g.buffer(-0.3).difference(white.buffer(0.3)).representative_point() for kind, g in grounds.items()}
    square = min(white.geoms, key=lambda g: g.distance(grounds["marking_cycleway"].centroid)).centroid

    def seen(scale):
        """What the map shows at those places, and what its legend says of the two colours."""
        sheet = sitemap.choose_sheet(tuple(d.meta["bbox"]), "A3", scale, sitemap._focus(d))
        img, legend, _ = sitemap.plan_page(d, sheet, sitemap.STYLES[style])
        a = np.asarray(img).astype(int)
        at = sitemap.Canvas(sheet, (0, 0, 0)).px([[p.x, p.y] for p in (*bare.values(), square)])
        return [tuple(a[int(v), int(u)]) for u, v in at], {c: text for _, c, text in legend if c in fills}

    fills = [sitemap.PAINTED[LAYERS[kind]] for kind in bare]
    red, blue = sitemap.PAINTED["red"], sitemap.PAINTED["blue"]
    assert seen(500) == ([*fills, sitemap.LANE_WHITE],
                         {red: "Red cycle lanes and crossings", blue: "Parking bays for the disabled"})
    spots, named = seen(2000)
    assert not set(spots) & set(fills) and not named
