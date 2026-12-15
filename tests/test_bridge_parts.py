"""Detailed bridges in the CAD export, from open data and an editable bridges.json: parts on layers of their own,
guessed parameters marked, an edited file changing the next export."""

from __future__ import annotations

import inspect
import json

import numpy as np
import pytest

from archi_print_prep.config import ArchiError
from archi_print_prep.site import bridge_parts, tools
from archi_print_prep.site.tools import export_site_model
from fixtures.make_site import BRIDGE_E, E0, GROUND_M, N0, write_bridge_site
from test_terrain_edges import _obj_groups


@pytest.fixture(scope="module")
def job(jobs):
    name = "site-bridge-parts-0000"
    write_bridge_site(jobs / name)
    return name


def _bridges_json(jobs, job):
    return jobs / job / "00-gis" / "bridges.json"


def test_a_bridge_starts_as_a_beam_with_every_default_marked(jobs, job):
    out = export_site_model(job, ["obj", "ifc", "dxf"])
    entries = json.loads(_bridges_json(jobs, job).read_text(encoding="utf-8"))["bridges"]
    assert len(entries) == 1 and out.data["bridges_file"].endswith("bridges.json")
    (key, p), = entries.items()
    assert key.startswith("b") and p["type"] == "beam" and p["carries"] == "road"
    assert {"type", "sidewalk_m", "railing_m"} <= set(p["guessed"])  # open data gives none of these
    assert "build from defaults" in " ".join(out.data["issues"]) or "defaults" in " ".join(out.data["issues"])
    groups = _obj_groups(jobs / job / "cad" / "site.obj")
    assert any(k.startswith("walkway_") for k in groups) and any(k.startswith("railing_") for k in groups)
    assert not any(k.startswith(("pylon_", "cable_")) for k in groups)  # a beam has none


def test_an_edited_bridges_json_changes_the_next_export_and_is_kept(jobs, job):
    import ifcopenshell
    import trimesh

    path = _bridges_json(jobs, job)
    data = json.loads(path.read_text(encoding="utf-8"))
    (key,) = data["bridges"]
    p = data["bridges"][key]
    p.update(type="cable-stayed", name="Test bridge", pylons=[{"s_m": 36.0, "height_m": 24.0, "shape": "A"}],
             cable_step_m=8.0)
    p["guessed"] = [g for g in p["guessed"] if g != "type"]
    path.write_text(json.dumps(data), encoding="utf-8")
    out = export_site_model(job, ["obj", "ifc"])
    after = json.loads(path.read_text(encoding="utf-8"))["bridges"][key]
    assert after["name"] == "Test bridge" and after["pylons"][0]["height_m"] == 24.0  # kept as edited
    assert "type" not in after["guessed"] and "pylons" not in after["guessed"]  # the user gave the pylon
    groups = _obj_groups(jobs / job / "cad" / "site.obj")
    pylon = [k for k in groups if k.startswith("pylon_")]
    cables = [k for k in groups if k.startswith("cable_")]
    assert pylon and cables
    # the pylon stands where it was put, on the deck's centreline mid-span, and as tall as asked above the deck
    deck_v, deck_f = groups["bridge_1"]
    deck = trimesh.Trimesh(deck_v, deck_f, process=False)
    v = np.vstack([groups[k][0] for k in pylon])
    apex = v[np.argmax(v[:, 2])]
    hits, _, _ = deck.ray.intersects_location([[apex[0], apex[1], 500.0]], [[0.0, 0.0, -1.0]])
    r = bridge_parts.PYLON_LEG_R_M  # the highest vertex of a leaning rod is up to its radius off the axis
    assert abs(apex[0] - (BRIDGE_E - E0)) < 0.5 + r and abs(apex[1] - 0.0) < 0.5 + r  # on the line, mid-span
    assert abs((apex[2] - hits[:, 2].max()) - 24.0) < 0.5 + r  # height above the deck
    # every part on a layer of its own, in the IFC too
    f = ifcopenshell.open(str(jobs / job / "cad" / "site.ifc"))
    layers = {l.Name for l in f.by_type("IfcPresentationLayerAssignment")}
    assert {"PYLONS", "CABLES", "BRIDGES", "ABUTMENTS"} <= layers
    kinds = {e.ObjectType for e in f.by_type("IfcCivilElement")}
    assert {"Pylon", "Cable", "BridgeDeck", "Abutment"} <= kinds
    deck_el = next(e for e in f.by_type("IfcCivilElement") if e.ObjectType == "BridgeDeck")
    props = {q.Name: q.NominalValue.wrappedValue for ps in deck_el.IsDefinedBy
             if ps.RelatingPropertyDefinition.is_a("IfcPropertySet")
             and ps.RelatingPropertyDefinition.Name == "Archi_Bridge"
             for q in ps.RelatingPropertyDefinition.HasProperties}
    assert props["Type"] == "cable-stayed" and "sidewalk_m" in props["Guessed"]


def test_each_type_builds_its_own_parts(jobs, job):
    path = _bridges_json(jobs, job)
    base = json.loads(path.read_text(encoding="utf-8"))
    (key,) = base["bridges"]
    expect = {"arch": ("structure_", "cable_"), "truss": ("structure_",), "suspension": ("pylon_", "structure_", "cable_"),
              "beam": ()}
    for kind, groups_wanted in expect.items():
        data = json.loads(json.dumps(base))
        data["bridges"][key] = {k: v for k, v in data["bridges"][key].items()
                                if k not in ("pylons", "rise_m", "truss_height_m", "hanger_step_m")}
        data["bridges"][key]["type"] = kind
        path.write_text(json.dumps(data), encoding="utf-8")
        export_site_model(job, ["obj"])
        groups = _obj_groups(jobs / job / "cad" / "site.obj")
        for g in groups_wanted:
            assert any(k.startswith(g) for k in groups), f"{kind}: no {g}"
        assert (kind != "beam") or not any(k.startswith(("structure_", "pylon_")) for k in groups)
    path.write_text(json.dumps(base), encoding="utf-8")


def test_an_unknown_type_is_refused(jobs, job):
    path = _bridges_json(jobs, job)
    data = json.loads(path.read_text(encoding="utf-8"))
    (key,) = data["bridges"]
    original = json.dumps(data)
    data["bridges"][key]["type"] = "bascule"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ArchiError, match="bridges.json.*bascule.*beam"):
        export_site_model(job, ["obj"])
    path.write_text(original, encoding="utf-8")


def test_a_fetch_leaves_bridges_json_alone():
    assert "BRIDGES_FILE" not in inspect.getsource(tools.fetch_site_data) and "bridges.json" not in inspect.getsource(
        tools.fetch_site_data)


def test_the_print_model_says_what_it_leaves_out_and_the_readme_names_the_sources(jobs, job):
    from archi_print_prep.site.tools import build_site

    path = _bridges_json(jobs, job)
    data = json.loads(path.read_text(encoding="utf-8"))
    (key,) = data["bridges"]
    data["bridges"][key]["type"] = "cable-stayed"
    path.write_text(json.dumps(data), encoding="utf-8")
    built = build_site(job, 1000, "creality-k2-0.4", terrain="contour")
    assert any("leaves out" in i or "leave out" in i for i in built.data["issues"])
    export_site_model(job, ["obj"])
    readme = (jobs / job / "cad" / "README.txt").read_text(encoding="utf-8")
    assert "bridge details" in readme and "Mapillary" in readme and "bridges.json" in readme
