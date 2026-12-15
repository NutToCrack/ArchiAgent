"""The Rhino 3dm export, read back with rhino3dm: layers and colours, buildings as closed extrusions, user strings,
and the same objects as the OBJ."""

from __future__ import annotations

import json

import pytest

from archi_print_prep.site import cad
from archi_print_prep.site.tools import export_site_model
from test_cad_layers import layered_job  # noqa: F401  (a fixture)

rh = pytest.importorskip("rhino3dm")


def _groups(path) -> list[str]:
    return [line[2:].strip() for line in path.read_text(encoding="ascii").splitlines() if line.startswith("g ")]


@pytest.fixture(scope="module")
def exported(layered_job, jobs):  # noqa: F811
    gis = jobs / layered_job / "00-gis" / "buildings.json"
    data = json.loads(gis.read_text(encoding="utf-8"))
    for b in data:  # a guessed height on the tower
        if b["id"].endswith("5"):
            b.update(estimated=True, source="EGiB, height estimated from 12 floors")
    gis.write_text(json.dumps(data), encoding="utf-8")
    result = export_site_model(layered_job, formats=["obj", "3dm"]).data
    return result, jobs / layered_job / "cad"


def test_not_written_unless_asked(layered_job, jobs):  # noqa: F811
    export_site_model(layered_job)
    assert not (jobs / layered_job / "cad" / "site.3dm").exists()


def test_layers_and_colours(exported):
    result, cad_dir = exported
    f = rh.File3dm.Read(str(cad_dir / "site.3dm"))
    assert f.Settings.ModelUnitSystem == rh.UnitSystem.Meters
    assert f.Settings.ModelAbsoluteTolerance == pytest.approx(0.001)
    layers = {lay.FullPath: lay for lay in f.Layers}
    parent = next(p for p in layers if "::" not in p)
    for kind in ("terrain", "buildings", "buildings_estimated", "water", "trees"):
        assert f"{parent}::{cad.layer_name(kind)}" in layers
    assert tuple(layers[f"{parent}::{cad.layer_name('buildings_estimated')}"].Color)[:3] == (240, 214, 176)
    assert tuple(layers[f"{parent}::{cad.layer_name('terrain')}"].Color)[:3] == (184, 188, 158)
    assert tuple(layers[f"{parent}::{cad.layer_name('water')}"].Color)[:3] == (115, 158, 204)


def test_buildings_are_closed_extrusions_with_user_strings(exported):
    result, cad_dir = exported
    f = rh.File3dm.Read(str(cad_dir / "site.3dm"))
    solids = [o for o in f.Objects if o.Geometry.ObjectType == rh.ObjectType.Extrusion]
    assert solids and all(o.Geometry.IsSolid for o in solids)
    assert len(solids) + result["rhino_mesh_buildings"] == result["buildings"]
    courtyard = [o for o in solids if o.Geometry.ProfileCount == 2]
    assert len(courtyard) == 1  # the courtyard block has its yard as an inner profile
    tower = next(o for o in solids if o.Attributes.GetUserString("Id").endswith("5"))
    assert tower.Attributes.GetUserString("HeightEstimated") == "true"
    assert "estimated" in tower.Attributes.GetUserString("Source")
    assert float(tower.Attributes.GetUserString("Height")) == pytest.approx(40.0, abs=0.5)
    box = tower.Geometry.GetBoundingBox(True)
    assert box.Max.Z - box.Min.Z == pytest.approx(40.0 + cad.BUILDING_SINK_M, abs=1.5)  # lifted to its own base
    ground = next(o for o in f.Objects if o.Attributes.Name == "terrain").Geometry.GetBoundingBox(True)
    assert ground.Min.Z - 1.0 <= box.Min.Z <= ground.Max.Z  # on the ground, not at z = 0 of the profile
    other = next(o for o in solids if o.Attributes.GetUserString("Id").endswith("1"))
    assert other.Attributes.GetUserString("HeightEstimated") == "false"


def test_objects_match_the_obj(exported):
    result, cad_dir = exported
    f = rh.File3dm.Read(str(cad_dir / "site.3dm"))
    assert len(list(f.Objects)) == len(_groups(cad_dir / "site.obj")) == result["rhino_objects"]
    assert any(x.endswith("site.3dm") for x in result["paths"])
    estimated = [g for g in _groups(cad_dir / "site.obj") if g.startswith("building_estimated_")]
    assert len(estimated) == 1


def test_unweld_splits_creases_only():
    import numpy as np
    from archi_print_prep.site.rhino import _unweld

    # two triangles sharing an edge: flat (stay welded) and folded 90° (split)
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0.0]])
    flat = np.array([[0, 1, 2], [1, 3, 2]])
    assert len(_unweld(v, flat)[0]) == 4
    v2 = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 1.0]])
    fold = np.array([[0, 1, 2], [1, 3, 2]])
    assert len(_unweld(v2, fold)[0]) == 6


def test_missing_rhino3dm_fails_clearly_and_keeps_the_other_formats(layered_job, jobs, monkeypatch):  # noqa: F811
    import sys

    from archi_print_prep.config import ArchiError

    monkeypatch.setitem(sys.modules, "rhino3dm", None)  # as if there were no build for this system
    with pytest.raises(ArchiError, match="rhino3dm"):
        export_site_model(layered_job, formats=["obj", "3dm"])
    assert export_site_model(layered_job, formats=["obj"]).data["buildings"] > 0
