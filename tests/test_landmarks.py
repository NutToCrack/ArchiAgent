"""Landmarks from a synthetic surface model: a stepped tower with a spire, a dome, and a block that is no landmark."""

from __future__ import annotations

import numpy as np
import pytest
import trimesh
from shapely.geometry import box

from archi_print_prep.site import landmarks
from fixtures.make_site import E0, N0

CELL = 0.5
GROUND = 100.0


def _surface(fn, half=40.0):
    es = np.arange(E0 - half, E0 + half + CELL / 2, CELL)
    ns = np.arange(N0 - half, N0 + half + CELL / 2, CELL)
    ee, nn = np.meshgrid(es, ns)
    return landmarks.Surface(es, ns, fn(ee - E0, nn - N0).astype(np.float64))


def _ground(pts):  # pts: northing, easting columns, local metres
    return np.full(len(pts), GROUND)


def _tower(x, y):
    h = np.full(x.shape, GROUND)
    for half, top in ((10.0, 130.0), (8.0, 145.0), (5.0, 160.0)):  # three setbacks on a 20 m base
        h = np.where((np.abs(x) <= half) & (np.abs(y) <= half), top, h)
    spire = (np.abs(x - 1.0) <= 0.5) & (np.abs(y - 1.0) <= 0.5)  # 1 m wide, 15 m over the top level
    return np.where(spire, 175.0, h)


def _top_at(mesh, x, y):
    hits, _, _ = mesh.ray.intersects_location([[x, y, 500.0]], [[0, 0, -1]])
    return float(hits[:, 2].max())


def _mesh(lm):
    m = lm.solid.to_mesh()
    return trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts), process=False)


OUTLINE = box(-10, -10, 10, 10)  # local metres


def test_stepped_tower_with_a_spire_is_a_landmark_built_in_levels():
    s = _surface(_tower)
    info = landmarks.classify(s, OUTLINE, 160.0, _ground, E0, N0)
    assert info is not None and info["delta_m"] >= 10.0 - 1e-6 and info["spread_m"] >= 8.0
    lm = landmarks.build(s, OUTLINE, "b", _ground, GROUND - 0.3, E0, N0, info)
    assert lm.shape_source == "surface levels" and lm.spires == 1 and lm.solid is not None
    mesh = _mesh(lm)
    assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0
    for (x, y), top in (((-9.0, 0.0), 130.0), ((-6.5, 0.0), 145.0), ((-3.0, 0.0), 160.0)):
        assert _top_at(mesh, x, y) == pytest.approx(top, abs=0.5)  # three stepped blocks
    assert _top_at(mesh, 1.0, 1.0) == pytest.approx(175.0, abs=0.5)  # the spire reaches the fixture's top
    assert lm.height_check_m <= 0.5


def _dome(x, y):
    r = np.hypot(x, y)
    return np.where(r < 20.0, GROUND + np.sqrt(np.maximum(400.0 - r * r, 0.0)), GROUND)


def test_dome_is_a_closed_solid_within_half_a_metre_of_the_surface_model():
    s = _surface(_dome)
    outline = box(-20, -20, 20, 20)
    info = landmarks.classify(s, outline, 105.0, _ground, E0, N0)
    assert info is not None
    lm = landmarks.build(s, outline, "d", _ground, GROUND - 0.3, E0, N0, info)
    assert lm.shape_source == "surface mesh"
    mesh = _mesh(lm)
    assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0
    for x, y in ((0.0, 0.0), (6.0, 3.0), (-10.0, 8.0), (14.0, 0.0)):
        want = GROUND + np.sqrt(400.0 - x * x - y * y)
        assert _top_at(mesh, x, y) == pytest.approx(want, abs=0.5)
    assert np.isclose(mesh.bounds[0][0], -20.0, atol=0.1) and np.isclose(mesh.bounds[1][1], 20.0, atol=0.1)  # the outline


def test_a_block_matching_its_lod1_top_is_no_landmark():
    s = _surface(lambda x, y: np.where((np.abs(x) <= 10) & (np.abs(y) <= 10), 130.0, GROUND))
    assert landmarks.classify(s, OUTLINE, 130.0, _ground, E0, N0) is None
    # trees over a roof edge do not make one either: a few cells 6 m over the roof stay under the limits
    s2 = _surface(lambda x, y: np.where((np.abs(x) <= 10) & (np.abs(y) <= 10),
                                        np.where((x > 8) & (y > 8), 136.0, 130.0), GROUND))
    assert landmarks.classify(s2, OUTLINE, 130.0, _ground, E0, N0) is None


def test_a_stadium_bowl_keeps_its_pitch_open():
    def stadium(x, y):
        r = np.hypot(x, y)
        ring = (r > 12.0) & (r < 20.0)
        return np.where(ring, GROUND + 25.0, GROUND + 0.2)

    s = _surface(stadium)
    outline = box(-21, -21, 21, 21)
    info = landmarks.classify(s, outline, GROUND + 19.5, _ground, E0, N0)
    assert info is not None
    lm = landmarks.build(s, outline, "s", _ground, GROUND - 0.3, E0, N0, info)
    assert lm.open_m2 > 300 and lm.approximate
    mesh = _mesh(lm)
    assert _top_at(mesh, 16.0, 0.0) == pytest.approx(GROUND + 25.0, abs=0.5)
    hits, _, _ = mesh.ray.intersects_location([[0.0, 0.0, 500.0]], [[0, 0, -1]])
    assert len(hits) == 0  # nothing over the pitch


def test_shapes_and_scan_checks():
    s = _surface(lambda x, y: np.where((np.abs(x) <= 10) & (np.abs(y) <= 10), 130.0, GROUND))
    assert landmarks.scan_shows(s, OUTLINE, _ground, E0, N0) == pytest.approx(1.0)
    assert landmarks.scan_shows(s, box(25, 25, 35, 35), _ground, E0, N0) == pytest.approx(0.0)  # not in the scan


# ----------------------------------------------------------------------------- in the export


def _job(jobs, name, with_surface=True, tower=True):
    import json

    from fixtures.make_site import write_site

    gis = write_site(jobs / name)
    t = np.load(gis / "terrain.npz")
    np.savez_compressed(gis / "terrain.npz", es=t["es"], ns=t["ns"], heights=np.full_like(t["heights"], GROUND))
    ring = [[E0 - 10, N0 - 10], [E0 + 10, N0 - 10], [E0 + 10, N0 + 10], [E0 - 10, N0 + 10]]
    other = [[E0 + 30, N0 - 10], [E0 + 40, N0 - 10], [E0 + 40, N0 + 0], [E0 + 30, N0 + 0]]  # a plain block
    b = [{"id": "tower", "footprint": ring, "holes": [], "base_h": GROUND, "top_h": 160.0, "source": "GUGiK LoD1 test"},
         {"id": "plain", "footprint": other, "holes": [], "base_h": GROUND, "top_h": 112.0, "source": "GUGiK LoD1 test"}]
    (gis / "buildings.json").write_text(json.dumps(b), encoding="utf-8")
    if with_surface:
        def fn(x, y):
            h = _tower(x, y) if tower else np.full(x.shape, GROUND)
            return np.where((x > 30) & (x < 40) & (y > -10) & (y < 0), 112.0, h)

        s = _surface(fn, half=60.0)
        np.savez_compressed(gis / "surface.npz", es=s.es, ns=s.ns, heights=s.heights.astype(np.float32))
    return name


def test_export_marks_and_builds_the_landmark(jobs):
    import json

    from archi_print_prep.site.tools import export_site_model

    name = _job(jobs, "site-synthetic-landmark-0000")
    data = export_site_model(name, formats=["obj", "dxf", "ifc"]).data
    assert [x["id"] for x in data["landmarks"]] == ["tower"]
    lm = data["landmarks"][0]
    assert lm["shape_source"] == "surface levels" and lm["spires"] == 1 and lm["height_check_m"] <= 0.5
    assert "LANDMARKS" in data["layers"]["model"]
    obj = (jobs / name / "cad" / "site.obj").read_text(encoding="ascii")
    assert "g landmark_" in obj and "g building_" in obj  # the plain block stays a block
    flags = {b["id"]: b for b in json.loads((jobs / name / "00-gis" / "buildings.json").read_text(encoding="utf-8"))}
    assert flags["tower"]["landmark"] is True and "surface model" in flags["tower"]["landmark_reason"]
    assert "landmark" not in flags["plain"]
    import ifcopenshell

    ifc = ifcopenshell.open(str(jobs / name / "cad" / "site.ifc"))
    psets = {p.Name for p in ifc.by_type("IfcPropertySet")}
    assert "Archi_Landmark" in psets


def test_without_the_surface_model_the_export_is_as_before(jobs):
    from archi_print_prep.config import ArchiError
    from archi_print_prep.site.tools import export_site_model

    name = _job(jobs, "site-synthetic-nolandmark-0000", with_surface=False)
    data = export_site_model(name, formats=["obj"]).data
    assert data["landmarks"] == [] and "LANDMARKS" not in data["layers"]["model"]
    assert "landmark" not in (jobs / name / "cad" / "site.obj").read_text(encoding="ascii")
    with pytest.raises(ArchiError, match="surface"):
        export_site_model(name, formats=["obj"], landmarks={"add": ["plain"]})


def test_landmarks_can_be_added_and_left_out_by_id(jobs):
    from archi_print_prep.site.tools import export_site_model

    name = _job(jobs, "site-synthetic-landmark-ids-0000")
    left = export_site_model(name, formats=["obj"], landmarks={"leave_out": ["tower"]}).data
    assert left["landmarks"] == []
    added = export_site_model(name, formats=["obj"], landmarks={"add": ["plain"]}).data
    assert {x["id"] for x in added["landmarks"]} == {"tower", "plain"}


def test_a_guessed_building_is_corrected_by_the_scan_or_noted_when_it_is_not_in_it(jobs):
    import json

    from archi_print_prep.site.tools import export_site_model

    name = _job(jobs, "site-synthetic-landmark-guess-0000")
    path = jobs / name / "00-gis" / "buildings.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data[0].update(top_h=119.5, estimated=True, source="EGiB, height estimated")  # the stadium case: 19.5 m guessed
    data.append({"id": "egib-new", "footprint": [[E0 - 35, N0 + 20], [E0 - 25, N0 + 20], [E0 - 25, N0 + 30],
                                                 [E0 - 35, N0 + 30]], "holes": [], "base_h": GROUND, "top_h": 108.0,
                 "estimated": True, "source": "EGiB, height estimated"})  # built after the scan
    path.write_text(json.dumps(data), encoding="utf-8")
    out = export_site_model(name, formats=["obj"]).data
    assert [x["id"] for x in out["landmarks"]] == ["tower"]
    assert out["buildings_not_in_scan"] == ["egib-new"]
    assert any("egib-new" in i for i in out["issues"])
