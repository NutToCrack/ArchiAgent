import hashlib
import json
import re

import numpy as np
import pytest
import trimesh

from archi_print_prep import core
from archi_print_prep.jobs import prep_dir
from archi_print_prep.meshutil import face_thickness
from archi_print_prep.threemf import read_3mf_objects


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_all_reference_models_pass(prepared):
    """Acceptance: all three reference models pass check_printability with no manual mesh edits."""
    for name, data in prepared.items():
        result = core.check_printability(data["job_id"]).data
        assert result["overall"] == "pass", (name, result["parts"])
        for part in result["parts"]:
            assert part["watertight"] and part["is_volume"]
            assert part["bodies"] == 1 and part["floating_bodies"] == 0


def test_source_unchanged(jobs, prepared):
    """Acceptance: source models have the same checksum before and after a run."""
    before = _sha(jobs / "inbox" / "tower.ifc")
    data = core.prepare_model("inbox/tower.ifc", 200, "creality-k2-0.4").data
    assert data["source_unchanged"] is True
    assert _sha(jobs / "inbox" / "tower.ifc") == before
    manifest = json.loads((prep_dir(data["job_id"]) / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["source"]["sha256"] == before


def test_thin_partition_is_thickened(prepared):
    job = prepared["house"]["job_id"]
    mesh = trimesh.load_mesh(prep_dir(job) / "part-01-ground-floor.stl")
    # faces of the partition, which runs along Y at the middle of the house, away from the south wall
    c = mesh.triangles_center
    idx = np.where((np.abs(mesh.face_normals[:, 0]) > 0.99) & (np.abs(c[:, 0]) < 2) & (np.abs(c[:, 1]) < 15))[0]
    assert len(idx)
    t = face_thickness(mesh, idx, 1e-4)
    assert np.allclose(t, 1.2, atol=0.03)


def test_parts_stack_and_sit_on_the_bed(prepared):
    job = prepared["tower"]["job_id"]
    manifest = json.loads((prep_dir(job) / "manifest.json").read_text(encoding="utf-8"))
    offsets = [p["z_offset_mm"] for p in manifest["parts"]]
    assert offsets == sorted(offsets)
    assert offsets[0] == pytest.approx(-3.0, abs=0.02)  # the 3 mm base sits under the ground floor
    for p in manifest["parts"]:
        mesh = trimesh.load_mesh(prep_dir(job) / p["file"])
        assert mesh.bounds[0][2] == pytest.approx(0.0, abs=1e-4)
    # consecutive storeys meet exactly at the cuts
    for a, b in zip(manifest["parts"], manifest["parts"][1:]):
        assert a["z_offset_mm"] + a["size_mm"][2] == pytest.approx(b["z_offset_mm"], abs=0.06)


def test_prepare_is_idempotent(jobs, prepared):
    job = prepared["house"]["job_id"]
    first = {p.name: _sha(p) for p in prep_dir(job).glob("part-*.stl")}
    core.prepare_model("inbox/house.ifc", 200, "creality-k2-0.4")
    second = {p.name: _sha(p) for p in prep_dir(job).glob("part-*.stl")}
    assert first == second


def test_previews_and_report(prepared):
    job = prepared["tower"]["job_id"]
    out = core.render_preview(job, ["axo", "section", "plans", "exploded"])
    assert len(out.images) == 4 and all(p.is_file() and p.stat().st_size > 5000 for p in out.images)
    report = core.job_report(job)
    assert "## Parts" in report and "part-05-roof" in report


def test_plan_cuts_are_labelled_with_building_levels(prepared, monkeypatch):
    """Plan cuts name the level in metres, as storey elevations do, not a height in model millimetres."""
    from PIL import Image

    from archi_print_prep import render

    labels = []

    def capture(panels, size, title, subtitle, mm_per_m):
        labels.extend(label for label, _, _ in panels)
        return Image.new("RGB", size, "white")

    monkeypatch.setattr(render, "draw_sections", capture)
    core.render_preview(prepared["tower"]["job_id"], ["plans"])
    levels = [float(re.search(r"cut at level ([+-]\d+\.\d\d) m", s).group(1)) for s in labels]
    assert len(levels) == 5 and levels == sorted(levels)
    # storeys every 3 m with 0.25 m slabs: an upper storey's part runs from the underside of its own slab to
    # the underside of the next, so the cut at mid-height is 1.25 m above the storey's floor level
    assert levels[1] == pytest.approx(3.0 + 1.25, abs=0.05)
    assert levels[2] == pytest.approx(6.0 + 1.25, abs=0.05)


def test_export_fits_bed(prepared):
    job = prepared["tower"]["job_id"]
    data = core.export_job(job).data
    assert len(data["plates"]) == 1
    objects = read_3mf_objects(prep_dir(job) / data["plates"][0]["file"])
    assert len(objects) == 5
    bed = data["bed_mm"]
    for _, v, f in objects:
        assert len(f)
        assert v.min(axis=0)[0] >= 0 and v.min(axis=0)[1] >= 0 and v.min(axis=0)[2] == pytest.approx(0, abs=1e-3)
        assert v.max(axis=0)[0] <= bed[0] and v.max(axis=0)[1] <= bed[1]


def test_thin_kept_fails_check(jobs):
    data = core.prepare_model("inbox/house.ifc", 500, "creality-k2-0.4", thin_policy="keep").data
    result = core.check_printability(data["job_id"]).data
    assert result["overall"] == "fail"
    assert any(p["thin_area_mm2"] > 0 for p in result["parts"])
    # put the default job back for the other tests
    core.prepare_model("inbox/house.ifc", 200, "creality-k2-0.4")
