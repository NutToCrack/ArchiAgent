"""One CAD export from a grid of jobs: two neighbouring synthetic jobs that share a building, a tree, a parcel and
a bridge across their common edge."""

from __future__ import annotations

import json

import numpy as np
import pytest

from archi_print_prep.config import ArchiError
from archi_print_prep.site.tools import export_site_model
from fixtures.make_site import BRIDGE_E, E0, N0, SEAM_N, write_bridge_pair


@pytest.fixture(scope="module")
def pair(jobs):
    return write_bridge_pair(jobs)


@pytest.fixture(scope="module")
def joined(jobs, pair):
    out = export_site_model(job_ids=list(pair))
    return out, jobs / out.data["job_id"]


def _obj_groups(path):
    names = [l[2:] for l in path.read_text(encoding="ascii").splitlines() if l.startswith("g ")]
    return names


def test_the_join_takes_each_thing_once(joined, pair):
    out, folder = joined
    assert out.data["parts"] == list(pair) and "joined" in out.data["job_id"]
    parts = json.loads((folder / "parts.json").read_text(encoding="utf-8"))
    assert parts["parts"] == list(pair)
    groups = _obj_groups(folder / "cad" / "site.obj")
    # the shared 3D-model building and the guessed one across the seam: one each
    assert sum(g.startswith("building_") or g.startswith("plot_building_") for g in groups) == 2
    assert sum(g.startswith("tree_") for g in groups) == 1
    assert sum(g.startswith("bridge_") for g in groups) == 1  # one deck across the edge


def test_the_deck_spans_the_cutting_across_the_edge(joined):
    _, folder = joined
    v = []
    cur = None
    for l in (folder / "cad" / "site.obj").read_text(encoding="ascii").splitlines():
        if l.startswith("g "):
            cur = l[2:]
        elif l.startswith("v ") and cur and cur.startswith("bridge_"):
            v.append([float(x) for x in l.split()[1:]])
    v = np.asarray(v)
    # the deck runs on both sides of the seam (local y = SEAM_N - N0 = 10 m)
    assert v[:, 1].min() < 10 - 20 and v[:, 1].max() > 10 + 20


def test_terrain_has_no_gap_or_overlap_along_the_edge(joined):
    _, folder = joined
    pts = np.loadtxt(folder / "cad" / "terrain-points.csv", delimiter=",", skiprows=1)
    ys = np.unique(np.round(pts[:, 1], 3))
    steps = np.diff(ys)
    assert steps.max() == pytest.approx(1.0, abs=1e-3) and steps.min() == pytest.approx(1.0, abs=1e-3)
    # each node once
    assert len(np.unique(np.round(pts[:, :2], 3), axis=0)) == len(pts)
    assert ys.min() < -70 and ys.max() > 70


def test_a_grid_that_does_not_line_up_is_resampled(joined):
    out, _ = joined
    assert any("resampled" in i for i in out.data["issues"])


def test_a_joined_job_exports_again_by_its_id(joined, jobs):
    out, _ = joined
    again = export_site_model(out.data["job_id"], ["csv"])
    assert again.data["job_id"] == out.data["job_id"] and again.data["buildings"] == out.data["buildings"]


def test_the_terrain_points_limit_is_a_setting(pair, monkeypatch):
    monkeypatch.setenv("ARCHI_MAX_TERRAIN_POINTS", "5000")
    out = export_site_model(job_ids=list(pair), formats=["csv"])
    assert out.data["terrain_resolution_m"] > 1.0 and any("ARCHI_MAX_TERRAIN_POINTS" in i for i in out.data["issues"])


def test_jobs_that_do_not_touch_are_refused(jobs, pair):
    far = jobs / "site-bridge-pair-far"
    import shutil
    shutil.copytree(jobs / pair[0], far)
    site = json.loads((far / "00-gis" / "site.json").read_text(encoding="utf-8"))
    site["bbox"][1] += 3000
    site["bbox"][3] += 3000
    t = np.load(far / "00-gis" / "terrain.npz")
    np.savez_compressed(far / "00-gis" / "terrain.npz", es=t["es"], ns=t["ns"] + 3000, heights=t["heights"])
    (far / "00-gis" / "site.json").write_text(json.dumps(site), encoding="utf-8")
    with pytest.raises(ArchiError, match="touch"):
        export_site_model(job_ids=[pair[0], "site-bridge-pair-far"], formats=["csv"])
