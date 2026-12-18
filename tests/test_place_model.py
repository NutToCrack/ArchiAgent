"""The architect's own model on a fetched site: where it lands, how it meets the ground, and what it covers."""

from __future__ import annotations

import json

import numpy as np
import pytest

from archi.config import ArchiError
from archi.site import project as placing
from archi.site.tools import export_site_model, place_model_on_site
from fixtures.make_site import E0, N0, write_site


@pytest.fixture
def site_job(jobs, request):
    job = f"site-synthetic-place-{abs(hash(request.node.name)) % 10000:04d}"
    write_site(jobs / job)
    return job


def test_it_lands_in_the_middle_of_the_plot_when_nothing_is_given(site_job, jobs):
    out = place_model_on_site(site_job, path=str(jobs / "inbox" / "house.ifc")).data
    assert out["placed_from"] == "parcel_centre" and out["height_from"] == "ground_median"
    meta = json.loads((jobs / site_job / "00-gis" / "project.json").read_text(encoding="utf-8"))
    assert meta["placement"]["anchor"] == "footprint_centre"
    assert meta["footprint"] and meta["elements"] > 0
    mesh = np.load(jobs / site_job / "00-gis" / "project.npz")
    assert len(mesh["vertices"]) and len(mesh["faces"])
    # placed in site coordinates, not the model's own
    assert abs(mesh["vertices"][:, 0].mean() - E0) < 120 and abs(mesh["vertices"][:, 1].mean() - N0) < 120


def test_a_point_and_a_rotation_are_followed(site_job, jobs):
    out = place_model_on_site(site_job, path=str(jobs / "inbox" / "house.ifc"),
                              at=[E0 + 10, N0 - 10], rotation=30).data
    assert out["placed_at"] == [round(E0 + 10, 2), round(N0 - 10, 2)]
    assert out["rotation_deg"] == 30 and out["placed_from"] == "given"
    mesh = np.load(jobs / site_job / "00-gis" / "project.npz")
    centre = mesh["vertices"][:, :2].mean(axis=0)
    assert abs(centre[0] - (E0 + 10)) < 20 and abs(centre[1] - (N0 - 10)) < 20


def test_it_sits_in_the_slope_and_reports_cut_and_fill(site_job, jobs):
    out = place_model_on_site(site_job, path=str(jobs / "inbox" / "house.ifc")).data
    assert out["ground_min_m"] <= out["ground_median_m"] <= out["ground_max_m"]
    assert out["cut_m3"] >= 0 and out["fill_m3"] >= 0
    assert out["height_above_ground_m"] > 0, "a house stands above the ground it sits in"
    assert out["footprint_m2"] > 0


def test_a_given_zero_height_wins(site_job, jobs):
    out = place_model_on_site(site_job, path=str(jobs / "inbox" / "house.ifc"), zero_height=140.0).data
    assert out["height_from"] == "given" and out["zero_height_m"] == 140.0


def test_it_says_when_the_model_hangs_past_the_fetched_area(site_job, jobs):
    out = place_model_on_site(site_job, path=str(jobs / "inbox" / "house.ifc"), at=[E0 + 59, N0 + 59]).data
    assert any("past the fetched area" in i or "poza pobranym" in i for i in out["issues"]), out["issues"]


def test_the_exports_read_what_was_written(site_job, jobs):
    place_model_on_site(site_job, path=str(jobs / "inbox" / "house.ifc"))
    placed = placing.read(jobs / site_job / "00-gis")
    assert placed is not None and placed["name"] == "house"
    assert len(placed["vertices"]) and placed["top_h"] > placed["base_h"]


def test_deleting_the_placement_takes_the_model_out(site_job, jobs):
    place_model_on_site(site_job, path=str(jobs / "inbox" / "house.ifc"))
    (jobs / site_job / "00-gis" / "project.json").unlink()
    assert placing.read(jobs / site_job / "00-gis") is None


def test_a_model_with_no_geometry_is_refused(site_job, jobs, tmp_path):
    empty = tmp_path / "empty.ifc"
    empty.write_text("ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\nENDSEC;\nEND-ISO-10303-21;\n", encoding="ascii")
    with pytest.raises(ArchiError):
        place_model_on_site(site_job, path=str(empty))


def test_the_cad_export_carries_the_placed_model(site_job, jobs):
    import trimesh

    place_model_on_site(site_job, path=str(jobs / "inbox" / "house.ifc"))
    result = export_site_model(site_job, formats=["obj", "dxf", "gltf"]).data
    assert result["project"] == "house"
    folder = jobs / site_job / "cad"
    obj = (folder / "site.obj").read_text(encoding="ascii")
    assert "g house" in obj and "usemtl project" in obj
    assert "newmtl project" in (folder / "site.mtl").read_text(encoding="ascii")
    scene = trimesh.load(folder / "site.glb", force="scene")
    assert "project" in scene.geometry
    dxf = (folder / "site.dxf").read_text(encoding="utf-8", errors="replace")
    assert "PROJECT_BUILDING" in dxf  # its own CAD layer, named in the user's language


def test_the_ground_under_the_building_is_flat(site_job, jobs):
    """The pad is the floor of the cut: flat at the building's base, with the terrain around it untouched."""
    from archi.site import cad
    from archi.site.project import read as read_placement
    from archi.site.tools import _load

    place_model_on_site(site_job, path=str(jobs / "inbox" / "house.ifc"))
    _, site = _load(jobs / site_job / "00-gis")
    placed = read_placement(jobs / site_job / "00-gis")
    geo = cad.SiteGeometry(site, project=placed)
    import shapely

    shape = geo.project["shape"]
    centres = geo.terrain_vertices[geo.terrain_faces].mean(axis=1)
    pad = shapely.contains_xy(shape.buffer(-1e-6), centres[:, 0], centres[:, 1])
    assert pad.any(), "the footprint has terrain triangles under it"
    heights = geo.terrain_vertices[geo.terrain_faces[pad]][:, :, 2]
    assert np.allclose(heights, geo.project["base"], atol=1e-6), float(np.ptp(heights))
    around = geo.terrain_vertices[geo.terrain_faces[~pad]][:, :, 2]
    assert np.ptp(around) > 0.5, "the terrain around it keeps its relief"


def test_a_print_of_the_site_says_the_placed_model_is_not_in_it(site_job, jobs):
    from archi.site.tools import build_site

    place_model_on_site(site_job, path=str(jobs / "inbox" / "house.ifc"))
    out = build_site(site_job, scale=1000).data
    assert any("prepare_model" in i for i in out["issues"]), out["issues"]
