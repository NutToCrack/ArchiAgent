"""The asset library: real sizes, recorded provenance, and instances on a site that cost one line each."""

from __future__ import annotations

import json

import numpy as np
import pytest
import trimesh

from archi.config import ArchiError


@pytest.fixture
def library(jobs):
    """A clean library inside the test jobs folder."""
    import shutil

    from archi import assets

    folder = jobs / "assets"
    shutil.rmtree(folder, ignore_errors=True)
    assets.catalogue.__module__  # keep the import used
    return folder


def _write_box(path, size=(1.8, 4.3, 1.4), units_scale=1.0, up="z"):
    box = trimesh.creation.box(extents=[v * units_scale for v in size])
    if up == "y":
        box.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1.0, 0.0, 0.0]))
    box.export(path)
    return path


def test_an_asset_keeps_its_real_size(jobs, library):
    from archi import assets

    meta = assets.add(_write_box(jobs / "inbox" / "car.obj"), "cars", name="Small car", licence="CC0")
    assert meta["category"] == "cars" and meta["id"] == "small-car"
    assert meta["size_m"] == [1.8, 4.3, 1.4] and meta["licence"] == "CC0"
    assert meta["print_ready"] is True and meta["triangles"] == 12
    assert (jobs / "assets" / "cars" / "small-car" / "asset.json").is_file()
    assert (jobs / "assets" / "cars" / "small-car" / "asset.obj").is_file()


def test_units_and_an_up_axis_are_converted_and_recorded(jobs, library):
    from archi import assets

    mm = assets.add(_write_box(jobs / "inbox" / "bench-mm.obj", size=(0.5, 1.6, 0.9), units_scale=1000),
                    "street_furniture", name="Bench mm", units="mm")
    assert mm["size_m"] == [0.5, 1.6, 0.9] and mm["scaled_from"] == "mm"
    y_up = assets.add(_write_box(jobs / "inbox" / "tree-y.obj", size=(3.0, 3.0, 8.0), up="y"),
                      "trees", name="Tree y up", up="y")
    assert y_up["size_m"] == [3.0, 3.0, 8.0] and y_up["turned_from"] == "y"


def test_a_size_that_is_not_a_real_size_is_refused(jobs, library):
    from archi import assets

    with pytest.raises(ArchiError, match="units"):
        assets.add(_write_box(jobs / "inbox" / "huge.obj", size=(1.8, 4.3, 1.4), units_scale=1000), "cars",
                   name="Car in mm with no units")


def test_the_catalogue_reports_what_it_holds(jobs, library):
    from archi import assets

    assets.add(_write_box(jobs / "inbox" / "a.obj"), "cars", name="A", licence="CC0")
    assets.add(_write_box(jobs / "inbox" / "b.obj", size=(0.6, 0.6, 1.8)), "people", name="B")
    cat = assets.catalogue()
    assert {a["id"] for a in cat} == {"a", "b"}
    assert all("size_m" in a and "category" in a for a in cat)
    assert assets.get("a")["name"] == "A"
    with pytest.raises(ArchiError, match="No asset"):
        assets.get("missing")


def test_the_tool_says_when_a_licence_is_missing(jobs, library):
    from archi.assets import add_asset

    out = add_asset(str(jobs / "inbox" / "c.obj"), "cars", name="C") if _write_box(jobs / "inbox" / "c.obj") else None
    assert any("licence" in i for i in out.data["issues"])
    assert "1.8" in out.summary and "cars" in out.summary


def test_assets_are_placed_as_lines_not_copies(jobs, library):
    from archi import assets
    from archi.site.tools import place_assets, read_assets
    from fixtures.make_site import E0, N0, write_site

    job = "site-synthetic-assets-0000"
    write_site(jobs / job)
    assets.add(_write_box(jobs / "inbox" / "car.obj"), "cars", name="Car", licence="CC0")
    out = place_assets(job, "car", at=[[E0 + 5, N0 + 5], [E0 - 5, N0 - 5]], rotation=30).data
    assert out["placed"] == 2 and out["total"] == 2
    stored = read_assets(jobs / job / "00-gis")
    assert len(stored) == 2 and stored[0]["asset"] == "car" and stored[0]["rotation"] == 30
    # the geometry stays in the library
    assert not (jobs / job / "00-gis" / "car.obj").exists()
    again = place_assets(job, "car", at=[[E0, N0]]).data
    assert again["total"] == 3
    assert place_assets(job, "car", at=[[E0, N0]], replace=True).data["total"] == 1


def test_points_outside_the_area_are_left_out(jobs, library):
    from archi import assets
    from archi.site.tools import place_assets
    from fixtures.make_site import E0, N0, write_site

    job = "site-synthetic-assets-outside-0000"
    write_site(jobs / job)
    assets.add(_write_box(jobs / "inbox" / "car.obj"), "cars", name="Car")
    out = place_assets(job, "car", at=[[E0, N0], [E0 + 5000, N0]]).data
    assert out["placed"] == 1 and any("outside" in i for i in out["issues"])
    with pytest.raises(ArchiError, match="outside"):
        place_assets(job, "car", at=[[E0 + 5000, N0]])


def test_placed_assets_stand_on_the_ground_in_the_export(jobs, library):
    from archi import assets
    from archi.site.tools import export_site_model, place_assets
    from fixtures.make_site import E0, N0, write_site

    job = "site-synthetic-assets-export-0000"
    write_site(jobs / job)
    assets.add(_write_box(jobs / "inbox" / "car.obj"), "cars", name="Car", licence="CC0")
    place_assets(job, "car", at=[[E0 + 5, N0 + 5]])
    result = export_site_model(job, formats=["obj", "dxf", "gltf"]).data
    assert result["assets"] == 1
    obj = (jobs / job / "cad" / "site.obj").read_text(encoding="ascii")
    assert "g cars-car-1" in obj and "usemtl assets" in obj
    assert "ASSETS" in (jobs / job / "cad" / "site.dxf").read_text(encoding="utf-8", errors="replace")
    scene = trimesh.load(jobs / job / "cad" / "site.glb", force="scene")
    assert "assets" in scene.geometry
    meta = json.loads((jobs / job / "00-gis" / "assets.json").read_text(encoding="utf-8"))
    assert meta["instances"][0]["at"] == [E0 + 5, N0 + 5]


def test_a_printable_asset_reaches_the_print_model(jobs, library):
    from archi import assets
    from archi.site.tools import build_site, place_assets
    from fixtures.make_site import E0, N0, write_site

    job = "site-synthetic-assets-print-0000"
    write_site(jobs / job)
    assets.add(_write_box(jobs / "inbox" / "car.obj"), "cars", name="Car", licence="CC0")
    place_assets(job, "car", at=[[E0 + 2, N0 - 25]])
    plain = build_site(job, 200, "creality-k2-0.4", terrain="flat", trees=False, assets=False).data
    with_asset = build_site(job, 200, "creality-k2-0.4", terrain="flat", trees=False).data
    assert with_asset["assets"] == 1 and plain["assets"] == 0
    # the car adds volume to the solid and nothing else changed
    assert with_asset["parts"][0]["size_mm"] == plain["parts"][0]["size_mm"]


def test_an_asset_too_small_to_print_is_left_out_with_a_reason(jobs, library):
    from archi import assets
    from archi.site.tools import build_site, place_assets
    from fixtures.make_site import E0, N0, write_site

    job = "site-synthetic-assets-small-0000"
    write_site(jobs / job)
    assets.add(_write_box(jobs / "inbox" / "car.obj"), "cars", name="Car", licence="CC0")
    place_assets(job, "car", at=[[E0 + 2, N0 - 25]])
    data = build_site(job, 5000, "creality-k2-0.4", terrain="flat", trees=False).data
    assert data["assets"] == 0
    assert any("Car" in i for i in data["issues"])
