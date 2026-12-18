"""The glTF export (site.glb): one object per layer, Y up as every viewer expects, and the orthophoto baked in."""

from __future__ import annotations

import json

import numpy as np
import pytest
import trimesh
from PIL import Image

from archi.site.tools import export_site_model
from fixtures.make_site import write_site

WIDTH = HEIGHT = 600


@pytest.fixture(scope="module")
def glb(jobs):
    job = "site-synthetic-gltf-0000"
    write_site(jobs / job)
    export_site_model(job, formats=["gltf"])
    return trimesh.load(jobs / job / "cad" / "site.glb", force="scene")


def test_the_default_export_writes_a_glb(jobs):
    job = "site-synthetic-gltf-default-0000"
    write_site(jobs / job)
    result = export_site_model(job).data
    assert (jobs / job / "cad" / "site.glb").is_file()
    assert any(p.endswith("site.glb") for p in result["paths"])
    # README and export.json list it, so the architect knows which file is which
    assert "site.glb" in json.loads((jobs / job / "cad" / "export.json").read_text(encoding="utf-8"))["files"]
    assert "site.glb" in (jobs / job / "cad" / "README.txt").read_text(encoding="utf-8")


def test_one_object_per_layer(glb):
    names = set(glb.geometry)
    assert "terrain" in names and "buildings" in names
    assert "plot" in names, "the plot boundary is a layer of its own"
    # a city block is one object per layer here, not one per building: that is what the IFC is for
    assert len(names) < 30


def test_y_is_up(glb):
    """glTF's convention is +Y up and every viewer applies it, so the site has to arrive turned."""
    terrain = glb.geometry["terrain"].copy()
    terrain.apply_transform(glb.graph.get("terrain")[0])
    size = terrain.extents
    assert size[1] < size[0] / 5 and size[1] < size[2] / 5, f"height should be the Y extent, got {size}"


def test_metres_and_the_local_origin(glb, jobs):
    """Coordinates stay in metres around the local origin, as in the other formats."""
    bounds = glb.bounds
    assert np.all(np.abs(bounds) < 500), bounds


def test_the_orthophoto_is_baked_in(jobs):
    job = "site-synthetic-gltf-texture-0000"
    gis = write_site(jobs / job)
    bbox = json.loads((gis / "site.json").read_text(encoding="utf-8"))["bbox"]
    Image.new("RGB", (WIDTH, HEIGHT), (120, 130, 110)).save(gis / "orthophoto.jpg")
    (gis / "orthophoto.json").write_text(json.dumps({
        "file": "orthophoto.jpg", "bbox": bbox, "pixel_m": (bbox[2] - bbox[0]) / WIDTH, "size_px": [WIDTH, HEIGHT],
        "year": 2025, "sheet": "N-34-test", "native_pixel_m": 0.1}), encoding="utf-8")
    export_site_model(job, formats=["gltf"], texture=True)
    scene = trimesh.load(jobs / job / "cad" / "site.glb", force="scene")
    terrain = scene.geometry["terrain"]
    assert terrain.visual.uv is not None and len(terrain.visual.uv) == len(terrain.vertices)
    assert terrain.visual.material.baseColorTexture is not None, "the photo travels inside the glb"
    # the glb carries the image itself, so no file has to travel with it
    assert not (jobs / job / "cad" / "orthophoto.jpg").is_file()
