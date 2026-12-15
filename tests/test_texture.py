"""The orthophoto as a texture in the OBJ (and the 3dm): texture coordinates that put the photo's corners on the
area's corners, and a material that names the image."""

from __future__ import annotations

import json
import re

import pytest
from PIL import Image

from archi_print_prep.config import ArchiError
from archi_print_prep.site.tools import export_site_model
from fixtures.make_site import write_site

WIDTH, HEIGHT = 1200, 1200


@pytest.fixture(scope="module")
def textured(jobs):
    job = "site-synthetic-texture-0000"
    gis = write_site(jobs / job)
    bbox = json.loads((gis / "site.json").read_text(encoding="utf-8"))["bbox"]
    Image.new("RGB", (WIDTH, HEIGHT), (120, 130, 110)).save(gis / "orthophoto.jpg")
    (gis / "orthophoto.json").write_text(json.dumps({
        "file": "orthophoto.jpg", "bbox": bbox, "pixel_m": (bbox[2] - bbox[0]) / WIDTH, "size_px": [WIDTH, HEIGHT],
        "year": 2025, "sheet": "N-34-test", "native_pixel_m": 0.1}), encoding="utf-8")
    return job, bbox


def test_obj_has_texture_coordinates_that_match_the_area(textured, jobs):
    job, bbox = textured
    result = export_site_model(job, formats=["obj"], texture=True).data
    folder = jobs / job / "cad"
    assert (folder / "orthophoto.jpg").is_file() and any(p.endswith("orthophoto.jpg") for p in result["paths"])
    assert "map_Kd orthophoto.jpg" in (folder / "site.mtl").read_text(encoding="ascii")
    lines = (folder / "site.obj").read_text(encoding="ascii").splitlines()
    vt = [tuple(map(float, x.split()[1:])) for x in lines if x.startswith("vt ")]
    assert vt and any(x.startswith("usemtl ortho") for x in lines)
    first = next(i for i, x in enumerate(lines) if x.startswith("g terrain"))
    verts = []
    for x in lines[first:]:
        if x.startswith("g ") and not x.startswith("g terrain"):
            break
        if x.startswith("v "):
            verts.append(tuple(map(float, x.split()[1:])))
    faces = [re.findall(r"(\d+)/(\d+)", x) for x in lines[first:] if x.startswith("f ")][:200]
    e0, n0, e1, n1 = bbox
    cx, cy = result["origin"]  # the frame's origin: the area centre in EPSG:2180, local x = E - origin
    assert faces and len(vt) >= len(verts)
    start = len([x for x in lines[:first] if x.startswith("v ")])
    checked = 0
    for face in faces:
        for v, t in face:
            x, y, _ = verts[int(v) - 1 - start]
            u, w = vt[int(t) - 1]
            assert abs(u - (x + cx - e0) / (e1 - e0)) * WIDTH < 1.0  # within a pixel
            assert abs(w - (y + cy - n0) / (n1 - n0)) * HEIGHT < 1.0
            checked += 1
    assert checked > 50
    # the corners of the terrain are the corners of the photo
    us = [t[0] for t in vt]
    assert min(us) == pytest.approx(0.0, abs=1.0 / WIDTH) and max(us) == pytest.approx(1.0, abs=1.0 / WIDTH)


def test_no_texture_unless_asked(textured, jobs):
    job, _ = textured
    export_site_model(job, formats=["obj"])
    folder = jobs / job / "cad"
    assert "vt " not in (folder / "site.obj").read_text(encoding="ascii")
    assert "map_Kd" not in (folder / "site.mtl").read_text(encoding="ascii")


def test_texture_needs_the_photo(jobs):
    gis = write_site(jobs / "site-synthetic-notexture-0000")
    assert gis.is_dir()
    with pytest.raises(ArchiError, match="orthophoto"):
        export_site_model("site-synthetic-notexture-0000", formats=["obj"], texture=True)


def test_3dm_gets_the_photo_as_a_material(textured, jobs):
    rh = pytest.importorskip("rhino3dm")
    job, _ = textured
    export_site_model(job, formats=["3dm"], texture=True)
    f = rh.File3dm.Read(str(jobs / job / "cad" / "site.3dm"))
    terrain = next(o for o in f.Objects if o.Attributes.Name == "terrain")
    assert terrain.Geometry.TextureCoordinates.Count == terrain.Geometry.Vertices.Count
    assert len(f.Materials) == 1
