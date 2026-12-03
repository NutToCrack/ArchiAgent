"""The Archi viewer (an MCP App): offered to hosts that show apps, hidden from the rest, and its data correct."""

import base64
import json
import os
import sys
import zlib

import anyio
import numpy as np
import trimesh
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from archi_print_prep import viewer

APPS = {"io.modelcontextprotocol/ui": {"mimeTypes": ["text/html;profile=mcp-app"]}}
SHOWN = {"prepare_model", "check_printability", "render_preview", "export_job", "build_site", "make_site_map"}


async def _session(jobs, fn, extensions=None):
    env = {**os.environ, "ARCHI_JOBS_DIR": str(jobs)}
    params = StdioServerParameters(command=sys.executable, args=["-m", "archi_print_prep.server"], env=env)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write, extensions=extensions) as session:
            init = await session.initialize()
            return await fn(session, init)


def _decode(header, data):
    """The compact mesh as the view reads it: positions, faces, a colour per face when there are colours."""
    blob = zlib.decompress(data)
    v, f = header["vertices"], header["faces"]
    pad = -(v * 6) % 4
    assert len(blob) == v * 6 + pad + f * 12 + (f * 3 if header["colors"] else 0)
    faces = np.frombuffer(blob, "<u4", f * 3, v * 6 + pad).reshape(-1, 3)
    assert faces.max() < v and sum(p["faces"][1] for p in header["parts"]) == f
    return faces


async def _chunks(s, tool, args):
    """All chunks of a viewer download, as the view collects them."""
    offset, total, header, data = 0, 1, None, b""
    while offset < total:
        res = await s.call_tool(tool, {**args, "offset": offset})
        assert not res.is_error, res.content[0].text
        sc = res.structured_content
        header = sc.get("header", header)
        total = sc["total"]
        data += base64.b64decode(sc["data"])
        offset = len(data)
    return header, data


def test_the_viewer_with_a_host_that_shows_apps(jobs):
    async def run(s: ClientSession, init):
        tools = {t.name: t for t in (await s.list_tools()).tools}
        assert set(viewer.APP_ONLY) <= set(tools)
        for name in SHOWN:
            assert tools[name].meta["ui"]["resourceUri"] == viewer.VIEWER_URI, name
        for name in viewer.APP_ONLY:
            assert tools[name].meta["ui"]["visibility"] == ["app"], name
        page = (await s.read_resource(viewer.VIEWER_URI)).contents[0]
        assert page.mime_type == "text/html;profile=mcp-app"
        assert "ui/initialize" in page.text and "__ARCHI_" not in page.text and page.text.startswith("<!doctype html>")

        res = await s.call_tool("prepare_model", {"source_path": "inbox/house.ifc", "scale": 200,
                                                  "printer_profile": "creality-k2-0.4"})
        job = res.structured_content["job_id"]
        assert res.meta[viewer.META_KEY]["mesh"]["header"]["view"] == "model"  # the model comes with the result
        check = await s.call_tool("check_printability", {"job_id": job})
        # the view can't always call back (the Claude desktop app routes no view calls), so the coloured model
        # comes with the result, in _meta, which the model never sees
        inline = check.meta[viewer.META_KEY]
        assert inline["jobs_dir"] == str(jobs) and inline["sep"] == os.sep
        header = inline["mesh"]["header"]
        _decode(header, base64.b64decode(inline["mesh"]["data"]))
        assert header["colors"] and len(header["legend"]) == 3
        assert [p["name"] for p in header["parts"]] == [p["name"] for p in res.structured_content["parts"]]
        assert viewer.META_KEY not in json.dumps([c.model_dump() for c in check.content])  # nothing of it in content
        # the same through the view's own tool, for hosts that route its calls
        h2, data = await _chunks(s, "viewer_mesh", {"job_id": job, "colors": "check"})
        assert h2["faces"] == header["faces"]
        _decode(h2, data)
        plates = await s.call_tool("export_job", {"job_id": job})
        ph = plates.meta[viewer.META_KEY]["mesh"]["header"]
        _decode(ph, base64.b64decode(plates.meta[viewer.META_KEY]["mesh"]["data"]))
        assert ph["view"] == "plates" and sum(g.get("kind") == "bed" for g in ph["parts"]) == ph["plates"] >= 1

        heat = check.structured_content["heatmap_path"]
        h, png = await _chunks(s, "viewer_file", {"job_id": job, "path": heat})
        assert png.startswith(b"\x89PNG") and h["mime"] == "image/png"
        # nothing outside the job, nothing but images, and no opening of files it doesn't know
        for args in ({"job_id": job, "path": "inbox/house.ifc"}, {"job_id": job, "path": f"{job}/../inbox/house.ifc"},
                     {"job_id": job, "path": f"{job}/02-prep/manifest.json"}):
            assert (await s.call_tool("viewer_file", args)).is_error, args
        assert (await s.call_tool("viewer_open", {"job_id": job, "path": f"{job}/02-prep/manifest.json"})).is_error

    anyio.run(_session, jobs, run, APPS)


def test_the_viewer_stays_out_of_clients_without_apps(jobs):
    async def run(s: ClientSession, init):
        names = {t.name for t in (await s.list_tools()).tools}
        assert not set(viewer.APP_ONLY) & names
        res = await s.call_tool("viewer_mesh", {"job_id": "x"})
        assert res.is_error and "viewer only" in res.content[0].text
        res = await s.call_tool("prepare_model", {"source_path": "inbox/house.ifc", "scale": 200,
                                                  "printer_profile": "creality-k2-0.4"})
        assert not (res.meta or {}).get(viewer.META_KEY)  # a terminal gets nothing extra

    anyio.run(_session, jobs, run)


def test_map_pages_come_as_images(jobs):
    from fixtures.make_site import write_site

    from archi_print_prep.site import sitemap

    job = "site-synthetic-viewer-00000000"
    write_site(jobs / job)
    out = sitemap.make_site_map(job, paper="A4")
    pay = viewer.payload_for("make_site_map", out.data)
    assert [p["name"] for p in pay["pages"]] == [p["name"] for p in out.data["pages"]]
    img = base64.b64decode(pay["pages"][0]["data"])
    assert pay["pages"][0]["mime"] == "image/webp" and img[:4] == b"RIFF" and img[8:12] == b"WEBP"
    assert viewer.payload_for("fetch_site_data", {}) is None


def test_decimation_keeps_the_shape_and_maps_faces_back():
    sphere = trimesh.creation.icosphere(subdivisions=6, radius=50.0)  # 81,920 faces
    v, f, keep = viewer.decimate(np.asarray(sphere.vertices), np.asarray(sphere.faces), max_faces=5000)
    assert 1000 < len(f) <= 5000 and len(keep) == len(f) and keep.max() < len(sphere.faces)
    r = np.linalg.norm(v, axis=1)
    assert np.abs(r - 50.0).max() < 3.0  # still a 50 mm ball
    small = trimesh.creation.box(extents=[1, 2, 3])
    v2, f2, k2 = viewer.decimate(np.asarray(small.vertices), np.asarray(small.faces), max_faces=5000)
    assert len(f2) == 12 and (k2 == np.arange(12)).all()  # small models pass through untouched
