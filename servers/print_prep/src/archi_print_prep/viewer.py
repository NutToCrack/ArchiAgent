"""The Archi viewer: results shown in the chat, as an MCP App (extension io.modelcontextprotocol/ui).

The tools that build, check, preview, draw or export link to ui://archi/viewer.html. A host that shows MCP Apps
(the Claude desktop app, claude.ai) renders it under the tool call: the 3D model to turn and zoom, coloured by
thickness after a check, the preview images, the map pages and the plates, with buttons that open the files on this
computer. The view loads what it shows through three tools only it can call (visibility "app"); a client that did
not negotiate MCP Apps never sees them. Nothing it loads goes into the model's context.
"""

from __future__ import annotations

import base64
import os
import subprocess
import sys
import threading
import zlib
from collections import OrderedDict
from importlib import resources
from pathlib import Path
from typing import Annotated, Any, Literal

import anyio
import numpy as np
import trimesh
from mcp.server.apps import APP_MIME_TYPE, Apps, client_supports_apps
from mcp.server.mcpserver.resources import FunctionResource
from mcp_types import CallToolResult, TextContent, ToolAnnotations
from pydantic import Field

from . import __version__, i18n, render
from .config import ArchiError, jobs_dir
from .core import CHECK_COLORS
from .i18n import tr
from .jobs import job_dir, prep_dir, read_manifest

VIEWER_URI = "ui://archi/viewer.html"
LINK = {"ui": {"resourceUri": VIEWER_URI}}  # _meta for a tool whose result the viewer shows
APP_ONLY = ("viewer_mesh", "viewer_file", "viewer_open")
MAX_FACES = 150_000  # the model as the viewer gets it: plenty to read a site or a storey, a few MB at most
CHUNK_BYTES = 3 * 2 ** 17  # per call (384 KiB), so no message grows large; a multiple of 3, so base64 joins
READABLE = {".png": "image/png"}
OPENABLE = {".pdf", ".3mf", ".stl", ".png", ".md", ".ifc", ".dxf", ".obj", ".csv", ".txt"}
_CACHE_SIZE = 4

apps = Apps()
_cache: OrderedDict[tuple[Any, ...], tuple[dict[str, Any], bytes]] = OrderedDict()
_lock = threading.Lock()


def viewer_html() -> str:
    """The view, with the version and the language of Archi's files filled in."""
    html = resources.files("archi_print_prep").joinpath("data", "viewer", "viewer.html").read_text(encoding="utf-8")
    return html.replace("__ARCHI_VERSION__", __version__).replace("__ARCHI_LANG__", i18n.current())


apps.add_resource(FunctionResource(
    uri=VIEWER_URI, name="archi_viewer", title="Archi viewer", mime_type=APP_MIME_TYPE, fn=viewer_html,
    description="Archi's results in the chat: the 3D model, checks, previews, map pages, plates",
    meta={"ui": {"prefersBorder": True}}))


# ----------------------------------------------------------------------------- files


def _inside_job(job_id: str, path: str) -> Path:
    """A file of this job, from a path as tool results give it (relative to the jobs folder)."""
    base = job_dir(job_id).resolve()
    p = (jobs_dir() / path).resolve()
    if p != base and base not in p.parents:
        raise ArchiError(f"{path} is not a file of job {job_id}.")
    if not p.exists():
        raise ArchiError(f"{path} does not exist (any more). Run the tool that made it again.")
    return p


def read_chunk(job_id: str, path: str, offset: int = 0) -> dict[str, Any]:
    p = _inside_job(job_id, path)
    mime = READABLE.get(p.suffix.lower())
    if mime is None or not p.is_file():
        raise ArchiError(f"The viewer shows only {', '.join(READABLE)} files, not {p.name}.")
    data = p.read_bytes()
    return _chunk(data, offset, {"mime": mime, "name": p.name})


def open_path(job_id: str, path: str, reveal: bool = False) -> dict[str, Any]:
    """Open a job file in its usual program on this computer, or show it in its folder."""
    p = _inside_job(job_id, path)
    if not reveal and (not p.is_file() or p.suffix.lower() not in OPENABLE):
        raise ArchiError(f"The viewer doesn't open {p.name}; use reveal to show it in its folder.")
    if sys.platform == "win32":
        if reveal:
            subprocess.Popen(["explorer", f"/select,{p}"] if p.is_file() else ["explorer", str(p)])  # noqa: S603,S607
        else:
            os.startfile(str(p))  # noqa: S606 - the user asked for this file, inside their jobs folder
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(p)] if reveal else ["open", str(p)])  # noqa: S603,S607
    else:
        subprocess.Popen(["xdg-open", str(p.parent if reveal and p.is_file() else p)])  # noqa: S603,S607
    return {"opened": str(p), "reveal": reveal}


def _chunk(data: bytes, offset: int, header: dict[str, Any] | None) -> dict[str, Any]:
    if not 0 <= offset <= len(data):
        raise ArchiError(f"offset {offset} is outside the {len(data)} bytes.")
    part = data[offset:offset + CHUNK_BYTES]
    out: dict[str, Any] = {"total": len(data), "offset": offset, "data": base64.b64encode(part).decode("ascii")}
    if offset == 0 and header is not None:
        out["header"] = header
    return out


# ----------------------------------------------------------------------------- the model


def decimate(vertices: np.ndarray, faces: np.ndarray, max_faces: int = MAX_FACES
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fewer triangles for the viewer: merge the vertices in each cell of a grid, grown until few enough faces
    survive. Returns vertices, faces and, for each face kept, its index in the input (so its colour carries over).
    Walls stay where they were to within a cell; only detail smaller than a cell goes."""
    keep = np.arange(len(faces))
    if len(faces) <= max_faces:
        return vertices, faces, keep
    lo = vertices.min(axis=0)
    tri = vertices[faces]
    area = float(np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum() / 2)
    cell = max(np.sqrt(area / max_faces) * 0.1, 1e-3)
    for _ in range(60):
        key = np.floor((vertices - lo) / cell).astype(np.int64)
        _, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.ravel()
        f = inv[faces]
        ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
        if ok.sum() <= max_faces:
            break
        cell *= 1.15
    n = int(inv.max()) + 1
    pos = np.zeros((n, 3))
    np.add.at(pos, inv, vertices)
    pos /= np.bincount(inv, minlength=n)[:, None]
    keep = np.nonzero(ok)[0]
    return pos, f[keep], keep


def _load(job_id: str) -> tuple[dict[str, Any], list[tuple[dict[str, Any], trimesh.Trimesh]]]:
    """The parts as check_printability loads them (same faces, same order), so check colours line up."""
    manifest = read_manifest(job_id)
    out = prep_dir(job_id)
    parts = [(p, trimesh.load_mesh(out / p["file"], process=True)) for p in manifest["parts"]]
    if not parts:
        raise ArchiError(f"Job {job_id} has no part files.")
    return manifest, parts


def encode_model(job_id: str, colors: str = "model") -> tuple[dict[str, Any], bytes]:
    """The job's parts in place, fewer triangles, as one compressed buffer: uint16 positions (quantised to the
    bounds), uint32 faces, and with colors="check" one RGB byte triple per face from the last check."""
    manifest, parts = _load(job_id)
    prep = prep_dir(job_id)
    saved = None
    if colors == "check":
        path = prep / "previews" / CHECK_COLORS
        if not path.is_file():
            raise ArchiError(f"Job {job_id} has no check yet. Run check_printability first.")
        saved = np.load(path)
    verts, faces, cols, part_of, info = [], [], [], [], []
    offset = 0
    for i, (p, mesh) in enumerate(parts):
        v = np.asarray(mesh.vertices, dtype=float) + [0.0, 0.0, float(p.get("z_offset_mm", 0.0))]
        verts.append(v)
        faces.append(np.asarray(mesh.faces) + offset)
        offset += len(v)
        part_of.append(np.full(len(mesh.faces), i))
        if saved is not None:
            c = saved[p["name"]] if p["name"] in saved.files else None
            if c is None or len(c) != len(mesh.faces):
                raise ArchiError(f"The check of job {job_id} is older than its parts. Run check_printability again.")
            cols.append(c)
        info.append({"name": p["name"], "size_mm": p.get("size_mm"), "fits_bed": p.get("fits_bed")})
    v, f = np.vstack(verts), np.vstack(faces)
    total = len(f)
    v, f, keep = decimate(v, f)
    owner = np.concatenate(part_of)[keep]
    order = np.argsort(owner, kind="stable")  # faces grouped by part, as the header's ranges say
    f, keep, owner = f[order], keep[order], owner[order]
    starts = np.searchsorted(owner, np.arange(len(parts)))
    counts = np.bincount(owner, minlength=len(parts))
    for k, rec in enumerate(info):
        rec["faces"] = [int(starts[k]), int(counts[k])]
    lo, hi = v.min(axis=0), v.max(axis=0)
    q = np.round((v - lo) / np.maximum(hi - lo, 1e-9) * 65535).astype("<u2")
    blob = q.tobytes()
    blob += b"\0" * (-len(blob) % 4)
    blob += f.astype("<u4").tobytes()
    if saved is not None:
        blob += np.concatenate(cols)[keep].astype(np.uint8).tobytes()
    header = {
        "format": 1, "compression": "deflate", "vertices": int(len(v)), "faces": int(len(f)),
        "faces_total": int(total), "bounds": [lo.round(4).tolist(), hi.round(4).tolist()], "parts": info,
        "colors": saved is not None, "scale": manifest.get("scale"), "kind": manifest.get("kind", "building"),
        "bed_mm": manifest.get("printer_profile", {}).get("bed_mm"),
    }
    if saved is not None:
        prof = manifest["printer_profile"]
        header["legend"] = [{"rgb": list(render.CRITICAL), "label": tr("map.under", mm=float(prof["min_wall_mm"]))},
                            {"rgb": list(render.WARNING), "label": tr("map.under", mm=float(prof["target_wall_mm"]))},
                            {"rgb": list(render.GAP), "label": tr("map.gap", mm=float(prof["min_gap_mm"]))}]
    return header, zlib.compress(blob, 6)


def model_chunk(job_id: str, colors: str = "model", offset: int = 0) -> dict[str, Any]:
    prep = prep_dir(job_id)
    stamp = tuple(sorted((f.name, f.stat().st_mtime_ns) for f in prep.glob("*.stl")))
    if colors == "check":
        c = prep / "previews" / CHECK_COLORS
        stamp += ((c.name, c.stat().st_mtime_ns),) if c.is_file() else ()
    key = (str(jobs_dir()), job_id, colors, stamp)
    with _lock:
        hit = _cache.get(key)
        if hit is None:
            hit = encode_model(job_id, colors)
            _cache[key] = hit
            while len(_cache) > _CACHE_SIZE:
                _cache.popitem(last=False)
        else:
            _cache.move_to_end(key)
    header, data = hit
    return _chunk(data, offset, header)


# ----------------------------------------------------------------------------- tools only the view can call


VIEW_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
OPENS = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=False, open_world_hint=False)
JobId = Annotated[str, Field(description="Job id from the tool result the viewer shows")]


async def _answer(fn: Any, *args: Any) -> CallToolResult:
    try:
        data = await anyio.to_thread.run_sync(fn, *args)
    except ArchiError as exc:
        return CallToolResult(content=[TextContent(type="text", text=str(exc))], is_error=True)
    note = f"{data.get('offset', 0)} of {data['total']} bytes" if "total" in data else "done"
    return CallToolResult(content=[TextContent(type="text", text=note)], structured_content=data)


@apps.tool(resource_uri=VIEWER_URI, visibility=["app"], name="viewer_mesh", title="Viewer: model",
           annotations=VIEW_ONLY,
           description="For the Archi viewer only: the job's parts as a compact mesh, in chunks.")
async def viewer_mesh(job_id: JobId, colors: Literal["model", "check"] = "model", offset: int = 0) -> CallToolResult:
    return await _answer(model_chunk, job_id, colors, offset)


@apps.tool(resource_uri=VIEWER_URI, visibility=["app"], name="viewer_file", title="Viewer: image",
           annotations=VIEW_ONLY, description="For the Archi viewer only: a PNG of the job, in chunks.")
async def viewer_file(job_id: JobId, path: str, offset: int = 0) -> CallToolResult:
    return await _answer(read_chunk, job_id, path, offset)


@apps.tool(resource_uri=VIEWER_URI, visibility=["app"], name="viewer_open", title="Viewer: open a file",
           annotations=OPENS,
           description="For the Archi viewer only: open a job file in its program, or show it in its folder.")
async def viewer_open(job_id: JobId, path: str, reveal: bool = False) -> CallToolResult:
    return await _answer(open_path, job_id, path, reveal)


async def hide_app_tools(ctx: Any, call_next: Any) -> Any:
    """Server middleware: a client that did not negotiate MCP Apps (a terminal, an older host) neither sees nor
    calls the viewer's own tools; hosts that did hide them from the model themselves (visibility "app")."""
    if ctx.method == "tools/list":
        result = await call_next(ctx)
        if not client_supports_apps(ctx):
            if isinstance(result, dict) and isinstance(result.get("tools"), list):  # serialised by now
                result = {**result, "tools": [t for t in result["tools"] if t.get("name") not in APP_ONLY]}
            elif hasattr(result, "tools"):
                result.tools = [t for t in result.tools if t.name not in APP_ONLY]
        return result
    if ctx.method == "tools/call" and isinstance(ctx.params, dict) and ctx.params.get("name") in APP_ONLY \
            and not client_supports_apps(ctx):
        return CallToolResult(content=[TextContent(type="text", text="This tool is for the Archi viewer only.")],
                              is_error=True)
    return await call_next(ctx)
