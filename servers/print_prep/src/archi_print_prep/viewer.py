"""The Archi viewer: results shown in the chat, as an MCP App (extension io.modelcontextprotocol/ui).

The tools that build, check, preview, draw or export link to ui://archi/viewer.html. A host that shows MCP Apps
(the Claude desktop app, claude.ai) renders it under the tool call: the 3D model to turn and zoom, coloured by
thickness after a check, the preview images, the map pages and the plates on the bed.

What the view shows travels with the tool result, in its _meta under META_KEY: a compact mesh (fewer triangles,
quantised, compressed) or downscaled page images. _meta never reaches the model, and it is added only for clients
that negotiated MCP Apps, so a terminal gets nothing extra. The Claude desktop app runs Claude Code with no route
for a view's own tool calls and lets it read only the ui:// page itself, so the view cannot fetch anything later.
Where a host does route them, the view's buttons open files through viewer_open (visibility "app"); elsewhere they
offer the path to copy. viewer_mesh and viewer_file serve the same data for hosts that route calls.
"""

from __future__ import annotations

import base64
import io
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
from PIL import Image
from pydantic import Field

from . import __version__, i18n, render
from .config import ArchiError, jobs_dir
from .core import CHECK_COLORS
from .i18n import tr
from .jobs import job_dir, prep_dir, read_manifest

VIEWER_URI = "ui://archi/viewer.html"
LINK = {"ui": {"resourceUri": VIEWER_URI}}  # _meta for a tool whose result the viewer shows
META_KEY = "archi/viewer"  # the result's _meta key the view reads (hosts strip com.anthropic/ keys only)
APP_ONLY = ("viewer_mesh", "viewer_file", "viewer_open")
MAX_FACES = 80_000  # the model as the viewer gets it: enough to read a site or a storey, about 1 MB compressed
MAX_STL_BYTES = 400 * 2 ** 20  # bigger jobs (dozens of tiles) skip the 3D view rather than slow every call
PAGE_PX = 1600  # map pages as the viewer shows them; the PDF keeps full resolution
CHUNK_BYTES = 3 * 2 ** 17  # per call (384 KiB) for viewer_mesh/viewer_file; a multiple of 3, so base64 joins
READABLE = {".png": "image/png"}
OPENABLE = {".pdf", ".3mf", ".stl", ".png", ".md", ".ifc", ".dxf", ".obj", ".csv", ".txt"}
PLATE_GAP_MM = 30.0
BED_RGB = (176, 190, 205)
_CACHE_SIZE = 32

apps = Apps()
_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
_lock = threading.Lock()


def viewer_html() -> str:
    """The view, with the version and the language of Archi's files filled in."""
    html = resources.files("archi_print_prep").joinpath("data", "viewer", "viewer.html").read_text(encoding="utf-8")
    return html.replace("__ARCHI_VERSION__", __version__).replace("__ARCHI_LANG__", i18n.current())


apps.add_resource(FunctionResource(
    uri=VIEWER_URI, name="archi_viewer", title="Archi viewer", mime_type=APP_MIME_TYPE, fn=viewer_html,
    description="Archi's results in the chat: the 3D model, checks, previews, map pages, plates",
    meta={"ui": {"prefersBorder": True, "permissions": {"clipboardWrite": {}}}}))


def _cached(key: tuple[Any, ...], make: Any) -> Any:
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    value = make()
    with _lock:
        _cache[key] = value
        while len(_cache) > _CACHE_SIZE:
            _cache.popitem(last=False)
    return value


# ----------------------------------------------------------------------------- fewer triangles


def decimate(vertices: np.ndarray, faces: np.ndarray, max_faces: int = MAX_FACES
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fewer triangles for the viewer: merge the vertices in each cell of a grid, the finest grid that leaves few
    enough faces. Returns vertices, faces and, for each face kept, its index in the input (so its colour carries
    over). Walls stay where they were to within a cell; only detail smaller than a cell goes."""
    if len(faces) <= max_faces:
        return vertices, faces, np.arange(len(faces))
    lo = vertices.min(axis=0)
    span = np.maximum(vertices.max(axis=0) - lo, 1e-9)

    def collapse(cell: float) -> tuple[np.ndarray, np.ndarray]:
        k = np.floor((vertices - lo) / cell).astype(np.int64)
        n = np.floor(span / cell).astype(np.int64) + 1
        key = (k[:, 0] * n[1] + k[:, 1]) * n[2] + k[:, 2]
        _, inv = np.unique(key, return_inverse=True)
        f = inv.ravel()[faces]
        ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
        return inv.ravel(), ok

    tri = vertices[faces]
    area = float(np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum() / 2)
    small, big = 1e-4, max(float(span.max()), 1e-3)
    guess = min(max(np.sqrt(area / max_faces) * 0.3, small * 2), big / 2)
    best = None
    lo_c, hi_c = small, big  # too fine (too many faces) .. coarse enough
    cell = guess
    for _ in range(14):  # bisection on a log scale: the finest cell that fits the budget
        inv, ok = collapse(cell)
        if ok.sum() <= max_faces:
            best, hi_c = (cell, inv, ok), cell
        else:
            lo_c = cell
        if best is not None and hi_c / lo_c < 1.08:
            break
        cell = np.sqrt(lo_c * hi_c) if best is not None else min(cell * 2, big)
    if best is None:
        best = (big, *collapse(big))
    _, inv, ok = best
    n = int(inv.max()) + 1
    pos = np.zeros((n, 3))
    np.add.at(pos, inv, vertices)
    pos /= np.bincount(inv, minlength=n)[:, None]
    keep = np.nonzero(ok)[0]
    return pos, inv[faces[keep]], keep


# ----------------------------------------------------------------------------- the model


def _load_part(path: Path, budget: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """A part as check_printability loads it (same faces, same order, so check colours line up), with fewer
    triangles. Cached by file and time, so a check right after a build reuses the build's work."""
    st = path.stat()

    def make() -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        mesh = trimesh.load_mesh(path, process=True)
        v, f, keep = decimate(np.asarray(mesh.vertices, dtype=float), np.asarray(mesh.faces), budget)
        return v, f, keep, len(mesh.faces)

    return _cached(("part", str(path), st.st_mtime_ns, st.st_size, budget), make)


def _budgets(paths: list[Path]) -> list[int]:
    sizes = [max(p.stat().st_size, 1) for p in paths]  # binary STL: 50 bytes a face
    total = sum(sizes)
    return [max(2_000, int(MAX_FACES * s / total)) for s in sizes]


def _encode(groups: list[dict[str, Any]], header: dict[str, Any]) -> tuple[dict[str, Any], bytes]:
    """groups: dicts with name, vertices, faces, optional colors (RGB bytes per face) and rgb (a plain colour).
    One buffer: uint16 positions quantised to the bounds, uint32 faces, then RGB bytes per face when any group
    has colours; compressed with zlib ("deflate" for the browser's DecompressionStream)."""
    verts, faces, cols, info, offset, start = [], [], [], [], 0, 0
    any_colors = any(g.get("colors") is not None for g in groups)
    for g in groups:
        v, f = np.asarray(g["vertices"], dtype=float), np.asarray(g["faces"], dtype=np.int64)
        verts.append(v)
        faces.append(f + offset)
        offset += len(v)
        if any_colors:
            c = g.get("colors")
            cols.append(c if c is not None else np.tile(np.array(g.get("rgb", (236, 234, 227)), np.uint8), (len(f), 1)))
        rec = {k: g[k] for k in ("name", "size_mm", "fits_bed", "rgb", "kind") if g.get(k) is not None}
        rec["faces"] = [start, len(f)]
        start += len(f)
        info.append(rec)
    v, f = np.vstack(verts), np.vstack(faces)
    lo, hi = v.min(axis=0), v.max(axis=0)
    q = np.round((v - lo) / np.maximum(hi - lo, 1e-9) * 65535).astype("<u2")
    blob = q.tobytes()
    blob += b"\0" * (-len(blob) % 4)
    blob += f.astype("<u4").tobytes()
    if any_colors:
        blob += np.vstack(cols).astype(np.uint8).tobytes()
    head = {"format": 1, "compression": "deflate", "vertices": int(len(v)), "faces": int(len(f)),
            "bounds": [lo.round(4).tolist(), hi.round(4).tolist()], "parts": info, "colors": any_colors, **header}
    return head, zlib.compress(blob, 6)


def _check_colors(prep: Path) -> Any:
    path = prep / "previews" / CHECK_COLORS
    if not path.is_file():
        raise ArchiError("This job has no check yet. Run check_printability first.")
    return np.load(path)


def encode_model(job_id: str, colors: str = "model") -> tuple[dict[str, Any], bytes]:
    """The job's parts in place (storeys at their heights, tiles side by side), fewer triangles. With
    colors="check", each face in the colour of the last check; with colors="plates", the plates as exported,
    side by side, each on its bed."""
    manifest = read_manifest(job_id)
    prep = prep_dir(job_id)
    if not manifest.get("parts"):
        raise ArchiError(f"Job {job_id} has no part files.")
    paths = [prep / p["file"] for p in manifest["parts"]]
    if sum(p.stat().st_size for p in paths) > MAX_STL_BYTES:
        raise ArchiError("The model is too big to show in the chat; open the STL files instead.")
    loaded = {p["name"]: _load_part(path, b) for p, path, b in zip(manifest["parts"], paths, _budgets(paths))}
    prof = manifest.get("printer_profile", {})
    header: dict[str, Any] = {"scale": manifest.get("scale"), "kind": manifest.get("kind", "building"),
                              "bed_mm": prof.get("bed_mm"), "view": colors,
                              "faces_total": int(sum(x[3] for x in loaded.values()))}
    groups = []
    if colors == "plates":
        bed = prof.get("bed_mm") or [220, 220, 250]
        parts = {p["name"]: p for p in manifest["parts"]}
        plates = manifest.get("plates") or []
        if not plates or not all("placements" in pl for pl in plates):
            raise ArchiError(f"Job {job_id} has no plate layout yet. Run export_job first.")
        for k, plate in enumerate(plates):
            dx = k * (bed[0] + PLATE_GAP_MM)
            slab = trimesh.creation.box(extents=[bed[0], bed[1], 0.6])
            slab.apply_translation([dx + bed[0] / 2, bed[1] / 2, -0.3])
            groups.append({"name": tr("view.plate", n=plate["index"]), "vertices": slab.vertices, "faces": slab.faces,
                           "rgb": BED_RGB, "kind": "bed"})
            for pl in plate["placements"]:
                p, (v, f, _, _) = parts[pl["part"]], loaded[pl["part"]]
                v = v.copy()
                if p.get("bed_rotation_deg"):
                    a = np.radians(-p["bed_rotation_deg"])
                    v[:, :2] = v[:, :2] @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
                v -= v.min(axis=0)
                if pl["rotated"]:
                    v[:, :2] = np.column_stack([-v[:, 1], v[:, 0]])
                    v -= v.min(axis=0)
                v += [dx + pl["x"], pl["y"], 0.0]
                groups.append({"name": pl["part"], "vertices": v, "faces": f, "size_mm": p.get("size_mm"),
                               "fits_bed": p.get("fits_bed")})
        header["plates"] = len(plates)
        return _encode(groups, header)
    saved = _check_colors(prep) if colors == "check" else None
    for p in manifest["parts"]:
        v, f, keep, n = loaded[p["name"]]
        g = {"name": p["name"], "vertices": v + [0.0, 0.0, float(p.get("z_offset_mm", 0.0))], "faces": f,
             "size_mm": p.get("size_mm"), "fits_bed": p.get("fits_bed")}
        if saved is not None:
            c = saved[p["name"]] if p["name"] in saved.files else None
            if c is None or len(c) != n:
                raise ArchiError(f"The check of job {job_id} is older than its parts. Run check_printability again.")
            g["colors"] = c[keep]
        groups.append(g)
    if saved is not None:
        header["legend"] = [{"rgb": list(render.CRITICAL), "label": tr("map.under", mm=float(prof["min_wall_mm"]))},
                            {"rgb": list(render.WARNING), "label": tr("map.under", mm=float(prof["target_wall_mm"]))},
                            {"rgb": list(render.GAP), "label": tr("map.gap", mm=float(prof["min_gap_mm"]))}]
    return _encode(groups, header)


def _page_image(path: Path) -> dict[str, str]:
    """A map page for the viewer: at most PAGE_PX across, as WebP."""
    img = Image.open(path).convert("RGB")
    k = PAGE_PX / max(img.size)
    if k < 1:
        img = img.resize((max(1, int(img.width * k)), max(1, int(img.height * k))), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="WEBP", quality=84, method=4)
    return {"mime": "image/webp", "data": base64.b64encode(buf.getvalue()).decode("ascii")}


def payload_for(tool: str, data: dict[str, Any]) -> dict[str, Any] | None:
    """What the view needs for this tool's result, to send in the result's _meta. None when it needs nothing
    beyond the result itself; a note instead of the data when the data can't be made."""
    job = data.get("job_id")
    if not job:
        return None
    out: dict[str, Any] = {"v": 1, "jobs_dir": str(jobs_dir()), "sep": os.sep}
    try:
        if tool in ("build_site", "prepare_model", "check_printability", "export_job"):
            colors = {"check_printability": "check", "export_job": "plates"}.get(tool, "model")
            header, blob = encode_model(job, colors)
            out["mesh"] = {"header": header, "data": base64.b64encode(blob).decode("ascii")}
        elif tool == "make_site_map":
            out["pages"] = [{"name": p["name"], **_page_image(jobs_dir() / p["preview"])} for p in data.get("pages", [])]
    except ArchiError as exc:
        out["note"] = str(exc)
    return out


# ----------------------------------------------------------------------------- files, for hosts that route calls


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
    return _chunk(p.read_bytes(), offset, {"mime": mime, "name": p.name})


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


def model_chunk(job_id: str, colors: str = "model", offset: int = 0) -> dict[str, Any]:
    header, data = encode_model(job_id, colors)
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
async def viewer_mesh(job_id: JobId, colors: Literal["model", "check", "plates"] = "model",
                      offset: int = 0) -> CallToolResult:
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
