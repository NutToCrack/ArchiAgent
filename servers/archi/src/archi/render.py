"""Small orthographic preview images, drawn with Pillow. No GPU or display needed.

Faces are sorted back to front and filled with flat shading; sharp edges and
silhouettes are drawn on top of the face they belong to, so hidden edges stay hidden.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

import manifold3d as mf
import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

from .model import mfx
from .i18n import tr
from .model.meshutil import HAS_EMBREE

SS = 2  # supersampling factor
BACKGROUND = (255, 255, 255)
MODEL = np.array([0.93, 0.92, 0.89])  # off-white, like white PLA
POCHE = np.array([0.20, 0.20, 0.20])  # cut faces in sections
EDGE = (55, 55, 55)
TEXT = (25, 25, 25)
TEXT_2 = (102, 102, 102)
LIGHT = np.array([-0.3, -0.7, 0.9]) / np.linalg.norm([-0.3, -0.7, 0.9])

# Status colours for the thickness map (validated for colour-vision deficiency; each has a legend label).
CRITICAL = (0xDC, 0x3C, 0x3D)
WARNING = (0xF2, 0xA6, 0x00)
GAP = (0x25, 0x7D, 0xE0)
NOT_MEASURED = (0xB8, 0xB8, 0xB8)

VIEWS = {
    # forward (camera looks along), world up for the image
    "top": (np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0])),
    "axo": (-np.array([-1.0, -1.0, 0.82]) / np.linalg.norm([-1.0, -1.0, 0.82]), np.array([0.0, 0.0, 1.0])),
    "front": (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
}


@lru_cache(maxsize=16)
def _font(px: int):
    """DejaVu Sans, bundled: Pillow's default font has no Polish, German or Cyrillic letters."""
    try:
        with resources.as_file(resources.files("archi").joinpath("data", "fonts", "DejaVuSans.ttf")) as f:
            return ImageFont.truetype(str(f), px)
    except OSError:  # pragma: no cover - font missing from a broken install
        return ImageFont.load_default(size=px)


@dataclass
class Layer:
    mesh: trimesh.Trimesh
    colors: np.ndarray | None = None  # (faces, 3) floats 0..1; None = model colour


def _camera(view: str):
    f, up = VIEWS[view]
    f = f / np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return f, r, u


def draw_meshes(layers: list[Layer], view: str, size: tuple[int, int], title: str, subtitle: str = "",
                mm_per_m: float | None = None, legend: list[tuple[tuple[int, int, int], str]] | None = None,
                poche_plane: tuple[np.ndarray, float] | None = None) -> Image.Image:
    """Render meshes (model millimetres) in one orthographic view."""
    W, H = size[0] * SS, size[1] * SS
    img = Image.new("RGB", (W, H), BACKGROUND)
    d = ImageDraw.Draw(img)
    f, r, u = _camera(view)

    verts, faces, colors, offset = [], [], [], 0
    for layer in layers:
        m = layer.mesh
        if len(m.faces) == 0:
            continue
        verts.append(m.vertices)
        faces.append(m.faces + offset)
        offset += len(m.vertices)
        c = np.tile(MODEL, (len(m.faces), 1)) if layer.colors is None else layer.colors
        colors.append(c)
    header = 64 * SS
    footer = 40 * SS if (legend or mm_per_m) else 12 * SS
    if verts:
        mesh = trimesh.Trimesh(np.vstack(verts), np.vstack(faces), process=False)
        col = np.vstack(colors).astype(np.float64)
        normals = mesh.face_normals
        if poche_plane is not None:
            n, off = poche_plane
            on_plane = (np.abs(mesh.triangles_center @ n - off) < 1e-3) & (normals @ n < -0.99)
            col[on_plane] = POCHE
        sx, sy, depth = mesh.vertices @ r, mesh.vertices @ u, mesh.vertices @ f
        pad = 28 * SS
        span_x = max(np.ptp(sx), 1e-6)
        span_y = max(np.ptp(sy), 1e-6)
        px = min((W - 2 * pad) / span_x, (H - header - footer - pad) / span_y)
        cx = (W - span_x * px) / 2 - sx.min() * px
        cy = header + (H - header - footer - span_y * px) / 2 + sy.max() * px

        shade = 0.55 + 0.45 * np.clip(normals @ LIGHT, 0, 1)
        shade = np.where(np.all(col == POCHE, axis=1), 1.0, shade)
        fill = np.clip(col * shade[:, None] * 255, 0, 255).astype(np.uint8)
        if HAS_EMBREE:
            _raycast(img, mesh, fill, (f, r, u), px, cx, cy, float(depth.min()), float(np.ptp(depth)))
        else:
            _painter(d, mesh, fill, f, cx + sx * px, cy - sy * px, depth)
        if mm_per_m:
            _scale_bar(d, W, H, px, mm_per_m)
    if legend:
        _legend(d, W, H, legend)
    d.text((24 * SS, 16 * SS), title, fill=TEXT, font=_font(17 * SS))
    if subtitle:
        d.text((24 * SS, 40 * SS), subtitle, fill=TEXT_2, font=_font(12 * SS))
    return img.resize(size, Image.LANCZOS)


def _raycast(img: Image.Image, mesh: trimesh.Trimesh, fill: np.ndarray, basis, px: float, cx: float, cy: float,
             depth_min: float, depth_span: float) -> None:
    """One orthographic ray per pixel; sharp creases and depth jumps become edge lines."""
    f, r, u = basis
    W, H = img.size
    sx, sy = mesh.vertices @ r, mesh.vertices @ u
    x0 = max(int((cx + sx.min() * px)) - 2, 0)
    x1 = min(int((cx + sx.max() * px)) + 3, W)
    y0 = max(int((cy - sy.max() * px)) - 2, 0)
    y1 = min(int((cy - sy.min() * px)) + 3, H)
    jj, ii = np.mgrid[y0:y1, x0:x1]
    a = (ii + 0.5 - cx) / px
    b = (cy - (jj + 0.5)) / px
    origins = a.reshape(-1, 1) * r + b.reshape(-1, 1) * u + (depth_min - 1.0) * f
    directions = np.broadcast_to(f, origins.shape)
    tri = mesh.ray.intersects_first(origins, directions).reshape(a.shape)
    hit = tri >= 0
    safe = np.where(hit, tri, 0)
    n = mesh.face_normals[safe]
    v0 = mesh.vertices[mesh.faces[safe, 0]]
    o = origins.reshape(*a.shape, 3)
    denom = np.einsum("ijk,k->ij", n, f)
    denom = np.where(np.abs(denom) < 1e-9, 1e-9, denom)
    t = np.einsum("ijk,ijk->ij", n, v0 - o) / denom
    t = np.where(hit, t, np.inf)

    rgb = np.asarray(img)[y0:y1, x0:x1].copy()
    rgb[hit] = fill[tri[hit]]
    edge = np.zeros_like(hit)
    jump = max(depth_span * 0.01, 3.0 / px)
    for axis in (0, 1):
        h2 = np.roll(hit, -1, axis)
        t2 = np.roll(t, -1, axis)
        n2 = np.roll(n, -1, axis)
        both = hit & h2
        crease = both & (np.einsum("ijk,ijk->ij", n, n2) < math.cos(math.radians(25)))
        with np.errstate(invalid="ignore"):
            step = both & (np.abs(np.where(both, t - t2, 0.0)) > jump)
        border = hit != h2
        e = crease | step | border
        if axis == 0:
            e[-1, :] = False
        else:
            e[:, -1] = False
        edge |= e
    rgb[edge] = EDGE
    img.paste(Image.fromarray(rgb), (x0, y0))


def _painter(d: ImageDraw.ImageDraw, mesh: trimesh.Trimesh, fill: np.ndarray, f: np.ndarray, X: np.ndarray,
             Y: np.ndarray, depth: np.ndarray) -> None:
    """Fallback without Embree: faces back to front. Large overlapping faces can sort wrongly."""
    normals = mesh.face_normals
    front = normals @ f < 0
    face_depth = depth[mesh.faces].mean(axis=1)
    order = np.argsort(-face_depth)
    order = order[front[order]]
    rank = np.full(len(mesh.faces), -1)
    rank[order] = np.arange(len(order))

    # sharp edges and silhouettes, each owned by the nearer visible face
    edges_of: dict[int, list[tuple[int, int]]] = {}
    if len(mesh.face_adjacency):
        adj = mesh.face_adjacency
        fa, fb = adj[:, 0], adj[:, 1]
        pick = (mesh.face_adjacency_angles > math.radians(25)) | (front[fa] != front[fb])
        pick &= front[fa] | front[fb]
        for (a, b), (e0, e1) in zip(adj[pick], mesh.face_adjacency_edges[pick]):
            owner = a if rank[a] >= rank[b] else b
            edges_of.setdefault(int(owner), []).append((int(e0), int(e1)))
    for fi in order:
        tri = mesh.faces[fi]
        d.polygon([(X[i], Y[i]) for i in tri], fill=tuple(int(c) for c in fill[fi]))
        for e0, e1 in edges_of.get(int(fi), ()):
            d.line([(X[e0], Y[e0]), (X[e1], Y[e1])], fill=EDGE, width=SS)


def _scale_bar(d: ImageDraw.ImageDraw, W: int, H: int, px_per_mm: float, mm_per_m: float) -> None:
    target_px = W * 0.18
    for metres in (0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500):
        if metres * mm_per_m * px_per_mm >= target_px:
            break
    length = metres * mm_per_m * px_per_mm
    x0, y0 = 24 * SS, H - 22 * SS
    d.rectangle([x0, y0, x0 + length, y0 + 4 * SS], fill=TEXT)
    label = tr("render.scale_bar", m=float(metres), mm=float(metres * mm_per_m))
    d.text((x0 + length + 10 * SS, y0 - 6 * SS), label, fill=TEXT_2, font=_font(11 * SS))


def _legend(d: ImageDraw.ImageDraw, W: int, H: int, items: list[tuple[tuple[int, int, int], str]]) -> None:
    font = _font(11 * SS)
    x, y = W - 24 * SS, H - 24 * SS
    for color, label in reversed(items):
        tw = d.textlength(label, font=font)
        x -= tw
        d.text((x, y - 5 * SS), label, fill=TEXT, font=font)
        x -= 18 * SS
        d.rectangle([x, y - 4 * SS, x + 12 * SS, y + 8 * SS], fill=color)
        x -= 22 * SS


def draw_sections(polys: list[tuple[str, list[np.ndarray], tuple[float, float, float, float]]],
                  size: tuple[int, int], title: str, subtitle: str, mm_per_m: float) -> Image.Image:
    """Horizontal cuts, one panel per part. polys: (label, loops, bounds x0 y0 x1 y1)."""
    W, H = size[0] * SS, size[1] * SS
    img = Image.new("RGB", (W, H), BACKGROUND)
    d = ImageDraw.Draw(img)
    header, footer, pad = 64 * SS, 40 * SS, 24 * SS
    n = max(len(polys), 1)
    cols = min(n, 3)
    rows = math.ceil(n / cols)
    cell_w = (W - pad * (cols + 1)) / cols
    cell_h = (H - header - footer - pad * rows) / rows
    spans = [max(b[2] - b[0], b[3] - b[1], 1e-6) for _, _, b in polys] or [1]
    px = min(min(cell_w, cell_h - 20 * SS) / max(spans), 1e9)
    for i, (label, loops, (x0, y0, x1, y1)) in enumerate(polys):
        c, rr = i % cols, i // cols
        ox = pad + c * (cell_w + pad) + (cell_w - (x1 - x0) * px) / 2
        oy = header + rr * (cell_h + pad) + 20 * SS
        # even-odd fill: XOR every loop into one mask, so courtyards and voids stay open
        cw, ch = int(cell_w) + 2, int(cell_h) + 2
        mask = np.zeros((ch, cw), dtype=bool)
        bx, by = int(ox), int(oy)
        for loop in loops:
            layer = Image.new("L", (cw, ch), 0)
            pts = [(ox - bx + (p[0] - x0) * px, oy - by + (y1 - p[1]) * px) for p in loop]
            ImageDraw.Draw(layer).polygon(pts, fill=255)
            mask ^= np.asarray(layer) > 0
        img.paste((50, 50, 50), (bx, by, bx + cw, by + ch), mask=Image.fromarray(mask.astype(np.uint8) * 255))
        d.text((ox, oy - 18 * SS), label, fill=TEXT_2, font=_font(11 * SS))
    _scale_bar(d, W, H, px, mm_per_m)
    d.text((24 * SS, 16 * SS), title, fill=TEXT, font=_font(17 * SS))
    d.text((24 * SS, 40 * SS), subtitle, fill=TEXT_2, font=_font(12 * SS))
    return img.resize(size, Image.LANCZOS)


def mesh_to_manifold(mesh: trimesh.Trimesh) -> mf.Manifold:
    m = mf.Mesh(vert_properties=np.ascontiguousarray(mesh.vertices, dtype=np.float32),
                tri_verts=np.ascontiguousarray(mesh.faces, dtype=np.uint32))
    m.merge()
    return mfx.from_mesh(m)


def manifold_mesh(man: mf.Manifold) -> trimesh.Trimesh:
    mesh = man.to_mesh()
    return trimesh.Trimesh(np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3],
                           np.asarray(mesh.tri_verts, dtype=np.int64), process=False)
