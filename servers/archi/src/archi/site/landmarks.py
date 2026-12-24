"""Landmarks: buildings whose shape GUGiK's LoD1 flattens, rebuilt from the surface model (NMPT).

A building is a landmark when the surface model stands LANDMARK_M above its LoD1 top, or, from SPREAD_MIN_M2 up, its
roof heights spread more than SPREAD_M (or when asked for by id), unless its LoD2 model fits the surface model: then it keeps that and is no
landmark. An outline never lies exactly on the scan, so within EDGE_M of it a cell far under the roof further in is the
ground or the wall, and takes that roof's height. Its shape comes from the surface model's heights inside the outline:
1. trees and thin parts are taken out (a 3 x 3 median); what stands more than SPIRE_MIN_M above the median in a small
   cluster is a spire, mast or chimney, built as a cone from the roof to its highest cell;
2. cells near the ground inside a high building are open (a stadium's pitch) and stay void;
3. stepped roofs (a few flat levels) become stepped blocks with vertical walls; curved roofs (a dome, a stadium's
   bowl) a height surface meshed from the cells, cut to the outline.
A landmark reports how far its top lies from the surface model (the 95th percentile) where that says something: for
stepped blocks and LoD2 planes, not for a mesh or a shell made of the same cells. A roof over open
space (a canopy, a stadium roof) is a shell of SHELL_M carried by the outline when the entry asks for it. The scan
shows only the top: facade detail, undersides and anything built after the scan are not in it.

Everything here is in local metres (EPSG:2180 less the export's E0, N0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import manifold3d as mf
import numpy as np
import shapely
from scipy import ndimage
from shapely.geometry import Polygon, box

from ..model import mfx

LANDMARK_M = 10.0  # the surface model stands this much over the LoD1 top
SPREAD_M = 8.0  # or the roof heights (5th to 95th percentile) differ this much
SPREAD_MIN_M2 = 300.0  # smaller outlines are houses: a scan a few metres off, or a tree, spreads them that much
SPIRE_MIN_M = 3.0  # a cluster standing this far over the median-filtered roof is a thin part
SPIRE_MAX_M2 = 40.0  # clusters larger than this are roof, not spires
SPIRE_R_M = (0.25, 3.0)
OPEN_M = 2.5  # surface within this of the ground: open space
OPEN_MIN_M2 = 100.0
LEVEL_TOL_M = 0.6
MAX_LEVELS = 6
LEVEL_COVERAGE = 0.85
LEVEL_SHARE = 0.02  # a level holds at least this share of the cells
SIMPLIFY_M = 0.3  # no outline vertex moves more than this
SHELL_M = 0.5
LOD2_FIT_M = 1.5  # a LoD2 roof within this (95th percentile) of the surface model fits
LOD2_COVER = 0.8
MIN_CELLS = 12
EDGE_M = 1.0  # how far an outline can be off the scan
EDGE_DROP_M = 2.0  # a cell that near the outline and this far under the roof further in is not roof
OPEN_CELLS = 5  # the opening's window, in cells
MAX_SPIRES = 24  # the most prominent thin parts are built; a stadium roof has hundreds of small masts


@dataclass
class Surface:
    es: np.ndarray  # cell centres, ascending (EPSG:2180)
    ns: np.ndarray
    heights: np.ndarray  # rows = northing, cols = easting, metres

    @property
    def cell(self) -> float:
        return float(self.es[1] - self.es[0])


@dataclass
class Landmark:
    id: str
    reason: str
    shape_source: str  # lod2 | surface levels | surface mesh
    height_check_m: float | None  # None where the shape is the surface model itself
    delta_m: float
    spread_m: float
    approximate: bool
    spires: int
    solid: Any  # manifold in local metres, or None where the building keeps its LoD1 block
    open_m2: float = 0.0


def _cells(surface: Surface, polygon: Polygon, e0: float, n0: float, pad: int = 2) -> dict[str, Any] | None:
    """The surface's cells over a polygon's bbox (plus pad cells), in local metres."""
    c = surface.cell
    x0, y0, x1, y1 = polygon.bounds
    j0 = int(np.searchsorted(surface.es - e0, x0 - pad * c))
    j1 = int(np.searchsorted(surface.es - e0, x1 + pad * c))
    i0 = int(np.searchsorted(surface.ns - n0, y0 - pad * c))
    i1 = int(np.searchsorted(surface.ns - n0, y1 + pad * c))
    if j1 - j0 < 3 or i1 - i0 < 3:
        return None
    xs, ys = surface.es[j0:j1] - e0, surface.ns[i0:i1] - n0
    xx, yy = np.meshgrid(xs, ys)
    return {"xs": xs, "ys": ys, "xx": xx, "yy": yy, "raw": surface.heights[i0:i1, j0:j1].astype(np.float64),
            "inside": shapely.contains_xy(polygon, xx, yy)}


def _trim_edges(cells: dict[str, Any], ground: np.ndarray, outline: Polygon) -> tuple[np.ndarray, np.ndarray]:
    """(heights, core): the cells more than EDGE_M inside the outline are the core. Near the outline, a cell far under
    the nearest core cell takes its height, and so does every cell outside, so the ground around the building is
    neither part of its roof nor pulls its edges down. An outline too narrow for a core is all core."""
    inside = cells["inside"]
    filled = np.where(np.isfinite(cells["raw"]), cells["raw"], ground)
    core = inside & shapely.contains_xy(outline.buffer(-EDGE_M), cells["xx"], cells["yy"])
    if core.sum() < MIN_CELLS:
        core = inside
    if not core.any():
        return filled, core
    near = filled[tuple(ndimage.distance_transform_edt(~core, return_distances=False, return_indices=True))]
    keep = core | (inside & (filled >= near - EDGE_DROP_M))
    return np.where(keep, filled, near), core


def _roof_and_spires(raw: np.ndarray, ground: np.ndarray, inside: np.ndarray, xx: np.ndarray, yy: np.ndarray,
                     cell: float) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """The roof without its thin parts, and the thin parts. A grey opening (erosion, then dilation) removes what is
    narrower than OPEN_CELLS cells and keeps the corners of larger roofs; a small cluster standing SPIRE_MIN_M over the
    opened roof is a spire, mast or chimney, and the roof under it is the opened one. Larger clusters (a long ridge, a
    steep rim) are roof and stay."""
    filled = np.where(np.isfinite(raw), raw, ground)
    opened = ndimage.grey_opening(filled, size=(OPEN_CELLS, OPEN_CELLS), mode="nearest")
    labels, n = ndimage.label(((filled - opened) >= SPIRE_MIN_M) & inside)
    roof = filled.copy()
    spires = []
    for k in range(1, n + 1):
        sel = labels == k
        area = sel.sum() * cell * cell
        if area > SPIRE_MAX_M2:
            continue
        roof[sel] = opened[sel]
        top_i = np.unravel_index(np.argmax(np.where(sel, filled, -np.inf)), raw.shape)
        spires.append({"x": float(xx[sel].mean()), "y": float(yy[sel].mean()), "top": float(filled[top_i]),
                       "base": float(opened[top_i]), "r": float(np.clip(np.sqrt(area / np.pi), *SPIRE_R_M)),
                       "mask": sel})
    spires.sort(key=lambda sp: sp["base"] - sp["top"])  # tallest over its roof first
    for sp in spires[MAX_SPIRES:]:
        roof[sp["mask"]] = np.where(np.isfinite(raw[sp["mask"]]), raw[sp["mask"]], roof[sp["mask"]])  # left as roof
    return roof, spires[:MAX_SPIRES]


def _levels(values: np.ndarray) -> list[float] | None:
    """The flat levels of a stepped roof, or None where the heights are continuous (a dome, a bowl)."""
    if len(values) < MIN_CELLS:
        return None
    order = np.sort(values)
    breaks = np.flatnonzero(np.diff(order) > 0.3)  # a gap in the sorted heights
    groups = np.split(order, breaks + 1)
    levels = [float(np.median(g)) for g in groups if len(g) >= LEVEL_SHARE * len(values)
              and np.ptp(g) <= 2 * LEVEL_TOL_M]
    if not levels or len(levels) > MAX_LEVELS:
        return None
    near = np.min(np.abs(values[:, None] - np.array(levels)[None, :]), axis=1) <= LEVEL_TOL_M
    return levels if near.mean() >= LEVEL_COVERAGE else None


def _block(polygons: Any, height: float, base: float) -> Any:
    rings = [np.asarray(r.coords)[:-1] for p in getattr(polygons, "geoms", [polygons]) if p.geom_type == "Polygon"
             for r in [p.exterior, *p.interiors]]
    return mfx.extrude(mfx.even_odd(rings), height).translate([0.0, 0.0, base]) if rings else mf.Manifold()


def _stepped(cells: dict[str, Any], roof: np.ndarray, solid_mask: np.ndarray, levels: list[float],
             outline: Polygon, base: float, cell: float) -> tuple[Any, np.ndarray]:
    """Stepped blocks: each cell belongs to the nearest level, each level's cells rise from the base to it."""
    lv = np.array(levels)
    which = np.argmin(np.abs(roof[:, :, None] - lv[None, None, :]), axis=2)
    top = lv[which]
    blocks = []
    for i, level in enumerate(levels):
        sel = solid_mask & (which == i)
        if not sel.any():
            continue
        xs, ys = cells["xx"][sel], cells["yy"][sel]
        squares = shapely.box(xs - cell / 2, ys - cell / 2, xs + cell / 2, ys + cell / 2)
        region = shapely.union_all(squares).intersection(outline).simplify(SIMPLIFY_M)
        if not region.is_empty:
            blocks.append(_block(region, level - base, base))
    solid = mf.Manifold.batch_boolean(blocks, mf.OpType.Add) if len(blocks) > 1 else (blocks[0] if blocks else mf.Manifold())
    return solid, top


def _height_field(cells: dict[str, Any], roof: np.ndarray, base: float, cell: float) -> Any:
    """A closed solid under the surface over the cells' whole rectangle: the top from the cells (the edge cells
    repeated half a cell out), vertical sides, a bottom meshed as a fan from its middle."""
    ny, nx = roof.shape
    padded = np.pad(roof, 1, mode="edge")
    xs = np.concatenate([[cells["xs"][0] - cell], cells["xs"], [cells["xs"][-1] + cell]])
    ys = np.concatenate([[cells["ys"][0] - cell], cells["ys"], [cells["ys"][-1] + cell]])
    ny, nx = padded.shape
    xx, yy = np.meshgrid(xs, ys)
    top = np.column_stack([xx.ravel(), yy.ravel(), padded.ravel()])
    idx = np.arange(ny * nx).reshape(ny, nx)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    faces = [np.column_stack([a.ravel(), b.ravel(), c.ravel()]), np.column_stack([a.ravel(), c.ravel(), d.ravel()])]
    ring = np.concatenate([idx[0, :-1], idx[:-1, -1], idx[-1, :0:-1], idx[:0:-1, 0]])  # counter-clockwise
    bottom = top[ring].copy()
    bottom[:, 2] = base
    centre = np.array([[xs.mean(), ys.mean(), base]])
    verts = np.vstack([top, bottom, centre])
    nb = len(ring)
    j = np.arange(nb)
    k = (j + 1) % nb
    t_i, t_k = ring[j], ring[k]
    b_j, b_k = len(top) + j, len(top) + k
    faces += [np.column_stack([t_i, b_j, b_k]), np.column_stack([t_i, b_k, t_k]),
              np.column_stack([b_j, np.full(nb, len(top) + nb), b_k])]
    mesh = mf.Mesh64(vert_properties=np.ascontiguousarray(verts), tri_verts=np.ascontiguousarray(
        np.vstack(faces), dtype=np.uint64))
    return mfx.from_mesh(mesh)


def _cone(sp: dict[str, float]) -> Any:
    height = sp["top"] - sp["base"] + 0.3
    return mf.Manifold.cylinder(height, sp["r"], 0.12 * sp["r"] if height > 4 * sp["r"] else 0.5 * sp["r"]).translate(
        [sp["x"], sp["y"], sp["base"] - 0.3])


def scan_shows(surface: Surface, outline: Polygon, ground: Callable[[np.ndarray], np.ndarray], e0: float, n0: float
               ) -> float:
    """The share of the outline's cells standing at least 2 m above the ground: 0 where the scan does not show a
    building (one built after it)."""
    cells = _cells(surface, outline, e0, n0, pad=0)
    if cells is None or not cells["inside"].any():
        return 1.0
    g = ground(np.column_stack([cells["yy"][cells["inside"]], cells["xx"][cells["inside"]]]))
    return float(np.mean(cells["raw"][cells["inside"]] - g >= 2.0))


def classify(surface: Surface, outline: Polygon, top: float, ground: Callable[[np.ndarray], np.ndarray], e0: float,
             n0: float, forced: bool = False, roofs: list[dict[str, Any]] | None = None) -> dict[str, Any] | None:
    """Whether the surface model says this building is a landmark: {"reason", "delta_m", "spread_m"} or None. One
    whose LoD2 roofs fit the surface model is none; a building asked for by id is one whatever they say."""
    cells = _cells(surface, outline, e0, n0)
    if cells is None or cells["inside"].sum() < MIN_CELLS:
        return None
    raw, inside = cells["raw"], cells["inside"]
    g = ground(np.column_stack([cells["yy"].ravel(), cells["xx"].ravel()])).reshape(raw.shape)
    heights, core = _trim_edges(cells, g, outline)
    roof, found = _roof_and_spires(heights, g, inside, cells["xx"], cells["yy"], surface.cell)
    if not forced and roofs and lod2_fit(roofs, cells, roof, core, e0, n0)[0]:
        return None
    vals = roof[inside]
    peaks = [sp["top"] for sp in found]
    delta = float(max([float(np.nanpercentile(raw[inside], 99)), *peaks]) - top)
    spread = float(np.percentile(vals, 95) - np.percentile(vals, 5))
    if forced:
        return {"reason": "asked for by id", "delta_m": delta, "spread_m": spread}
    if delta >= LANDMARK_M:
        return {"reason": f"the surface model stands {delta:.1f} m above its LoD1 top", "delta_m": delta,
                "spread_m": spread}
    if spread >= SPREAD_M and outline.area >= SPREAD_MIN_M2:
        return {"reason": f"its roof heights spread {spread:.1f} m", "delta_m": delta, "spread_m": spread}
    return None


def lod2_fit(roofs: list[dict[str, Any]], cells: dict[str, Any], roof: np.ndarray, core: np.ndarray, e0: float,
             n0: float) -> tuple[bool, float]:
    """Whether a building's LoD2 roof planes lie on the surface model, away from the outline: (fits, the 95th
    percentile of the gap)."""
    gaps = np.full(roof.shape, np.nan)
    for r in roofs:
        ring = np.asarray(r["ring"], dtype=np.float64)
        xy = ring[:, :2] - [e0, n0]
        sel = shapely.contains_xy(Polygon(xy), cells["xx"], cells["yy"]) & core
        if sel.sum() < 2:
            continue
        a, b, c = np.linalg.lstsq(np.column_stack([xy, np.ones(len(xy))]), ring[:, 2], rcond=None)[0]
        gaps[sel] = np.abs(a * cells["xx"][sel] + b * cells["yy"][sel] + c - roof[sel])
    covered = np.isfinite(gaps)
    if not core.any() or covered.sum() < LOD2_COVER * core.sum():
        return False, float("inf")
    p95 = float(np.percentile(gaps[covered], 95))
    return p95 <= LOD2_FIT_M, p95


def build(surface: Surface, outline: Polygon, b_id: str, ground: Callable[[np.ndarray], np.ndarray], base: float,
          e0: float, n0: float, info: dict[str, Any], shell: bool = False, roofs: list[dict[str, Any]] | None = None
          ) -> Landmark | None:
    """The landmark's solid from the surface model, or None where it cannot be made (the block stays)."""
    cells = _cells(surface, outline, e0, n0)
    if cells is None:
        return None
    c = surface.cell
    raw, inside = cells["raw"], cells["inside"]
    g = ground(np.column_stack([cells["yy"].ravel(), cells["xx"].ravel()])).reshape(raw.shape)
    heights, core = _trim_edges(cells, g, outline)
    roof, spires = _roof_and_spires(heights, g, inside, cells["xx"], cells["yy"], c)
    open_mask = inside & (roof - g < OPEN_M) & (roof.max() - g > 4 * OPEN_M)
    open_area = float(open_mask.sum() * c * c)
    if open_area < OPEN_MIN_M2:
        open_mask = np.zeros_like(inside)
        open_area = 0.0
    solid_mask = inside & ~open_mask
    if solid_mask.sum() < MIN_CELLS:
        return None
    source = "surface"
    solid = None
    top_at = roof
    if roofs:  # only a building asked for by id gets here with roofs that fit
        fits, p95 = lod2_fit(roofs, cells, roof, core, e0, n0)
        if fits:
            return Landmark(b_id, info["reason"], "lod2", round(p95, 2), info["delta_m"], info["spread_m"], False, 0, None)
    if shell:
        base_cells = np.maximum(roof - SHELL_M, g)
        pieces = []
        xs, ys = cells["xx"][solid_mask], cells["yy"][solid_mask]
        # a roof of constant thickness over every cell, carried by the outline's wall
        lv = _levels(roof[solid_mask])
        if lv is None:
            lv = list(np.round(np.unique(np.round(roof[solid_mask] / 0.5) * 0.5), 2)[:MAX_LEVELS * 4])
        which = np.argmin(np.abs(roof[:, :, None] - np.array(lv)[None, None, :]), axis=2)
        for i, level in enumerate(lv):
            sel = solid_mask & (which == i)
            if not sel.any():
                continue
            x, y = cells["xx"][sel], cells["yy"][sel]
            region = shapely.union_all(shapely.box(x - c / 2, y - c / 2, x + c / 2, y + c / 2)).intersection(outline)
            if not region.is_empty:
                pieces.append(_block(region, SHELL_M, level - SHELL_M))
        wall = outline.exterior.buffer(0.25).intersection(outline.buffer(0.25))
        pieces.append(_block(wall, float(np.max(roof[solid_mask])) - base, base))
        solid = mf.Manifold.batch_boolean(pieces, mf.OpType.Add) if len(pieces) > 1 else pieces[0]
        source, top_at = "surface shell", roof
        del xs, ys, base_cells
    else:
        levels = _levels(roof[solid_mask])
        if levels is not None:
            solid, top_at = _stepped(cells, roof, solid_mask, levels, outline, base, c)
            source = "surface levels"
        else:
            field = _height_field(cells, np.where(solid_mask, roof, np.maximum(roof, base)), base, c)
            cutter = outline
            if open_mask.any():
                x, y = cells["xx"][open_mask], cells["yy"][open_mask]
                void = shapely.union_all(shapely.box(x - c / 2, y - c / 2, x + c / 2, y + c / 2))
                cutter = outline.difference(void)
            cut = _block(cutter.simplify(SIMPLIFY_M), float(np.nanmax(roof)) + 2.0 - base, base)
            solid = field ^ cut if not field.is_empty() else mf.Manifold()
            source = "surface mesh"
    if solid is None or solid.is_empty():
        return None
    for sp in spires:  # thin parts rise from the roof under them
        cone = _cone(sp)
        solid = solid + cone
    if solid.is_empty() or solid.volume() <= 0:
        return None
    check = None
    if source == "surface levels":
        gap = np.abs(top_at - heights)
        for sp in spires:
            gap[sp["mask"]] = 0.0
        check = round(float(np.percentile(gap[solid_mask], 95)), 2)
    return Landmark(b_id, info["reason"], source, check, info["delta_m"], info["spread_m"],
                    approximate=bool(shell or open_area), spires=len(spires), solid=solid, open_m2=open_area)
