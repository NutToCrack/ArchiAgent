"""Turn the downloaded site data into a printable solid.

Two techniques, each used where it is robust:

- Terrain, street space, roads and the plot groove are one height per point, drawn as a fine raster (about
  0.1-0.2 mm per pixel on the model) and meshed as a closed heightfield. Printability is enforced on the
  raster with grey-level morphology: an opening with a disk the size of the minimum wall removes ridges
  and slivers, a closing with a disk the size of the minimum gap fills grooves too tight to print.
- Buildings are vector prisms with true vertical walls: footprints merged in 2D into blocks, one prism
  per roof height within each group of touching buildings, unioned onto the terrain.

Model frame: x = (E - E0) * k, y = (N - N0) * k, with (E0, N0) the centre of the area and
k = 1000 / scale millimetres per metre. Terrain height H maps to
z = base_mm + (H - H_min) * k * exaggeration. Buildings keep their true height above the ground.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import manifold3d as mf
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator

from ..config import ArchiError, Deadline
from ..i18n import tr
from . import roads as road_shapes

LAYER_MM = 0.2
ROAD_DEPTH_MM = 0.6  # three layers: reads clearly, prints without supports
STREET_DEPTH_MM = 0.2  # the street between plots and footpaths: one layer, so carriageways step down again
PATH_MAX_SCALE = 1000  # footpaths are engraved at 1:1000 and larger; smaller, they read as noise
PARCEL_GROOVE_MM = 1.0
MAX_PIXELS = 2_500_000  # keeps memory and time modest on an 8 GB laptop
FINEST_PIXEL_MM = 0.1
SIMPLIFY_MM = 0.02  # flat roofs and terraces collapse to a few triangles; nothing moves more than this
TERRAIN_PRESETS = ("flat", "minimal", "contour", "exact")
SMOOTHING_M = {"contour": 2.0, "minimal": 4.0, "exact": 0.7}  # Gaussian sigma on the ground, per preset
ROAD_MODES = ("streets", "engraved", "raised", "none")


@dataclass
class SiteInput:
    bbox: tuple[float, float, float, float]  # EPSG:2180
    es: np.ndarray
    ns: np.ndarray
    heights: np.ndarray  # rows = northing, cols = easting, metres
    buildings: list[dict[str, Any]]  # footprint [[E, N], ...], holes, base_h, top_h
    roads: list[dict[str, Any]]  # width_m, line [[E, N], ...] or area; level road | path | rail
    parcels: list[list[list[list[float]]]]  # the plot: polygons -> rings -> points
    land_parcels: list[dict[str, Any]] = field(default_factory=list)  # every parcel around: uses, polygons


@dataclass
class SiteOptions:
    scale: int
    terrain: str = "contour"
    contour_interval_m: float | None = None
    vertical_exaggeration: float = 1.0
    buildings: bool = True
    roads: str = "streets"
    mark_parcel: bool = True
    base_mm: float = 3.0
    min_wall_mm: float = 0.8
    min_gap_mm: float = 0.5
    tile_mm: tuple[float, float] | None = None  # usable bed per tile; None builds one piece


@dataclass
class TerrainInfo:
    preset: str
    h_min: float
    h_max: float
    relief_mm: float
    interval_m: float | None = None
    step_mm: float | None = None
    layers_per_step: float | None = None
    levels: int = 0
    pixel_mm: float = 0.0
    notes: list[str] = field(default_factory=list)


class Frame:
    def __init__(self, site: SiteInput, opts: SiteOptions):
        e0, n0, e1, n1 = site.bbox
        self.E0, self.N0 = (e0 + e1) / 2, (n0 + n1) / 2
        self.k = 1000.0 / opts.scale
        self.h_min = float(np.min(site.heights))
        self.ex = opts.vertical_exaggeration
        self.base = opts.base_mm

    def xy(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float64)
        return np.column_stack([(pts[:, 0] - self.E0) * self.k, (pts[:, 1] - self.N0) * self.k])

    def z(self, h: np.ndarray | float) -> np.ndarray:
        return self.base + (np.asarray(h) - self.h_min) * self.k * self.ex


def choose_interval(relief_m: float, k: float, ex: float, requested: float | None, levels_target: int
                    ) -> tuple[float, float]:
    """Contour interval in metres and the step it makes on the model, snapped to whole 0.2 mm layers."""
    if requested:
        interval = requested
    else:
        interval = next((c for c in (0.25, 0.5, 1, 2, 2.5, 5, 10, 20, 50)
                         if relief_m / c <= levels_target and c * k * ex >= 3 * LAYER_MM), 50.0)
    step = max(round(interval * k * ex / LAYER_MM), 1) * LAYER_MM
    return step / (k * ex), step


def polyline_band(line: np.ndarray, width: float) -> list[np.ndarray]:
    """Polygons covering a polyline buffered to the given width: segment rectangles plus round joints."""
    r = width / 2
    polys = []
    for p, q in zip(line[:-1], line[1:]):
        d = q - p
        length = float(np.hypot(*d))
        if length < 1e-9:
            continue
        nrm = np.array([-d[1], d[0]]) / length * r
        polys.append(np.array([p + nrm, q + nrm, q - nrm, p - nrm]))
    angles = np.linspace(0, 2 * math.pi, 13)[:-1]
    circle = np.column_stack([np.cos(angles), np.sin(angles)]) * r
    for p in line:
        polys.append(circle + p)
    return polys


def _heightfield(xs: np.ndarray, ys: np.ndarray, z: np.ndarray) -> mf.Manifold:
    """A closed solid under a height grid: top surface, four walls and a flat bottom at z = 0."""
    ny, nx = z.shape
    X, Y = np.meshgrid(xs, ys)
    top = np.column_stack([X.ravel(), Y.ravel(), z.ravel()])
    idx = np.arange(nx * ny).reshape(ny, nx)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    faces = [np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)]
    loop = np.concatenate([idx[0, :], idx[1:, -1], idx[-1, -2::-1], idx[-2:0:-1, 0]])  # anticlockwise
    nb = len(loop)
    bottom = top[loop].copy()
    bottom[:, 2] = 0.0
    b0 = nx * ny + np.arange(nb)
    b1 = np.roll(b0, -1)
    t0, t1 = loop, np.roll(loop, -1)
    faces += [np.column_stack([t0, b0, b1]), np.column_stack([t0, b1, t1])]
    center = nx * ny + nb
    faces.append(np.column_stack([np.full(nb, center), b1, b0]))
    verts = np.vstack([top, bottom, [[X.mean(), Y.mean(), 0.0]]])
    mesh = mf.Mesh(vert_properties=verts.astype(np.float32), tri_verts=np.vstack(faces).astype(np.uint32))
    man = mf.Manifold(mesh)
    if man.status() != mf.Error.NoError:
        raise ArchiError(f"Could not build the site surface ({man.status()}).")
    return man


def _disk(radius_px: float) -> np.ndarray:
    r = max(1, int(round(radius_px)))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return xx * xx + yy * yy <= r * r


class Raster:
    """The model's footprint as a pixel grid; draws polygons given in model millimetres.

    With divisions (tiles across, tiles down), each tile gets a whole number of pixels, so every tile seam
    runs exactly along a column or row of grid points.
    """

    def __init__(self, x0: float, y0: float, x1: float, y1: float, max_pixels: int = MAX_PIXELS,
                 divisions: tuple[int, int] = (1, 1)):
        res = max(FINEST_PIXEL_MM, math.sqrt((x1 - x0) * (y1 - y0) / max_pixels))
        dx, dy = divisions
        self.nx = dx * max(1, math.ceil((x1 - x0) / res / dx - 1e-9)) + 1
        self.ny = dy * max(1, math.ceil((y1 - y0) / res / dy - 1e-9)) + 1
        self.rx, self.ry = (x1 - x0) / (self.nx - 1), (y1 - y0) / (self.ny - 1)
        self.res = (self.rx + self.ry) / 2
        self.x0, self.y0 = x0, y0
        self.xs = np.linspace(x0, x1, self.nx)
        self.ys = np.linspace(y0, y1, self.ny)

    def px(self, mm: float) -> float:
        return mm / self.res

    def coverage(self, polygons: list[np.ndarray], holes: list[np.ndarray] = (), ss: int = 4) -> np.ndarray:
        """How much of each pixel lies inside the polygons and outside the holes, 0..1.

        Drawn at ss times the resolution in a crop around the shapes, then averaged: edges that run at
        an angle to the grid become smooth one-pixel slopes instead of a sawtooth of pixel-wide teeth.
        """
        out = np.zeros((self.ny, self.nx), dtype=np.float32)
        if not polygons:
            return out
        pts = np.vstack(polygons)
        c0 = max(int(np.floor((pts[:, 0].min() - self.x0) / self.rx)) - 1, 0)
        r0 = max(int(np.floor((pts[:, 1].min() - self.y0) / self.ry)) - 1, 0)
        c1 = min(int(np.ceil((pts[:, 0].max() - self.x0) / self.rx)) + 2, self.nx)
        r1 = min(int(np.ceil((pts[:, 1].max() - self.y0) / self.ry)) + 2, self.ny)
        if c1 <= c0 or r1 <= r0:
            return out
        img = Image.new("L", ((c1 - c0) * ss, (r1 - r0) * ss), 0)
        draw = ImageDraw.Draw(img)
        # pixel centres sit on grid points, so pixel (r, c) covers [c - 0.5, c + 0.5) in grid units
        for fill, group in ((255, polygons), (0, holes)):
            for poly in group:
                draw.polygon([(((x - self.x0) / self.rx - c0 + 0.5) * ss, ((y - self.y0) / self.ry - r0 + 0.5) * ss)
                              for x, y in poly], fill=fill)
        a = np.asarray(img, dtype=np.float32).reshape(r1 - r0, ss, c1 - c0, ss).mean(axis=(1, 3)) / 255.0
        out[r0:r1, c0:c1] = a
        return out


def _ccw(ring: np.ndarray) -> np.ndarray:
    x, y = ring[:, 0], ring[:, 1]
    area = np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))
    return ring if area > 0 else ring[::-1]


def _rect(x0: float, y0: float, x1: float, y1: float) -> mf.CrossSection:
    return mf.CrossSection([np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])])


SEAM_CLEARANCE_MM = 0.05  # as at the outer edges: a trimmed building's wall never lies on a tile's side wall
EDGE_PASSES = 20  # at most, for the tile-edge rule on the ground to settle
SEAM_NUDGE_MM = 0.002  # the ground's grid line on a seam moves this far aside, so no cut runs through vertices
SQUASH = 50.0  # see _open_along


def _open(cs: mf.CrossSection, r: float) -> mf.CrossSection:
    """Remove whatever is narrower than 2r, keeping square corners square."""
    if cs.is_empty():
        return cs
    return cs.offset(-r, mf.JoinType.Miter).offset(r, mf.JoinType.Miter) ^ cs


def _open_along(cs: mf.CrossSection, axis: int, length: float) -> mf.CrossSection:
    """Remove what reaches less than length along one axis (0 = x, 1 = y), measured in straight lines.

    Squashed SQUASH times along the axis, a round opening of radius length / 2 / SQUASH works like a flat
    one: in real size a 0.8 mm by 0.016 mm ellipse that must fit inside the outline. A wall-thick piece
    keeps its corners; the tip of a wedge, where straight lines across it are short, goes.
    """
    sx, sy = (1 / SQUASH, 1.0) if axis == 0 else (1.0, 1 / SQUASH)
    r = length / 2 / SQUASH
    squashed = cs.scale((sx, sy))
    opened = squashed.offset(-r, mf.JoinType.Round, circular_segments=8).offset(r, mf.JoinType.Round,
                                                                               circular_segments=8)
    return opened.scale((1 / sx, 1 / sy)) ^ cs


def _square_off(piece: mf.CrossSection, cell: tuple[float, float, float, float], seam_sides: tuple[bool, ...],
                min_wall: float) -> mf.CrossSection:
    """Square off a tile's piece of a building where it meets a seam.

    Where a wall crosses a seam at an angle, the cut leaves a wedge whose tip is thinner than a wall. Within a
    wall's width of each seam side of the cell, every straight line across the seam must reach a wall's width
    into the building, or that part goes: the piece then ends in a short face square to the seam.
    seam_sides: (left, bottom, right, top), True where that side of the cell is a seam.
    """
    x0, y0, x1, y1 = cell
    big = 1e4
    bands = [(0, _rect(x0, -big, x0 + min_wall, big)), (1, _rect(-big, y0, big, y0 + min_wall)),
             (0, _rect(x1 - min_wall, -big, x1, big)), (1, _rect(-big, y1 - min_wall, big, y1))]
    for (axis, band), is_seam in zip(bands, seam_sides):
        if is_seam and not piece.is_empty():
            piece = (piece - band) + (_open_along(piece, axis, min_wall) ^ band)
    return piece


def _trim_at_seams(cs: mf.CrossSection, xs: np.ndarray, ys: np.ndarray, min_wall: float,
                   outer: tuple[float, float, float, float] | None = None) -> mf.CrossSection:
    """A footprint as the tiles will hold it: cut at the seams, with nothing narrower than a wall on any tile.

    Where a building crosses a seam by less than the minimum wall, even along part of the seam (a corner of a
    rotated block, a wing), the cut would leave a strip on that tile too thin to print. So each tile's piece
    keeps SEAM_CLEARANCE_MM back from the seam, loses whatever is narrower than a wall, and is squared off
    where a wall crosses the seam at an angle. The model's outer edges (outer: x0, y0, x1, y1) are treated the
    same way: the area boundary cuts buildings just like a seam does. A building well across a seam keeps
    both pieces, and the gap between them closes again with the other gaps under the minimum gap (see
    _building_prisms), so it is simply cut there. A building narrower than a wall on every tile is left as it
    was, for the printability check to report.
    """
    if cs.is_empty():  # its bounds would span everything
        return cs
    b = cs.bounds()
    c = SEAM_CLEARANCE_MM
    cx = [float(s) for s in xs if b[0] - c < s < b[2] + c]
    cy = [float(s) for s in ys if b[1] - c < s < b[3] + c]
    # left, bottom, right, top: True where the footprint reaches the model's outer edge on that side
    edge = [False] * 4
    if outer is not None:
        edge = [b[0] <= outer[0] + 2 * c, b[1] <= outer[1] + 2 * c, b[2] >= outer[2] - 2 * c,
                b[3] >= outer[3] - 2 * c]
    if not cx and not cy and not any(edge):
        return cs
    ex = [outer[0] if edge[0] else b[0] - 1.0, *cx, outer[2] if edge[2] else b[2] + 1.0]
    ey = [outer[1] if edge[1] else b[1] - 1.0, *cy, outer[3] if edge[3] else b[3] + 1.0]
    r = min_wall / 2
    pieces = []
    for i in range(len(ex) - 1):
        for j in range(len(ey) - 1):
            seam_sides = (i > 0 or edge[0], j > 0 or edge[1],  # left, bottom, right, top
                          i < len(ex) - 2 or edge[2], j < len(ey) - 2 or edge[3])
            cell = (ex[i] + (c if seam_sides[0] else 0.0), ey[j] + (c if seam_sides[1] else 0.0),
                    ex[i + 1] - (c if seam_sides[2] else 0.0), ey[j + 1] - (c if seam_sides[3] else 0.0))
            piece = cs ^ _rect(*cell)
            if piece.is_empty():
                continue
            wide = _open(piece, r)
            for _ in range(2):  # squaring off can leave a fin across the seam narrower than a wall: open again
                wide = _open(_square_off(wide, cell, seam_sides, min_wall), r)
            if not wide.is_empty():
                pieces.append(wide)
    return mf.CrossSection.batch_boolean(pieces, mf.OpType.Add) if pieces else cs


def _open_at_edges(z: np.ndarray, n: int) -> np.ndarray:
    """Lower ground that reaches less than n pixels in from an edge of this block to the level beside it.

    A straight run of n pixels across, and one down, must fit under the ground with nothing beyond the edge;
    a strip narrower than that along an edge is what a tile cut would leave thinner than a wall. Only the
    band of n pixels along the edges changes, and a wide area keeps its corners.
    """
    out = z.copy()
    low = float(z.min()) - 1e3
    across = ndimage.grey_opening(z, size=(1, n), mode="constant", cval=low)
    down = ndimage.grey_opening(z, size=(n, 1), mode="constant", cval=low)
    for sl, opened in (((slice(None), slice(0, n)), across), ((slice(None), slice(-n, None)), across),
                       ((slice(0, n), slice(None)), down), ((slice(-n, None), slice(None)), down)):
        out[sl] = np.minimum(out[sl], opened[sl])
    return out


def _printable_ground(z: np.ndarray, wall_r_px: float, gap_r_px: float, cols: list[int], rows: list[int]
                      ) -> tuple[np.ndarray, int, int]:
    """Ground with no ridge thinner than a wall and no groove narrower than the gap, and, per tile along its
    edges, no strip that the cut leaves thinner than a wall. Returns it and the pixels lowered and raised.

    The edge rule goes last: it only lowers ground, and ground it lowers at a seam looks like a groove that
    filling would raise again.
    """
    opened = ndimage.grey_opening(z, footprint=_disk(wall_r_px), mode="nearest")
    closed = ndimage.grey_closing(opened, footprint=_disk(gap_r_px), mode="nearest")
    n = 2 * max(1, int(round(wall_r_px))) + 1
    out = closed
    # lowering a seam line can leave the neighbouring tile a short strip in turn: repeat until nothing changes
    # (each pass only lowers, so it settles; a few passes in practice)
    for _ in range(EDGE_PASSES):
        nxt = _per_tile(lambda b: _open_at_edges(b, n), out, cols, rows)
        settled = np.abs(nxt - out).max() < 1e-9
        out = nxt
        if settled:
            break
    lowered = int((((z - opened) > 0.05) | ((closed - out) > 0.05)).sum())
    return out, lowered, int(((closed - opened) > 0.05).sum())


def _per_tile(fn, z: np.ndarray, cols: list[int], rows: list[int]) -> np.ndarray:
    """Apply a raster filter to each tile on its own, so it treats tile seams as edges.

    Neighbouring tiles share the grid points on their seam; there the lower result wins, so no tile keeps a
    strip of its neighbour's higher ground.
    """
    out = np.full(z.shape, np.inf)
    for r0, r1 in zip(rows[:-1], rows[1:]):
        for c0, c1 in zip(cols[:-1], cols[1:]):
            sl = (slice(r0, r1 + 1), slice(c0, c1 + 1))
            out[sl] = np.minimum(out[sl], fn(z[sl]))
    return out


def _unpinch(cs: mf.CrossSection, eps: float = 0.02) -> mf.CrossSection:
    """Separate outlines that touch at a single point (buildings meeting corner to corner).

    A pinch point extrudes to an edge shared by four faces, which no slicer or checker reads as a
    closed solid. Shrinking and regrowing by 0.02 mm with rounded joins opens each pinch by a hair.
    """
    return cs.offset(-eps, mf.JoinType.Round, circular_segments=8).offset(
        eps, mf.JoinType.Round, circular_segments=8).simplify(0.005)


def _groups(regions: list[mf.CrossSection], gap: float) -> list[list[int]]:
    """Indices of footprints closer to each other than the gap, directly or through neighbours."""
    grown = [cs.offset(gap / 2 + 1e-3, mf.JoinType.Miter) for cs in regions]
    bb = np.array([g.bounds() for g in grown]).reshape(-1, 4)  # x0, y0, x1, y1
    order = np.argsort(bb[:, 0], kind="stable")
    starts = bb[order, 0]
    parent = list(range(len(regions)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for k, i in enumerate(order):
        # boxes that start before this one ends along x, then overlap it along y, then really touch it
        cand = order[k + 1:np.searchsorted(starts, bb[i, 2], side="right")]
        cand = cand[(bb[cand, 1] <= bb[i, 3]) & (bb[i, 1] <= bb[cand, 3])]
        for j in cand:
            if root(i) != root(j) and not (grown[i] ^ grown[j]).is_empty():
                parent[root(i)] = root(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(regions)):
        groups.setdefault(root(i), []).append(i)
    return list(groups.values())


def _building_prisms(placed: list[tuple[mf.CrossSection, float]], area_in: mf.CrossSection, min_gap: float,
                     z0: float, deadline: Deadline | None = None) -> tuple[list[mf.Manifold], float]:
    """Prisms for the buildings, joined into blocks the way a model maker would.

    Buildings closer than the minimum gap form a group, such as a terrace or a block with party walls; a
    free-standing building is a group of one. Within a group there is one prism per roof height, covering
    every footprint of the group at least that tall. Footprints are merged in 2D first, so neighbours sharing a
    party wall become one block, and the prisms nest instead of touching; each higher level is inset by a hair
    more than the one below, so nested walls never coincide. Each level is closed by half the minimum gap, so
    a gap too narrow to print fills up to the lower neighbour's height. Roofs are rounded to whole print
    layers, which is as fine as the printer goes. Prisms start inside the terrain base (z0), never on the
    model's bottom face.

    Nesting only within groups keeps the geometry in proportion to the number of buildings. Nesting every
    building into every lower roof height of the whole site grew with its square: 1,300 buildings gave 59
    million triangles, and a 3D union too big to finish.
    Returns the prisms and the largest area filled at one level, in mm².
    """
    if not placed:
        return [], 0.0
    placed = [(cs, round(top / LAYER_MM) * LAYER_MM) for cs, top in placed]
    half = min_gap / 2
    prisms, filled = [], 0.0
    for members in _groups([cs for cs, _ in placed], min_gap):
        if deadline:
            deadline.check()
        group = [placed[i] for i in members]
        tops = sorted({round(top, 3) for _, top in group})
        inset = min(0.001, 0.05 / len(tops))
        for i, t in enumerate(tops):
            region = mf.CrossSection.batch_boolean([cs for cs, top in group if top >= t - 1e-6], mf.OpType.Add)
            before = region.area()
            if half > 0:
                region = region.offset(half, mf.JoinType.Miter).offset(-half, mf.JoinType.Miter)
            region = _unpinch(region)
            if i:
                region = region.offset(-inset * i, mf.JoinType.Miter)
            region = region ^ area_in
            filled = max(filled, region.area() - before)
            if not region.is_empty():
                prisms.append(region.extrude(t - z0).translate([0.0, 0.0, z0]))
    return prisms, filled


def build_site_solid(site: SiteInput, opts: SiteOptions, deadline: Deadline, max_triangles: int | None = None
                     ) -> tuple[mf.Manifold, Frame, TerrainInfo, dict[str, Any], tuple[np.ndarray, np.ndarray]]:
    """The whole site as one closed solid, and the tile edges to cut it along (see tiles).

    Tile seams are known from the start, so nothing thinner than a wall is left along them: buildings that
    barely cross a seam are trimmed back to it, and the terrain filters treat each tile's edges as edges.
    """
    f = Frame(site, opts)
    xs, ys = (site.es - f.E0) * f.k, (site.ns - f.N0) * f.k
    edges = tile_edges(float(xs[0]), float(ys[0]), float(xs[-1]), float(ys[-1]), opts.tile_mm)
    grid = Raster(float(xs[0]), float(ys[0]), float(xs[-1]), float(ys[-1]),
                  divisions=(len(edges[0]) - 1, len(edges[1]) - 1))
    cols = [int(round((e - grid.x0) / grid.rx)) for e in edges[0]]  # grid columns on the tile edges
    rows = [int(round((e - grid.y0) / grid.ry)) for e in edges[1]]
    GY, GX = np.meshgrid(grid.ys, grid.xs, indexing="ij")
    # generalise the terrain the way a model maker would: laser-scanned heights carry a few centimetres of
    # noise, which on flat ground breaks contour steps into slivers
    cell_m = float(site.es[1] - site.es[0]) if len(site.es) > 1 else 1.0
    sigma_m = SMOOTHING_M.get(opts.terrain, 0.0)
    heights = ndimage.gaussian_filter(site.heights, sigma=sigma_m / cell_m, mode="nearest") if sigma_m else site.heights
    h = RegularGridInterpolator((ys, xs), heights, bounds_error=False, fill_value=None)((GY, GX))
    h_min, h_max = float(site.heights.min()), float(site.heights.max())
    relief = (h_max - h_min) * f.k * f.ex
    info = TerrainInfo(opts.terrain, round(h_min, 2), round(h_max, 2), round(relief, 2),
                       pixel_mm=round(grid.res, 3))
    counts: dict[str, Any] = {"buildings": 0, "buildings_skipped": 0, "roads": 0, "street_parcels": 0,
                              "parcel_marked": False}

    # 1. terrain
    if opts.terrain == "flat" or relief < LAYER_MM:
        if opts.terrain != "flat":
            info.notes.append(tr("site.flat_note", relief=float(relief)))
        z = np.full(h.shape, f.base)
    elif opts.terrain == "exact":
        z = f.z(h)
        info.notes.append(tr("site.exact_note"))
    else:
        target = 3 if opts.terrain == "minimal" else 12
        req = opts.contour_interval_m
        if opts.terrain == "minimal" and not req:
            req = max((h_max - h_min) / 3, 0.1)
        interval, step = choose_interval(h_max - h_min, f.k, f.ex, req, target)
        # each step rises over one pixel across the contour line, so step walls are smooth, not toothed
        slope = np.hypot(*np.gradient(h)) + 1e-6  # metres per pixel
        z = np.full(h.shape, f.base)
        for level in np.arange(h_min + interval, h_max + 1e-9, interval):
            z += step * np.clip((h - level) / slope + 0.5, 0.0, 1.0)
        info.interval_m, info.step_mm = round(interval, 3), round(step, 2)
        info.layers_per_step = round(step / LAYER_MM, 1)
        info.levels = int(np.floor((h_max - h_min) / interval + 1e-9))
    ground = z.copy()
    deadline.check()

    # 2. building footprints (vector): clipped just inside the tile, parts thinner than a wall removed
    x0, y0, x1, y1 = float(xs[0]), float(ys[0]), float(xs[-1]), float(ys[-1])
    area_in = _rect(x0, y0, x1, y1).offset(-0.05, mf.JoinType.Miter)  # walls never on the tile's side walls
    ground_at = RegularGridInterpolator((grid.ys, grid.xs), ground, bounds_error=False, fill_value=None)
    placed: list[tuple[mf.CrossSection, float]] = []
    if opts.buildings:
        r = opts.min_wall_mm / 2
        for b in site.buildings:
            rings = [f.xy(np.array(b["footprint"]))] + [f.xy(np.array(x)) for x in b.get("holes", [])]
            inside = mf.CrossSection(rings, mf.FillRule.EvenOdd) ^ area_in  # courtyards stay open
            kept = inside.offset(-r, mf.JoinType.Miter).offset(r, mf.JoinType.Square).simplify(0.01) ^ area_in
            kept = _trim_at_seams(kept, edges[0][1:-1], edges[1][1:-1], opts.min_wall_mm, (x0, y0, x1, y1))
            if kept.is_empty() or kept.area() < opts.min_wall_mm ** 2:
                counts["buildings_skipped"] += 1
                continue
            # sit on the lowest ground under the footprint, so nothing floats
            pts = np.vstack([np.asarray(q) for q in kept.to_polygons()])
            pts = np.clip(np.vstack([pts, pts.mean(axis=0, keepdims=True)]), [x0, y0], [x1, y1])
            g = float(np.min(ground_at(np.column_stack([pts[:, 1], pts[:, 0]]))))
            placed.append((kept, g + (b["top_h"] - b["base_h"]) * f.k))
            counts["buildings"] += 1
        deadline.check()
    built = np.zeros(z.shape, dtype=bool)
    for cs, _ in placed:
        built |= grid.coverage([np.asarray(q) for q in cs.to_polygons()]) > 0
    clear = ndimage.uniform_filter(
        (~ndimage.binary_dilation(built, structure=_disk(grid.px(opts.min_gap_mm)))).astype(np.float32), size=3)

    # 3. street space, carriageways, paths and the plot boundary on the raster, kept clear of buildings
    roads = streets = walks = np.zeros(z.shape, dtype=np.float32)
    near = (site.bbox[0] - 20, site.bbox[1] - 20, site.bbox[2] + 20, site.bbox[3] + 20)

    def draw(shape) -> np.ndarray:
        outer, holes = road_shapes.rings(road_shapes.clip(shape, near))
        return grid.coverage([f.xy(r) for r in outer], [f.xy(r) for r in holes]) * clear

    if opts.roads != "none" and site.roads:
        roads = draw(road_shapes.carriageways(site.roads))
        counts["roads"] = sum(road_shapes.engraved(r) for r in site.roads)
        if opts.roads == "streets" and opts.scale <= PATH_MAX_SCALE:
            walks = draw(road_shapes.paths(site.roads))
    if opts.roads == "streets" and site.land_parcels:
        streets = draw(road_shapes.street_space(site.land_parcels))
        counts["street_parcels"] = sum(road_shapes.is_road_parcel(p.get("uses", [])) for p in site.land_parcels)
    plot = np.zeros(z.shape, dtype=np.float32)
    if opts.mark_parcel and site.parcels:
        polys = []
        for poly in site.parcels:
            for ring in poly:
                pts = f.xy(np.array(ring))
                if not np.allclose(pts[0], pts[-1]):
                    pts = np.vstack([pts, pts[:1]])
                polys += polyline_band(pts, PARCEL_GROOVE_MM)
        plot = grid.coverage(polys) * clear
        counts["parcel_marked"] = bool((plot > 0.5).any())
    if opts.roads == "raised":
        z = z + ROAD_DEPTH_MM * roads * (1.0 - plot) - ROAD_DEPTH_MM * plot
    else:
        z = z - np.maximum.reduce([ROAD_DEPTH_MM * roads, STREET_DEPTH_MM * streets, STREET_DEPTH_MM * walks,
                                   ROAD_DEPTH_MM * plot])

    # 4. printability of the terrain
    z, removed_px, filled_px = _printable_ground(z, grid.px(opts.min_wall_mm / 2), grid.px(opts.min_gap_mm / 2),
                                                 cols, rows)
    removed, filled = removed_px * grid.res ** 2, filled_px * grid.res ** 2
    deadline.check()

    # 5. mesh the terrain, add the buildings
    # A cut exactly through a row of grid points can leave vertices a few nanometres apart where a groove crosses
    # the seam; STL keeps 32-bit floats, so reading the tile back merged them into a pinch (not watertight,
    # several bodies). Nudge the seam's grid line aside: the cut then crosses triangles, never vertices.
    mesh_xs, mesh_ys = grid.xs.copy(), grid.ys.copy()
    mesh_xs[cols[1:-1]] -= SEAM_NUDGE_MM
    mesh_ys[rows[1:-1]] -= SEAM_NUDGE_MM
    solid = _heightfield(mesh_xs, mesh_ys, z).simplify(SIMPLIFY_MM)
    prisms, gaps_closed = _building_prisms(placed, area_in, opts.min_gap_mm, f.base / 2, deadline)
    if prisms:
        deadline.check()
        # the union runs in one native call that no deadline can interrupt: refuse one that is too big
        triangles = sum(p.num_tri() for p in prisms)
        if max_triangles and triangles > max_triangles:
            raise ArchiError(
                f"The {len(placed)} buildings would need {triangles:,} triangles, more than the "
                f"{max_triangles:,} Archi joins in one go. Use a smaller area or a smaller scale (a larger "
                "denominator), leave buildings out, or raise ARCHI_MAX_TRIANGLES.")
        solid = mf.Manifold.batch_boolean([solid, *prisms], mf.OpType.Add)
        pieces = solid.decompose()
        if len(pieces) > 1:
            solid = max(pieces, key=lambda m: m.volume())
    counts["thin_removed_mm2"] = round(removed, 1)
    counts["gaps_filled_mm2"] = round(filled + gaps_closed, 1)
    # collapse sub-micrometre slivers from the 2D offsets; nothing moves more than 0.01 mm
    return solid.simplify(0.01), f, info, counts, edges


def tile_edges(x0: float, y0: float, x1: float, y1: float, tile_mm: tuple[float, float] | None
               ) -> tuple[np.ndarray, np.ndarray]:
    """Edges of the fewest equal tiles of at most tile_mm that cover the model; one tile when tile_mm is None."""
    nx = max(1, math.ceil((x1 - x0) / tile_mm[0] - 1e-9)) if tile_mm else 1
    ny = max(1, math.ceil((y1 - y0) / tile_mm[1] - 1e-9)) if tile_mm else 1
    return np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1)


def tiles(solid: mf.Manifold, edges: tuple[np.ndarray, np.ndarray]) -> list[tuple[str, mf.Manifold]]:
    """Split the model along the tile edges build_site_solid used."""
    xs, ys = edges
    nx, ny = len(xs) - 1, len(ys) - 1
    if nx == ny == 1:
        return [("site", solid)]
    out = []
    for r in range(ny):
        for c in range(nx):
            t = solid
            if c > 0:
                t = t.trim_by_plane((1.0, 0.0, 0.0), float(xs[c]))
            if c < nx - 1:
                t = t.trim_by_plane((-1.0, 0.0, 0.0), -float(xs[c + 1]))
            if r > 0:
                t = t.trim_by_plane((0.0, 1.0, 0.0), float(ys[r]))
            if r < ny - 1:
                t = t.trim_by_plane((0.0, -1.0, 0.0), -float(ys[r + 1]))
            if not t.is_empty():
                out.append((f"site-r{r + 1}c{c + 1}", t))
    return out
