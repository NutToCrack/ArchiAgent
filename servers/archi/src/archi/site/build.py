"""Turn the downloaded site data into a printable solid.

Two techniques, each used where it is robust:

- Terrain, green areas, sidewalks, roads and the plot groove are one height per point, drawn as a fine raster
  (about 0.1-0.2 mm per pixel on the model) and meshed as a closed heightfield. Like a model maker's city model,
  the levels are cheated so they read: green +0.4 mm, plots 0, sidewalks -0.2 mm, carriageways -0.6 mm.
  Printability is enforced on the raster with grey-level morphology: an opening with a disk the size of the
  minimum wall removes ridges and slivers, a closing with a disk the size of the minimum gap fills grooves too
  tight to print.
- Buildings are vector prisms with true vertical walls: footprints merged in 2D into blocks, one prism
  per roof height within each group of touching buildings, unioned onto the terrain.
- Bridges are vector decks across the gap the elevation model leaves under them, at the height of the road
  where it reaches their ends, with piers where a print needs them (see bridges.py).
- Trees are clusters of balls on a trunk no thinner than the printer's target wall, so a slicer never drops the
  trunk (see greenery.model_tree); unlike the CAD export, they are stylised, not measured.

Model frame: x = (E - E0) * k, y = (N - N0) * k, with (E0, N0) the centre of the area and
k = 1000 / scale millimetres per metre. Terrain height H maps to
z = base_mm + (H - H_0) * k * exaggeration, with H_0 the lowest ground, or datum_h when given: neighbouring jobs
of a grid built with the same datum_h share one height frame and one set of contour levels, so they meet flush.
Buildings keep their true height above the ground.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field
from typing import Any

import manifold3d as mf
import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator
from shapely.geometry import LineString

from ..model import mfx
from ..config import ArchiError, Deadline
from ..i18n import tr
from . import bridges as bridge_shapes
from . import greenery as green_shapes
from . import roads as road_shapes

LAYER_MM = 0.2
ROAD_DEPTH_MM = 0.6  # three layers: reads clearly, prints without supports
STREET_DEPTH_MM = 0.2  # sidewalks and footpaths: one layer, so carriageways step down again
GREEN_RAISE_MM = 0.4  # green areas: two layers above the plots, so lawns and woods read against paving
PATH_MAX_SCALE = 1000  # footpaths are engraved at 1:1000 and larger; smaller, they read as noise
PARCEL_GROOVE_MM = 1.0
MAX_PIXELS = 2_500_000  # keeps memory and time modest on an 8 GB laptop
FINEST_PIXEL_MM = 0.1
SIMPLIFY_MM = 0.02  # flat roofs and terraces collapse to a few triangles; nothing moves more than this
TERRAIN_PRESETS = ("flat", "minimal", "contour", "exact")
SMOOTHING_M = {"contour": 2.0, "minimal": 4.0, "exact": 0.7}  # Gaussian sigma on the ground, per preset
ROAD_MODES = ("streets", "engraved", "raised", "none")
DECK_MIN_MM = 1.0  # a deck is never thinner, five layers: stiff enough to bridge a span
PIER_M = 1.2  # a pier's thickness along the deck; never thinner than 1.5 minimum walls
MAX_SPAN_MM = 40.0  # longest deck span left without a pier: most printers bridge this without supports
# Terraces, streets and road grooves all lie on whole layers. A deck's top half a layer above the road, and a
# deck of whole layers, never lie flush with any of them: faces that nearly coincide leave vertices a few
# nanometres apart, which the STL's 32-bit floats merge into a tile that is no longer closed.
DECK_LIFT_MM = LAYER_MM / 2
ROUND_SEGMENTS = 24  # per full circle, in the small round offsets that shape decks, piers and fills
SLIVER_MM = 0.04  # notches this deep or less, from clipping one outline to another, are filled
PIER_INSET_MM = 0.02  # a pier's sides stay this far inside the deck's, so no faces coincide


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
    street_land: dict[str, Any] | None = None  # BDOT10k land under roads and squares (street_land.json)
    greenery: dict[str, Any] | None = None  # BDOT10k greenery: high, medium, low polygons (greenery.json)
    cover: dict[str, Any] | None = None  # OpenStreetMap land cover and water (osm.json)
    trees: list[dict[str, Any]] = field(default_factory=list)  # GUGiK's trees (trees.json, see greenery.trees_in)
    tree_crowns: dict[str, np.ndarray] | None = None  # their crowns as scanned (trees.npz)
    slopes: list[dict[str, Any]] = field(default_factory=list)  # BDOT10k slopes and earthworks (slopes.json)
    deck_heights: list[list[float]] = field(default_factory=list)  # surface-model samples on bridges (deck_heights.json)
    surface: dict[str, np.ndarray] | None = None  # the surface model: es, ns, heights (surface.npz)
    lanes: dict[str, Any] | None = None  # lane lines and zebra crossings (lanes.json, see lanes.py)
    outline: list[list[float]] | None = None  # the area, when jobs joined leave part of bbox empty (site/join.py)
    off_road: list[dict[str, Any]] = field(default_factory=list)  # paint past the kerbs (site/kerb_fit.py)


@dataclass
class SiteOptions:
    scale: int
    terrain: str = "flat"  # the relief only when asked for: contour (layered), minimal, or exact (real)
    contour_interval_m: float | None = None
    vertical_exaggeration: float = 1.0
    buildings: bool = True
    trees: bool = True
    greenery: bool = True  # green areas raised GREEN_RAISE_MM
    target_wall_mm: float = 1.2  # a tree's trunk is never thinner
    roads: str = "streets"
    bridges: bool = True
    mark_parcel: bool = True
    base_mm: float = 3.0
    min_wall_mm: float = 0.8
    min_gap_mm: float = 0.5
    tile_mm: tuple[float, float] | None = None  # usable bed per tile; None builds one piece
    datum_h: float | None = None  # height at the top of the base (z = base_mm); None: the lowest ground
    assets: list[dict[str, Any]] = field(default_factory=list)  # library assets placed on this site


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
    datum_h: float | None = None
    notes: list[str] = field(default_factory=list)


class Frame:
    def __init__(self, site: SiteInput, opts: SiteOptions):
        e0, n0, e1, n1 = site.bbox
        self.E0, self.N0 = (e0 + e1) / 2, (n0 + n1) / 2
        self.k = 1000.0 / opts.scale
        # the height at z = base: the site's lowest point, or the datum a grid of jobs shares
        self.h_min = float(np.min(site.heights)) if opts.datum_h is None else float(opts.datum_h)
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
    man = mfx.from_mesh(mesh)
    if man.is_empty():
        raise ArchiError("Could not build the site surface: it isn't a closed solid.")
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


def _close(cs: mf.CrossSection, e: float) -> mf.CrossSection:
    """Fill notches narrower than 2e, such as a clip leaves where two outlines run along each other."""
    if cs.is_empty():
        return cs
    return mfx.offset(mfx.offset(cs, e, mf.JoinType.Round, ROUND_SEGMENTS), -e, mf.JoinType.Round, ROUND_SEGMENTS)


def _open_round(cs: mf.CrossSection, r: float) -> mf.CrossSection:
    """Remove whatever is narrower than 2r, rounding off corners sharper than a right angle: a disk of radius r
    fits everywhere inside, so no wedge is thinner than 2r. (Not intersected with cs again: where its edges run
    along cs's, that would cut notches a few micrometres deep.) Arcs get ROUND_SEGMENTS: by default an arc this
    small gets three or four, and the opening cuts jags instead of rounding."""
    if cs.is_empty():
        return cs
    return mfx.offset(mfx.offset(cs, -r, mf.JoinType.Round, ROUND_SEGMENTS), r, mf.JoinType.Round, ROUND_SEGMENTS)


def _open_along(cs: mf.CrossSection, axis: int, length: float) -> mf.CrossSection:
    """Remove what reaches less than length along one axis (0 = x, 1 = y), measured in straight lines.

    Squashed SQUASH times along the axis, a round opening of radius length / 2 / SQUASH works like a flat
    one: in real size a 0.8 mm by 0.016 mm ellipse that must fit inside the outline. A wall-thick piece
    keeps its corners; the tip of a wedge, where straight lines across it are short, goes.
    """
    sx, sy = (1 / SQUASH, 1.0) if axis == 0 else (1.0, 1 / SQUASH)
    r = length / 2 / SQUASH
    squashed = cs.scale((sx, sy))
    opened = mfx.offset(mfx.offset(squashed, -r, mf.JoinType.Round, 8), r, mf.JoinType.Round, 8)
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


def _printable_ground(z: np.ndarray, wall_r_px: float, gap_r_px: float, cols: list[int], rows: list[int],
                      deadline: Deadline | None = None) -> tuple[np.ndarray, int, int]:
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
        if deadline:
            deadline.check()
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
    return mfx.offset(mfx.offset(cs, -eps, mf.JoinType.Round, 8), eps, mf.JoinType.Round, 8).simplify(0.005)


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


TREE_CLEARANCE_MM = 0.3  # a crown keeps this far from a tile seam and from the model's edge
TREE_TRIANGLES = 1_000_000  # trees get at most this many triangles; past it their balls get coarser, then the
# smallest trees go
MIN_TREE_MM = 1.5  # a tree lower than this on the model is left out
TREE_SINK_MM = 0.3  # a trunk reaches this far into the ground, so it fuses with it
ASSET_TRIANGLES = 400_000  # library assets get at most this many triangles between them
TREE_STEP_MM = (0.2, 0.3, 0.5)  # crown radius, height and crown base are rounded to these, so alike trees share
TREE_VARIANTS = 5  # one solid; this many arrangements of balls per size


def _tree_solids(site: SiteInput, f: Frame, opts: SiteOptions, grid: Raster, z: np.ndarray, built: np.ndarray,
                 on_road: np.ndarray, seams: tuple[np.ndarray, np.ndarray], outer: tuple[float, float, float, float],
                 budget: int, deadline: Deadline | None = None) -> tuple[list[mf.Manifold], int, int]:
    """A model tree (greenery.model_tree) at every scanned tree with room for one: (solids, trees, left out).

    Each keeps its scanned height and crown, on a trunk no thinner than the target wall. A crown shrinks to keep
    the minimum gap from buildings and from a neighbour it would nearly touch (a neighbour it overlaps well
    fuses with it, like trees in a grove), and to keep off tile seams and the model's edge; a crown that ends
    up no wider than its trunk is left out, as is a tree standing in a carriageway.
    """
    if not site.trees:
        return [], 0, 0
    t = site.trees
    pts = f.xy(np.array([[r["e"], r["n"]] for r in t]))
    top = np.array([r["height"] for r in t]) * f.k
    crown_r = np.array([r["crown_r"] for r in t]) * f.k
    base = np.array([max(r["crown_base"] - r["ground"], 0.0) for r in t]) * f.k
    trunk_r = np.maximum(opts.target_wall_mm / 2, np.array([r.get("trunk_d", 0.0) for r in t]) * f.k / 2)
    gap = opts.min_gap_mm
    x0, y0, x1, y1 = outer
    col = np.clip(np.round((pts[:, 0] - grid.x0) / grid.rx).astype(int), 0, len(grid.xs) - 1)
    row = np.clip(np.round((pts[:, 1] - grid.y0) / grid.ry).astype(int), 0, len(grid.ys) - 1)
    room = ndimage.distance_transform_edt(~built, sampling=(grid.ry, grid.rx))[row, col] - gap
    for lines, axis in ((seams[0], 0), (seams[1], 1)):
        for line in lines:
            room = np.minimum(room, np.abs(pts[:, axis] - line) - TREE_CLEARANCE_MM)
    room = np.minimum(room, np.minimum.reduce([pts[:, 0] - x0, x1 - pts[:, 0], pts[:, 1] - y0, y1 - pts[:, 1]])
                      - TREE_CLEARANCE_MM)
    radius = np.minimum(crown_r, 0.45 * top)
    if len(pts) > 1:
        from scipy.spatial import cKDTree

        d = cKDTree(pts).query(pts, k=2)[0][:, 1]
        apart = radius < d / 2 + gap / 2  # too close to fuse well: leave a printable gap instead
        radius = np.where(apart, np.minimum(radius, (d - gap) / 2), radius)
    radius = np.minimum(radius, room)
    keep = ((radius >= np.maximum(0.9, 1.5 * trunk_r)) & (top >= MIN_TREE_MM) & ~on_road[row, col])
    ground = RegularGridInterpolator((grid.ys, grid.xs), z, bounds_error=False, fill_value=None)
    order = np.flatnonzero(keep)
    order = order[np.argsort(-radius[order], kind="stable")]  # the biggest first: they stay if the budget runs out
    rs, ts, bs = TREE_STEP_MM
    keys = [(round(radius[i] / rs) * rs, round(top[i] / ts) * ts, round(min(base[i], top[i]) / bs) * bs,
             round(float(trunk_r[i]), 2), zlib.crc32(t[i]["id"].encode()) % TREE_VARIANTS if "id" in t[i] else 0)
            for i in order]
    facet = green_shapes.BALL_FACET_MM
    for _ in range(4):
        shapes: dict[tuple, mf.Manifold] = {}
        for key in dict.fromkeys(keys):
            if deadline:
                deadline.check()
            r, h, b, tr_, seed = key
            shapes[key] = green_shapes.model_tree(r, h, b, tr_, seed, TREE_SINK_MM, facet)
        total = sum(shapes[k].num_tri() for k in keys)
        if total <= budget or facet > 4 * green_shapes.BALL_FACET_MM:
            break
        facet *= math.sqrt(total / budget) * 1.1
    solids, used = [], 0
    for i, key in zip(order, keys):
        n = shapes[key].num_tri()
        if used + n > budget:
            break
        x, y, tr_ = float(pts[i, 0]), float(pts[i, 1]), float(trunk_r[i])
        g = float(np.min(ground(np.column_stack([y + np.array([0, 0, 0, tr_, -tr_]),
                                                 x + np.array([0, tr_, -tr_, 0, 0])]))))
        solids.append(shapes[key].translate((x, y, g)))
        used += n
    return solids, len(solids), len(t) - len(solids)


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
    million triangles, and a 3D union too big to finish. Within a group, the footprints at or above each roof
    height are joined from the top down, each tier once onto the tiers above it, rather than all over again
    for every roof height. The deadline is checked for every tier, so a big group can't run on unchecked.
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
        tiers: dict[float, list[mf.CrossSection]] = {}
        for i in members:
            cs, top = placed[i]
            tiers.setdefault(round(top, 3), []).append(cs)
        tops = sorted(tiers)
        at_least: dict[float, mf.CrossSection] = {}
        above: list[mf.CrossSection] = []
        for t in reversed(tops):
            if deadline:
                deadline.check()
            at_least[t] = mf.CrossSection.batch_boolean(tiers[t] + above, mf.OpType.Add)
            above = [at_least[t]]
        inset = min(0.001, 0.05 / len(tops))
        for i, t in enumerate(tops):
            if deadline:
                deadline.check()
            region = at_least.pop(t)
            before = region.area()
            if half > 0:
                region = region.offset(half, mf.JoinType.Miter).offset(-half, mf.JoinType.Miter)
            region = _unpinch(region)
            if i:
                region = region.offset(-inset * i, mf.JoinType.Miter)
            region = region ^ area_in
            filled = max(filled, region.area() - before)
            if not region.is_empty():
                prisms.append(mfx.extrude(region, t - z0).translate([0.0, 0.0, z0]))
    return prisms, filled


def deck_clearance(opts: SiteOptions) -> float:
    """Under a deck, the ground fills up to it where the opening is lower than this, so what stays open under a
    deck is never a slot too narrow to print; a deck that nowhere clears the ground by this much is no deck."""
    return 2 * opts.min_gap_mm


def deck_thickness(f: Frame, opts: SiteOptions) -> float:
    return math.ceil(max(bridge_shapes.DECK_M * f.k, DECK_MIN_MM, opts.min_wall_mm) / LAYER_MM - 1e-9) * LAYER_MM


def _deck_offset(kind: str, opts: SiteOptions) -> float:
    """Where a deck's top sits against the ground at its ends: on the road surface as the model has it there,
    lifted by DECK_LIFT_MM."""
    if kind == "road":
        road = {"streets": -ROAD_DEPTH_MM, "engraved": -ROAD_DEPTH_MM, "raised": ROAD_DEPTH_MM}.get(opts.roads, 0.0)
    elif kind == "path" and opts.roads == "streets" and opts.scale <= PATH_MAX_SCALE:
        road = -STREET_DEPTH_MM
    else:
        road = 0.0
    return road + DECK_LIFT_MM


def _decks(site: SiteInput, f: Frame, opts: SiteOptions, grid: Raster, ground: np.ndarray, exact: np.ndarray
           ) -> tuple[list[tuple[bridge_shapes.Deck, float]], list[bridge_shapes.Deck]]:
    """Bridges as decks: (decks that clear the ground, with their top's offset; decks that don't). A deck with
    no abutment in the area is a placeholder (Deck.estimated). ground is the model's terrain, exact the real
    ground in the same frame, on which headroom over the ways beneath is worked out.

    A deck whose underside nowhere clears the ground by deck_clearance carries a way the elevation model already
    has, as over a culvert, on a low viaduct the scan kept, or where the scan predates the bridge: that way is
    engraved like any other.
    """
    levels = ("road", "rail") + (("path",) if opts.scale <= PATH_MAX_SCALE else ())
    at = RegularGridInterpolator((grid.ys, grid.xs), ground, bounds_error=False, fill_value=np.nan)
    at_exact = RegularGridInterpolator((grid.ys, grid.xs), exact, bounds_error=False, fill_value=np.nan)

    def ground_at(p: np.ndarray) -> np.ndarray:
        return at(np.column_stack([p[:, 1], p[:, 0]]))

    def true_at(p: np.ndarray) -> np.ndarray:
        return at_exact(np.column_stack([p[:, 1], p[:, 0]]))

    thick = deck_thickness(f, opts)
    real, low = [], []
    water = bridge_shapes.water_shapes(site.cover, f.xy)
    for d in bridge_shapes.find_decks(site.roads, levels, f.xy, f.k, ground_at, f.k * f.ex, true_at, water):
        if not d.usable:
            continue  # no ground under it in the area: it only passes the area by
        off = _deck_offset(d.kind, opts)
        pts = np.vstack([bridge_shapes.sample_chain(c, 0.5)[1] for c in d.chains])
        g = ground_at(pts)
        ok = np.isfinite(g)
        if ok.any() and float(np.max(d.top(pts[ok], off) - thick - g[ok])) >= deck_clearance(opts):
            real.append((d, off))
        else:
            low.append(d)
    return real, low


def _mask_outline(mask: np.ndarray, grid: Raster, smooth: float) -> mf.CrossSection:
    """A pixel mask as a cross-section in model millimetres, each pixel the square around its grid point, with
    its pixel steps rounded off by smooth."""
    rects = []
    for r in np.flatnonzero(mask.any(axis=1)):
        edge = np.diff(np.r_[0, mask[r].astype(np.int8), 0])
        y0, y1 = grid.ys[r] - grid.ry / 2, grid.ys[r] + grid.ry / 2
        for a, b in zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)):
            rects.append(_rect(grid.xs[a] - grid.rx / 2, y0, grid.xs[b - 1] + grid.rx / 2, y1))
    if not rects:
        return mf.CrossSection()
    cs = mf.CrossSection.batch_boolean(rects, mf.OpType.Add)
    return cs.offset(smooth, mf.JoinType.Round).offset(-2 * smooth, mf.JoinType.Round).offset(smooth, mf.JoinType.Round)


def _bridge_solids(decks: list[tuple[bridge_shapes.Deck, float]], f: Frame, opts: SiteOptions, grid: Raster,
                   z: np.ndarray, below: np.ndarray, edges: tuple[np.ndarray, np.ndarray],
                   area_in: mf.CrossSection) -> tuple[list[mf.Manifold], int, int]:
    """Decks, piers and fills as solids.

    Returns (solids, decks built, piers). Decks are trimmed at the seams like buildings. Where the gap between a
    deck and the ground under it is too low to print open, near an abutment, a fill stands under the deck: a
    solid from the ground into the deck, with upright sides under the deck's own. (Raising the ground there
    instead left a sawtooth of pixel-wide teeth wherever the fill's edge ran at an angle to the grid.) Piers (see
    bridges.pier_plan) stand where a seam or the model's edge cuts a deck in the air, flush with the cut, and
    along spans longer than MAX_SPAN_MM, off the carriageways and tracks below (below: how much of each pixel
    they cover) wherever there is room.
    """
    ex, ey = edges
    x0, y0, x1, y1 = float(ex[0]), float(ey[0]), float(ex[-1]), float(ey[-1])
    c = SEAM_CLEARANCE_MM
    thick = deck_thickness(f, opts)
    t = max(PIER_M * f.k, 1.5 * opts.min_wall_mm)
    r = opts.min_wall_mm / 2
    filled = z.copy()  # the ground with the fills, for placing piers
    built = []
    for d, off in decks:
        # closed, so no notch (as between ramps that part) is a slot too narrow to print; opened, so no wing is
        # too thin
        cs = bridge_shapes.to_cross_section(d.outline) ^ area_in
        cs = cs.offset(0.6 * opts.min_gap_mm, mf.JoinType.Round).offset(-0.6 * opts.min_gap_mm, mf.JoinType.Round)
        cs = cs.offset(-r, mf.JoinType.Miter).offset(r, mf.JoinType.Square) ^ area_in
        cs = _trim_at_seams(cs, ex[1:-1], ey[1:-1], opts.min_wall_mm, (x0, y0, x1, y1))
        if cs.is_empty() or cs.area() < opts.min_wall_mm ** 2:
            continue
        under = grid.coverage([np.asarray(q) for q in cs.to_polygons()]) > 0.5
        rr, cc = np.nonzero(under)
        bottom = np.full(z.shape, np.inf)
        bottom[rr, cc] = d.top(np.column_stack([grid.xs[cc], grid.ys[rr]]), off) - thick
        # the fill: where the opening is low, in a shape with no fin or slot under a wall
        wall = _disk(grid.px(opts.min_wall_mm / 2))
        low = ndimage.binary_closing(under & (bottom - z < deck_clearance(opts)), structure=wall) & under
        low = ndimage.binary_opening(low, structure=wall)
        fill = mf.CrossSection()
        if low.any():
            fill = _close(_mask_outline(low, grid, grid.res) ^ cs, SLIVER_MM).offset(-PIER_INSET_MM, mf.JoinType.Miter)
            fill = _open_round(fill, 1.1 * r)
            filled[low] = np.maximum(filled[low], bottom[low] + 0.4 * thick)
        # an abutment under each end that meets the ground, whatever the opening: a deck end never hangs in the air
        # above a slope that falls away (the fill above stands only where the opening is too low to print)
        reach = max(bridge_shapes.ABUTMENT_LEN_M * f.k, 4 * opts.min_wall_mm)
        feet = [bridge_shapes.to_cross_section(g) ^ cs for g in bridge_shapes.abutment_feet(d, reach)]
        feet = [_open_round(g, 1.1 * r) for g in feet if not g.is_empty()]
        feet = [g for g in feet if not g.is_empty()]
        if feet:
            fill = mf.CrossSection.batch_boolean([fill, *feet] if not fill.is_empty() else feet, mf.OpType.Add)
        built.append((d, off, cs, fill))

    ground = RegularGridInterpolator((grid.ys, grid.xs), filled, bounds_error=False, fill_value=np.nan)
    taken = RegularGridInterpolator((grid.ys, grid.xs), below, method="nearest", bounds_error=False, fill_value=0.0)
    solids: list[mf.Manifold] = []
    piers = 0
    big = 1e4
    for d, off, cs, fill in built:
        def top(p: np.ndarray, d=d, off=off) -> np.ndarray:
            return d.top(p, off)

        solids.append(bridge_shapes.deck_solid(cs, top, thick, step=2.0))
        if not fill.is_empty():
            # into the deck, clear of its faces and of the piers' tops
            solids.append(bridge_shapes.pier_solid(fill, top, f.base / 2, 0.4 * thick, step=2.0))
        feet: list[mf.CrossSection] = []
        for chain, hw in zip(d.chains, d.half_width):
            s, pts, tan = bridge_shapes.sample_chain(chain, min(0.5, t / 2))
            g = ground(pts[:, ::-1])
            up = np.isfinite(g) & (top(pts) - thick - g >= opts.min_gap_mm)
            inside = (pts[:, 0] > x0 + c) & (pts[:, 0] < x1 - c) & (pts[:, 1] > y0 + c) & (pts[:, 1] < y1 - c)
            col, row = np.searchsorted(ex, pts[:, 0]), np.searchsorted(ey, pts[:, 1])
            piece = np.where(inside, row * (len(ex) + 1) + col, -1)
            nrm = np.column_stack([-tan[:, 1], tan[:, 0]])
            u, v = np.linspace(-hw, hw, 9), np.linspace(-t / 2, t / 2, 3)
            probe = (pts[:, None, None, :] + nrm[:, None, None, :] * u[None, :, None, None]
                     + tan[:, None, None, :] * v[None, None, :, None]).reshape(-1, 2)
            free = taken(probe[:, ::-1]).reshape(len(pts), -1).max(axis=1) < 0.05
            for k, why, nb in bridge_shapes.pier_plan(s, up, piece, free, MAX_SPAN_MM, t / 2 + c):
                p = pts[k]
                if why == "seam":
                    # a wall under the cut end, flush with the seam or the model's edge it was cut at
                    window = _rect(p[0] - 2 * hw - t, p[1] - 2 * hw - t, p[0] + 2 * hw + t, p[1] + 2 * hw + t)
                    bands = []
                    if col[k] != col[nb]:
                        e = float(ex[col[k]] if pts[nb, 0] > p[0] else ex[col[k] - 1])
                        bands.append(_rect(e - c - t, -big, e - c, big) if pts[nb, 0] > p[0]
                                     else _rect(e + c, -big, e + c + t, big))
                    if row[k] != row[nb]:
                        e = float(ey[row[k]] if pts[nb, 1] > p[1] else ey[row[k] - 1])
                        bands.append(_rect(-big, e - c - t, big, e - c) if pts[nb, 1] > p[1]
                                     else _rect(-big, e + c, big, e + c + t))
                    if not bands:  # left the model past a corner: fall back to a pier across the deck
                        bands = [mf.CrossSection([np.array([p - tan[k] * t / 2 - nrm[k] * 2 * hw,
                                                            p + tan[k] * t / 2 - nrm[k] * 2 * hw,
                                                            p + tan[k] * t / 2 + nrm[k] * 2 * hw,
                                                            p - tan[k] * t / 2 + nrm[k] * 2 * hw])])]
                    foot = mf.CrossSection.batch_boolean(bands, mf.OpType.Add) ^ window
                else:
                    foot = mf.CrossSection([np.array([p - tan[k] * t / 2 - nrm[k] * 1.5 * hw,
                                                      p + tan[k] * t / 2 - nrm[k] * 1.5 * hw,
                                                      p + tan[k] * t / 2 + nrm[k] * 1.5 * hw,
                                                      p - tan[k] * t / 2 + nrm[k] * 1.5 * hw])])
                    ci, ri = int(np.clip(col[k], 1, len(ex) - 1)), int(np.clip(row[k], 1, len(ey) - 1))
                    foot = foot ^ _rect(ex[ci - 1] + c, ey[ri - 1] + c, ex[ci] - c, ey[ri] - c)
                foot = _open(foot ^ cs, r)
                if not foot.is_empty() and foot.area() >= opts.min_wall_mm ** 2:
                    feet.append(foot)
        # piers that touch (where a deck crosses two seams at a corner, or chains meet) become one, and so do
        # piers closer than a printable gap; none grows across a seam, and where a seam cuts one at an angle its
        # corner is rounded off, not left a wedge too thin to print
        if not feet:
            continue
        g = opts.min_gap_mm
        joined = mf.CrossSection.batch_boolean(feet, mf.OpType.Add)
        joined = _close(_close(joined, g) ^ cs, SLIVER_MM)
        seams = [_rect(e - c, -big, e + c, big) for e in ex[1:-1]] + [_rect(-big, e - c, big, e + c) for e in ey[1:-1]]
        if seams:
            joined = joined - mf.CrossSection.batch_boolean(seams, mf.OpType.Add)
        joined = _open_round(joined, 1.1 * r)
        for foot in joined.decompose():
            foot = foot.offset(-PIER_INSET_MM, mf.JoinType.Miter)
            if foot.is_empty():
                continue
            q = np.vstack([np.asarray(x) for x in foot.to_polygons()])
            if float(np.min(top(q))) - 0.4 * thick > f.base / 2:
                # into the deck, above the raised ground, its top following the deck's
                solids.append(bridge_shapes.pier_solid(foot, top, f.base / 2, 0.4 * thick, step=2.0))
                piers += 1
    return solids, len(built), piers


ASSET_SINK_MM = 0.2  # an asset reaches this far into the ground, so it fuses with it
MIN_ASSET_MM = 2.0  # an asset shorter than this on the model is left out: at 1:1000 a car is 4 mm long


def _asset_solids(instances: list[dict[str, Any]], f: Frame, opts: SiteOptions, grid: Raster, z: np.ndarray,
                  seams: tuple[np.ndarray, np.ndarray], outer: tuple[float, float, float, float],
                  budget: int, deadline: Deadline | None = None) -> tuple[list[mf.Manifold], int, list[str]]:
    """Library assets at this scale, standing on the model's ground: (solids, placed, why the rest are not).

    An asset is somebody else's mesh, so it is let into a print only when the library measured it watertight and
    in one piece, and only when it is big enough at this scale to come out as the thing it is. It never crosses
    a tile seam or the model's edge: half a car is worse than no car.
    """
    from .. import assets as library

    if not instances:
        return [], 0, []
    ground = RegularGridInterpolator((grid.ys, grid.xs), z, bounds_error=False, fill_value=None)
    x0, y0, x1, y1 = outer
    cache: dict[str, tuple[dict[str, Any], np.ndarray, np.ndarray]] = {}
    solids: list[mf.Manifold] = []
    left_out: dict[str, int] = {}
    triangles = 0
    for item in instances:
        if deadline:
            deadline.check()
        key = f"{item['category']}/{item['asset']}"
        if key not in cache:
            entry = library.get(item["asset"], item["category"])
            mesh = library.mesh_of(entry)
            cache[key] = (entry, np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces))
        entry, verts, faces = cache[key]
        size = [v * f.k for v in entry["size_m"]]
        if not entry.get("print_ready"):
            left_out[tr("site.asset_open", name=entry["name"])] = left_out.get(
                tr("site.asset_open", name=entry["name"]), 0) + 1
            continue
        if max(size) < MIN_ASSET_MM or min(size[0], size[1]) < opts.min_wall_mm:
            reason = tr("site.asset_small", name=entry["name"], mm=round(max(size), 1))
            left_out[reason] = left_out.get(reason, 0) + 1
            continue
        at = f.xy(np.array([[float(item["at"][0]), float(item["at"][1])]]))[0]
        room = min(at[0] - x0, x1 - at[0], at[1] - y0, y1 - at[1])
        for lines, axis in ((seams[0], 0), (seams[1], 1)):
            for line in lines:
                room = min(room, abs(at[axis] - line))
        if room < max(size[0], size[1]) / 2 + TREE_CLEARANCE_MM:
            reason = tr("site.asset_edge", name=entry["name"])
            left_out[reason] = left_out.get(reason, 0) + 1
            continue
        if budget and triangles + len(faces) > budget:
            reason = tr("site.asset_budget", name=entry["name"])
            left_out[reason] = left_out.get(reason, 0) + 1
            continue
        pts = verts * f.k
        pts[:, :2] = pts[:, :2] @ _rotation_2d(float(item.get("rotation", 0.0))).T
        z_at = float(ground([[at[1], at[0]]])[0]) if item.get("z") is None else f.z(np.array([float(item["z"])]))[0]
        pts += np.array([at[0], at[1], z_at - float(pts[:, 2].min()) - ASSET_SINK_MM])
        man = mfx.from_mesh(mf.Mesh(vert_properties=pts.astype(np.float32),
                                    tri_verts=np.ascontiguousarray(faces, dtype=np.uint32)))
        if man.is_empty():
            reason = tr("site.asset_open", name=entry["name"])
            left_out[reason] = left_out.get(reason, 0) + 1
            continue
        solids.append(man)
        triangles += len(faces)
    notes = [note if n == 1 else f"{note} ({n}x)" for note, n in left_out.items()]
    return solids, len(solids), notes


def _rotation_2d(degrees: float) -> np.ndarray:
    a = math.radians(degrees)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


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
                       pixel_mm=round(grid.res, 3), datum_h=opts.datum_h)
    counts: dict[str, Any] = {"buildings": 0, "buildings_skipped": 0, "roads": 0, "street_parcels": 0,
                              "sidewalks_m2": 0, "green_m2": 0, "parcel_marked": False, "bridges": 0,
                              "bridge_piers": 0, "bridges_on_ground": 0, "bridges_estimated": 0, "trees": 0,
                              "trees_skipped": 0, "assets": 0}

    # 1. terrain. With a shared datum, ground above it rises even where this job alone is flat
    if opts.terrain == "flat" or (relief < LAYER_MM and opts.datum_h is None):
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
        # levels sit at datum + m * interval (the datum is this site's lowest point unless one is given)
        levels = f.h_min + interval * np.arange(1, int(np.floor((h_max - f.h_min) / interval + 1e-9)) + 1)
        # each step rises over one pixel across the contour line, so step walls are smooth, not toothed
        slope = np.hypot(*np.gradient(h)) + 1e-6  # metres per pixel
        # a level under all of this ground is a whole step everywhere: count those at once
        below = int((levels <= float(np.min(h - 0.5 * slope))).sum())
        z = np.full(h.shape, f.base + step * below)
        for level in levels[below:]:
            deadline.check()
            z += step * np.clip((h - level) / slope + 0.5, 0.0, 1.0)
        info.interval_m, info.step_mm = round(interval, 3), round(step, 2)
        info.layers_per_step = round(step / LAYER_MM, 1)
        info.levels = int((levels > h_min).sum())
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
            deadline.check()
            rings = [f.xy(np.array(b["footprint"]))] + [f.xy(np.array(x)) for x in b.get("holes", [])]
            inside = mfx.even_odd(rings) ^ area_in  # courtyards stay open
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
        deadline.check()
        built |= grid.coverage([np.asarray(q) for q in cs.to_polygons()]) > 0
    clear = ndimage.uniform_filter(
        (~ndimage.binary_dilation(built, structure=_disk(grid.px(opts.min_gap_mm)))).astype(np.float32), size=3)

    # 2b. bridges: decks where they clear the ground; the others carry roads the ground already has
    decks, low = _decks(site, f, opts, grid, ground, f.z(h)) if opts.bridges and site.roads else ([], [])
    ground_roads = site.roads + [dict(site.roads[i], brunnel="") for d in low for i in d.roads]
    counts["bridges_on_ground"] = len(low)
    counts["bridges_estimated"] = sum(1 for d, _ in decks if d.estimated)

    # 3. green areas, sidewalks, carriageways, paths and the plot boundary on the raster, kept clear of buildings
    roads = streets = walks = green = np.zeros(z.shape, dtype=np.float32)
    near = (site.bbox[0] - 20, site.bbox[1] - 20, site.bbox[2] + 20, site.bbox[3] + 20)

    def draw(shape) -> np.ndarray:
        outer, holes = road_shapes.rings(road_shapes.clip(shape, near))
        return grid.coverage([f.xy(r) for r in outer], [f.xy(r) for r in holes]) * clear

    # a strip between carriageways (a median, a gore where a ramp parts) too narrow for a ridge to print between
    # their grooves is carriageway too; a wider one stays
    strip = 0.75 * opts.min_wall_mm / f.k

    def carriageways() -> Any:
        shape = road_shapes.ground_carriageways(ground_roads, site.street_land)
        return shape.buffer(strip, quad_segs=4).buffer(-strip, quad_segs=4) if not shape.is_empty else shape

    if opts.roads != "none" and site.roads:
        roads = draw(carriageways())
        counts["roads"] = sum(road_shapes.engraved(r) for r in ground_roads)
        if opts.roads == "streets" and opts.scale <= PATH_MAX_SCALE:
            walks = draw(road_shapes.paths(ground_roads))
    inside = shapely.box(*site.bbox)
    levels = green_shapes.green_areas(site.greenery, site.cover)
    green_shape = shapely.union_all([g for g in levels.values() if not g.is_empty]) if any(
        not g.is_empty for g in levels.values()) else shapely.Polygon()
    if opts.greenery and not green_shape.is_empty:
        green = draw(green_shape)
        counts["green_m2"] = round(green_shape.intersection(inside).area)
    if opts.roads == "streets":
        walk_shape = road_shapes.sidewalks(ground_roads, site.land_parcels, site.street_land, green_shape,
                                           paths=opts.scale <= PATH_MAX_SCALE)
        if not walk_shape.is_empty:
            streets = draw(walk_shape)
            counts["sidewalks_m2"] = round(walk_shape.intersection(inside).area)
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
    # green rises where nothing is paved or engraved; where coverage is partial (an edge), in proportion
    if opts.roads == "raised":
        z = (z + ROAD_DEPTH_MM * roads * (1.0 - plot) - ROAD_DEPTH_MM * plot
             + GREEN_RAISE_MM * green * (1.0 - np.maximum(roads, plot)))
    else:
        paved = np.maximum.reduce([roads, streets, walks, plot])
        z = (z - np.maximum.reduce([ROAD_DEPTH_MM * roads, STREET_DEPTH_MM * streets, STREET_DEPTH_MM * walks,
                                    ROAD_DEPTH_MM * plot])
             + GREEN_RAISE_MM * green * (1.0 - paved))

    # 4. printability of the terrain
    z, removed_px, filled_px = _printable_ground(z, grid.px(opts.min_wall_mm / 2), grid.px(opts.min_gap_mm / 2),
                                                 cols, rows, deadline)
    removed, filled = removed_px * grid.res ** 2, filled_px * grid.res ** 2
    deadline.check()

    # 4b. bridges: decks and piers, and fills where the gap under a deck is too narrow to print
    bridge_solids: list[mf.Manifold] = []
    if decks:
        below = roads if opts.roads != "none" else draw(carriageways())
        rails = road_shapes.path_lines(site.roads, "rail", bridges=False)
        if rails:
            below = np.maximum(below, draw(shapely.union_all([LineString(x).buffer(2.5) for x in rails])))
        bridge_solids, counts["bridges"], counts["bridge_piers"] = _bridge_solids(
            decks, f, opts, grid, z, below, edges, area_in)
        deadline.check()

    # 5. mesh the terrain, add the buildings
    # A cut exactly through a row of grid points can leave vertices a few nanometres apart where a groove crosses
    # the seam; STL keeps 32-bit floats, so reading the tile back merged them into a pinch (not watertight,
    # several bodies). Nudge the seam's grid line aside: the cut then crosses triangles, never vertices.
    mesh_xs, mesh_ys = grid.xs.copy(), grid.ys.copy()
    mesh_xs[cols[1:-1]] -= SEAM_NUDGE_MM
    mesh_ys[rows[1:-1]] -= SEAM_NUDGE_MM
    solid = mfx.simplify(_heightfield(mesh_xs, mesh_ys, z), SIMPLIFY_MM)
    prisms, gaps_closed = _building_prisms(placed, area_in, opts.min_gap_mm, f.base / 2, deadline)
    prisms += bridge_solids
    triangles = sum(p.num_tri() for p in prisms)
    if opts.trees and site.trees:
        budget = min(TREE_TRIANGLES, max_triangles - triangles) if max_triangles else TREE_TRIANGLES
        tree_solids, counts["trees"], counts["trees_skipped"] = _tree_solids(
            site, f, opts, grid, z, built, roads > 0.5, (edges[0][1:-1], edges[1][1:-1]), (x0, y0, x1, y1),
            max(budget, 0), deadline)
        prisms += tree_solids
        triangles += sum(p.num_tri() for p in tree_solids)
    if opts.assets:
        budget = max(min(ASSET_TRIANGLES, max_triangles - triangles) if max_triangles else ASSET_TRIANGLES, 0)
        asset_solids, counts["assets"], asset_notes = _asset_solids(
            opts.assets, f, opts, grid, z, (edges[0][1:-1], edges[1][1:-1]), (x0, y0, x1, y1), budget, deadline)
        prisms += asset_solids
        triangles += sum(p.num_tri() for p in asset_solids)
        info.notes += asset_notes
    if prisms:
        deadline.check()
        # the union runs in one native call that no deadline can interrupt: refuse one that is too big
        if max_triangles and triangles > max_triangles:
            raise ArchiError(
                f"The {len(placed)} buildings and {counts['bridges']} bridges would need {triangles:,} triangles, "
                f"more than the {max_triangles:,} Archi joins in one go. Use a smaller area or a smaller scale (a "
                "larger denominator), leave buildings or bridges out, or raise ARCHI_MAX_TRIANGLES.")
        solid = mf.Manifold.batch_boolean([solid, *prisms], mf.OpType.Add)
        pieces = mfx.shells(solid)  # a closed pocket is a piece of its own, left out: filled
        if len(pieces) > 1:
            solid = max(pieces, key=lambda m: m.volume())
    counts["thin_removed_mm2"] = round(removed, 1)
    counts["gaps_filled_mm2"] = round(filled + gaps_closed, 1)
    # collapse sub-micrometre slivers from the 2D offsets; nothing moves more than 0.01 mm
    return mfx.simplify(solid, 0.01), f, info, counts, edges


def tile_edges(x0: float, y0: float, x1: float, y1: float, tile_mm: tuple[float, float] | None
               ) -> tuple[np.ndarray, np.ndarray]:
    """Edges of the fewest equal tiles of at most tile_mm that cover the model; one tile when tile_mm is None."""
    nx = max(1, math.ceil((x1 - x0) / tile_mm[0] - 1e-9)) if tile_mm else 1
    ny = max(1, math.ceil((y1 - y0) / tile_mm[1] - 1e-9)) if tile_mm else 1
    return np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1)


EMPTY_BODY_MM3 = 1e-3  # a body with less volume than this (a 0.1 mm cube) has nothing to print
SMALL_VOID_MM3 = 1.0  # a closed pocket smaller than this is filled: a slicer fills it anyway


def without_empty_bodies(man: mf.Manifold) -> mf.Manifold:
    """The solid without bodies that hold no volume, such as a sliver a cut leaves behind, and without small
    closed pockets (bodies of negative volume), such as one a tree's crown and the ground close in."""
    pieces = mfx.shells(man)
    if len(pieces) < 2:
        return man
    kept = [p for p in pieces if p.volume() >= EMPTY_BODY_MM3 or p.volume() <= -SMALL_VOID_MM3]
    return mfx.compose(kept) if kept and len(kept) < len(pieces) else man


def tiles(solid: mf.Manifold, edges: tuple[np.ndarray, np.ndarray], deadline: Deadline | None = None
          ) -> list[tuple[str, mf.Manifold]]:
    """Split the model along the tile edges build_site_solid used."""
    xs, ys = edges
    nx, ny = len(xs) - 1, len(ys) - 1
    if nx == ny == 1:
        return [("site", without_empty_bodies(solid))]
    out = []
    for r in range(ny):
        for c in range(nx):
            if deadline:
                deadline.check()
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
                out.append((f"site-r{r + 1}c{c + 1}", without_empty_bodies(t)))
    return out
