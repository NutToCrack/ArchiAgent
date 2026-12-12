"""Export a site for design software: real size, metres, georeferenced.

Unlike build_site, which makes a model to print and look at (levels cheated so they read, trees as clusters of
balls on thick trunks, everything grown to the printer's minimum wall), this writes the site as it is, for
Archicad and Revit: terrain, carriageways, sidewalks and green areas as surfaces of one ground, context
buildings, trees at their scanned size, and the plot, in metres.

Coordinates are local: x = E - E0, y = N - N0 with (E0, N0) the area centre rounded to whole metres
in EPSG:2180, and z the true height (PL-KRON86-NH). CAD programs misbehave hundreds of kilometres from
their origin (Revit warns beyond about 30 km), so the offset is stored instead: in the IFC as an
IfcMapConversion, and in a README next to the files.

Formats:
- IFC4: terrain and its green areas as IfcGeographicElement, carriageways, sidewalks and bridge decks as
  IfcCivilElement, buildings as IfcBuildingElementProxy extruded from their outline (clean cuts in plans), trees
  as IfcGeographicElement (trunk and scanned crown), plot outline as IfcAnnotation. Opens in Revit, Archicad,
  FreeCAD, Bonsai.
- DXF (R2000), two files. site.dxf is the 3D model: polyface meshes on a layer per kind, with the triangles'
  diagonals hidden, so plans and wireframes show real edges only. site-plan.dxf is the 2D site plan: outlines on
  layers with lineweights (plot 0.50, buildings and tracks 0.35, kerbs 0.25, sidewalk edges, tree crowns and
  index contours 0.18, parcels, medium greenery with its hatch and contours 0.13 mm).
- OBJ + MTL: one group per kind, z up. Opens in Blender, Rhino, SketchUp, FreeCAD.
- CSV: terrain points x, y, z, for terrain tools that build from survey points.

Bridge decks span the gaps the elevation model (bare ground) has under bridges, as in the printed model
(see bridges.py), but at their real size and without the piers a print needs. Outlines that are straight on
the ground are straight here: derived outlines are simplified to STRAIGHT_M, so walls, kerbs and sidewalk
edges are single lines, not runs of short segments.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import manifold3d as mf
import numpy as np
import shapely
import shapely.affinity
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator
from shapely.geometry import LineString, Polygon, box
from shapely.ops import polylabel

from ..config import ArchiError
from ..i18n import tr
from . import bridges as bridge_shapes
from . import greenery as green_shapes
from . import roads as road_shapes
from .build import SiteInput
from .dxf import Dxf, feature_edges

FORMATS = ("ifc", "dxf", "obj", "csv")
MAX_TERRAIN_POINTS = 250_000
BUILDING_SINK_M = 0.3  # buildings start a little below the lowest ground under them, so none float
SMOOTHING_M = 0.7
DECK_CLEARANCE_M = 1.0  # a bridge whose deck nowhere clears the ground by this much is left to the terrain
CUT_BLOCK = 16  # grid cells per side of the blocks outlines are split into before triangles are clipped
SNAP_M = 1e-4  # clipped edges are snapped to this grid
STRAIGHT_M = 0.05  # derived outlines (buildings, kerbs, sidewalks, green) keep no bend smaller than this
TRUNK_SINK_M = 0.3  # a trunk starts this far under the ground
TRUNK_SEGMENTS = 10
CONTOUR_SMOOTHING_M = 2.0  # contours follow the ground generalised like a surveyor's, not every kerb
PARCEL_TEXT_M = 1.2

# Surfaces of the ground, each kept out of the ones before it. Kind -> IFC class, predefined or object type.
SURFACES = ("roads", "sidewalks", "green_medium", "woods", "green_low")
SURFACE_IFC = {"roads": ("IfcCivilElement", None), "sidewalks": ("IfcCivilElement", None),
               "green_medium": ("IfcGeographicElement", "Shrubs"), "woods": ("IfcGeographicElement", "Woods"),
               "green_low": ("IfcGeographicElement", "Lawns")}
# DXF layers: kind -> (ACI colour, lineweight in mm or None for the default)
LAYERS_3D = {"terrain": (8, None), "roads": (250, None), "sidewalks": (9, None), "green_medium": (3, None),
             "woods": (94, None), "green_low": (83, None), "trees": (94, None), "buildings": (7, None),
             "bridges": (252, None), "plot": (1, 0.50)}
LAYERS_2D = {"plot": (1, 0.50), "buildings": (7, 0.35), "tracks": (7, 0.35), "kerbs": (7, 0.25),
             "bridges": (7, 0.25), "sidewalk_edges": (8, 0.18), "trees": (94, 0.18), "woods": (94, 0.18),
             "contours_major": (34, 0.18), "parcels": (8, 0.13), "green_medium": (3, 0.13),
             "contours": (32, 0.13), "green_low": (83, 0.13), "trails": (8, 0.13), "parcel_numbers": (8, 0.13)}


def layer_name(kind: str) -> str:
    return tr(f"dxf.{kind}")


def _straight(shape: Any, tolerance: float = STRAIGHT_M) -> Any:
    return shape.simplify(tolerance, preserve_topology=True) if not shape.is_empty else shape


def _polys(shape: Any) -> list[Polygon]:
    return [g for g in getattr(shape, "geoms", [shape]) if g.geom_type == "Polygon" and not g.is_empty]


def _lines(shape: Any) -> list[np.ndarray]:
    """The lines of a shape's boundary or of a line shape, as (n, 2) arrays."""
    out = []
    for g in getattr(shape, "geoms", [shape]):
        if g.is_empty:
            continue
        if g.geom_type == "Polygon":
            out += [np.asarray(g.exterior.coords)] + [np.asarray(r.coords) for r in g.interiors]
        elif g.geom_type in ("LineString", "LinearRing"):
            out.append(np.asarray(g.coords))
        elif hasattr(g, "geoms"):
            out += _lines(g)
    return [line for line in out if len(line) >= 2]


def contour_lines(xs: np.ndarray, ys: np.ndarray, h: np.ndarray, level: float) -> list[np.ndarray]:
    """Lines where a grid of heights crosses a level (marching squares), joined into polylines."""
    ny, nx = h.shape
    above = h > level
    case = (above[:-1, :-1] * 1 + above[:-1, 1:] * 2 + above[1:, 1:] * 4 + above[1:, :-1] * 8).astype(np.int8)
    ii, jj = np.nonzero((case > 0) & (case < 15))
    if not len(ii):
        return []
    centre = (h[:-1, :-1] + h[:-1, 1:] + h[1:, 1:] + h[1:, :-1])[ii, jj] / 4 > level
    # a cell's edges: 0 bottom, 1 right, 2 top, 3 left; nodes are grid edges, so neighbours share them
    table = {1: [(3, 0)], 2: [(0, 1)], 3: [(3, 1)], 4: [(1, 2)], 6: [(0, 2)], 7: [(3, 2)], 8: [(2, 3)],
             9: [(0, 2)], 11: [(1, 2)], 12: [(1, 3)], 13: [(0, 1)], 14: [(3, 0)]}

    def node(i: int, j: int, edge: int) -> tuple[int, int, int]:
        return ((i, j, 0), (i, j + 1, 1), (i + 1, j, 0), (i, j, 1))[edge]

    links: dict[tuple, list[tuple]] = {}
    for i, j, c, up in zip(ii.tolist(), jj.tolist(), case[ii, jj].tolist(), centre.tolist()):
        if c == 5:
            pairs = [(0, 1), (2, 3)] if up else [(3, 0), (1, 2)]
        elif c == 10:
            pairs = [(3, 0), (1, 2)] if up else [(0, 1), (2, 3)]
        else:
            pairs = table[c]
        for a, b in pairs:
            p, q = node(i, j, a), node(i, j, b)
            links.setdefault(p, []).append(q)
            links.setdefault(q, []).append(p)

    def point(n: tuple[int, int, int]) -> tuple[float, float]:
        i, j, vertical = n
        if vertical:
            t = (level - h[i, j]) / (h[i + 1, j] - h[i, j])
            return float(xs[j]), float(ys[i] + t * (ys[i + 1] - ys[i]))
        t = (level - h[i, j]) / (h[i, j + 1] - h[i, j])
        return float(xs[j] + t * (xs[j + 1] - xs[j])), float(ys[i])

    lines, seen = [], set()
    starts = [n for n, nb in links.items() if len(nb) == 1] + list(links)  # open ends first, then rings
    for start in starts:
        if start in seen:
            continue
        chain, prev, cur = [start], None, start
        seen.add(start)
        while True:
            nxt = [n for n in links[cur] if n != prev and n not in seen]
            if not nxt:
                if len(chain) > 2 and start in links[cur]:
                    chain.append(start)  # a ring closes
                break
            prev, cur = cur, nxt[0]
            seen.add(cur)
            chain.append(cur)
        if len(chain) >= 2:
            lines.append(np.array([point(n) for n in chain]))
    return lines


def contour_interval(relief_m: float) -> float:
    return 0.5 if relief_m <= 10 else 1.0 if relief_m <= 40 else 2.0 if relief_m <= 100 else 5.0


class SiteGeometry:
    """Everything in local metres, ready to write in any format."""

    def __init__(self, site: SiteInput):
        e0, n0, e1, n1 = site.bbox
        self.E0, self.N0 = float(round((e0 + e1) / 2)), float(round((n0 + n1) / 2))
        stride = 1
        while (len(site.es) // stride) * (len(site.ns) // stride) > MAX_TERRAIN_POINTS:
            stride += 1
        self.stride = stride
        # the height service rounds to 0.1 m, which turns flat fields into 10 cm stairs; a 0.7 m Gaussian
        # removes the rounding and keeps ditches, banks and slopes
        cell = float(site.es[1] - site.es[0]) if len(site.es) > 1 else 1.0
        smooth = ndimage.gaussian_filter(site.heights, sigma=SMOOTHING_M / cell, mode="nearest")
        es, ns, h = site.es[::stride], site.ns[::stride], smooth[::stride, ::stride]
        self.resolution = float(site.es[1] - site.es[0]) * stride
        xs, ys = es - self.E0, ns - self.N0
        self.xs, self.ys = xs, ys
        X, Y = np.meshgrid(xs, ys)
        self.grid_points = np.column_stack([X.ravel(), Y.ravel(), h.ravel()])
        self.ground = RegularGridInterpolator((ys, xs), h, bounds_error=False, fill_value=None)
        broad = ndimage.gaussian_filter(site.heights, sigma=CONTOUR_SMOOTHING_M / cell, mode="nearest")
        self.contour_grid = (site.es - self.E0, site.ns - self.N0, broad)
        ny, nx = h.shape
        idx = np.arange(nx * ny).reshape(ny, nx)
        a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
        tris = np.vstack([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
        self.bridges, on_ground = self._bridges(site, RegularGridInterpolator((ys, xs), h, bounds_error=False,
                                                                              fill_value=np.nan), xs, ys)
        roads = site.roads + on_ground
        # outlines in local metres, a metre past the grid, so none runs along the grid's own border
        frame = box(xs[0] - 1.0, ys[0] - 1.0, xs[-1] + 1.0, ys[-1] + 1.0)

        def local(shape: Any) -> Any:
            if shape is None or shape.is_empty:
                return Polygon()
            return shapely.affinity.translate(shape, -self.E0, -self.N0).intersection(frame)

        footprints = shapely.union_all([shapely.make_valid(Polygon(b["footprint"], [r for r in b.get("holes", [])
                                                                                     if len(r) >= 4]))
                                        for b in site.buildings if len(b["footprint"]) >= 4]) \
            if site.buildings else Polygon()
        levels = green_shapes.green_areas(site.greenery, site.cover)
        green = shapely.union_all([g for g in levels.values() if not g.is_empty]) \
            if any(not g.is_empty for g in levels.values()) else Polygon()
        ways = road_shapes.carriageways(roads) if site.roads else Polygon()
        walks = road_shapes.sidewalks(roads, site.land_parcels, site.street_land, green, footprints) \
            if site.roads else Polygon()
        wanted = {"roads": ways, "sidewalks": walks, "green_medium": levels["medium"], "woods": levels["high"],
                  "green_low": levels["low"]}
        shapes, taken = {}, Polygon()
        for kind in SURFACES:
            s = _straight(local(wanted[kind]))
            if not s.is_empty and not taken.is_empty:
                s = s.difference(taken)
            shapes[kind] = s
            taken = taken.union(s) if not s.is_empty else taken
        self.shapes = shapes
        self.terrain_vertices, faces = partition(self.grid_points, tris, (nx - 1) * (ny - 1), (xs, ys),
                                                 [shapes[k] for k in SURFACES])
        self.terrain_faces = faces[0]
        self.surfaces = dict(zip(SURFACES, faces[1:]))
        self.road_faces = self.surfaces["roads"]
        self.buildings = self._buildings(site)
        self.trees = self._trees(site)
        self.parcel_lines = self._parcel(site)
        self.plan = self._plan(site, roads, ways, walks, local)

    def local(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float64)
        return np.column_stack([pts[:, 0] - self.E0, pts[:, 1] - self.N0])

    def _buildings(self, site: SiteInput) -> list[dict[str, Any]]:
        out = []
        for b in site.buildings:
            outline = shapely.make_valid(Polygon(self.local(np.array(b["footprint"])),
                                                 [self.local(np.array(h)) for h in b.get("holes", [])
                                                  if len(h) >= 4]))
            outline = _straight(outline)
            polys = [p for p in _polys(outline) if p.area >= 1.0]
            if not polys:
                continue
            rings = [np.asarray(r.coords)[:-1] for p in polys for r in [p.exterior, *p.interiors]]
            cs = mf.CrossSection(rings, mf.FillRule.EvenOdd)
            pts = np.vstack(rings)
            ground = float(np.min(self.ground(np.column_stack([pts[:, 1], pts[:, 0]]))))
            base = min(ground, b["base_h"]) - BUILDING_SINK_M
            mesh = cs.extrude(b["top_h"] - base).translate([0.0, 0.0, base]).to_mesh()
            out.append({"id": b["id"], "height_m": round(b["top_h"] - b["base_h"], 2), "source": b.get("source", ""),
                        "outline": polys, "base": base, "top": float(b["top_h"]),
                        "vertices": np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3],
                        "faces": np.asarray(mesh.tri_verts, dtype=np.int64)})
        return out

    def _trees(self, site: SiteInput) -> list[dict[str, Any]]:
        """Trees at their scanned size: the crown as GUGiK's hull of the laser points, and a trunk of the
        estimated width from under the ground into the crown."""
        import trimesh

        crowns = site.tree_crowns
        if not site.trees or crowns is None:
            return []
        lo, hi = np.array([self.xs[0], self.ys[0]]), np.array([self.xs[-1], self.ys[-1]])
        out = []
        for i, t in enumerate(site.trees):
            v, _ = green_shapes.crown_mesh(crowns, i)
            if len(v) < 4:
                continue
            xy = self.local(np.array([[t["e"], t["n"]]]))[0]
            if not ((xy >= lo) & (xy <= hi)).all():
                continue
            try:
                hull = trimesh.convex.convex_hull(np.column_stack([self.local(v[:, :2]), v[:, 2]]))
            except Exception:  # flat or degenerate scan: no crown to draw
                continue
            ground = float(self.ground([[xy[1], xy[0]]])[0])
            r = float(t.get("trunk_d", 0.3)) / 2
            top = float(t["crown_base"]) + 0.3 * (float(t["crown_top"]) - float(t["crown_base"]))
            trunk = trimesh.creation.cylinder(r, top - ground + TRUNK_SINK_M, sections=TRUNK_SEGMENTS)
            trunk.apply_translation([xy[0], xy[1], (top + ground - TRUNK_SINK_M) / 2])
            out.append({"id": t["id"], "height": float(t["height"]), "crown_d": round(2 * float(t["crown_r"]), 2),
                        "trunk_d": float(t.get("trunk_d", 0.3)), "scanned": t.get("scanned", ""),
                        "xy": xy, "ground": ground,
                        "crown_xy": self.local(np.array([[t["crown_e"], t["crown_n"]]]))[0],
                        "crown_r": float(t["crown_r"]),
                        "crown": (np.asarray(hull.vertices), np.asarray(hull.faces, dtype=np.int64)),
                        "trunk": (np.asarray(trunk.vertices), np.asarray(trunk.faces, dtype=np.int64))})
        return out

    def _bridges(self, site: SiteInput, ground: RegularGridInterpolator, xs: np.ndarray, ys: np.ndarray
                 ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Bridge decks, the outline from OpenStreetMap, the top at the ground's height at the ends; and the
        bridge ways whose deck lies on the ground, to be drawn as roads."""
        def ground_at(p: np.ndarray) -> np.ndarray:
            return ground(np.column_stack([p[:, 1], p[:, 0]]))

        area = mf.CrossSection([np.array([[xs[0], ys[0]], [xs[-1], ys[0]], [xs[-1], ys[-1]], [xs[0], ys[-1]]])])
        out, on_ground = [], []
        for d in bridge_shapes.find_decks(site.roads, bridge_shapes.LEVEL_ORDER, self.local, 1.0, ground_at):
            if not d.usable:
                continue
            pts = np.vstack([bridge_shapes.sample_chain(c, 1.0)[1] for c in d.chains])
            g = ground_at(pts)
            ok = np.isfinite(g)
            if not ok.any() or float(np.max(d.top(pts[ok]) - bridge_shapes.DECK_M - g[ok])) < DECK_CLEARANCE_M:
                on_ground += [dict(site.roads[i], brunnel="") for i in d.roads]
                continue
            cs = bridge_shapes.to_cross_section(d.outline) ^ area
            if cs.is_empty():
                continue
            mesh = bridge_shapes.deck_solid(cs, d.top, bridge_shapes.DECK_M, step=2.0).to_mesh()
            out.append({"kind": d.kind, "estimated": d.estimated, "crossings": len(d.cross),
                        "outline": [np.asarray(q) for q in cs.to_polygons()],
                        "vertices": np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3],
                        "faces": np.asarray(mesh.tri_verts, dtype=np.int64)})
        return out, on_ground

    def _parcel(self, site: SiteInput) -> list[np.ndarray]:
        lines = []
        for poly in site.parcels:
            for ring in poly:
                pts = self.local(np.array(ring))
                if not np.allclose(pts[0], pts[-1]):
                    pts = np.vstack([pts, pts[:1]])
                # densify every metre so the outline follows the ground
                dense = [pts[0]]
                for p, q in zip(pts[:-1], pts[1:]):
                    n = max(1, int(np.ceil(np.hypot(*(q - p)))))
                    dense += [p + (q - p) * t for t in np.linspace(0, 1, n + 1)[1:]]
                dense = np.array(dense)
                z = self.ground(np.column_stack([dense[:, 1], dense[:, 0]])) + 0.05
                lines.append(np.column_stack([dense, z]))
        return lines

    def _plan(self, site: SiteInput, roads: list[dict[str, Any]], ways: Any, walks: Any, local: Any
              ) -> dict[str, Any]:
        """The 2D site plan's linework, in local metres, by layer kind."""
        plan: dict[str, Any] = {k: [] for k in LAYERS_2D}
        plan["hatch"] = []
        inside = box(self.xs[0], self.ys[0], self.xs[-1], self.ys[-1])
        for poly in site.parcels:
            plan["plot"] += [self.local(np.array(r)) for r in poly]
        for p in site.land_parcels:
            for poly in p["polygons"]:
                plan["parcels"] += [self.local(np.array(r)) for r in poly]
            if p.get("number") and p["polygons"]:
                rings = max(p["polygons"], key=lambda q: len(q[0]))
                try:
                    shape = shapely.make_valid(Polygon(self.local(np.array(rings[0])),
                                                       [self.local(np.array(r)) for r in rings[1:] if len(r) >= 4]))
                    shape = max(_polys(shape), key=lambda g: g.area)
                    at = polylabel(shape, tolerance=0.2)
                except (ValueError, TypeError):
                    continue
                if inside.contains(at):
                    plan["parcel_numbers"].append(((at.x, at.y), p["number"]))
        for b in self.buildings:
            for p in b["outline"]:
                plan["buildings"] += _lines(p)
        footprints = shapely.union_all([p for b in self.buildings for p in b["outline"]]) if self.buildings \
            else Polygon()
        kerbs = local(road_shapes.carriageways(roads, private=True)) if roads else Polygon()
        kerbs = _straight(kerbs)
        plan["kerbs"] = _lines(kerbs.boundary.intersection(inside)) if not kerbs.is_empty else []
        walk = self.shapes["sidewalks"]
        if not walk.is_empty:
            keep_off = kerbs.union(footprints).buffer(0.1) if not kerbs.union(footprints).is_empty else Polygon()
            plan["sidewalk_edges"] = _lines(walk.boundary.difference(keep_off).intersection(inside))
        for kind in ("green_medium", "woods", "green_low"):
            shape = self.shapes[kind].intersection(inside)
            plan[kind] = _lines(shape)
            if kind == "green_medium":
                plan["hatch"] = [[np.asarray(p.exterior.coords)] + [np.asarray(r.coords) for r in p.interiors]
                                 for p in _polys(shape)]
        for line in road_shapes.path_lines(roads, "rail", bridges=True):
            plan["tracks"] += _lines(local(LineString(line)))
        for line in road_shapes.trails(roads):
            plan["trails"] += _lines(local(LineString(line)))
        for b in self.bridges:
            plan["bridges"] += [np.vstack([q, q[:1]]) for q in b["outline"]]
        for t in self.trees:
            plan["trees"].append(("circle", t["crown_xy"], t["crown_r"]))
            plan["trees"].append(("circle", t["xy"], t["trunk_d"] / 2))
        xs, ys, h = self.contour_grid
        relief = float(h.max() - h.min())
        step = contour_interval(relief)
        self.contour_interval = step
        for k in range(int(math.ceil(h.min() / step)), int(math.floor(h.max() / step)) + 1):
            level = k * step
            major = k % 5 == 0
            for line in contour_lines(xs, ys, h, level):
                g = LineString(line).simplify(0.1)
                plan["contours_major" if major else "contours"].append((np.asarray(g.coords), level))
        return plan


def _plane_z(tri: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Heights of points on the planes of triangles: tri (n, 3, 3), xy (n, k, 2) -> (n, k)."""
    p0 = tri[:, None, 0]
    v1, v2 = tri[:, None, 1] - p0, tri[:, None, 2] - p0
    d = xy - p0[..., :2]
    den = v1[..., 0] * v2[..., 1] - v2[..., 0] * v1[..., 1]
    l1 = (d[..., 0] * v2[..., 1] - v2[..., 0] * d[..., 1]) / den
    l2 = (v1[..., 0] * d[..., 1] - d[..., 0] * v1[..., 1]) / den
    return p0[..., 2] + l1 * v1[..., 2] + l2 * v2[..., 2]


def partition(points: np.ndarray, tris: np.ndarray, ncell: int, axes: tuple[np.ndarray, np.ndarray],
              shapes: list[Any]) -> tuple[np.ndarray, list[np.ndarray]]:
    """A grid's triangles split along outlines that don't overlap: (vertices, [triangles outside them all,
    triangles inside the first, inside the second, ...]).

    The grid has two triangles per cell, the first `ncell` of `tris` one per cell row by row, then the second.
    Triangles wholly on one side keep their vertices; those an outline crosses are clipped against it and
    triangulated again, each new vertex on its triangle's plane, so the surface keeps its shape and each outline
    becomes a run of edges instead of a staircase of whole triangles.
    """
    shapes = [s if s is not None else Polygon() for s in shapes]
    present = [s for s in shapes if not s.is_empty]
    if not present:
        return points, [tris] + [np.zeros((0, 3), dtype=np.int64) for _ in shapes]
    union = shapely.union_all(present)
    xs, ys = axes
    nxc, nyc = len(xs) - 1, len(ys) - 1
    dx, dy = float(xs[1] - xs[0]), float(ys[1] - ys[0])
    crossed = np.zeros((nyc, nxc), dtype=bool)
    for s in present:
        edge = shapely.get_coordinates(shapely.segmentize(s.boundary, min(dx, dy) / 4))
        crossed[np.clip(((edge[:, 1] - ys[0]) / dy).astype(int), 0, nyc - 1),
                np.clip(((edge[:, 0] - xs[0]) / dx).astype(int), 0, nxc - 1)] = True
    crossed = ndimage.binary_dilation(crossed)  # a triangle can meet an outline at a corner of its cell
    cell = np.arange(len(tris)) % ncell
    cut = crossed.ravel()[cell]
    centre = points[tris].mean(axis=1)
    label = np.zeros(len(tris), dtype=np.int64)
    for k, s in enumerate(shapes, start=1):
        if s.is_empty:
            continue
        shapely.prepare(s)
        label[~cut & (label == 0) & shapely.contains_xy(s, centre[:, 0], centre[:, 1])] = k
    groups: list[list[np.ndarray]] = [[tris[~cut & (label == k)]] for k in range(len(shapes) + 1)]

    t_cut = np.flatnonzero(cut)
    rows, cols = cell[t_cut] // nxc, cell[t_cut] % nxc
    nbx = nxc // CUT_BLOCK + 1
    block = (rows // CUT_BLOCK) * nbx + cols // CUT_BLOCK
    tri = points[tris[t_cut]]
    polys = shapely.polygons(np.concatenate([tri[:, :, :2], tri[:, :1, :2]], axis=1))
    new_points, base = [], len(points)
    for k, s in enumerate([union] + shapes):
        if s.is_empty:
            continue
        pieces = {}
        for b in np.unique(block):  # the outline cut into blocks first, so each triangle meets a small piece of it
            r0, c0 = (b // nbx) * CUT_BLOCK, (b % nbx) * CUT_BLOCK
            r1, c1 = min(r0 + CUT_BLOCK, nyc), min(c0 + CUT_BLOCK, nxc)
            pieces[b] = s.intersection(box(xs[c0] - dx, ys[r0] - dy, xs[c1] + dx, ys[r1] + dy))
        piece = np.array([pieces[b] for b in block], dtype=object)
        # the union's outside is the plain ground; each outline's inside is its surface
        side = shapely.difference(polys, piece) if k == 0 else shapely.intersection(polys, piece)
        # on a 0.1 mm grid, so a point where an outline crosses a shared edge is the same point in both triangles
        side = shapely.set_precision(side, SNAP_M)
        parts, src = shapely.get_parts(side, return_index=True)
        poly = shapely.get_type_id(parts) == 3  # polygons; a clip can also leave a stray point or line
        parts, src = parts[poly], src[poly]
        if not len(parts):
            continue
        tri_parts, tsrc = shapely.get_parts(shapely.constrained_delaunay_triangles(parts), return_index=True)
        tsrc = src[tsrc]
        xy = shapely.get_coordinates(shapely.get_exterior_ring(tri_parts)).reshape(-1, 4, 2)[:, :3]
        area = ((xy[:, 1, 0] - xy[:, 0, 0]) * (xy[:, 2, 1] - xy[:, 0, 1])
                - (xy[:, 2, 0] - xy[:, 0, 0]) * (xy[:, 1, 1] - xy[:, 0, 1]))
        keep = np.abs(area) > 1e-8
        xy, tsrc, area = xy[keep], tsrc[keep], area[keep]
        xy[area < 0] = xy[area < 0][:, ::-1]  # counter-clockwise, so normals point up like the grid's
        z = _plane_z(tri[tsrc], xy)
        verts = np.concatenate([xy, z[..., None]], axis=2).reshape(-1, 3)
        new_points.append(verts)
        groups[k].append(base + np.arange(len(verts)).reshape(-1, 3))
        base += len(verts)
    allv = np.vstack([points, *new_points])
    # vertices shared by neighbouring pieces were written once per piece: merge them
    uniq, inverse = np.unique(np.round(allv / SNAP_M) * SNAP_M, axis=0, return_inverse=True)
    inverse = inverse.ravel()

    def whole(faces: np.ndarray) -> np.ndarray:  # a sliver whose corners merged is no triangle
        f = inverse[faces]
        q = uniq[f][:, :, :2]
        area = ((q[:, 1, 0] - q[:, 0, 0]) * (q[:, 2, 1] - q[:, 0, 1])
                - (q[:, 2, 0] - q[:, 0, 0]) * (q[:, 1, 1] - q[:, 0, 1]))
        return f[area > 0]

    return uniq, [whole(np.vstack(g)) for g in groups]


def cut_along(points: np.ndarray, tris: np.ndarray, ncell: int, axes: tuple[np.ndarray, np.ndarray], shape: Any
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A grid's triangles split along one outline: (vertices, triangles outside it, triangles inside it)."""
    verts, (out, inside) = partition(points, tris, ncell, axes, [shape])
    return verts, out, inside


# ----------------------------------------------------------------------------- writers


def _compact(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    used, inverse = np.unique(faces, return_inverse=True)
    return vertices[used], inverse.reshape(faces.shape)


def _tree_mesh(t: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    (cv, cf), (tv, tf) = t["crown"], t["trunk"]
    return np.vstack([tv, cv]), np.vstack([tf, cf + len(tv)])


def write_ifc(geo: SiteGeometry, path: Path, label: str) -> dict[str, int]:
    import ifcopenshell.api.aggregate as aggregate
    import ifcopenshell.api.context as context
    import ifcopenshell.api.georeference as georeference
    import ifcopenshell.api.geometry as geometry
    import ifcopenshell.api.project as project
    import ifcopenshell.api.pset as pset
    import ifcopenshell.api.root as root
    import ifcopenshell.api.spatial as spatial
    import ifcopenshell.api.unit as unit

    f = project.create_file(version="IFC4")
    proj = root.create_entity(f, ifc_class="IfcProject", name=f"Site {label}")
    unit.assign_unit(f, length={"is_metric": True, "raw": "METERS"})
    model = context.add_context(f, context_type="Model")
    body = context.add_context(f, context_type="Model", context_identifier="Body", target_view="MODEL_VIEW",
                               parent=model)
    site_el = root.create_entity(f, ifc_class="IfcSite", name=label)
    aggregate.assign_object(f, products=[site_el], relating_object=proj)
    geometry.edit_object_placement(f, product=site_el)
    georeference.add_georeferencing(f, name="EPSG:2180")
    georeference.edit_georeferencing(
        f, coordinate_operation={"Eastings": geo.E0, "Northings": geo.N0, "OrthogonalHeight": 0.0},
        projected_crs={"Name": "EPSG:2180", "Description": "ETRS89 / Poland CS92 (PUWG 1992)",
                       "VerticalDatum": "PL-KRON86-NH"})

    def place(el: Any, rep: Any) -> Any:
        geometry.assign_representation(f, product=el, representation=rep)
        geometry.edit_object_placement(f, product=el)
        spatial.assign_container(f, products=[el], relating_structure=site_el)
        return el

    def element(cls: str, name: str, vertices: np.ndarray, faces: np.ndarray, predefined: str | None = None,
                object_type: str | None = None):
        el = root.create_entity(f, ifc_class=cls, name=name, predefined_type=predefined)
        if object_type:
            el.ObjectType = object_type
        rep = geometry.add_mesh_representation(f, context=body, vertices=[vertices.round(4).tolist()],
                                               faces=[faces.tolist()])
        return place(el, rep)

    def extrusion(name: str, outline: list[Polygon], base: float, top: float):
        """A building as solids extruded from its outline: Archicad and Revit cut these cleanly in plans."""
        el = root.create_entity(f, ifc_class="IfcBuildingElementProxy", name=name)
        solids = []
        for p in outline:
            def curve(ring: Any) -> Any:
                pts = np.asarray(ring.coords)
                return f.createIfcPolyline([f.createIfcCartesianPoint([float(x), float(y)]) for x, y in pts])

            if p.interiors:
                profile = f.createIfcArbitraryProfileDefWithVoids("AREA", None, curve(p.exterior),
                                                                  [curve(r) for r in p.interiors])
            else:
                profile = f.createIfcArbitraryClosedProfileDef("AREA", None, curve(p.exterior))
            at = f.createIfcAxis2Placement3D(f.createIfcCartesianPoint([0.0, 0.0, float(base)]), None, None)
            solids.append(f.createIfcExtrudedAreaSolid(profile, at, f.createIfcDirection([0.0, 0.0, 1.0]),
                                                       float(top - base)))
        rep = f.createIfcShapeRepresentation(body, "Body", "SweptSolid", solids)
        return place(el, rep)

    element("IfcGeographicElement", "Terrain", *_compact(geo.terrain_vertices, geo.terrain_faces),
            predefined="TERRAIN")
    counts = {"terrain": 1, "roads": 0, "sidewalks": 0, "green_areas": 0}
    names = {"roads": "Roads", "sidewalks": "Sidewalks", "green_medium": "Medium greenery (shrubs, hedges)",
             "woods": "High greenery (woods)", "green_low": "Low greenery (lawns)"}
    for kind in SURFACES:
        faces = geo.surfaces[kind]
        if not len(faces):
            continue
        cls, object_type = SURFACE_IFC[kind]
        element(cls, names[kind], *_compact(geo.terrain_vertices, faces),
                predefined="USERDEFINED" if object_type else None, object_type=object_type)
        counts["roads" if kind == "roads" else "sidewalks" if kind == "sidewalks" else "green_areas"] += 1
    for i, b in enumerate(geo.bridges):
        name = f"Bridge deck {i + 1}" + (" (placeholder)" if b["estimated"] else "")
        el = element("IfcCivilElement", name, b["vertices"], b["faces"])
        ps = pset.add_pset(f, product=el, name="Archi_BridgeDeck")
        height = ("estimated: its ends lie outside the area, so it stands flat at the headroom of what it crosses"
                  if b["estimated"] else "from the terrain at its ends"
                  + (", raised to clear the ways beneath" if b["crossings"] else ""))
        pset.edit_pset(f, pset=ps, properties={"Carries": b["kind"], "Depth": bridge_shapes.DECK_M,
                                               "Placeholder": bool(b["estimated"]),
                                               "Source": f"OpenStreetMap bridge; height {height}"})
    for b in geo.buildings:
        el = extrusion(f"Context building {b['id'][-12:]}", b["outline"], b["base"], b["top"])
        ps = pset.add_pset(f, product=el, name="Archi_ContextBuilding")
        pset.edit_pset(f, pset=ps, properties={"Height": b["height_m"], "Source": b["source"]})
    for t in geo.trees:
        el = element("IfcGeographicElement", f"Tree {t['id']}", *_tree_mesh(t), predefined="USERDEFINED",
                     object_type="Tree")
        ps = pset.add_pset(f, product=el, name="Archi_Tree")
        pset.edit_pset(f, pset=ps, properties={
            "Height": round(t["height"], 2), "CrownDiameter": t["crown_d"], "TrunkDiameter": t["trunk_d"],
            "TrunkEstimated": True, "Scanned": t["scanned"],
            "Source": "GUGiK 3D tree models (LoD1), CC BY 4.0; crown from laser scanning, trunk width estimated"})
    for i, line in enumerate(geo.parcel_lines):
        ann = root.create_entity(f, ifc_class="IfcAnnotation", name=f"Plot boundary {i + 1}")
        pts = [f.createIfcCartesianPoint([float(v) for v in p]) for p in line.round(3)]
        curve = f.createIfcPolyline(pts)
        rep = f.createIfcShapeRepresentation(body, "Annotation", "Curve3D", [curve])
        ann.Representation = f.createIfcProductDefinitionShape(None, None, [rep])
        geometry.edit_object_placement(f, product=ann)
        spatial.assign_container(f, products=[ann], relating_structure=site_el)
    f.write(str(path))
    return {**counts, "bridge_decks": len(geo.bridges), "buildings": len(geo.buildings), "trees": len(geo.trees),
            "plot_outlines": len(geo.parcel_lines)}


def write_dxf(geo: SiteGeometry, path: Path) -> None:
    """The 3D model: polyface meshes, the triangles' diagonals hidden, and the plot as a 3D polyline."""
    d = Dxf()
    name = {k: d.layer(layer_name(k), colour, weight) for k, (colour, weight) in LAYERS_3D.items()}
    d.mesh(name["terrain"], geo.terrain_vertices, geo.terrain_faces)
    for kind in SURFACES:
        d.mesh(name[kind], geo.terrain_vertices, geo.surfaces[kind])
    for b in geo.bridges:
        d.mesh(name["bridges"], b["vertices"], b["faces"])
    for b in geo.buildings:
        d.mesh(name["buildings"], b["vertices"], b["faces"])
    for t in geo.trees:
        for v, fc in (t["trunk"], t["crown"]):
            d.mesh(name["trees"], v, fc, feature_edges(v, fc, 30.0))
    for line in geo.parcel_lines:
        d.polyline(name["plot"], line, closed=True)
    d.write(path)


def write_plan_dxf(geo: SiteGeometry, path: Path) -> None:
    """The 2D site plan: outlines on layers with the lineweights of a site plan (see LAYERS_2D)."""
    d = Dxf()
    dash = d.linetype("ARCHI_DASH", "Dashed __ __ __", [1.0, -0.6])
    name = {k: d.layer(layer_name(k), colour, weight, dash if k == "trails" else "Continuous")
            for k, (colour, weight) in LAYERS_2D.items()}
    plan = geo.plan
    for kind in ("contours", "contours_major"):
        for line, _ in plan[kind]:
            d.polyline(name[kind], line, closed=len(line) > 2 and np.allclose(line[0], line[-1]))
    for kind in ("green_low", "woods", "green_medium", "parcels", "sidewalk_edges", "kerbs", "trails", "tracks",
                 "bridges", "buildings", "plot"):
        for line in plan[kind]:
            d.polyline(name[kind], line, closed=len(line) > 2 and np.allclose(line[0], line[-1]))
    if plan["hatch"]:
        d.hatch(name["green_medium"], plan["hatch"], spacing=1.0)
    for _, centre, r in plan["trees"]:
        d.circle(name["trees"], centre, r)
    for at, text in plan["parcel_numbers"]:
        d.text(name["parcel_numbers"], at, PARCEL_TEXT_M, text)
    d.write(path)


def write_obj(geo: SiteGeometry, path: Path) -> None:
    mtl = path.with_suffix(".mtl")
    mtl.write_text("\n".join([
        "newmtl terrain", "Kd 0.72 0.74 0.62",
        "newmtl roads", "Kd 0.35 0.35 0.37",
        "newmtl sidewalks", "Kd 0.78 0.77 0.74",
        "newmtl green_medium", "Kd 0.42 0.58 0.32",
        "newmtl woods", "Kd 0.30 0.46 0.26",
        "newmtl green_low", "Kd 0.60 0.74 0.45",
        "newmtl trees", "Kd 0.33 0.50 0.28",
        "newmtl bridges", "Kd 0.62 0.62 0.64",
        "newmtl buildings", "Kd 0.92 0.91 0.88",
        "newmtl plot", "Kd 0.85 0.20 0.20", ""]), encoding="ascii")
    lines = [f"# Archi site export, metres, z up; local origin E {geo.E0:.0f} N {geo.N0:.0f} (EPSG:2180)",
             f"mtllib {mtl.name}"]
    offset = 1

    def block(name: str, material: str, verts: np.ndarray, tris: np.ndarray) -> None:
        nonlocal offset
        used, inverse = np.unique(tris, return_inverse=True)
        lines.extend([f"g {name}", f"usemtl {material}"])
        lines.extend(f"v {x:.3f} {y:.3f} {z:.3f}" for x, y, z in verts[used])
        faces = inverse.reshape(tris.shape) + offset
        lines.extend(f"f {a} {b} {c}" for a, b, c in faces)
        offset += len(used)

    block("terrain", "terrain", geo.terrain_vertices, geo.terrain_faces)
    for kind in SURFACES:
        if len(geo.surfaces[kind]):
            block(kind, kind, geo.terrain_vertices, geo.surfaces[kind])
    for i, b in enumerate(geo.bridges):
        block(f"bridge_{i + 1}", "bridges", b["vertices"], b["faces"])
    for i, b in enumerate(geo.buildings):
        block(f"building_{i + 1}", "buildings", b["vertices"], b["faces"])
    for i, t in enumerate(geo.trees):
        block(f"tree_{i + 1}", "trees", *_tree_mesh(t))
    for i, line in enumerate(geo.parcel_lines):
        lines.extend([f"g plot_{i + 1}", "usemtl plot"])
        lines.extend(f"v {x:.3f} {y:.3f} {z:.3f}" for x, y, z in line)
        lines.append("l " + " ".join(str(offset + k) for k in range(len(line))))
        offset += len(line)
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def write_csv(geo: SiteGeometry, path: Path) -> None:
    with path.open("w", encoding="ascii") as fh:
        fh.write("x,y,z\n")
        for x, y, z in geo.grid_points:
            fh.write(f"{x:.3f},{y:.3f},{z:.3f}\n")


def write_readme(geo: SiteGeometry, path: Path, label: str, files: list[str], sources: dict[str, Any]) -> None:
    src = "\n".join(tr("cad.source", layer=tr(f"layer.{k}"), source=v.get("source", ""), licence=v.get("licence", ""),
                      fetched=v.get("fetched", "")) for k, v in sources.items())
    layers = ", ".join(f"{layer_name(k)} {w:.2f}" for k, (_, w) in LAYERS_2D.items())
    path.write_text(tr("cad.readme", label=label, written=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      e=float(geo.E0), n=float(geo.N0), res=float(geo.resolution), smooth=float(SMOOTHING_M),
                      buildings=len(geo.buildings), bridges=len(geo.bridges), deck=bridge_shapes.DECK_M,
                      trees=len(geo.trees), contours=float(getattr(geo, "contour_interval", 0.0)),
                      layers=layers, files=", ".join(files), sources=src), encoding="utf-8")


def export(site: SiteInput, out_dir: Path, label: str, formats: list[str], sources: dict[str, Any]
           ) -> dict[str, Any]:
    bad = [x for x in formats if x not in FORMATS]
    if bad:
        raise ArchiError(f"Unknown format(s) {', '.join(bad)}. Use any of: {', '.join(FORMATS)}.")
    out_dir.mkdir(parents=True, exist_ok=True)
    geo = SiteGeometry(site)
    files, counts = [], {}
    if "ifc" in formats:
        counts = write_ifc(geo, out_dir / "site.ifc", label)
        files.append("site.ifc")
    if "dxf" in formats:
        write_dxf(geo, out_dir / "site.dxf")
        write_plan_dxf(geo, out_dir / "site-plan.dxf")
        files += ["site.dxf", "site-plan.dxf"]
    if "obj" in formats:
        write_obj(geo, out_dir / "site.obj")
        files += ["site.obj", "site.mtl"]
    if "csv" in formats:
        write_csv(geo, out_dir / "terrain-points.csv")
        files.append("terrain-points.csv")
    write_readme(geo, out_dir / "README.txt", label, files, sources)
    (out_dir / "export.json").write_text(json.dumps({
        "origin_2180": [geo.E0, geo.N0], "units": "m", "up": "z", "height_datum": "PL-KRON86-NH",
        "terrain_resolution_m": geo.resolution, "files": files}, indent=2), encoding="utf-8")
    return {
        "origin_2180": [geo.E0, geo.N0],
        "terrain_resolution_m": geo.resolution,
        "terrain_triangles": int(len(geo.terrain_faces)),
        "road_triangles": int(len(geo.road_faces)),
        "sidewalk_triangles": int(len(geo.surfaces["sidewalks"])),
        "green_triangles": int(sum(len(geo.surfaces[k]) for k in ("green_medium", "woods", "green_low"))),
        "bridge_decks": len(geo.bridges),
        "buildings": len(geo.buildings),
        "trees": len(geo.trees),
        "plot_outlines": len(geo.parcel_lines),
        "files": files + ["README.txt"],
        **({"ifc_elements": counts} if counts else {}),
    }
