"""Export a site for design software: real size, metres, georeferenced.

Unlike build_site, which makes a model to print and look at (levels cheated so they read, trees as clusters of
balls on thick trunks, everything grown to the printer's minimum wall), this writes the site as it is, for
Archicad and Revit: terrain, carriageways, track beds, paved areas (cycleways, car parks, squares, footpaths,
sidewalks), water and green areas as surfaces of one ground, buildings (those on the plot apart), trees at their
scanned size, and the plot, parcels, spot heights and slopes, in metres.

Every kind of thing has its own layer, with the same name in every file (see LAYERS_3D, LAYERS_2D and the dxf.*
names in the message catalogs): IfcPresentationLayerAssignment in the IFC (Archicad takes its layers from it),
DXF layers, OBJ groups. Revit doesn't read IFC layers: it sorts by IFC class, so each IFC element also carries
an ObjectType (Carriageway, Sidewalk, Lawns, Tree, ExistingOnPlot...).

Coordinates are local: x = E - E0, y = N - N0 with (E0, N0) the area centre rounded to whole metres
in EPSG:2180, and z the true height (PL-KRON86-NH). CAD programs misbehave hundreds of kilometres from
their origin (Revit warns beyond about 30 km), so the offset is stored instead: in the IFC as an
IfcMapConversion, and in a README next to the files. An OutputFrame changes that to fit a model the user has:
another grid (PUWG 2000, EPSG:2176 to 2179), another origin, a height that becomes z = 0, and an outline
everything is cut to. The geometry is still built in local EPSG:2180 metres; the outline cuts it there, and
every vertex is then moved into the frame (the grids are turned and scaled against each other, so an offset
would not do).

Formats:
- IFC4: terrain, water and green areas as IfcGeographicElement; carriageways, track beds, paved areas and bridge
  decks as IfcCivilElement; buildings as IfcBuildingElementProxy extruded from their outline (clean cuts in
  plans); trees as IfcGeographicElement (trunk and scanned crown); plot, parcels, their numbers, spot heights and
  the study area as IfcAnnotation. Opens in Revit, Archicad, FreeCAD, Bonsai.
- DXF (R2000), two files. site.dxf is the 3D model: polyface meshes on a layer per kind, with the triangles'
  diagonals hidden, so plans and wireframes show real edges only. site-plan.dxf is the 2D site plan: outlines on
  layers with lineweights (plot 0.50, buildings and tracks 0.35, kerbs and bridges 0.25, sidewalk edges, squares,
  water, tree crowns, woods and index contours 0.18, everything else 0.13 mm). Only layers with something on
  them are written.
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
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import manifold3d as mf
import numpy as np
import shapely
import shapely.affinity
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import ConvexHull, QhullError
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import polylabel, substring

from ..model import mfx
from ..config import ArchiError, env_limits
from ..i18n import source_name, tr
from . import bridge_parts as bridge_detail
from . import landmarks as landmark_shapes
from . import bridges as bridge_shapes
from . import greenery as green_shapes
from . import markings as road_markings
from . import roads as road_shapes
from . import geo as grids
from .build import SiteInput
from .dxf import Dxf, feature_edges

FORMATS = ("ifc", "dxf", "obj", "csv", "3dm", "gltf")
DEFAULT_FORMATS = ("ifc", "dxf", "obj", "csv", "gltf")  # what an export writes when formats is not given
BUILDING_SINK_M = 0.3  # buildings start a little below the lowest ground under them, so none float
SMOOTHING_M = 0.7
DECK_CLEARANCE_M = 1.0  # a bridge whose deck nowhere clears the ground by this much is left to the terrain
PAINT_LIFT_M = 0.02  # road paint lies this far over the ground or the deck, so that the two do not flicker
PAINT_M2 = 0.01  # and no scrap of it smaller than this is drawn
DECK_RIM_M = 1.0  # a deck's outline, drawn from the way's width, may be off by this at its sides
DECK_STEP_M = 1.0  # a deck's top bends between the terrain's grid lines: paint on it has corners this often
DECK_ALONG_M = 5.0  # paint this long at the very side of a deck runs along it: a line passing beneath leaves less there
CUT_BLOCK = 16  # grid cells per side of the blocks outlines are split into before triangles are clipped
SNAP_M = 1e-4  # clipped edges are snapped to this grid
STRAIGHT_M = 0.05  # derived outlines (buildings, kerbs, sidewalks, green) keep no bend smaller than this
TRUNK_SINK_M = 0.3  # a trunk starts this far under the ground
TRUNK_SEGMENTS = 10
CONTOUR_SMOOTHING_M = 2.0  # contours follow the ground generalised like a surveyor's, not every kerb
PARCEL_TEXT_M = 1.2

PLOT_SHARE = 0.5  # a building with at least this share of its footprint on the plot is on the plot
SPOT_STEPS_M = (10.0, 20.0, 25.0, 50.0, 100.0)  # spot heights on a grid at the first step giving at most SPOT_MAX
SPOT_MAX = 150
SPOT_TEXT_M = 0.8
SPOT_MARK_M = 0.15  # the radius of a spot height's dot
PART_TYPES = {"bridge_sidewalks": "BridgeSidewalk", "bridge_railings": "BridgeRailing", "piers": "Pier",
              "pylons": "Pylon", "cables": "Cable", "superstructure": "BridgeStructure"}
OBJ_PART = {"bridge_sidewalks": "walkway", "bridge_railings": "railing", "piers": "pier", "pylons": "pylon",
            "cables": "cable", "superstructure": "structure"}  # OBJ group names; the decks' are bridge_N
ORTHOPHOTO_NAME = "orthophoto.jpg"  # the texture, next to the OBJ and the 3dm
ABUTMENT_INTO_M = 0.3  # an abutment's foot lies this far below the lowest ground under it
WATER_PERCENTILE = 10  # a body of water's level: this percentile of the ground inside its outline
WATER_SPREAD_M = 5.0  # ground inside an outline spreading more than this (5th to 95th percentile) isn't still water
SPOT_CLEAR_M = 1.0  # grid points keep this far from the plot's edge and from buildings
SPOT_SPACING_M = 2.0  # a spot height closer than this to one before it is left out (a notch in the plot)
RECREATION = {("landuse", "pitch"), ("landuse", "playground"), ("landuse", "track")}  # OpenMapTiles land use
WATERWAYS = ("river", "canal", "stream", "ditch", "drain")

# Surfaces of the ground, each kept out of the ones before it.
SURFACES = ("roads", "tracks") + road_shapes.PAVED_KINDS + ("water", "recreation", "green_medium", "woods",
                                                             "green_low")
# kind -> IFC class and ObjectType. Archicad takes IFC elements' layers from the layer assignment; Revit sorts them
# by class and keeps the ObjectType, which its filters and schedules can use.
SURFACE_IFC = {"roads": ("IfcCivilElement", "Carriageway"), "tracks": ("IfcCivilElement", "Railway"),
               "cycleways": ("IfcCivilElement", "Cycleway"), "parking": ("IfcCivilElement", "Parking"),
               "squares": ("IfcCivilElement", "Square"), "footpaths": ("IfcCivilElement", "Footway"),
               "sidewalks": ("IfcCivilElement", "Sidewalk"), "water": ("IfcGeographicElement", "Water"),
               "recreation": ("IfcGeographicElement", "Recreation"),
               "green_medium": ("IfcGeographicElement", "Shrubs"), "woods": ("IfcGeographicElement", "Woods"),
               "green_low": ("IfcGeographicElement", "Lawns")}
SURFACE_NAMES = {"roads": "Carriageways", "tracks": "Track beds", "cycleways": "Cycleways", "parking": "Car parks",
                 "squares": "Squares and pedestrian areas", "footpaths": "Footpaths", "sidewalks": "Sidewalks",
                 "water": "Water", "recreation": "Pitches and playgrounds",
                 "green_medium": "Medium greenery (shrubs, hedges)", "woods": "High greenery (woods)",
                 "green_low": "Low greenery (lawns)"}
# DXF layers: kind -> (ACI colour, lineweight in mm or None for the default)
LAYERS_3D = {"terrain": (8, None), "roads": (250, None), "tracks": (8, None), "cycleways": (12, None),
             "parking": (251, None), "squares": (254, None), "footpaths": (31, None), "sidewalks": (9, None),
             "water": (150, None), "recreation": (72, None), "green_medium": (3, None), "woods": (94, None),
             "green_low": (83, None), "trees": (94, None), "buildings": (7, None), "buildings_estimated": (30, None), "landmarks": (41, None),
             "plot_buildings": (7, None), "bridges": (252, None), "abutments": (253, None), "bridge_sidewalks": (9, None),
             "bridge_railings": (7, None), "piers": (253, None), "pylons": (254, None), "cables": (7, None),
             "superstructure": (252, None), "marking_continuous": (7, 0.13), "marking_dashed": (7, 0.13),
             "marking_stop_line": (7, 0.13), "marking_crossing": (7, 0.13), "marking_symbol": (7, 0.13),
             "marking_parking": (7, 0.13), "marking_hatching": (7, 0.13), "marking_red": (1, 0.13),
             "marking_cycleway": (12, 0.13), "marking_disabled": (5, 0.13), "plot": (1, 0.50),
             "parcels": (8, 0.13), "study_area": (8, 0.13),
             "project": (30, None), "assets": (14, None)}
LAYERS_2D = {"plot": (1, 0.50), "buildings": (7, 0.35), "plot_buildings": (7, 0.35), "tracks": (7, 0.35),
             "kerbs": (7, 0.25), "bridges": (7, 0.25), "sidewalk_edges": (8, 0.18), "squares": (8, 0.18),
             "water": (5, 0.18), "trees": (94, 0.18), "woods": (94, 0.18), "contours_major": (34, 0.18),
             "parcels": (8, 0.13), "footpaths": (8, 0.13), "cycleways": (12, 0.13), "parking": (8, 0.13),
             "recreation": (72, 0.13), "green_medium": (3, 0.13), "green_low": (83, 0.13),
             "contours": (32, 0.13), "slopes": (33, 0.13), "waterways": (5, 0.13), "trails": (8, 0.13),
             "spot_heights": (7, 0.13), "parcel_numbers": (8, 0.13), "study_area": (8, 0.13),
             "marking_continuous": (7, 0.13), "marking_dashed": (7, 0.13), "marking_stop_line": (7, 0.13),
             "marking_crossing": (7, 0.13), "marking_symbol": (7, 0.13), "marking_parking": (7, 0.13),
             "marking_hatching": (7, 0.13), "marking_red": (1, 0.13), "marking_cycleway": (12, 0.13),
             "marking_disabled": (5, 0.13)}
DASHED = ("trails", "study_area")


class OutputFrame:
    """Where the files put things: the grid (crs), the point that becomes 0,0 there (origin, easting first; None:
    the area centre, rounded to whole metres), the true height that becomes z = 0, and an outline in the grid's
    coordinates that everything is cut to (clip; None: the whole area)."""

    def __init__(self, crs: str | None = None, origin: list[float] | None = None, zero_height: float = 0.0,
                 clip: list[list[float]] | None = None):
        crs = crs or grids.site_crs()
        if crs not in grids.output_crs():
            raise ArchiError(f"crs must be one of {', '.join(grids.output_crs())} for this site, not '{crs}'.")
        if origin is not None:
            if len(origin) != 2 or not all(math.isfinite(float(v)) for v in origin):
                raise ArchiError("origin must be [easting, northing] in the chosen crs.")
            _check_in_grid(crs, [origin], "origin")
        if not math.isfinite(float(zero_height)):
            raise ArchiError("zero_height must be a height in metres.")
        self.crs = crs
        self.origin = None if origin is None else (float(origin[0]), float(origin[1]))
        self.zero_height = float(zero_height)
        self.clip = None
        if clip is not None:
            pts = np.asarray(clip, dtype=np.float64)
            if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
                raise ArchiError("clip must be a polygon: at least three [easting, northing] points in the crs.")
            _check_in_grid(crs, pts, "clip")
            poly = shapely.make_valid(Polygon(pts))
            if poly.is_empty or poly.area < 1.0:
                raise ArchiError("clip encloses no area.")
            self.clip = poly

    @property
    def is_default(self) -> bool:
        return self.crs == grids.site_crs() and self.origin is None and self.zero_height == 0.0 and self.clip is None


def _check_in_grid(crs: str, pts: Any, what: str) -> None:
    """Catch coordinates in another grid or with the axes swapped: PUWG 2000 eastings start with the zone."""
    pts = np.asarray(pts, dtype=np.float64)
    if crs in grids.CRS_LOMBARDY:
        if not all(grids.in_lombardy(float(e), float(n)) for e, n in pts):
            raise ArchiError(f"{what} is not in {crs} as [easting, northing]: check the grid and the order of the "
                             "coordinates.")
        return
    if crs == "EPSG:2180":
        ok = all(grids.in_poland(float(e), float(n)) for e, n in pts)
    else:
        zone = grids.CRS_2000[crs]
        ok = bool(np.all((pts[:, 0] > zone * 1e6 + 1e5) & (pts[:, 0] < zone * 1e6 + 9e5)
                         & (pts[:, 1] > 5.3e6) & (pts[:, 1] < 6.2e6)))
    if not ok:
        raise ArchiError(f"{what} is not in {crs} as [easting, northing]: check the grid and the order of the "
                         "coordinates (PUWG 2000 eastings start with the zone number, e.g. 7 500 000 in zone 7).")


def _number(v: float) -> str:
    """A coordinate for the README and the summary: whole metres without decimals, else to the millimetre."""
    return f"{v:.0f}" if float(v).is_integer() else f"{v:.3f}".rstrip("0").rstrip(".")


def building_kind(b: dict[str, Any]) -> str:
    """The layer of a building: on the plot, else with a guessed height (so it can be told apart), else context."""
    return ("plot_buildings" if b["on_plot"] else "landmarks" if b["roof"] == "landmark" or b["landmark"] is not None
            else "buildings_estimated" if b["estimated"] else "buildings")


def layer_name(kind: str) -> str:
    return tr(f"dxf.{kind}")


def _straight(shape: Any, tolerance: float = STRAIGHT_M) -> Any:
    return shape.simplify(tolerance, preserve_topology=True) if not shape.is_empty else shape


def _step(values: np.ndarray) -> float:
    return float(values[1] - values[0]) if len(values) > 1 else 1.0


def _one_piece(shape: Any) -> Polygon:
    parts = sorted(_polys(shape), key=lambda g: -g.area)
    if not parts or parts[0].area < 1.0:
        raise ArchiError("clip does not overlap the jobs' area.")
    if len(parts) > 1 and parts[1].area >= 1.0:
        raise ArchiError("clip cuts the jobs' area into several pieces: give an outline that leaves one.")
    return parts[0]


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
    """Everything in local metres, ready to write in any format; with a frame, moved into it (see reframe)."""

    def __init__(self, site: SiteInput, frame: OutputFrame | None = None, bridge_params: dict[str, Any] | None = None,
                 texture: dict[str, Any] | None = None, landmarks: dict[str, Any] | None = None,
                 project: dict[str, Any] | None = None, assets: list[dict[str, Any]] | None = None):
        self.landmark_options = landmarks or {}  # {"add": [ids], "leave_out": [ids], "shell": [ids]}
        self.surface = (landmark_shapes.Surface(np.asarray(site.surface["es"]), np.asarray(site.surface["ns"]),
                                                np.asarray(site.surface["heights"]))
                        if site.surface is not None and len(site.surface["es"]) > 2 else None)
        self.landmarks: list[Any] = []  # landmarks.Landmark, as built
        self.not_in_scan: list[str] = []  # guessed buildings the surface model does not show
        self.bridge_params = {k: dict(v) for k, v in (bridge_params or {}).items()}  # bridges.json: see bridge_parts
        e0, n0, e1, n1 = site.bbox
        self.E0, self.N0 = float(round((e0 + e1) / 2)), float(round((n0 + n1) / 2))
        self.frame = frame or OutputFrame()
        self.crs, self.origin, self.zero_height = grids.site_crs(), (self.E0, self.N0), 0.0
        self.clip_past_area = False  # the clip reaches past the fetched area, so the files stop short of it
        self.clip = self._local_clip(site) if self.frame.clip is not None else None
        if site.outline is not None:  # jobs joined that leave part of the box empty
            own = shapely.make_valid(Polygon(self.local(np.asarray(site.outline))))
            self.clip = own if self.clip is None else _one_piece(self.clip.intersection(own))
        stride = 1
        while (len(site.es) // stride) * (len(site.ns) // stride) > env_limits().max_terrain_points:
            stride += 1
        self.fetched_resolution = _step(site.es)
        self.stride = stride
        # the height service rounds to 0.1 m, which turns flat fields into 10 cm stairs; a 0.7 m Gaussian
        # removes the rounding and keeps ditches, banks and slopes
        cell = self.fetched_resolution
        smooth = ndimage.gaussian_filter(site.heights, sigma=SMOOTHING_M / cell, mode="nearest")
        es, ns, h = site.es[::stride], site.ns[::stride], smooth[::stride, ::stride]
        self.resolution = cell * stride
        xs, ys = es - self.E0, ns - self.N0
        self.xs, self.ys = xs, ys
        X, Y = np.meshgrid(xs, ys)
        self.grid_points = np.column_stack([X.ravel(), Y.ravel(), h.ravel()])
        self.ground = RegularGridInterpolator((ys, xs), h, bounds_error=False, fill_value=None)
        broad = ndimage.gaussian_filter(site.heights, sigma=CONTOUR_SMOOTHING_M / cell, mode="nearest")
        self.contour_grid = (site.es - self.E0, site.ns - self.N0, broad)
        ny, nx = h.shape
        tris = grid_triangles(h)
        self.bridges, on_ground = self._bridges(site, RegularGridInterpolator((ys, xs), h, bounds_error=False,
                                                                              fill_value=np.nan), xs, ys)
        roads = site.roads + on_ground
        # outlines in local metres, a metre past the grid, so none runs along the grid's own border
        frame = box(xs[0] - 1.0, ys[0] - 1.0, xs[-1] + 1.0, ys[-1] + 1.0)
        if self.clip is not None:
            frame = frame.intersection(self.clip)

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
        ways = road_shapes.ground_carriageways(roads, site.street_land) if site.roads else Polygon()
        paved = road_shapes.paved_areas(roads, site.land_parcels, site.street_land, green, footprints) \
            if site.roads else {k: Polygon() for k in road_shapes.PAVED_KINDS}
        cover = (site.cover or {}).get("areas", [])

        def areas(test: Any) -> Any:
            return road_shapes.polygons_shape([a["rings"] for a in cover
                                               if test(a) and a.get("brunnel", "") != "tunnel" and a.get("rings")])

        wanted = {"roads": ways, "tracks": road_shapes.rail_beds(roads) if site.roads else Polygon(), **paved,
                  "water": areas(lambda a: a.get("layer") == "water"),
                  "recreation": areas(lambda a: (a.get("layer"), a.get("class")) in RECREATION),
                  "green_medium": levels["medium"], "woods": levels["high"], "green_low": levels["low"]}
        self.project = self._project(project)
        pad = self.project["shape"] if self.project else Polygon()
        shapes, taken = {}, pad  # nothing is drawn under the architect's own building
        for kind in SURFACES:
            s = _straight(local(wanted[kind]))
            if not s.is_empty and not taken.is_empty:
                s = s.difference(taken)
            shapes[kind] = s
            taken = taken.union(s) if not s.is_empty else taken
        self.shapes = shapes
        outlines = [shapes[k] for k in SURFACES] + [pad]
        if self.clip is not None:  # what lies outside the clip is one more outline, left out
            outlines.append(box(xs[0] - 2.0, ys[0] - 2.0, xs[-1] + 2.0, ys[-1] + 2.0).difference(self.clip))
        self.terrain_vertices, faces = partition(self.grid_points, tris, (nx - 1) * (ny - 1), (xs, ys), outlines)
        self.terrain_faces = faces[0]
        self.surfaces = dict(zip(SURFACES, faces[1:1 + len(SURFACES)]))
        self.road_faces = self.surfaces["roads"]
        self._flatten_water()
        self._flatten_pad(faces[1 + len(SURFACES)])
        self.inside = box(self.xs[0], self.ys[0], self.xs[-1], self.ys[-1])
        if self.clip is not None:
            self.inside = self.inside.intersection(self.clip)
            inside = shapely.contains_xy(self.clip.buffer(1e-6), self.grid_points[:, 0], self.grid_points[:, 1])
            self.grid_points = self.grid_points[inside]
        self.plot = self._plot_shape(site)
        self.buildings = self._buildings(site)
        self.trees = self._trees(site)
        self.parcel_lines = self._parcel(site)
        self.land_lines = self._land_lines(site)
        self.study_area = self._drape(np.asarray(self.inside.exterior.coords))
        self.assets = self._assets(assets or [])
        self.spot_heights = self._spot_heights()
        self.plan = self._plan(site, roads, local)
        self.markings = self._markings(site, roads)
        for kind in road_markings.KINDS:
            self.plan[kind] = self._marking_rings(kind)
        # parcel numbers stand on the ground in the IFC
        self.parcel_number_z = [float(self.ground([[at[1], at[0]]])[0]) + 0.05 for at, _ in self.plan["parcel_numbers"]]
        self.texture, self.texture_name = texture, ORTHOPHOTO_NAME
        if texture:  # where each terrain vertex lies on the orthophoto, from the local (EPSG:2180) coordinates
            te0, tn0, te1, tn1 = texture["bbox"]
            self.terrain_uv = np.column_stack([(self.terrain_vertices[:, 0] + self.E0 - te0) / (te1 - te0),
                                               (self.terrain_vertices[:, 1] + self.N0 - tn0) / (tn1 - tn0)])
        if not self.frame.is_default:
            self.reframe()

    def reframe(self) -> None:
        """Move every vertex from local EPSG:2180 metres into the frame: its grid, less its origin, with heights
        less its zero height. Spot heights keep their true height as their label."""
        fr = self.frame
        ex, nx = grids.site_to(fr.crs, self.E0, self.N0)
        ox, oy = fr.origin if fr.origin is not None else (float(round(float(ex))), float(round(float(nx))))
        dz = fr.zero_height

        def xy(a: np.ndarray) -> np.ndarray:
            a = np.asarray(a, dtype=np.float64)
            if not len(a):
                return a
            e, n = grids.site_to(fr.crs, a[..., 0] + self.E0, a[..., 1] + self.N0)
            out = a.copy()
            out[..., 0], out[..., 1] = e - ox, n - oy
            if out.shape[-1] >= 3:
                out[..., 2] = a[..., 2] - dz
            return out

        def shape(g: Any) -> Any:
            return shapely.transform(g, lambda c: xy(c)) if g is not None and not g.is_empty else g

        self.terrain_vertices = xy(self.terrain_vertices)
        self.grid_points = xy(self.grid_points)
        for b in self.bridges:
            b["vertices"] = xy(b["vertices"])
            b["outline"] = [xy(q) for q in b["outline"]]
            for a in b["abutments"]:
                a["vertices"] = xy(a["vertices"])
            for items in b["parts"].values():
                for a in items:
                    a["vertices"] = xy(a["vertices"])
        for b in self.buildings:
            b["vertices"] = xy(b["vertices"])
            b["outline"] = [shape(q) for q in b["outline"]]
            b["base"], b["top"] = b["base"] - dz, b["top"] - dz
        for t in self.trees:
            t["xy"], t["crown_xy"] = xy(t["xy"]), xy(t["crown_xy"])
            t["ground"] -= dz
            t["crown"] = (xy(t["crown"][0]), t["crown"][1])
            t["trunk"] = (xy(t["trunk"][0]), t["trunk"][1])
        for a in self.assets:
            a["vertices"] = xy(a["vertices"])
        if self.project is not None:
            self.project["vertices"] = xy(self.project["vertices"])
            self.project["shape"] = shape(self.project["shape"])
            self.project["base"] -= dz
        self.parcel_lines = [xy(line) for line in self.parcel_lines]
        for items in self.markings.values():
            for m in items:
                m["vertices"], m["ring"] = xy(m["vertices"]), xy(m["ring"])
                m["holes"] = [xy(h) for h in m["holes"]]
        self.land_lines = [xy(line) for line in self.land_lines]
        self.study_area = xy(self.study_area)
        self.spot_heights = [(xy(p), z) for p, z in self.spot_heights]
        self.parcel_number_z = [z - dz for z in self.parcel_number_z]
        plan = self.plan
        for kind in LAYERS_2D:
            if kind == "spot_heights":
                plan[kind] = self.spot_heights
            elif kind in ("contours", "contours_major"):
                plan[kind] = [(xy(line), level) for line, level in plan[kind]]
            elif kind == "trees":
                plan[kind] = [(c, xy(centre), r) for c, centre, r in plan[kind]]
            elif kind == "parcel_numbers":
                plan[kind] = [(tuple(xy(np.asarray(at))), text) for at, text in plan[kind]]
            elif kind in road_markings.KINDS:  # taken from the rings, which this pass has already moved
                plan[kind] = self._marking_rings(kind)
            else:
                plan[kind] = [xy(line) for line in plan[kind]]
        plan["hatch"] = [[xy(ring) for ring in poly] for poly in plan["hatch"]]
        self.crs, self.origin, self.zero_height = fr.crs, (ox, oy), dz

    def origin_2180(self) -> tuple[float, float]:
        """Easting, northing in EPSG:2180 of the point at 0,0 in the files."""
        if self.crs == grids.site_crs():
            return self.origin
        e, n = grids.to_site_from(self.crs, self.origin[0], self.origin[1])
        return round(float(e), 3), round(float(n), 3)

    def _local_clip(self, site: SiteInput) -> Any:
        """The frame's clip as a polygon in local EPSG:2180 metres, inside the area."""
        ring = shapely.segmentize(self.frame.clip.exterior, 5.0)  # the grids are turned: keep the edges true
        pts = np.asarray(ring.coords)
        e, n = grids.to_site_from(self.frame.crs, pts[:, 0], pts[:, 1])
        clip = shapely.make_valid(Polygon(np.column_stack([e - self.E0, n - self.N0])))
        e0, n0, e1, n1 = site.bbox
        area = box(e0 - self.E0, n0 - self.N0, e1 - self.E0, n1 - self.N0)
        cut = clip.intersection(area)
        if cut.is_empty or cut.area < 1.0:
            raise ArchiError("clip does not overlap the job's area.")
        if len(_polys(cut)) != 1:
            raise ArchiError("clip cuts the job's area into several pieces: give an outline that leaves one.")
        self.clip_past_area = clip.difference(area).area > 1.0
        return _polys(cut)[0]

    def _flatten_water(self) -> None:
        """Each body of water at one level, a low percentile (WATER_PERCENTILE) of the elevation model's heights
        inside its outline: every terrain point and every vertex of its surface there goes to that level. The
        surface gets vertices of its own, so the bank keeps the real height along the outline, which is a hard
        edge: water level inside, the bank's height just outside. A body whose ground spreads more than
        WATER_SPREAD_M (a stream falling down a valley) is left as it is."""
        faces = self.surfaces["water"]
        water = self.shapes.get("water")
        if water is None or water.is_empty or not len(faces):
            return
        verts, pts = self.terrain_vertices, self.grid_points
        centre = verts[faces].mean(axis=1)
        out, extra, base = faces.copy(), [], len(verts)
        for part in _polys(water):
            mine = shapely.contains_xy(part.buffer(1e-6), centre[:, 0], centre[:, 1])
            if not mine.any():
                continue
            nodes = shapely.contains_xy(part, pts[:, 0], pts[:, 1])
            sample = pts[nodes, 2] if nodes.sum() >= 3 else verts[np.unique(faces[mine])][:, 2]
            if np.ptp(np.percentile(sample, [5, 95])) > WATER_SPREAD_M:
                continue
            level = float(np.percentile(sample, WATER_PERCENTILE))
            used = np.unique(faces[mine])
            copy = verts[used].copy()
            copy[:, 2] = level
            lookup = np.full(len(verts), -1, dtype=np.int64)
            lookup[used] = base + np.arange(len(used))
            out[mine] = lookup[faces[mine]]
            extra.append(copy)
            base += len(used)
            pts[nodes, 2] = level
        if extra:
            self.terrain_vertices = np.vstack([verts, *extra])
            self.surfaces["water"] = out

    def _project(self, project: dict[str, Any] | None) -> dict[str, Any] | None:
        """The architect's own model in local metres, with its plan outline (site/project.py wrote both)."""
        if project is None:
            return None
        verts = np.asarray(project["vertices"], dtype=np.float64).copy()
        verts[:, 0] -= self.E0
        verts[:, 1] -= self.N0
        rings = [Polygon(self.local(np.asarray(r))) for r in project["footprint"] if len(r) >= 4]
        shape = shapely.make_valid(shapely.union_all(rings)) if rings else Polygon()
        return {"vertices": verts, "faces": np.asarray(project["faces"]), "shape": shape,
                "name": project.get("name", "project"), "base": float(project.get("base_h", 0.0))}

    def _assets(self, instances: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Library assets standing on the ground, one entry per instance (archi/assets.py holds the library).

        The geometry is read once per asset and instanced here rather than stored per instance in the job: a
        street of forty cars is forty lines in assets.json, not forty copies of a car.
        """
        from .. import assets as library
        from . import project as placing

        if not instances:
            return []
        out: list[dict[str, Any]] = []
        meshes: dict[str, Any] = {}
        for n, item in enumerate(instances, start=1):
            key = f"{item['category']}/{item['asset']}"
            if key not in meshes:
                meshes[key] = library.mesh_of(library.get(item["asset"], item["category"]))
            mesh = meshes[key]
            x, y = float(item["at"][0]) - self.E0, float(item["at"][1]) - self.N0
            z = item.get("z")
            if z is None:
                z = float(self.ground([[y, x]])[0])
            verts = np.asarray(mesh.vertices, dtype=np.float64).copy()
            verts[:, :2] = verts[:, :2] @ placing.rotation(float(item.get("rotation", 0.0))).T
            verts += np.array([x, y, float(z) - float(mesh.bounds[0][2])])
            out.append({"name": f"{item['category']}-{item['asset']}-{n}", "category": item["category"],
                        "asset": item["asset"], "vertices": verts, "faces": np.asarray(mesh.faces)})
        return out

    def _flatten_pad(self, faces: np.ndarray) -> None:
        """The ground under the architect's building, flat at the building's own base height.

        Built like the water: the triangles inside the footprint get vertices of their own, so the terrain just
        outside keeps its real height and the outline is a hard edge — the face of the cut, which is what an
        excavation looks like. Where the building sits above the ground, the same edge is the fill. The volumes
        are in the placement's report; here it is only the shape.
        """
        if self.project is None or not len(faces):
            return
        verts = self.terrain_vertices
        used = np.unique(faces)
        copy = verts[used].copy()
        copy[:, 2] = self.project["base"]
        lookup = np.full(len(verts), -1, dtype=np.int64)
        lookup[used] = len(verts) + np.arange(len(used))
        self.terrain_vertices = np.vstack([verts, copy])
        self.terrain_faces = np.vstack([self.terrain_faces, lookup[faces]])
        inside = shapely.contains_xy(self.project["shape"], self.grid_points[:, 0], self.grid_points[:, 1])
        self.grid_points[inside, 2] = self.project["base"]

    def local(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float64)
        return np.column_stack([pts[:, 0] - self.E0, pts[:, 1] - self.N0])

    def _drape(self, pts: np.ndarray, lift: float = 0.05) -> np.ndarray:
        """A line laid on the ground: points every metre, `lift` above it."""
        pts = np.asarray(pts, dtype=np.float64)[:, :2]
        dense = [pts[0]]
        for p, q in zip(pts[:-1], pts[1:]):
            n = max(1, int(np.ceil(np.hypot(*(q - p)))))
            dense += [p + (q - p) * t for t in np.linspace(0, 1, n + 1)[1:]]
        dense = np.array(dense)
        z = self.ground(np.column_stack([dense[:, 1], dense[:, 0]])) + lift
        return np.column_stack([dense, z])

    def _painted_on(self, seen: Any, road: str) -> list[tuple[Any, Any, set[str]]]:
        """The bridge decks a marking is painted on. The photo looks from above: the paint it shows (`seen`) well
        inside a deck's outline, or along its side, is on that deck, and a line with none there passes beneath. A
        calculated marking (`seen` None) is on the deck of its own road."""
        if seen is None:
            return [d for d in self.deck_tops if road in d[2]]
        return [d for d in self.deck_tops if seen.intersection(d[0].buffer(-DECK_RIM_M)).length >= DECK_RIM_M
                or seen.intersection(d[0]).length >= DECK_ALONG_M]

    def _lay(self, pts: np.ndarray, decks: list[tuple[Any, Any, set[str]]], z: np.ndarray | None = None
             ) -> np.ndarray:
        """Points (n, 2) with the height of paint on them: over the ground (`z`, where it is known), and over the decks
        where one is there."""
        z = self.ground(np.column_stack([pts[:, 1], pts[:, 0]])) if z is None else z.copy()
        for outline, top, _ in decks:
            over = shapely.contains_xy(outline.buffer(DECK_RIM_M), pts[:, 0], pts[:, 1])
            if over.any():
                z[over] = np.fmax(z[over], top(pts[over]))
        return np.column_stack([pts, z + PAINT_LIFT_M])

    def _sheet(self, shape: Any, decks: list[tuple[Any, Any, set[str]]]) -> tuple[np.ndarray, np.ndarray]:
        """Paint of this shape as triangles, (vertices, faces): cut along the terrain's own ones, or it would lie in the
        ground between its corners, and on a deck in smaller ones, as the deck bends where the terrain does not."""
        on_deck = shape.intersection(shapely.union_all([d[0].buffer(DECK_RIM_M - SNAP_M) for d in decks])) if decks \
            else Polygon()
        meshes = []
        for part, step in ((shape.difference(on_deck) if decks else shape, None), (on_deck, DECK_STEP_M)):
            part = shapely.union_all(_polys(part))
            if part.is_empty:
                continue
            x0, y0, x1, y1 = part.bounds
            cols, rows = (slice(max(0, int(np.searchsorted(axis, lo)) - 2), int(np.searchsorted(axis, hi)) + 2)
                          for axis, lo, hi in ((self.xs, x0, x1), (self.ys, y0, y1)))
            xs, ys, h, turned = self.xs[cols], self.ys[rows], self.ground.values[rows, cols], None
            if step is not None:
                xs, ys, h, turned = finer_grid(xs, ys, h, max(1, math.ceil(self.resolution / step)))
            X, Y = np.meshgrid(xs, ys)
            verts, _, inside = cut_along(np.column_stack([X.ravel(), Y.ravel(), h.ravel()]), grid_triangles(h, turned),
                                         (len(xs) - 1) * (len(ys) - 1), (xs, ys), part)
            if len(inside):
                verts, faces = _compact(verts, inside)
                meshes.append((self._lay(verts[:, :2], decks, verts[:, 2]), faces))
        return _merge_meshes(meshes)

    def _marking_rings(self, kind: str) -> list[np.ndarray]:
        """The outlines of a layer's paint, those of its holes too: the ground between the stripes of a hatched area,
        the inside of a letter."""
        return [ring[:, :2] for m in self.markings[kind] for ring in (m["ring"], *m["holes"])]

    def _markings(self, site: SiteInput, roads: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
        """Road markings from lanes.json as painted surfaces, by layer (see markings.py).

        Each is cut to the area, laid on the ground or on the bridge deck it is painted on, and widened to the width
        that marking really has, so a lane line is 12 cm of paint rather than a hairline. A broken line becomes its
        separate dashes, and what is painted as a shape (arrows, symbols, the blocks of a stop or give-way line, the
        squares of a cycle crossing, hatched areas) keeps that shape. All of it follows the terrain's triangles
        (_sheet). What is painted on ground that is red or blue as a whole is cut out of that: two surfaces so close
        would flicker. Each: {"vertices", "faces", "ring": its outline, "holes": theirs}.
        """
        data = site.lanes or {}
        by_road = {r["id"]: r for r in roads}
        out: dict[str, list[dict[str, Any]]] = {kind: [] for kind in road_markings.KINDS}

        def add(kind: str, centre: np.ndarray, width: float, decks: list[tuple[Any, Any, set[str]]]) -> None:
            ring = road_markings.outline(centre, width)
            if ring is None:
                return
            vertices, faces = self._sheet(_painted(ring, []), decks)
            if len(faces):
                out[kind].append({"vertices": vertices, "faces": faces, "ring": ring, "holes": []})

        def add_shape(kind: str, rings: list[Any], road: str = "") -> None:
            poly = self._local_polygon(rings)
            decks = self._painted_on(poly, road)
            for g in _polys(poly.intersection(self.inside)):
                if g.area < PAINT_M2:
                    continue
                vertices, faces = self._sheet(g, decks)
                if len(faces):
                    ring, *holes = (self._lay(np.asarray(r.coords)[:, :2], decks) for r in (g.exterior, *g.interiors))
                    out[kind].append({"vertices": vertices, "faces": faces, "ring": ring, "holes": holes})

        for x in data.get("lines", []):
            for rings in x.get("shape", []):  # a line made of blocks
                add_shape(road_markings.kind_of(x), rings, str(x.get("road", "")))
            pts = self.local(np.asarray(x["line"], dtype=np.float64))
            if len(pts) < 2 or x.get("shape"):
                continue
            kind = road_markings.kind_of(x)
            width = road_markings.line_width(kind, by_road.get(str(x.get("road", ""))), x.get("sign"))
            whole = LineString(pts)
            seen = None
            if x.get("source") == "orthophoto":
                seen = shapely.union_all([substring(whole, a, b) for a, b in x["dashes"]]) if x.get("dashes") else whole
            decks = self._painted_on(seen, str(x.get("road", "")))
            cut = whole.intersection(self.inside)
            for g in getattr(cut, "geoms", [cut]):
                if g.geom_type != "LineString" or g.length < road_markings.MIN_RUN_M:
                    continue
                centre = self._lay(self._drape(np.asarray(g.coords))[:, :2], decks)
                if kind != "marking_dashed":
                    add(kind, centre, width, decks)
                    continue
                # a traced line is cut at the dashes the photo saw; a calculated one to its sign's pattern,
                # keeping one rhythm along the whole line, across both the pieces lanes.json was cut into and
                # the piece the study area clipped away
                offset = whole.project(Point(g.coords[0]))
                if x.get("dashes"):
                    runs = road_markings.dash_runs_at(centre, x["dashes"], offset)
                else:
                    dash, gap = road_markings.pattern_of(x.get("sign"))
                    runs = road_markings.dash_runs(centre, dash, gap, phase=road_markings.phase_of(x) + offset)
                for run in runs:
                    add(kind, run, width, decks)
        for p in data.get("parking", []):  # the lines of bays, and the dashes at the edge of a parking strip
            width = road_markings.PARKING_M.get(str(p.get("sign")), road_markings.LINE_M)
            for x in p.get("lines", []):
                whole = LineString(self.local(np.asarray(x["line"], dtype=np.float64)))
                decks = self._painted_on(whole, "") if p.get("source") == "orthophoto" else []
                cut = whole.intersection(self.inside)
                for g in getattr(cut, "geoms", [cut]):
                    if g.geom_type != "LineString" or g.length < road_markings.MIN_RUN_M:
                        continue
                    centre = self._lay(self._drape(np.asarray(g.coords))[:, :2], decks)
                    runs = [centre] if "dashes" not in x else \
                        road_markings.dash_runs_at(centre, x["dashes"], whole.project(Point(g.coords[0])))
                    for run in runs:
                        add("marking_parking", run, width, decks)
        for h in data.get("hatching", []):
            for rings in h.get("shape", []):
                add_shape("marking_hatching", rings)
        for c in data.get("crossings", []):
            for ring in c.get("stripes", []):
                if c.get("kind") == "cycle":  # squares, not stripes with a course of their own
                    add_shape("marking_crossing", [ring], str(c.get("road", "")))
                    continue
                pts = self.local(np.asarray(ring, dtype=np.float64))
                if len(pts) < 4 or not self.inside.contains(Polygon(pts)):
                    continue
                axis = road_markings.ring_axis(pts)
                if axis is not None:
                    seen = Polygon(pts) if c.get("source") == "orthophoto" else None
                    decks = self._painted_on(seen, str(c.get("road", "")))
                    add("marking_crossing", self._lay(self._drape(axis[0])[:, :2], decks), axis[1], decks)
        for s in (data.get("orthophoto") or {}).get("symbols", []):  # arrows, symbols, words: the standard's drawings
            for rings in s.get("shape", []):
                add_shape("marking_symbol", rings)
            for rings in s.get("red", []):
                add_shape("marking_red", rings)
        painted = [_painted(m["ring"], m["holes"]) for items in out.values() for m in items]
        tree = shapely.STRtree(painted)
        for c in data.get("coloured", []):
            kind = road_markings.GROUND_KINDS.get(str(c.get("colour")))
            if kind is None:
                continue
            ground = shapely.union_all([self._local_polygon(rings) for rings in c.get("outline", [])])
            for g in _polys(ground.intersection(self.inside)):
                decks = self._painted_on(g, "")
                bare = g.difference(shapely.union_all([painted[k] for k in tree.query(g)]))
                vertices, faces = self._sheet(bare, decks) if bare.area >= PAINT_M2 else ((), ())
                if len(faces):
                    ring, *holes = (self._lay(np.asarray(r.coords)[:, :2], decks) for r in (g.exterior, *g.interiors))
                    out[kind].append({"vertices": vertices, "faces": faces, "ring": ring, "holes": holes})
        return out

    def _local_polygon(self, rings: list[Any]) -> Any:
        """[outer, hole, ...] of lanes.json as a polygon in local metres."""
        if not rings or len(rings[0]) < 4:
            return Polygon()
        poly = Polygon(self.local(np.asarray(rings[0], dtype=np.float64)),
                       [self.local(np.asarray(r, dtype=np.float64)) for r in rings[1:] if len(r) >= 4])
        return poly if poly.is_valid else poly.buffer(0)

    def _plot_shape(self, site: SiteInput) -> Any:
        polys = []
        for poly in site.parcels:
            if poly and len(poly[0]) >= 4:
                polys.append(shapely.make_valid(Polygon(self.local(np.array(poly[0])),
                                                        [self.local(np.array(r)) for r in poly[1:] if len(r) >= 4])))
        return shapely.union_all(polys) if polys else Polygon()

    def _land_lines(self, site: SiteInput) -> list[np.ndarray]:
        """The parcels' boundaries inside the area, each shared boundary once, laid on the ground."""
        rings = [LineString(self.local(np.array(r))) for p in site.land_parcels for poly in p["polygons"]
                 for r in poly if len(r) >= 2]
        if not rings:
            return []
        net = shapely.line_merge(shapely.union_all(rings).intersection(self.inside))
        return [self._drape(line) for line in _lines(net)]

    def _spot_heights(self) -> list[tuple[np.ndarray, float]]:
        """Heights of the ground at the plot's corners and on a grid over the plot, or over the whole area when
        there is no plot; not under buildings, where the elevation model only bridges the gap."""
        region = self.plot.intersection(self.inside) if not self.plot.is_empty else self.inside
        if region.is_empty:
            return []
        pts: list[np.ndarray] = []
        for p in _polys(_straight(region, 0.5)) if not self.plot.is_empty else []:
            pts += list(np.asarray(p.exterior.coords)[:-1])
        step = next((s for s in SPOT_STEPS_M if region.area / s ** 2 <= SPOT_MAX), SPOT_STEPS_M[-1])
        x0, y0, x1, y1 = region.bounds
        gx = np.arange(math.ceil(x0 / step) * step, x1 + 1e-6, step)
        gy = np.arange(math.ceil(y0 / step) * step, y1 + 1e-6, step)
        if len(gx) and len(gy):
            X, Y = np.meshgrid(gx, gy)
            grid = np.column_stack([X.ravel(), Y.ravel()])
            keep = region.buffer(-SPOT_CLEAR_M) if not self.plot.is_empty else region
            ok = shapely.contains_xy(keep, grid[:, 0], grid[:, 1])
            footprints = [p for b in self.buildings for p in b["outline"]]
            if footprints:
                ok &= ~shapely.contains_xy(shapely.union_all(footprints).buffer(SPOT_CLEAR_M), grid[:, 0], grid[:, 1])
            pts += list(grid[ok])
        kept: list[np.ndarray] = []
        for p in pts:  # the plot's corners first, then the grid
            if all(np.hypot(*(p - q)) >= SPOT_SPACING_M for q in kept):
                kept.append(np.asarray(p, dtype=np.float64))
        if not kept:
            return []
        xy = np.round(np.array(kept), 2)
        z = self.ground(np.column_stack([xy[:, 1], xy[:, 0]]))
        return [(p, round(float(h), 2)) for p, h in zip(xy, z)]

    def _roof_solid(self, roofs: list[dict[str, Any]], base: float) -> Any | None:
        """A building with its LoD2 roof as one closed solid: each roof polygon stands as a vertical prism from `base`
        and is cut by its own roof plane, so the walls stand wherever a roof polygon ends, at the eaves and at every
        step between roofs. None when no roof polygon gives a solid (the building then keeps its flat roof)."""
        pieces = []
        top = max(max(p[2] for p in r["ring"]) for r in roofs)
        for r in roofs:
            ring = np.asarray(r["ring"], dtype=np.float64)
            xy = self.local(ring[:, :2])
            if abs(grids.ring_area(xy)) < 0.5:
                continue  # a wall-like sliver
            # the plane z = a x + b y + c through the roof polygon, in the local frame
            a, b, c = np.linalg.lstsq(np.column_stack([xy, np.ones(len(xy))]), ring[:, 2], rcond=None)[0]
            holes = [self.local(np.asarray(h, dtype=np.float64)[:, :2]) for h in r.get("holes", [])]
            prism = mfx.extrude(mfx.even_odd([xy, *holes]), top + 1.0 - base)
            if prism.is_empty():
                continue
            norm = float(np.sqrt(a * a + b * b + 1.0))
            kept = prism.translate([0.0, 0.0, base]).trim_by_plane((a / norm, b / norm, -1.0 / norm), -c / norm)
            if not kept.is_empty():
                pieces.append(kept)
        if not pieces:
            return None
        solid = mf.Manifold.batch_boolean(pieces, mf.OpType.Add) if len(pieces) > 1 else pieces[0]
        if self.clip is not None and not solid.is_empty():
            cut = mfx.extrude(mfx.even_odd([np.asarray(r.coords)[:-1] for p in _polys(self.clip)
                                            for r in [p.exterior, *p.interiors]]), top + 2.0 - base)
            solid = solid ^ cut.translate([0.0, 0.0, base])
        return None if solid.is_empty() or solid.volume() <= 0 else solid

    def _buildings(self, site: SiteInput) -> list[dict[str, Any]]:
        out = []
        for b in site.buildings:
            outline = shapely.make_valid(Polygon(self.local(np.array(b["footprint"])),
                                                 [self.local(np.array(h)) for h in b.get("holes", [])
                                                  if len(h) >= 4]))
            if self.clip is not None:
                outline = outline.intersection(self.clip)
            outline = _straight(outline)
            polys = [p for p in _polys(outline) if p.area >= 1.0]
            if not polys:
                continue
            rings = [np.asarray(r.coords)[:-1] for p in polys for r in [p.exterior, *p.interiors]]
            cs = mfx.even_odd(rings)
            pts = np.vstack(rings)
            ground = float(np.min(self.ground(np.column_stack([pts[:, 1], pts[:, 0]]))))
            base = min(ground, b["base_h"]) - BUILDING_SINK_M
            roof = self._roof_solid(b["roofs"], base) if b.get("roofs") else None
            lm = self._landmark(b, polys, base) if self.surface is not None else None
            if lm is not None and lm.solid is not None:
                mesh, roof_kind = lm.solid.to_mesh(), "landmark"
            elif roof is not None:
                mesh, roof_kind = roof.to_mesh(), "lod2"
            else:
                solid = mfx.extrude(cs, b["top_h"] - base)
                if solid.is_empty():
                    continue
                mesh, roof_kind = solid.translate([0.0, 0.0, base]).to_mesh(), "flat"
            area = sum(p.area for p in polys)
            on_plot = not self.plot.is_empty and sum(p.intersection(self.plot).area for p in polys) >= PLOT_SHARE * area
            out.append({"id": b["id"], "height_m": round(b["top_h"] - b["base_h"], 2), "source": b.get("source", ""),
                        "estimated": bool(b.get("estimated")), "roof": roof_kind, "landmark": lm, "on_plot": bool(on_plot),
                        "outline": polys, "base": base, "top": float(b["top_h"]),
                        "vertices": np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3],
                        "faces": np.asarray(mesh.tri_verts, dtype=np.int64)})
        return out

    def _landmark(self, b: dict[str, Any], polys: list[Polygon], base: float) -> Any | None:
        """The landmark this building is, rebuilt from the surface model, or None: not one, left out by id, or not
        in the scan. Guessed buildings the scan does not show are noted in self.not_in_scan."""
        opts = self.landmark_options
        outline = shapely.union_all(polys)
        ground = lambda pts: self.ground(pts)  # noqa: E731
        if b.get("estimated") and landmark_shapes.scan_shows(self.surface, outline, ground, self.E0, self.N0) < 0.1:
            if b["top_h"] - b["base_h"] >= 3.0:
                self.not_in_scan.append(b["id"])  # built after the scan: nothing to check its guessed height against
            return None
        if b["id"] in opts.get("leave_out", ()):
            return None
        forced = b["id"] in opts.get("add", ())
        info = landmark_shapes.classify(self.surface, outline, float(b["top_h"]), ground, self.E0, self.N0, forced, b.get("roofs"))
        if info is None:
            return None
        lm = landmark_shapes.build(self.surface, outline, b["id"], ground, base, self.E0, self.N0, info,
                                   shell=b["id"] in opts.get("shell", ()), roofs=b.get("roofs"))
        if lm is None:
            return None
        if lm.solid is not None and self.clip is not None:
            top = float(lm.solid.bounding_box()[5])
            lm.solid = lm.solid ^ self._clip_prism(base, top)
            if lm.solid.is_empty():
                return None
        self.landmarks.append(lm)
        return lm

    def _clip_prism(self, base: float, top: float) -> Any:
        return mfx.extrude(mfx.even_odd([np.asarray(r.coords)[:-1] for p in _polys(self.clip)
                                         for r in [p.exterior, *p.interiors]]), top + 1.0 - base).translate(
            [0.0, 0.0, base])

    def _trees(self, site: SiteInput) -> list[dict[str, Any]]:
        """Trees at their scanned size: the crown as GUGiK's hull of the laser points, and a trunk of the
        estimated width from under the ground into the crown."""
        import trimesh

        # one trunk of radius and height 1, stretched for each tree
        unit = trimesh.creation.cylinder(1.0, 1.0, sections=TRUNK_SEGMENTS)
        trunk_v, trunk_f = np.asarray(unit.vertices), np.asarray(unit.faces, dtype=np.int64)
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
            if self.clip is not None and not shapely.contains_xy(self.clip, xy[0], xy[1]):
                continue
            try:
                crown = _hull(np.column_stack([self.local(v[:, :2]), v[:, 2]]))
            except Exception:  # flat or degenerate scan: no crown to draw
                continue
            ground = float(self.ground([[xy[1], xy[0]]])[0])
            r = float(t.get("trunk_d", 0.3)) / 2
            top = float(t["crown_base"]) + 0.3 * (float(t["crown_top"]) - float(t["crown_base"]))
            trunk = (trunk_v * [r, r, top - ground + TRUNK_SINK_M]
                     + [xy[0], xy[1], (top + ground - TRUNK_SINK_M) / 2])
            out.append({"id": t["id"], "height": float(t["height"]), "crown_d": round(2 * float(t["crown_r"]), 2),
                        "trunk_d": float(t.get("trunk_d", 0.3)), "scanned": t.get("scanned", ""),
                        "xy": xy, "ground": ground,
                        "crown_xy": self.local(np.array([[t["crown_e"], t["crown_n"]]]))[0],
                        "crown_r": float(t["crown_r"]),
                        "crown": crown, "trunk": (trunk, trunk_f)})
        return out

    def _bridges(self, site: SiteInput, ground: RegularGridInterpolator, xs: np.ndarray, ys: np.ndarray
                 ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Bridge decks, the outline from OpenStreetMap, the top at the ground's height at the ends; and the
        bridge ways whose deck lies on the ground, to be drawn as roads."""
        def ground_at(p: np.ndarray) -> np.ndarray:
            return ground(np.column_stack([p[:, 1], p[:, 0]]))

        area = mf.CrossSection([np.array([[xs[0], ys[0]], [xs[-1], ys[0]], [xs[-1], ys[-1]], [xs[0], ys[-1]]])])
        if self.clip is not None:
            area = area ^ bridge_shapes.to_cross_section(self.clip)
        out, on_ground = [], []
        self.deck_tops: list[tuple[Any, Any, set[str]]] = []  # each deck's outline, its top at points, its ways' ids
        deck_h = np.asarray(site.deck_heights, dtype=np.float64).reshape(-1, 3)
        measured = np.column_stack([self.local(deck_h[:, :2]), deck_h[:, 2]]) if len(deck_h) else None
        water = bridge_shapes.water_shapes(site.cover, self.local)
        for d in bridge_shapes.find_decks(site.roads, bridge_shapes.LEVEL_ORDER, self.local, 1.0, ground_at,
                                          water=water, measured=measured):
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
            self.deck_tops.append((d.outline, d.top, {str(site.roads[i]["id"]) for i in d.roads}))
            mesh = bridge_shapes.deck_solid(cs, d.top, bridge_shapes.DECK_M, step=2.0).to_mesh()
            abutments = []
            for foot in bridge_shapes.abutment_feet(d, bridge_shapes.ABUTMENT_LEN_M):
                f = bridge_shapes.to_cross_section(foot) ^ area
                if f.is_empty():
                    continue
                probe = np.vstack([np.asarray(q) for q in f.to_polygons()])
                low = float(np.nanmin(np.r_[ground_at(probe), d.top(probe) - bridge_shapes.DECK_M]))
                solid = bridge_shapes.pier_solid(f, d.top, low - ABUTMENT_INTO_M, bridge_shapes.DECK_M, step=1.0)
                m = solid.to_mesh()
                abutments.append({"vertices": np.asarray(m.vert_properties, dtype=np.float64)[:, :3],
                                  "faces": np.asarray(m.tri_verts, dtype=np.int64)})
            chain = max(d.chains, key=lambda c: float(np.hypot(*np.diff(c, axis=0).T).sum()))
            key = bridge_detail.key_of(chain, (self.E0, self.N0))
            length = float(np.hypot(*np.diff(chain, axis=0).T).sum())
            params = bridge_detail.with_type_defaults(self.bridge_params.get(key) or bridge_detail.default_params(d, chain),
                                                      length)
            if params.get("type") not in bridge_detail.TYPES:
                raise ArchiError(f"bridges.json: bridge {key} has type '{params.get('type')}'. Use one of: "
                                 f"{', '.join(bridge_detail.TYPES)}.")
            self.bridge_params[key] = params
            parts = bridge_detail.build(d, chain, params, ground_at, area) if params.get("details", True) else {}
            out.append({"abutments": abutments, "key": key, "params": params,
                        "parts": {k: parts.get(k, []) for k in bridge_detail.KINDS},
                        "kind": d.kind, "estimated": d.estimated, "crossings": len(d.cross),
                        "measured": bool(d.measured_by),
                        "outline": [np.asarray(q) for q in cs.to_polygons()],
                        "vertices": np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3],
                        "faces": np.asarray(mesh.tri_verts, dtype=np.int64)})
        return out, on_ground

    def _parcel(self, site: SiteInput) -> list[np.ndarray]:
        """The plot's outline, laid on the ground."""
        lines = []
        for poly in site.parcels:
            for ring in poly:
                pts = self.local(np.array(ring))
                if not np.allclose(pts[0], pts[-1]):
                    pts = np.vstack([pts, pts[:1]])
                if self.clip is None:
                    lines.append(self._drape(pts))
                    continue
                for part in _lines(shapely.line_merge(LineString(pts).intersection(self.clip))):
                    lines.append(self._drape(part))
        return lines

    def _plan(self, site: SiteInput, roads: list[dict[str, Any]], local: Any) -> dict[str, Any]:
        """The 2D site plan's linework, in local metres, by layer kind."""
        plan: dict[str, Any] = {k: [] for k in LAYERS_2D}
        plan["hatch"] = []
        inside = self.inside
        def cut(line: np.ndarray) -> list[np.ndarray]:  # a line cut to the clip
            if self.clip is None:
                return [line]
            return _lines(shapely.line_merge(LineString(line).intersection(self.clip))) if len(line) >= 2 else []

        for poly in site.parcels:
            plan["plot"] += [q for r in poly for q in cut(self.local(np.array(r)))]
        for p in site.land_parcels:
            for poly in p["polygons"]:
                plan["parcels"] += [q for r in poly for q in cut(self.local(np.array(r)))]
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
                plan["plot_buildings" if b["on_plot"] else "buildings"] += _lines(p)
        footprints = shapely.union_all([p for b in self.buildings for p in b["outline"]]) if self.buildings \
            else Polygon()
        kerbs = local(road_shapes.ground_carriageways(roads, site.street_land, private=True)) if roads else Polygon()
        kerbs = _straight(kerbs)
        plan["kerbs"] = _lines(kerbs.boundary.intersection(inside)) if not kerbs.is_empty else []
        walk = self.shapes["sidewalks"]
        if not walk.is_empty:
            keep_off = kerbs.union(footprints).buffer(0.1) if not kerbs.union(footprints).is_empty else Polygon()
            plan["sidewalk_edges"] = _lines(walk.boundary.difference(keep_off).intersection(inside))
        # areas as closed outlines, so CAD can fill them and measure them
        for kind in ("squares", "footpaths", "cycleways", "parking", "water", "recreation", "green_medium", "woods",
                     "green_low"):
            shape = self.shapes[kind].intersection(inside)
            plan[kind] = _lines(shape)
            if kind == "green_medium":
                plan["hatch"] = [[np.asarray(p.exterior.coords)] + [np.asarray(r.coords) for r in p.interiors]
                                 for p in _polys(shape)]
        for line in road_shapes.path_lines(roads, "rail", bridges=True):
            plan["tracks"] += _lines(local(LineString(line)))
        for line in road_shapes.trails(roads):
            plan["trails"] += _lines(local(LineString(line)))
        for w in (site.cover or {}).get("waterways", []):
            if w.get("class") in WATERWAYS and w.get("brunnel", "") != "tunnel" and len(w.get("line", [])) >= 2:
                plan["waterways"] += _lines(local(LineString(w["line"])))
        for s in site.slopes:
            if len(s.get("line", [])) >= 2:
                plan["slopes"] += _lines(local(LineString(s["line"])))
        plan["spot_heights"] = self.spot_heights
        plan["study_area"] = [np.asarray(inside.exterior.coords)]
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
                for part in cut(np.asarray(g.coords)):
                    plan["contours_major" if major else "contours"].append((part, level))
        return plan


def _painted(ring: np.ndarray, holes: list[np.ndarray]) -> Any:
    """The area of paint between its rings, valid also where a line on a tight bend runs over itself."""
    p = Polygon(ring[:, :2], [h[:, :2] for h in holes])
    return p if p.is_valid else shapely.make_valid(p, method="structure", keep_collapsed=False)


def grid_triangles(h: np.ndarray, turned: np.ndarray | None = None) -> np.ndarray:
    """The triangles of a grid of heights: the first of every cell row by row, then the second. Each cell is split along
    the diagonal whose two corners are closer in height, so a slope that runs at an angle to the grid keeps its contour
    direction instead of turning into teeth; `turned` says for every cell whether it is the second diagonal instead."""
    ny, nx = h.shape
    idx = np.arange(nx * ny).reshape(ny, nx)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    across = _turned(h) if turned is None else turned
    first = np.where(across[..., None], np.stack([a, b, d], -1), np.stack([a, b, c], -1))
    second = np.where(across[..., None], np.stack([b, c, d], -1), np.stack([a, c, d], -1))
    return np.vstack([first.reshape(-1, 3), second.reshape(-1, 3)])


def _turned(h: np.ndarray) -> np.ndarray:
    """Which cells of a grid of heights are split from their second corner to their fourth."""
    return np.abs(h[:-1, 1:] - h[1:, :-1]) < np.abs(h[:-1, :-1] - h[1:, 1:]) - 1e-9


def finer_grid(xs: np.ndarray, ys: np.ndarray, h: np.ndarray, k: int
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The same surface on a grid `k` times as fine: (xs, ys, heights, which cells are split along their second
    diagonal). Its points lie on the triangles of the first grid (grid_triangles), not on a bilinear surface."""
    ny, nx = h.shape
    x, y = np.arange((nx - 1) * k + 1) / k, np.arange((ny - 1) * k + 1) / k
    i, j = np.minimum(y.astype(int), ny - 2)[:, None], np.minimum(x.astype(int), nx - 2)[None]
    u, v, across = x[None] - j, y[:, None] - i, _turned(h)
    a, b, c, d = h[i, j], h[i, j + 1], h[i + 1, j + 1], h[i + 1, j]
    straight = np.where(v <= u, a + u * (b - a) + v * (c - b), a + v * (d - a) + u * (c - d))
    turned = np.where(u + v <= 1, a + u * (b - a) + v * (d - a), c + (1 - u) * (d - c) + (1 - v) * (b - c))
    return (np.interp(x, np.arange(nx), xs), np.interp(y, np.arange(ny), ys),
            np.where(across[i, j], turned, straight), across.repeat(k, axis=0).repeat(k, axis=1))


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


def _merge_meshes(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Several (vertices, faces) pairs as one mesh, so a layer carries a single element."""
    verts, faces, offset = [], [], 0
    for v, fc in parts:
        verts.append(v)
        faces.append(np.asarray(fc) + offset)
        offset += len(v)
    if not verts:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    return np.concatenate(verts), np.concatenate(faces)


def _hull(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The convex hull of points as (vertices, triangles), facing out. Straight from Qhull, which is several times
    faster than trimesh's Trimesh for each of a town's trees; trimesh repairs the few that do not come out closed."""
    try:
        hull = ConvexHull(points, qhull_options="QbB Pp Qt")
        used = np.sort(hull.vertices)
        index = np.zeros(len(points), dtype=np.int64)
        index[used] = np.arange(len(used))
        vertices, faces = points[used], index[hull.simplices]
        tri = vertices[faces]
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        inward = np.einsum("ij,ij->i", cross, hull.equations[:, :3]) < 0
        faces[inward] = faces[inward][:, ::-1]
        n = len(vertices)
        a, b = faces.ravel(), faces[:, [1, 2, 0]].ravel()
        there, back = np.sort(a * n + b), np.sort(b * n + a)
        # closed and facing one way: each edge once in either direction, and no triangle without an area
        if (there[1:] != there[:-1]).all() and (there == back).all() and np.linalg.norm(cross, axis=1).min() > 1e-9:
            return vertices, faces
    except QhullError:
        pass
    import trimesh

    mesh = trimesh.convex.convex_hull(points)
    return np.asarray(mesh.vertices), np.asarray(mesh.faces, dtype=np.int64)


def _tree_mesh(t: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    (cv, cf), (tv, tf) = t["crown"], t["trunk"]
    return np.vstack([tv, cv]), np.vstack([tf, cf + len(tv)])


def write_ifc(geo: SiteGeometry, path: Path, label: str) -> dict[str, int]:
    import ifcopenshell.api.aggregate as aggregate
    import ifcopenshell.api.context as context
    import ifcopenshell.api.georeference as georeference
    import ifcopenshell.api.geometry as geometry
    import ifcopenshell.api.layer as layer_api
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
    georeference.add_georeferencing(f, name=geo.crs)
    georeference.edit_georeferencing(
        f, coordinate_operation={"Eastings": geo.origin[0], "Northings": geo.origin[1],
                                 "OrthogonalHeight": geo.zero_height},
        projected_crs={"Name": geo.crs, "Description": grids.CRS_NAMES[geo.crs], "VerticalDatum": grids.height_datum()})
    reps: dict[str, list[Any]] = {}  # layer kind -> the representations on it
    counts: dict[str, int] = {}
    placed: list[Any] = []  # every element, put into the site in one go at the end

    def mesh(vertices: np.ndarray, faces: np.ndarray) -> Any:
        """What geometry.add_mesh_representation makes, without its check of every index of every face."""
        points = f.createIfcCartesianPointList3D(vertices.round(4).tolist())
        polygons = [f.createIfcIndexedPolygonalFace(face) for face in (faces + 1).tolist()]
        return f.createIfcShapeRepresentation(body, body.ContextIdentifier, "Tessellation",
                                              [f.createIfcPolygonalFaceSet(points, None, polygons)])

    def place(kind: str, el: Any, rep: Any) -> Any:
        geometry.assign_representation(f, product=el, representation=rep)
        placed.append(el)
        reps.setdefault(kind, []).append(rep)
        counts[kind] = counts.get(kind, 0) + 1
        return el

    def element(kind: str, cls: str, name: str, vertices: np.ndarray, faces: np.ndarray,
                object_type: str | None = None, predefined: str | None = None):
        if object_type and cls == "IfcGeographicElement" and predefined is None:
            predefined = "USERDEFINED"
        el = root.create_entity(f, ifc_class=cls, name=name, predefined_type=predefined)
        if object_type:
            el.ObjectType = object_type
        return place(kind, el, mesh(vertices, faces))

    def extrusion(kind: str, name: str, outline: list[Polygon], base: float, top: float, object_type: str):
        """A building as solids extruded from its outline: Archicad and Revit cut these cleanly in plans."""
        el = root.create_entity(f, ifc_class="IfcBuildingElementProxy", name=name)
        el.ObjectType = object_type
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
        return place(kind, el, rep)

    def polyline(pts: np.ndarray) -> Any:
        return f.createIfcPolyline([f.createIfcCartesianPoint([float(v) for v in p]) for p in np.round(pts, 3)])

    def text(at: Iterable[float], literal: str) -> Any:
        where = f.createIfcAxis2Placement3D(f.createIfcCartesianPoint([float(v) for v in at]), None, None)
        return f.createIfcTextLiteral(literal, where, "RIGHT")

    def annotation(kind: str, name: str, items: list[Any], rep_type: str) -> Any:
        ann = root.create_entity(f, ifc_class="IfcAnnotation", name=name)
        rep = f.createIfcShapeRepresentation(body, "Annotation", rep_type, items)
        ann.Representation = f.createIfcProductDefinitionShape(None, None, [rep])
        placed.append(ann)
        reps.setdefault(kind, []).append(rep)
        counts[kind] = counts.get(kind, 0) + 1
        return ann

    element("terrain", "IfcGeographicElement", "Terrain", *_compact(geo.terrain_vertices, geo.terrain_faces),
            predefined="TERRAIN")
    for kind in SURFACES:
        faces = geo.surfaces[kind]
        if not len(faces):
            continue
        cls, object_type = SURFACE_IFC[kind]
        element(kind, cls, SURFACE_NAMES[kind], *_compact(geo.terrain_vertices, faces), object_type=object_type)
    for i, b in enumerate(geo.bridges):
        name = f"Bridge deck {i + 1}" + (" (placeholder)" if b["estimated"] else "")
        el = element("bridges", "IfcCivilElement", name, b["vertices"], b["faces"], object_type="BridgeDeck")
        ps = pset.add_pset(f, product=el, name="Archi_BridgeDeck")
        height = ("estimated: its ends lie outside the area, so it stands flat at the headroom of what it crosses"
                  if b["estimated"] else "from the terrain at its ends"
                  + (", raised to clear the ways beneath" if b["crossings"] else ""))
        pset.edit_pset(f, pset=ps, properties={"Carries": b["kind"], "Depth": bridge_shapes.DECK_M,
                                               "Placeholder": bool(b["estimated"]),
                                               "Source": f"OpenStreetMap bridge; height {height}"})
        p = b["params"]
        pset.edit_pset(f, pset=pset.add_pset(f, product=el, name="Archi_Bridge"), properties={
            "Key": b["key"], "Type": p["type"], "Name": p.get("name", ""),
            "Guessed": ", ".join(p.get("guessed", [])) or "none", "Parameters": "00-gis/bridges.json",
            "Source": p.get("source", "bridges.json")})
        for j, a in enumerate(b["abutments"]):
            element("abutments", "IfcCivilElement", f"Abutment {i + 1}.{j + 1}", a["vertices"], a["faces"],
                    object_type="Abutment")
        for kind in bridge_detail.KINDS:
            for a in b["parts"][kind]:
                element(kind, "IfcCivilElement", f"{a['name']} (bridge {i + 1})", a["vertices"], a["faces"],
                        object_type=PART_TYPES[kind])
    for b in geo.buildings:
        if b["roof"] != "flat":  # a roof shape is a mesh: it has no outline to extrude
            lm = b["landmark"]
            el = element(building_kind(b), "IfcBuildingElementProxy",
                         f"{'Landmark' if lm else 'Context building'} {b['id'][-12:]}", b["vertices"], b["faces"],
                         object_type="Landmark" if lm else "ContextBuilding")
            ps = pset.add_pset(f, product=el, name="Archi_ContextBuilding")
            pset.edit_pset(f, pset=ps, properties={
                "Height": b["height_m"], "HeightEstimated": b["estimated"], "OnPlot": b["on_plot"],
                "Source": b["source"] + (f", shape from {lm.shape_source}" if lm else ", roof LoD2")})
            if lm:
                ps = pset.add_pset(f, product=el, name="Archi_Landmark")
                pset.edit_pset(f, pset=ps, properties={"Landmark": True, "ShapeSource": lm.shape_source,
                                                       "HeightCheckM": lm.height_check_m, "Reason": lm.reason,
                                                       "Approximate": lm.approximate})
            continue
        if b["on_plot"]:
            kind, name, object_type = "plot_buildings", "Existing building on the plot", "ExistingOnPlot"
        else:
            kind, name, object_type = building_kind(b), "Context building", "ContextBuilding"
        el = extrusion(kind, f"{name} {b['id'][-12:]}", b["outline"], b["base"], b["top"], object_type)
        ps = pset.add_pset(f, product=el, name="Archi_ContextBuilding")
        pset.edit_pset(f, pset=ps, properties={"Height": b["height_m"], "HeightEstimated": b["estimated"],
                                               "OnPlot": b["on_plot"], "Source": b["source"]})
    for t in geo.trees:
        el = element("trees", "IfcGeographicElement", f"Tree {t['id']}", *_tree_mesh(t), object_type="Tree")
        ps = pset.add_pset(f, product=el, name="Archi_Tree")
        pset.edit_pset(f, pset=ps, properties={
            "Height": round(t["height"], 2), "CrownDiameter": t["crown_d"], "TrunkDiameter": t["trunk_d"],
            "TrunkEstimated": True, "Scanned": t["scanned"],
            "Source": "Regione Lombardia DBGT tree positions; height, crown and trunk assumed"
            if grids.site_crs() == grids.UTM32 else
            "GUGiK 3D tree models (LoD1), CC BY 4.0; crown from laser scanning, trunk width estimated"})
    for i, line in enumerate(geo.parcel_lines):
        annotation("plot", f"Plot boundary {i + 1}", [polyline(line)], "Curve3D")
    if geo.land_lines:
        annotation("parcels", "Parcel boundaries", [polyline(line) for line in geo.land_lines], "Curve3D")
    numbers = [text([*at, z], number) for (at, number), z in zip(geo.plan["parcel_numbers"], geo.parcel_number_z)]
    if numbers:
        annotation("parcel_numbers", "Parcel numbers", numbers, "Text")
    if geo.spot_heights:
        annotation("spot_heights", "Spot heights",
                   [text([*xy, z - geo.zero_height], f"{z:.2f}") for xy, z in geo.spot_heights], "Text")
    for kind in road_markings.KINDS:  # painted surfaces, one element per layer, not annotation curves
        items = geo.markings[kind]
        if items:
            element(kind, "IfcCivilElement", road_markings.NAMES[kind],
                    *_compact(*_merge_meshes([(m["vertices"], m["faces"]) for m in items])),
                    object_type="RoadMarking")
    annotation("study_area", "Study area", [polyline(geo.study_area)], "Curve3D")
    # One call for all: assign_container writes the site's whole list of elements anew each time, so a call per
    # element takes time with the square of their number (hours for the 47,000 of a joined town).
    spatial.assign_container(f, products=placed, relating_structure=site_el)
    for el in placed:
        geometry.edit_object_placement(f, product=el)
    for kind, items in reps.items():
        layer_api.assign_layer(f, items=items, layer=layer_api.add_layer(f, name=layer_name(kind)))
    f.write(str(path))
    return {**counts, "layers": len(reps)}


def _layers(d: Dxf, table: dict[str, tuple[int, float | None]], dash: str = "Continuous") -> Any:
    """A layer's name for a kind, declared the first time something goes on it: no empty layers in the file."""
    names: dict[str, str] = {}

    def name(kind: str) -> str:
        if kind not in names:
            colour, weight = table[kind]
            names[kind] = d.layer(layer_name(kind), colour, weight, dash if kind in DASHED else "Continuous")
        return names[kind]

    return name


def write_dxf(geo: SiteGeometry, path: Path) -> None:
    """The 3D model: polyface meshes, the triangles' diagonals hidden, and the plot, parcels and the study area as
    3D polylines on the ground."""
    d = Dxf()
    name = _layers(d, LAYERS_3D, d.linetype("ARCHI_DASH", "Dashed __ __ __", [1.0, -0.6]))
    d.linetype("ARCHI_LANE", "Lane line __   __", [2.0, -4.0])
    d.mesh(name("terrain"), geo.terrain_vertices, geo.terrain_faces)
    for kind in SURFACES:
        if len(geo.surfaces[kind]):
            d.mesh(name(kind), geo.terrain_vertices, geo.surfaces[kind])
    for b in geo.bridges:
        d.mesh(name("bridges"), b["vertices"], b["faces"])
        for a in b["abutments"]:
            d.mesh(name("abutments"), a["vertices"], a["faces"])
        for kind in bridge_detail.KINDS:
            for a in b["parts"][kind]:
                d.mesh(name(kind), a["vertices"], a["faces"])
    for b in geo.buildings:
        d.mesh(name(building_kind(b)), b["vertices"], b["faces"])
    if geo.project is not None:
        d.mesh(name("project"), geo.project["vertices"], geo.project["faces"])
    for a in geo.assets:
        d.mesh(name("assets"), a["vertices"], a["faces"])
    for t in geo.trees:
        for v, fc in (t["trunk"], t["crown"]):
            d.mesh(name("trees"), v, fc, feature_edges(v, fc, 30.0))
    for kind in road_markings.KINDS:  # paint has width: a marking is a surface, like the ground under it
        for m in geo.markings[kind]:
            d.mesh(name(kind), m["vertices"], m["faces"])
    for line in geo.parcel_lines:
        d.polyline(name("plot"), line, closed=len(line) > 2 and np.allclose(line[0], line[-1]))
    for line in geo.land_lines:
        d.polyline(name("parcels"), line, closed=len(line) > 2 and np.allclose(line[0], line[-1]))
    d.polyline(name("study_area"), geo.study_area, closed=True)
    d.write(path)


PLAN_LINES = ("study_area", "contours", "contours_major", "slopes", "waterways", "green_low", "woods", "green_medium",
              "recreation", "water", "parking", "footpaths", "cycleways", "squares", "parcels", "sidewalk_edges",
              "kerbs", "trails", "tracks", "bridges", "buildings", "plot_buildings", "plot")


def write_plan_dxf(geo: SiteGeometry, path: Path) -> None:
    """The 2D site plan: outlines on layers with the lineweights of a site plan (see LAYERS_2D)."""
    d = Dxf()
    name = _layers(d, LAYERS_2D, d.linetype("ARCHI_DASH", "Dashed __ __ __", [1.0, -0.6]))
    d.linetype("ARCHI_LANE", "Lane line __   __", [2.0, -4.0])
    plan = geo.plan
    for kind in PLAN_LINES:
        for line in plan[kind]:
            if kind in ("contours", "contours_major"):
                line = line[0]
            d.polyline(name(kind), line, closed=len(line) > 2 and np.allclose(line[0], line[-1]))
    for kind in road_markings.KINDS:  # the paint's own outline, closed, so the plan can hatch or fill it
        for ring in plan[kind]:
            d.polyline(name(kind), ring, closed=True)
    if plan["hatch"]:
        d.hatch(name("green_medium"), plan["hatch"], spacing=1.0)
    for _, centre, r in plan["trees"]:
        d.circle(name("trees"), centre, r)
    for at, text in plan["parcel_numbers"]:
        d.text(name("parcel_numbers"), at, PARCEL_TEXT_M, text)
    for xy, z in plan["spot_heights"]:
        d.circle(name("spot_heights"), xy, SPOT_MARK_M)
        d.text(name("spot_heights"), (xy[0], xy[1] + SPOT_MARK_M + 0.6 * SPOT_TEXT_M), SPOT_TEXT_M, f"{z:.2f}")
    d.write(path)


_OBJ_BUILDING = {"buildings": "building", "plot_buildings": "plot_building", "buildings_estimated": "building_estimated",
                 "landmarks": "landmark"}
OBJ_COLOURS = {"terrain": "0.72 0.74 0.62", "roads": "0.35 0.35 0.37", "tracks": "0.55 0.50 0.45",
               "cycleways": "0.70 0.45 0.42", "parking": "0.55 0.55 0.57", "squares": "0.82 0.80 0.76",
               "footpaths": "0.80 0.76 0.68", "sidewalks": "0.78 0.77 0.74", "water": "0.45 0.62 0.80",
               "recreation": "0.62 0.78 0.50", "green_medium": "0.42 0.58 0.32", "woods": "0.30 0.46 0.26",
               "green_low": "0.60 0.74 0.45", "trees": "0.33 0.50 0.28", "bridges": "0.62 0.62 0.64", "abutments": "0.50 0.50 0.52", "bridge_sidewalks": "0.70 0.70 0.70",
               "bridge_railings": "0.30 0.30 0.32", "piers": "0.55 0.55 0.57", "pylons": "0.80 0.80 0.82",
               "cables": "0.20 0.20 0.22", "superstructure": "0.60 0.60 0.62",
               "buildings": "0.92 0.91 0.88", "buildings_estimated": "0.94 0.84 0.69", "landmarks": "0.86 0.74 0.55", "plot_buildings": "0.95 0.86 0.78", "plot": "0.85 0.20 0.20",
               "marking_continuous": "0.93 0.93 0.90", "marking_dashed": "0.93 0.93 0.90",
               "marking_stop_line": "0.93 0.93 0.90", "marking_crossing": "0.95 0.95 0.93", "marking_symbol": "0.93 0.93 0.90",
               "marking_parking": "0.93 0.93 0.90", "marking_hatching": "0.93 0.93 0.90",
               "marking_red": "0.72 0.16 0.14", "marking_cycleway": "0.66 0.27 0.22",
               "marking_disabled": "0.15 0.36 0.66",
               "parcels": "0.45 0.45 0.45", "study_area": "0.45 0.45 0.45",
               "project": "0.90 0.55 0.30", "assets": "0.55 0.60 0.52"}


def write_obj(geo: SiteGeometry, path: Path) -> None:
    """One group per element, named for its layer, with a material per layer."""
    mtl = path.with_suffix(".mtl")
    textured = geo.texture is not None
    materials = [x for k, c in OBJ_COLOURS.items() for x in (f"newmtl {k}", f"Kd {c}")]
    if textured:  # the orthophoto lies on the ground and on what is draped over it
        materials += ["newmtl ortho", "Kd 1.0 1.0 1.0", f"map_Kd {ORTHOPHOTO_NAME}"]
    mtl.write_text("\n".join(materials) + "\n", encoding="ascii")
    lines = [f"# Archi site export, metres, z up; local origin E {_number(geo.origin[0])} N {_number(geo.origin[1])} "
             f"({geo.crs})" + (f"; z = 0 at {_number(geo.zero_height)} m (PL-KRON86-NH)" if geo.zero_height else ""),
             f"mtllib {mtl.name}"]
    offset = 1

    if textured:
        lines.extend(f"vt {u:.6f} {v:.6f}" for u, v in geo.terrain_uv)  # one for each terrain vertex

    def block(name: str, material: str, verts: np.ndarray, tris: np.ndarray, uv: bool = False) -> None:
        nonlocal offset
        used, inverse = np.unique(tris, return_inverse=True)
        lines.extend([f"g {name}", f"usemtl {'ortho' if uv and textured else material}"])
        lines.extend(f"v {x:.3f} {y:.3f} {z:.3f}" for x, y, z in verts[used])
        faces = inverse.reshape(tris.shape) + offset
        if uv and textured:
            tex = used[inverse.reshape(tris.shape)] + 1
            lines.extend(f"f {a}/{ta} {b}/{tb} {c}/{tc}" for (a, b, c), (ta, tb, tc) in zip(faces, tex))
        else:
            lines.extend(f"f {a} {b} {c}" for a, b, c in faces)
        offset += len(used)

    def polyline(name: str, material: str, line: np.ndarray) -> None:
        nonlocal offset
        lines.extend([f"g {name}", f"usemtl {material}"])
        lines.extend(f"v {x:.3f} {y:.3f} {z:.3f}" for x, y, z in line)
        lines.append("l " + " ".join(str(offset + k) for k in range(len(line))))
        offset += len(line)

    block("terrain", "terrain", geo.terrain_vertices, geo.terrain_faces, uv=True)
    for kind in SURFACES:
        if len(geo.surfaces[kind]):
            block(kind, kind, geo.terrain_vertices, geo.surfaces[kind], uv=kind != "water")
    for i, b in enumerate(geo.bridges):
        block(f"bridge_{i + 1}", "bridges", b["vertices"], b["faces"])
        for j, a in enumerate(b["abutments"]):
            block(f"abutment_{i + 1}_{j + 1}", "abutments", a["vertices"], a["faces"])
        for kind in bridge_detail.KINDS:
            for j, a in enumerate(b["parts"][kind]):
                block(f"{OBJ_PART[kind]}_{i + 1}_{j + 1}", kind, a["vertices"], a["faces"])
    for i, b in enumerate(geo.buildings):
        kind = building_kind(b)
        block(f"{_OBJ_BUILDING[kind]}_{i + 1}", kind, b["vertices"], b["faces"])
    if geo.project is not None:
        block(geo.project["name"], "project", geo.project["vertices"], geo.project["faces"])
    for a in geo.assets:
        block(a["name"], "assets", a["vertices"], a["faces"])
    for i, t in enumerate(geo.trees):
        block(f"tree_{i + 1}", "trees", *_tree_mesh(t))
    for i, line in enumerate(geo.parcel_lines):
        polyline(f"plot_{i + 1}", "plot", line)
    for i, line in enumerate(geo.land_lines):
        polyline(f"parcel_{i + 1}", "parcels", line)
    for kind in road_markings.KINDS:
        if geo.markings[kind]:
            block(kind, kind, *_merge_meshes([(m["vertices"], m["faces"]) for m in geo.markings[kind]]))
    polyline("study_area", "study_area", geo.study_area)
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def write_csv(geo: SiteGeometry, path: Path) -> None:
    with path.open("w", encoding="ascii") as fh:
        fh.write("x,y,z\n")
        for x, y, z in geo.grid_points:
            fh.write(f"{x:.3f},{y:.3f},{z:.3f}\n")


def write_readme(geo: SiteGeometry, path: Path, label: str, files: list[str], sources: dict[str, Any]) -> None:
    src = "\n".join(tr("cad.source", layer=source_name(k), source=v.get("source", ""), licence=v.get("licence", ""),
                      fetched=v.get("fetched", "")) for k, v in sources.items())
    layers = ", ".join(f"{layer_name(k)} {w:.2f}" for k, (_, w) in LAYERS_2D.items() if geo.plan.get(k))
    e, n, h = _number(geo.origin[0]), _number(geo.origin[1]), float(geo.zero_height)
    if geo.crs in grids.CRS_LOMBARDY:
        crs_name = grids.CRS_NAMES[geo.crs]
    elif geo.crs == "EPSG:2180":
        crs_name = tr("cad.crs_1992")
    else:
        zone = grids.CRS_2000[geo.crs]
        crs_name = tr("cad.crs_2000", zone=zone, meridian=3 * zone)
    frame = tr("cad.frame", e=e, n=n, crs=geo.crs, crs_name=crs_name,
               heights=tr("cad.heights_zero", h=h) if h else tr("cad.heights_true"),
               real=tr("cad.real_z", e=e, n=n, h=h) if h else tr("cad.real", e=e, n=n))
    if geo.frame.clip is not None:
        frame += "\n" + tr("cad.clipped")
    path.write_text(tr("cad.readme", label=label, written=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      frame=frame, res=float(geo.resolution), smooth=float(SMOOTHING_M),
                      buildings=len(geo.buildings), bridges=len(geo.bridges), deck=bridge_shapes.DECK_M,
                      model_layers=", ".join(layer_name(k) for k in model_layers(geo)),
                      trees=len(geo.trees), contours=float(getattr(geo, "contour_interval", 0.0)),
                      layers=layers, files=", ".join(files), sources=src), encoding="utf-8")


def model_layers(geo: SiteGeometry) -> list[str]:
    """The kinds with something on them in the 3D model, in the order of LAYERS_3D."""
    used = {"terrain", "study_area"} | {k for k in SURFACES if len(geo.surfaces[k])}
    used |= {building_kind(b) for b in geo.buildings}
    used |= {"abutments" for b in geo.bridges if b["abutments"]}
    used |= {k for b in geo.bridges for k in bridge_detail.KINDS if b["parts"][k]}
    if geo.project is not None:
        used.add("project")
    if geo.assets:
        used.add("assets")
    used |= {k for k, items in (("bridges", geo.bridges), ("trees", geo.trees), ("plot", geo.parcel_lines),
                                ("parcels", geo.land_lines)) if items}
    used |= {k for k in road_markings.KINDS if geo.markings[k]}
    return [k for k in LAYERS_3D if k in used]


def export(site: SiteInput, out_dir: Path, label: str, formats: list[str], sources: dict[str, Any],
           frame: OutputFrame | None = None, bridge_params: dict[str, Any] | None = None,
           texture: dict[str, Any] | None = None, landmarks: dict[str, Any] | None = None,
           project: dict[str, Any] | None = None, assets: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    bad = [x for x in formats if x not in FORMATS]
    if bad:
        raise ArchiError(f"Unknown format(s) {', '.join(bad)}. Use any of: {', '.join(FORMATS)}.")
    out_dir.mkdir(parents=True, exist_ok=True)
    geo = SiteGeometry(site, frame, bridge_params, texture, landmarks, project, assets)
    files, counts = [], {}
    if texture and ("obj" in formats or "3dm" in formats):
        shutil.copyfile(texture["path"], out_dir / ORTHOPHOTO_NAME)
        files.append(ORTHOPHOTO_NAME)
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
    if "gltf" in formats:
        from . import gltf
        gltf.write(geo, out_dir / "site.glb", label, OBJ_COLOURS, _tree_mesh, building_kind, bridge_detail.KINDS)
        files.append("site.glb")
    rhino_stats = None
    if "3dm" in formats:
        from . import rhino
        rhino_stats = rhino.write(geo, out_dir / "site.3dm", label, model_layers(geo), building_kind, _tree_mesh,
                                  layer_name)
        files.append("site.3dm")
    write_readme(geo, out_dir / "README.txt", label, files, sources)
    origin_2180 = list(geo.origin_2180())
    (out_dir / "export.json").write_text(json.dumps({
        "origin_2180": origin_2180, "units": "m", "up": "z", "height_datum": grids.height_datum(),
        "terrain_resolution_m": geo.resolution, "files": files, "crs": geo.crs, "origin": list(geo.origin),
        "zero_height": geo.zero_height, "clipped": geo.frame.clip is not None}, indent=2), encoding="utf-8")
    return {
        "origin_2180": origin_2180,
        "crs": geo.crs,
        "origin": list(geo.origin),
        "zero_height": geo.zero_height,
        "clipped": geo.frame.clip is not None,
        **({"texture": {k: texture[k] for k in ("pixel_m", "year") if k in texture}} if texture else {}),
        "fetched_resolution_m": geo.fetched_resolution,
        "bridge_params": geo.bridge_params,
        "clip_past_area": geo.clip_past_area,
        "terrain_resolution_m": geo.resolution,
        "terrain_triangles": int(len(geo.terrain_faces)),
        "road_triangles": int(len(geo.road_faces)),
        "sidewalk_triangles": int(len(geo.surfaces["sidewalks"])),
        "paved_triangles": int(sum(len(geo.surfaces[k]) for k in road_shapes.PAVED_KINDS)),
        "green_triangles": int(sum(len(geo.surfaces[k]) for k in ("green_medium", "woods", "green_low"))),
        "bridge_decks": len(geo.bridges),
        "buildings": len(geo.buildings),
        **({"project": geo.project["name"]} if geo.project is not None else {}),
        **({"assets": len(geo.assets)} if geo.assets else {}),
        "buildings_on_plot": sum(b["on_plot"] for b in geo.buildings),
        "buildings_guessed_height": sum(building_kind(b) == "buildings_estimated" for b in geo.buildings),
        "buildings_lod2_roofs": sum(b["roof"] == "lod2" for b in geo.buildings),
        "landmarks": [{"id": lm.id, "reason": lm.reason, "shape_source": lm.shape_source,
                       "height_check_m": lm.height_check_m, "approximate": lm.approximate, "spires": lm.spires,
                       **({"open_m2": round(lm.open_m2)} if lm.open_m2 else {})} for lm in geo.landmarks],
        "buildings_not_in_scan": list(geo.not_in_scan),
        "buildings_estimated": sum(b["estimated"] for b in geo.buildings),  # added from EGiB or OpenStreetMap
        "trees": len(geo.trees),
        "plot_outlines": len(geo.parcel_lines),
        "spot_heights": len(geo.spot_heights),
        # layer names as the files carry them: model for site.ifc, site.dxf and site.obj, plan for site-plan.dxf
        "layers": {"model": [layer_name(k) for k in model_layers(geo)],
                   "plan": {layer_name(k): w for k, (_, w) in LAYERS_2D.items() if geo.plan.get(k)}},
        "files": files + ["README.txt"],
        **({"ifc_elements": counts} if counts else {}),
        **({"rhino_objects": rhino_stats["objects"], "rhino_mesh_buildings": rhino_stats["mesh_buildings"]}
           if rhino_stats else {}),
    }
