"""The plot and what is around it, as the site rules need it, read from a site job's 00-gis/ folder.

The boundary is split in two: the stretches along a public road, which the road setback governs, and the rest,
which the WT distance rules govern. A plot edge counts as road frontage when it runs along a road parcel (land
use `dr` in the register) or along a road's corridor from OpenStreetMap, within half a metre.

The model stands on the site through the placement `place_model_on_site` wrote (00-gis/project.json). The
transform here is the same one that tool used, rebuilt from the same outlines, so the walls land exactly where
the exports show the building.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Polygon

from archi.config import ArchiError
from archi.jobs import job_dir
from archi.site import project as placing
from archi.site.tools import GIS_DIR, _load

FRONTAGE_TOL_M = 0.5
FOREST_USES = ("Ls",)  # the register's forest; Lz (wooded land) is not a forest in the sense of the fire rule
SKIP_LEVELS = ("path", "rail")
LIMIT_KEYS = ("max_height_m", "max_intensity", "max_site_coverage_pct", "min_biologically_active_pct")


@dataclass
class Transform:
    matrix: np.ndarray  # 2 x 2 rotation
    shift: np.ndarray  # 2
    dz: float

    def xy(self, pts: np.ndarray) -> np.ndarray:
        return np.asarray(pts, dtype=float)[:, :2] @ self.matrix.T + self.shift

    def poly(self, poly: Polygon) -> Polygon:
        shell = self.xy(np.asarray(poly.exterior.coords))
        holes = [self.xy(np.asarray(r.coords)) for r in poly.interiors]
        return Polygon(shell, holes)

    def shape(self, shape: Polygon | MultiPolygon) -> Polygon | MultiPolygon:
        if isinstance(shape, MultiPolygon):
            return MultiPolygon([self.poly(p) for p in shape.geoms])
        return self.poly(shape)

    def z(self, z: float) -> float:
        return z + self.dz


@dataclass
class SiteContext:
    job_id: str
    gis: Path
    label: str
    bbox: tuple[float, float, float, float]
    plot: Polygon | MultiPolygon | None
    plot_area_m2: float
    boundary: MultiLineString | None
    frontage: list[LineString]
    neighbour_boundary: Any  # the boundary without the road frontage; may be empty
    neighbours: list[dict[str, Any]]
    roads: list[dict[str, Any]]
    forest: Any  # polygon(s) or None
    forest_source: str | None
    es: np.ndarray
    ns: np.ndarray
    heights: np.ndarray
    plan_limits: dict[str, float] = field(default_factory=dict)
    plan_zone: str | None = None
    plan_status: str | None = None
    placement: dict[str, Any] | None = None

    def ground_at(self, e: float, n: float) -> float | None:
        if not len(self.es) or not len(self.ns):
            return None
        if not (self.es.min() - 1 <= e <= self.es.max() + 1 and self.ns.min() - 1 <= n <= self.ns.max() + 1):
            return None
        j = int(np.argmin(np.abs(self.es - e)))
        i = int(np.argmin(np.abs(self.ns - n)))
        return float(self.heights[i, j])

    def lowest_ground_along(self, shape: Polygon | MultiPolygon, step_m: float = 1.0) -> float | None:
        values = []
        for poly in (shape.geoms if isinstance(shape, MultiPolygon) else [shape]):
            ring = poly.exterior
            n = max(4, int(ring.length / step_m))
            for k in range(n):
                p = ring.interpolate(k / n, normalized=True)
                g = self.ground_at(p.x, p.y)
                if g is not None:
                    values.append(g)
        return min(values) if values else None


def _polygon(rings: list[list[list[float]]]) -> Polygon | None:
    if not rings or len(rings[0]) < 3:
        return None
    poly = shapely.make_valid(Polygon(rings[0], [r for r in rings[1:] if len(r) >= 3]))
    if poly.is_empty:
        return None
    if isinstance(poly, (Polygon, MultiPolygon)):
        return poly
    polys = [g for g in getattr(poly, "geoms", []) if isinstance(g, Polygon)]
    return shapely.union_all(polys) if polys else None


def gis_of(job_id: str) -> Path:
    gis = job_dir(job_id) / GIS_DIR
    if not (gis / "site.json").is_file():
        raise ArchiError(f"Job {job_id} has no site data. Run fetch_site_data first.")
    return gis


def load(gis: Path) -> SiteContext:
    meta, site = _load(gis)
    if meta.get("crs", "EPSG:2180") != "EPSG:2180":
        raise ArchiError(f"Job {gis.parent.name} is a site outside Poland. The rules this server checks are Polish "
                         "law, so it does not check a building there.")
    plot = None
    if site.parcels:
        polys = [p for p in (_polygon(poly) for poly in site.parcels) if p is not None]
        plot = shapely.union_all(polys).buffer(0) if polys else None
        if plot is not None and plot.is_empty:
            plot = None

    segments: list[LineString] = []
    if plot is not None:
        for poly in (plot.geoms if isinstance(plot, MultiPolygon) else [plot]):
            pts = np.asarray(poly.exterior.coords)
            segments += [LineString([a, b]) for a, b in zip(pts[:-1], pts[1:]) if np.linalg.norm(b - a) > 1e-6]

    road_land = [p for p in (_polygon(q["polygons"][0]) for q in site.land_parcels
                             if "dr" in (q.get("uses") or []) and q.get("polygons")) if p is not None]
    corridors = []
    for r in site.roads:
        if r.get("level") in SKIP_LEVELS or r.get("kind") in SKIP_LEVELS or not r.get("line"):
            continue
        width = float(r.get("width_m") or 5.0)
        corridors.append(LineString(r["line"]).buffer(width / 2 + FRONTAGE_TOL_M))
    # road parcels when the register has them, else the roads' corridors: an edge is frontage when it runs along one
    road_geom = shapely.union_all(road_land) if road_land else (shapely.union_all(corridors) if corridors else None)
    frontage, rest = [], []
    for seg in segments:
        along = road_geom is not None and seg.centroid.distance(road_geom) <= FRONTAGE_TOL_M \
            and seg.distance(road_geom) <= FRONTAGE_TOL_M
        (frontage if along else rest).append(seg)
    boundary = MultiLineString(segments) if segments else None
    neighbour_boundary = MultiLineString(rest) if rest else (MultiLineString([]) if boundary is not None else None)

    neighbours = []
    for b in site.buildings:
        poly = _polygon([b.get("footprint") or []] + list(b.get("holes") or []))
        if poly is None:
            continue
        neighbours.append({"id": str(b.get("id", "")), "poly": poly, "base_h": b.get("base_h"), "top_h": b.get("top_h"),
                           "estimated": bool(b.get("estimated"))})

    forest_polys = [p for p in (_polygon(q["polygons"][0]) for q in site.land_parcels
                                if set(q.get("uses") or []) & set(FOREST_USES) and q.get("polygons")) if p is not None]
    forest_source = "land register (Ls)" if forest_polys else None
    for rings in (site.greenery or {}).get("high") or []:  # one polygon = its rings, the first the outline
        p = _polygon(rings)
        if p is not None:
            forest_polys.append(p)
            forest_source = forest_source or "BDOT10k woods"
    forest = shapely.union_all(forest_polys) if forest_polys else None

    plan_limits, zone, status = {}, None, None
    zoning_path = gis / "zoning" / "zoning.json"
    if zoning_path.is_file():
        try:
            z = json.loads(zoning_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            z = {}
        plot_zones = (z.get("plot") or {})
        for key, state in (("pog", "adopted"), ("pog_draft", "draft")):
            zones = plot_zones.get(key) or []
            if zones:
                best = max(zones, key=lambda q: q.get("share_of_plot") or 0)
                plan_limits = {k: float(best[k]) for k in LIMIT_KEYS if isinstance(best.get(k), (int, float))}
                zone, status = best.get("designation") or best.get("symbol"), state
                break

    placement = None
    if (gis / placing.PLACEMENT_FILE).is_file():
        placement = json.loads((gis / placing.PLACEMENT_FILE).read_text(encoding="utf-8"))

    return SiteContext(job_id=gis.parent.name, gis=gis, label=meta.get("label", gis.parent.name), bbox=tuple(site.bbox),
                       plot=plot, plot_area_m2=round(float(plot.area), 1) if plot is not None else 0.0,
                       boundary=boundary, frontage=frontage, neighbour_boundary=neighbour_boundary,
                       neighbours=neighbours, roads=list(site.roads), forest=forest, forest_source=forest_source,
                       es=np.asarray(site.es), ns=np.asarray(site.ns), heights=np.asarray(site.heights),
                       plan_limits=plan_limits, plan_zone=zone, plan_status=status, placement=placement)


def transform_for(ctx: SiteContext, outlines: list[Polygon]) -> Transform | None:
    """The model's move onto the site, as place_model_on_site made it; None when nothing is placed."""
    if not ctx.placement:
        return None
    p = ctx.placement["placement"]
    matrix = placing.rotation(float(p.get("rotation_deg", 0.0)))
    target = np.array([float(p["easting"]), float(p["northing"])])
    if p.get("anchor") == "model_origin":
        shift = target
    else:
        middle = placing.footprint(outlines, matrix, np.zeros(2)).centroid
        shift = target - np.array([middle.x, middle.y])
    return Transform(matrix=matrix, shift=shift, dz=float(p.get("zero_height", 0.0)))
