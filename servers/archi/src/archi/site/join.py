"""Several jobs of a grid joined into one site, for one CAD export of an area too big for a single job.

A job keeps what reaches into its area: whole buildings, roads and parcels that cross its edge, polygons cut a
margin beyond it, OpenStreetMap pieces from the tiles around it, and its own terrain grid. Neighbouring jobs
therefore share things along their edges. Joining takes each thing once:
- terrain: one grid on the first finest job's nodes; a job whose grid does not line up is resampled onto it;
- buildings from the 3D models once by GUGiK id; guessed ones (land register, OpenStreetMap) by footprint, since
  their ids are numbered per job and their outlines cut to what the 3D models of that job lacked;
- trees by id, parcels by parcel id, roads, slopes and waterways by their geometry;
- land under streets, greenery and land cover dissolved, so the margins the jobs share are one area.
Bridges are not joined: the CAD export works out decks from the joined roads, so a deck across an edge is one.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import shapely
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator
from shapely.geometry import Polygon, box

from ..config import ArchiError
from . import services
from .build import SiteInput

GRID_TOLERANCE_M = 0.001  # grids closer than this line up and are copied, not resampled
SAME_BUILDING = 0.5  # a guessed building this much inside the ones kept is one of them


def join_sites(sites: list[SiteInput]) -> tuple[SiteInput, list[int]]:
    """One site from the jobs' sites, in the order given. Returns it and the indices of the jobs whose terrain
    was resampled because their grid did not line up with the first finest one."""
    if len(sites) < 2:
        raise ArchiError("Joining needs at least two jobs.")
    es, ns, heights, resampled = _terrain(sites)
    bbox = (min(s.bbox[0] for s in sites), min(s.bbox[1] for s in sites),
            max(s.bbox[2] for s in sites), max(s.bbox[3] for s in sites))
    trees, crowns = _trees(sites)
    joined = SiteInput(
        bbox=bbox, es=es, ns=ns, heights=heights,
        buildings=_buildings(sites),
        roads=_roads([r for s in sites for r in s.roads]),
        parcels=_unique([p for s in sites for p in s.parcels], json.dumps),
        land_parcels=_unique([p for s in sites for p in s.land_parcels], lambda p: p.get("id") or json.dumps(p)),
        street_land=_dissolve([s.street_land for s in sites]),
        greenery=_dissolve([s.greenery for s in sites]),
        cover=_cover([s.cover for s in sites]),
        trees=trees, tree_crowns=crowns,
        slopes=_unique([x for s in sites for x in s.slopes], json.dumps),
        deck_heights=_unique([p for s in sites for p in s.deck_heights], lambda p: (round(p[0], 1), round(p[1], 1))),
        outline=_outline(sites, bbox, float(es[1] - es[0])),
        off_road=_unique([x for s in sites for x in s.off_road], json.dumps),
    )
    return joined, resampled


def _step(s: SiteInput) -> float:
    return float(s.es[1] - s.es[0]) if len(s.es) > 1 else 1.0


def _terrain(sites: list[SiteInput]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """One grid over all the jobs. Where jobs overlap, their heights are averaged (on the same nodes they are the
    same heights from the same service); nodes no job covers take the nearest covered height and are cut away by
    the outline."""
    res = min(_step(s) for s in sites)
    ref = next(s for s in sites if abs(_step(s) - res) < GRID_TOLERANCE_M)
    e_ref, n_ref = float(ref.es[0]), float(ref.ns[0])
    tol = GRID_TOLERANCE_M / res

    def nodes(lo: float, hi: float, start: float) -> np.ndarray:
        k0 = math.floor((lo - start) / res + tol)
        k1 = math.ceil((hi - start) / res - tol)
        return start + res * np.arange(k0, k1 + 1)

    es = nodes(min(float(s.es[0]) for s in sites), max(float(s.es[-1]) for s in sites), e_ref)
    ns = nodes(min(float(s.ns[0]) for s in sites), max(float(s.ns[-1]) for s in sites), n_ref)
    total = np.zeros((len(ns), len(es)))
    count = np.zeros((len(ns), len(es)))
    resampled = []
    for i, s in enumerate(sites):
        ox, oy = (float(s.es[0]) - es[0]) / res, (float(s.ns[0]) - ns[0]) / res
        aligned = (abs(_step(s) - res) < GRID_TOLERANCE_M and abs(ox - round(ox)) < tol
                   and abs(oy - round(oy)) < tol)
        if aligned:
            c, r = int(round(ox)), int(round(oy))
            total[r:r + len(s.ns), c:c + len(s.es)] += s.heights
            count[r:r + len(s.ns), c:c + len(s.es)] += 1
            continue
        resampled.append(i)
        cols = np.flatnonzero((es >= s.es[0] - GRID_TOLERANCE_M) & (es <= s.es[-1] + GRID_TOLERANCE_M))
        rows = np.flatnonzero((ns >= s.ns[0] - GRID_TOLERANCE_M) & (ns <= s.ns[-1] + GRID_TOLERANCE_M))
        if not len(cols) or not len(rows):
            continue
        at = RegularGridInterpolator((s.ns, s.es), s.heights)
        nn, ee = np.meshgrid(np.clip(ns[rows], s.ns[0], s.ns[-1]), np.clip(es[cols], s.es[0], s.es[-1]),
                             indexing="ij")
        total[np.ix_(rows, cols)] += at((nn, ee))
        count[np.ix_(rows, cols)] += 1
    heights = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    if np.isnan(heights).any():
        nearest = ndimage.distance_transform_edt(np.isnan(heights), return_distances=False, return_indices=True)
        heights = heights[tuple(nearest)]
    return es, ns, heights, resampled


def _outline(sites: list[SiteInput], bbox: tuple[float, float, float, float], res: float
             ) -> list[list[float]] | None:
    """The jobs' areas together, when they leave part of the box around them empty (an L of jobs, say); None when
    they fill it. Gaps narrower than two grid cells are closed: jobs fetched side by side meet to the centimetre,
    not exactly."""
    union = shapely.union_all([box(*s.bbox) for s in sites])
    union = union.buffer(res, join_style="mitre").buffer(-res, join_style="mitre").intersection(box(*bbox))
    if box(*bbox).difference(union).area < res * res:
        return None
    parts = [g for g in getattr(union, "geoms", [union]) if g.geom_type == "Polygon" and g.area > 0]
    if len(parts) != 1:
        raise ArchiError("The jobs do not touch: join jobs that make one area, side by side or overlapping.")
    return np.round(np.asarray(parts[0].exterior.coords), 3).tolist()


def _footprint(b: dict[str, Any]) -> Any:
    return shapely.make_valid(Polygon(b["footprint"], [h for h in b.get("holes", []) if len(h) >= 3]))


def _buildings(sites: list[SiteInput]) -> list[dict[str, Any]]:
    """Buildings of the 3D models once by id; then the guessed ones, by footprint: one mostly covered by those kept
    is a copy from a neighbouring job (or a building the neighbour's 3D models have); of the others only the part
    nothing kept covers stays, so no two buildings overlap."""
    kept, seen = [], set()
    for s in sites:
        for b in s.buildings:
            if not b.get("estimated") and b["id"] not in seen and len(b["footprint"]) >= 3:
                seen.add(b["id"])
                kept.append(b)
    shapes = [_footprint(b) for b in kept]
    tree = shapely.STRtree(shapes)
    guessed: list[dict[str, Any]] = []
    for s in sites:
        for b in s.buildings:
            if not b.get("estimated") or len(b["footprint"]) < 3:
                continue
            shape = _footprint(b)
            if shape.area <= 0:
                continue
            near = [shapes[k] for k in tree.query(shape, predicate="intersects")]
            near += [g for g, _ in guessed if g.intersects(shape)]
            if near:
                covered = shapely.union_all(near)
                if shape.intersection(covered).area >= SAME_BUILDING * shape.area:
                    continue
                shape = shape.difference(covered)
            parts = sorted((g for g in getattr(shape, "geoms", [shape]) if g.geom_type == "Polygon"),
                           key=lambda g: -g.area)
            for j, part in enumerate(g for g in parts if g.area >= services.MIN_FILL_M2):
                entry = dict(b)
                if near:
                    entry.update(id=b["id"] + (f"-{j + 1}" if j else ""),
                                 footprint=np.round(np.asarray(part.exterior.coords)[:-1], 3).tolist(),
                                 holes=[np.round(np.asarray(r.coords)[:-1], 3).tolist() for r in part.interiors])
                guessed.append((part, entry))
    # guessed ids are numbered per job (osm-1 in two jobs are two buildings): number them afresh where they clash
    ids = {b["id"] for b in kept}
    out = list(kept)
    for _, b in guessed:
        bid, k = b["id"], 1
        while bid in ids:
            k += 1
            bid = f"{b['id']}~{k}"
        ids.add(bid)
        out.append({**b, "id": bid})
    return out


def _unique(items: list[Any], key) -> list[Any]:
    seen, out = set(), []
    for item in items:
        k = key(item)
        if k not in seen:
            seen.add(k)
            out.append(item)
    return out


# what jobs may tell apart for the same piece of road
GEOMETRY_ONLY = ("id", "width_m", "width_source", "name", "widened")


def _roads(roads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each road once by its geometry and class: OpenStreetMap pieces come from the same tiles in neighbouring jobs
    but are numbered per job, and their width is matched to the carriageways of each job's area, so a measured
    width wins over a class default. What any of them added at the kerbs (kerb_fit.py) stays. OpenStreetMap ids are
    numbered afresh."""
    out: dict[str, dict[str, Any]] = {}
    widened: dict[str, list[Any]] = {}
    for r in roads:
        k = json.dumps({key: v for key, v in r.items() if key not in GEOMETRY_ONLY}, sort_keys=True)
        if k not in out or (out[k].get("width_source") != "measured" and r.get("width_source") == "measured"):
            out[k] = r
        widened.setdefault(k, []).extend(r.get("widened", []))
    joined, n = [], 0
    for k, r in out.items():
        if widened[k]:
            r = {**r, "widened": widened[k]}
        if r.get("source") == "osm":
            n += 1
            r = {**r, "id": f"osm-{n}"}
        joined.append(r)
    return joined


def _polygons(shape: Any) -> list[list[list[list[float]]]]:
    """A shape as saved: polygons of rings of [e, n], the outline first."""
    out = []
    for g in getattr(shape, "geoms", [shape]):
        if g.geom_type == "Polygon" and g.area > 0.5:
            out.append([np.round(np.asarray(g.exterior.coords), 2).tolist()]
                       + [np.round(np.asarray(r.coords), 2).tolist() for r in g.interiors])
        elif g.geom_type in ("MultiPolygon", "GeometryCollection"):
            out += _polygons(g)
    return out


def _shape(polygons: list[list[list[list[float]]]]) -> Any:
    shapes = [shapely.make_valid(Polygon(p[0], [r for r in p[1:] if len(r) >= 4]))
              for p in polygons if len(p) and len(p[0]) >= 4]
    return shapely.union_all(shapes) if shapes else Polygon()


def _dissolve(layers: list[dict[str, Any] | None]) -> dict[str, Any] | None:
    """Areas of each kind (street_land.json, greenery.json) joined into one shape per kind."""
    present = [d for d in layers if d is not None]
    if not present:
        return None
    out: dict[str, Any] = {}
    for d in present:
        for kind, value in d.items():
            if kind not in out:
                out[kind] = value if not isinstance(value, list) else []
    for kind, value in out.items():
        if isinstance(value, list):
            out[kind] = _polygons(_shape([p for d in present for p in d.get(kind, [])]))
    return out


AREA_KEYS = ("layer", "class", "subclass", "brunnel")


def _cover(layers: list[dict[str, Any] | None]) -> dict[str, Any] | None:
    """OpenStreetMap land cover and water: areas dissolved per kind, waterways once each."""
    present = [d for d in layers if d is not None]
    if not present:
        return None
    groups: dict[tuple[str, ...], list[Any]] = {}
    for d in present:
        for a in d.get("areas", []):
            groups.setdefault(tuple(a.get(k, "") for k in AREA_KEYS), []).append(a["rings"])
    areas = [{**dict(zip(AREA_KEYS, k)), "rings": rings}
             for k, polys in groups.items() for rings in _polygons(_shape(polys))]
    waterways = _unique([w for d in present for w in d.get("waterways", [])], json.dumps)
    return {"areas": areas, "waterways": waterways}


def _trees(sites: list[SiteInput]) -> tuple[list[dict[str, Any]], dict[str, np.ndarray] | None]:
    """Each tree once by id, with its crown, in trees.npz's layout."""
    records, verts, faces, seen = [], [], [], set()
    for s in sites:
        crowns = s.tree_crowns
        for i, t in enumerate(s.trees):
            if t["id"] in seen:
                continue
            seen.add(t["id"])
            records.append(t)
            if crowns is not None and i + 1 < len(crowns["crown_at"]):
                verts.append(crowns["crown_v"][crowns["crown_at"][i]:crowns["crown_at"][i + 1]])
                faces.append(crowns["crown_f"][crowns["face_at"][i]:crowns["face_at"][i + 1]])
            else:  # no crown scanned: the export leaves the tree out, as it does in a single job
                verts.append(np.zeros((0, 3)))
                faces.append(np.zeros((0, 3), dtype=np.int32))
    if not records:
        return [], None
    return records, {"crown_v": np.vstack(verts), "crown_f": np.vstack(faces).astype(np.int32),
                     "crown_at": np.r_[0, np.cumsum([len(v) for v in verts])].astype(np.int64),
                     "face_at": np.r_[0, np.cumsum([len(f) for f in faces])].astype(np.int64)}


def join_sources(sources: list[dict[str, Any]]) -> dict[str, Any]:
    """The jobs' sources.json together: each layer from the first job that has it, fetched from the earliest to
    the latest date."""
    out: dict[str, Any] = {}
    for src in sources:
        for layer, entry in src.items():
            if layer not in out:
                out[layer] = dict(entry)
                out[layer]["_dates"] = set()
            if entry.get("fetched"):
                out[layer]["_dates"].add(entry["fetched"])
    for entry in out.values():
        dates = sorted(entry.pop("_dates"))
        if len(dates) > 1:
            entry["fetched"] = f"{dates[0]} ... {dates[-1]}"
    return out
