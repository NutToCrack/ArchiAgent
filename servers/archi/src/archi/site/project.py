"""The architect's own model placed on the site: where it stands, how it meets the ground, and what that costs.

This is the piece that turns a site export into *context*: the surroundings around a particular building, at a
particular place and height, rather than a patch of city. It does not change the architect's model. It records
a placement (00-gis/project.json) and the model's triangles in site coordinates (00-gis/project.npz), which the
CAD, glTF and print exports then read.

Where the model goes, in order of trust:

1. **The model's own survey point.** An IFC written with a georeference carries `IfcMapConversion`: eastings,
   northings, the height of the project zero, and the rotation of project north. When it is there and its grid
   is one Archi knows, the model places itself and nothing is guessed.
2. **A point given by the architect**, as [easting, northing] in EPSG:2180, with a rotation.
3. **The centre of the plot**, when neither is given. Always a guess, always reported as one.

Heights follow the same order: the survey point's own, else a height the architect gives, else the median
ground under the footprint — the building sits in the slope rather than on top of it, and the cut and the fill
are both reported so the architect sees what the placement would cost on site.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon

from ..config import ArchiError
from . import geo as grids

PLACEMENT_FILE = "project.json"
MESH_FILE = "project.npz"
FOOTPRINT_SIMPLIFY_M = 0.05
PAD_MARGIN_M = 0.3  # the flat pad under the building reaches this far past its footprint


@dataclass
class Placement:
    """Where the model stands, in EPSG:2180 metres and PL-KRON86-NH heights."""

    easting: float
    northing: float
    rotation_deg: float  # anticlockwise seen from above; 0 keeps the model's own north
    zero_height: float  # the real height of the model's z = 0
    source: str  # survey_point | given | parcel_centre
    height_source: str  # survey_point | given | ground_median
    anchor: str  # model_origin (a survey point) or footprint_centre (a point on the map)
    name: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def survey_point(path: Path) -> tuple[Placement | None, str | None]:
    """The model's own georeference, when it has one. Returns (placement, note about why it was not used)."""
    import ifcopenshell

    try:
        f = ifcopenshell.open(str(path))
    except Exception as exc:  # a file the reader will refuse anyway, with a better message
        raise ArchiError(f"{path.name} could not be read as IFC: {exc}")
    conversions = f.by_type("IfcMapConversion")
    if not conversions:
        return None, None
    mc = conversions[0]
    crs = getattr(mc.TargetCRS, "Name", "") or ""
    code = crs.strip().upper().replace("URN:OGC:DEF:CRS:", "").replace("EPSG::", "EPSG:")
    if not code.startswith("EPSG:"):
        code = f"EPSG:{code}" if code.isdigit() else code
    if code not in grids.output_crs():
        return None, f"the model's survey point is in {crs or 'an unnamed grid'}, which Archi cannot convert"
    abscissa = mc.XAxisAbscissa if mc.XAxisAbscissa is not None else 1.0
    ordinate = mc.XAxisOrdinate if mc.XAxisOrdinate is not None else 0.0
    east, north = float(mc.Eastings), float(mc.Northings)
    if code != grids.site_crs():  # a PUWG 2000 zone: bring it to the grid the site is in
        e_site, n_site = grids.to_site_from(code, east, north)
        east, north = float(e_site), float(n_site)
    return Placement(easting=east, northing=north,
                     rotation_deg=math.degrees(math.atan2(float(ordinate), float(abscissa))),
                     zero_height=float(mc.OrthogonalHeight or 0.0),
                     source="survey_point", height_source="survey_point", anchor="model_origin"), None


def rotation(degrees: float) -> np.ndarray:
    """Turning the model anticlockwise seen from above, as a 2x2 matrix."""
    a = math.radians(degrees)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], dtype=float)


def element_outlines(elements: list[Any]) -> list[Polygon]:
    """One convex outline per element. A wall or a slab is convex in plan, so the union of them follows an
    L-shaped or a courtyard building, which a single hull over the whole model would cut across."""
    out = []
    for e in elements:
        xy = np.unique(np.round(e.verts[:, :2], 3), axis=0)
        if len(xy) < 3:
            continue
        hull = shapely.convex_hull(shapely.MultiPoint(xy))
        if isinstance(hull, Polygon) and hull.area > 1e-6:
            out.append(hull)
    return out


def footprint(outlines: list[Polygon], transform: np.ndarray, shift: np.ndarray) -> Polygon | MultiPolygon:
    """The model's plan outline in site coordinates."""
    moved = []
    for poly in outlines:
        pts = np.asarray(poly.exterior.coords)[:, :2] @ transform.T + shift
        moved.append(Polygon(pts))
    if not moved:
        raise ArchiError("The model has no geometry to place.")
    shape = shapely.make_valid(shapely.union_all(moved)).buffer(0)
    return shape.simplify(FOOTPRINT_SIMPLIFY_M)


def place_mesh(elements: list[Any], transform: np.ndarray, shift: np.ndarray, dz: float
               ) -> tuple[np.ndarray, np.ndarray]:
    """Every element's triangles, turned and moved into site coordinates (EPSG:2180 metres, true heights)."""
    verts, faces, offset = [], [], 0
    for e in elements:
        v = np.asarray(e.verts, dtype=np.float64).copy()
        v[:, :2] = v[:, :2] @ transform.T + shift
        v[:, 2] += dz
        verts.append(v)
        faces.append(np.asarray(e.faces) + offset)
        offset += len(v)
    return np.concatenate(verts), np.concatenate(faces)


def ground_under(shape: Polygon | MultiPolygon, es: np.ndarray, ns: np.ndarray, heights: np.ndarray,
                 ) -> np.ndarray:
    """The terrain heights at the grid points inside the footprint."""
    e0, n0, e1, n1 = shape.bounds
    ei = np.flatnonzero((es >= e0 - 1) & (es <= e1 + 1))
    ni = np.flatnonzero((ns >= n0 - 1) & (ns <= n1 + 1))
    if not len(ei) or not len(ni):
        return np.array([])
    E, N = np.meshgrid(es[ei], ns[ni])
    pts = shapely.points(E.ravel(), N.ravel())
    inside = shapely.contains_xy(shape, E.ravel(), N.ravel()) if hasattr(shapely, "contains_xy") else \
        np.array([shape.contains(p) for p in pts])
    return heights[np.ix_(ni, ei)].ravel()[inside]


def earthworks(ground: np.ndarray, base_h: float, cell_m2: float) -> dict[str, float]:
    """Cut and fill against a building that sits with its zero at `base_h`."""
    if not len(ground):
        return {"cut_m3": 0.0, "fill_m3": 0.0, "ground_min_m": 0.0, "ground_max_m": 0.0, "ground_median_m": 0.0}
    over = np.clip(ground - base_h, 0, None)   # ground above the building's zero: cut away
    under = np.clip(base_h - ground, 0, None)  # ground below it: filled up
    return {"cut_m3": round(float(over.sum() * cell_m2)), "fill_m3": round(float(under.sum() * cell_m2)),
            "ground_min_m": round(float(ground.min()), 2), "ground_max_m": round(float(ground.max()), 2),
            "ground_median_m": round(float(np.median(ground)), 2)}


def write(gis: Path, placement: Placement, vertices: np.ndarray, faces: np.ndarray,
          shape: Polygon | MultiPolygon, source: Path, extra: dict[str, Any]) -> None:
    import json

    rings = [[list(map(float, xy)) for xy in np.asarray(p.exterior.coords)]
             for p in (shape.geoms if isinstance(shape, MultiPolygon) else [shape])]
    (gis / PLACEMENT_FILE).write_text(json.dumps({
        "note": "The architect's own model on this site. Delete this file to take it out of the exports; "
                "place_model_on_site writes it again. The model itself is never changed.",
        "source_file": str(source), "placement": placement.as_dict(), "footprint": rings, **extra},
        indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(gis / MESH_FILE, vertices=vertices.astype(np.float64), faces=faces.astype(np.int64))


def read(gis: Path) -> dict[str, Any] | None:
    """The placed model as the exports need it, or None when nothing is placed."""
    import json

    path = gis / PLACEMENT_FILE
    if not path.is_file():
        return None
    meta = json.loads(path.read_text(encoding="utf-8"))
    mesh = np.load(gis / MESH_FILE) if (gis / MESH_FILE).is_file() else None
    if mesh is None:
        raise ArchiError(f"{PLACEMENT_FILE} is there but {MESH_FILE} is not. Run place_model_on_site again.")
    return {"vertices": mesh["vertices"], "faces": mesh["faces"], "footprint": meta["footprint"],
            "placement": meta["placement"], "name": meta["placement"].get("name", ""),
            "base_h": float(meta.get("base_h", 0.0)), "top_h": float(meta.get("top_h", 0.0))}
