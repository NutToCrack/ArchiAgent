"""The Rhino 3dm export: layers named like the DXF's under a parent layer for the job, buildings as closed extrusions
(courtyards as inner profiles), surfaces and bridge decks as meshes, parcels and the crop frame as polylines, and the
facts about each building, tree and deck as user strings. Written with rhino3dm, which is imported only here."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

from ..config import ArchiError
from ..i18n import tr

TOLERANCE_M = 0.001
MIN_SEGMENT_M = 0.002  # shorter segments of a building's outline are dropped before it is extruded
CREASE_DEG = 35.0  # bridge decks are unwelded at edges sharper than this, so they shade crisply
# RGB of a layer by kind; the kinds the spec leaves out take the colour of what they belong to
COLOURS = {"terrain": (184, 188, 158), "roads": (90, 90, 95), "sidewalks": (200, 197, 189),
           "squares": (209, 204, 194), "parking": (140, 140, 146), "footpaths": (204, 194, 173),
           "cycleways": (178, 115, 107), "tracks": (140, 127, 115), "bridges": (158, 158, 163),
           "study_area": (200, 50, 50), "plot": (200, 50, 50), "buildings": (235, 232, 224),
           "plot_buildings": (235, 200, 176), "landmarks": (222, 190, 140), "buildings_estimated": (240, 214, 176), "water": (115, 158, 204),
           "woods": (90, 130, 78), "green_medium": (120, 155, 92), "green_low": (155, 188, 115),
           "recreation": (158, 199, 128), "trees": (84, 128, 72), "parcels": (115, 115, 115),
           "marking_continuous": (237, 237, 230), "marking_dashed": (237, 237, 230),
           "marking_stop_line": (237, 237, 230), "marking_crossing": (242, 242, 237), "marking_symbol": (237, 237, 230),
           "marking_parking": (237, 237, 230), "marking_hatching": (237, 237, 230), "marking_red": (184, 41, 36),
           "marking_cycleway": (168, 69, 56), "marking_disabled": (38, 92, 168),
           "abutments": (128, 128, 133), "bridge_sidewalks": (178, 178, 180), "bridge_railings": (77, 77, 82),
           "piers": (140, 140, 146), "pylons": (204, 204, 209), "cables": (51, 51, 56),
           "superstructure": (153, 153, 158), "project": (230, 140, 77), "assets": (140, 153, 133)}


def available() -> bool:
    try:
        import rhino3dm  # noqa: F401
    except ImportError:
        return False
    return True


def _unweld(vertices: np.ndarray, faces: np.ndarray, degrees: float = CREASE_DEG) -> tuple[np.ndarray, np.ndarray]:
    """Give each face at a vertex its own copy of it where the faces turn more than `degrees` from each other."""
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    n = np.cross(b - a, c - a)
    length = np.linalg.norm(n, axis=1)
    n = n / np.where(length > 0, length, 1.0)[:, None]
    cos = np.cos(np.radians(degrees))
    out_v, out_f, copies = [], np.zeros_like(faces), {}
    for fi, tri in enumerate(faces):
        for k, vi in enumerate(tri):
            for ci, (normal, new) in enumerate(copies.get(int(vi), [])):
                if float(normal @ n[fi]) >= cos:
                    out_f[fi, k] = new
                    break
            else:
                out_v.append(vertices[vi])
                copies.setdefault(int(vi), []).append((n[fi], len(out_v) - 1))
                out_f[fi, k] = len(out_v) - 1
    return np.asarray(out_v, dtype=np.float64).reshape(-1, 3), out_f


def _ring(coords: Any) -> list[tuple[float, float]] | None:
    """A closed ring without segments under 2 mm, or None when fewer than three corners are left."""
    pts: list[tuple[float, float]] = []
    for x, y in np.asarray(coords, dtype=np.float64)[:, :2]:
        if not pts or np.hypot(x - pts[-1][0], y - pts[-1][1]) >= MIN_SEGMENT_M:
            pts.append((float(x), float(y)))
    while len(pts) > 1 and np.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < MIN_SEGMENT_M:
        pts.pop()
    return pts + [pts[0]] if len(pts) >= 3 else None


def write(geo: Any, path: Path, label: str, kinds: list[str], building_kind: Any, tree_mesh: Any,
          layer_name: Any) -> dict[str, int]:
    """Write the 3dm; returns {"objects": n, "extrusions": n, "mesh_buildings": n} (the buildings that could not be
    closed extrusions and went in as closed meshes)."""
    try:
        import rhino3dm as rh
    except ImportError as exc:
        raise ArchiError(tr("export_site.no_rhino3dm")) from exc

    model = rh.File3dm()
    model.Settings.ModelUnitSystem = rh.UnitSystem.Meters
    model.Settings.ModelAbsoluteTolerance = TOLERANCE_M
    parent = rh.Layer()
    parent.Name, parent.Id = label, uuid.uuid4()
    model.Layers.Add(parent)
    index: dict[str, int] = {}
    for kind in kinds:
        layer = rh.Layer()
        layer.Name, layer.Id, layer.ParentLayerId = layer_name(kind), uuid.uuid4(), parent.Id
        layer.Color = (*COLOURS.get(kind, (128, 128, 128)), 255)
        model.Layers.Add(layer)
        index[kind] = len(model.Layers) - 1
    stats = {"objects": 0, "extrusions": 0, "mesh_buildings": 0}
    photo = None
    if geo.texture is not None and (path.parent / geo.texture_name).is_file():
        material = rh.Material()
        material.Name = "orthophoto"
        material.SetBitmapTexture(str(path.parent / geo.texture_name))
        model.Materials.Add(material)
        photo = len(model.Materials) - 1

    def attributes(kind: str, name: str, strings: dict[str, Any] | None = None, textured: bool = False) -> Any:
        a = rh.ObjectAttributes()
        a.LayerIndex, a.Name = index[kind], name
        if textured:
            a.MaterialIndex, a.MaterialSource = photo, rh.ObjectMaterialSource.MaterialFromObject
        for k, v in ((k, v) for k, v in (strings or {}).items() if v is not None):
            a.SetUserString(k, str(v).lower() if isinstance(v, bool) else str(v))
        return a

    def mesh(kind: str, name: str, verts: np.ndarray, tris: np.ndarray, strings: dict[str, Any] | None = None,
             crease: bool = False, uv: np.ndarray | None = None) -> None:
        if not len(tris):
            return
        used, inverse = np.unique(tris, return_inverse=True)
        v, f = verts[used], inverse.reshape(tris.shape)
        if crease:
            v, f = _unweld(v, f)
        m = rh.Mesh()
        for x, y, z in v:
            m.Vertices.Add(float(x), float(y), float(z))
        for p, q, r in f:
            m.Faces.AddFace(int(p), int(q), int(r))
        if uv is not None and photo is not None:
            for u, w in uv[used]:
                m.TextureCoordinates.Add(float(u), float(w))
        m.Normals.ComputeNormals()
        m.Compact()
        model.Objects.AddMesh(m, attributes(kind, name, strings, uv is not None and photo is not None))
        stats["objects"] += 1

    def polyline(kind: str, name: str, pts: np.ndarray) -> None:
        q = rh.Polyline(0)
        for x, y, z in pts:
            q.Add(float(x), float(y), float(z))
        model.Objects.AddCurve(q.ToPolylineCurve(), attributes(kind, name))
        stats["objects"] += 1

    def curve(ring: list[tuple[float, float]], z: float) -> Any:
        q = rh.Polyline(0)
        for x, y in ring:
            q.Add(x, y, z)
        return q.ToPolylineCurve()

    def extrusion(b: dict[str, Any]) -> Any | None:
        """The building as one closed extrusion, or None where the outline cannot make one."""
        if len(b["outline"]) != 1 or b["roof"] != "flat":  # a roof shape is a mesh
            return None
        poly = orient(b["outline"][0], 1.0)  # outer counter-clockwise, courtyards clockwise
        outer = _ring(poly.exterior.coords)
        if outer is None or b["top"] - b["base"] <= MIN_SEGMENT_M:
            return None
        holes = [r for r in (_ring(i.coords) for i in poly.interiors) if r is not None]
        if not Polygon(outer, holes).is_valid:
            return None
        # built at z = 0, where Rhino accepts the inner profiles, then lifted to its base
        solid = rh.Extrusion.Create(curve(outer, 0.0), float(b["top"] - b["base"]), True)
        if solid is None:
            return None
        for hole in holes:
            if not solid.AddInnerProfile(curve(hole, 0.0)):
                return None
        solid.Transform(rh.Transform.Translation(0.0, 0.0, float(b["base"])))
        return solid if solid.IsValid and solid.IsSolid else None

    uv = geo.terrain_uv if photo is not None else None
    mesh("terrain", "terrain", geo.terrain_vertices, geo.terrain_faces, uv=uv)
    from . import cad  # the tables of what lies where, once cad is loaded

    for kind in cad.SURFACES:
        if len(geo.surfaces[kind]):
            mesh(kind, kind, geo.terrain_vertices, geo.surfaces[kind], uv=None if kind == "water" else uv)
    for i, b in enumerate(geo.bridges):
        how = ("placeholder: its ends lie outside the area" if b["estimated"]
               else "measured by laser scanning (NMPT)" if b["measured"] else "from the terrain at its ends")
        mesh("bridges", f"bridge_{i + 1}", b["vertices"], b["faces"],
             {"Kind": b["kind"], "HeightSource": how, "Placeholder": b["estimated"]}, crease=True)
        for j, a in enumerate(b["abutments"]):
            mesh("abutments", f"abutment_{i + 1}_{j + 1}", a["vertices"], a["faces"])
        for kind in cad.bridge_detail.KINDS:
            for j, a in enumerate(b["parts"][kind]):
                mesh(kind, f"{cad.OBJ_PART[kind]}_{i + 1}_{j + 1}", a["vertices"], a["faces"])
    for i, b in enumerate(geo.buildings):
        kind = building_kind(b)
        strings = {"Id": b["id"], "Source": b["source"], "Height": b["height_m"], "HeightEstimated": b["estimated"]}
        if b["landmark"]:
            lm = b["landmark"]
            strings.update(Landmark=True, ShapeSource=lm.shape_source, HeightCheckM=lm.height_check_m,
                           Reason=lm.reason, Approximate=lm.approximate)
        solid = extrusion(b)
        name = f"{cad._OBJ_BUILDING[kind]}_{i + 1}"
        if solid is not None:
            model.Objects.AddExtrusion(solid, attributes(kind, name, strings))
            stats["objects"] += 1
            stats["extrusions"] += 1
        else:
            mesh(kind, name, b["vertices"], b["faces"], {**strings, "Roof": b["roof"]})
            stats["mesh_buildings"] += b["roof"] == "flat"
    if geo.project is not None:
        mesh("project", geo.project["name"], geo.project["vertices"], geo.project["faces"],
             {"Source": "the architect's own model"})
    for a in geo.assets:
        mesh("assets", a["name"], a["vertices"], a["faces"], {"Asset": a["asset"], "Category": a["category"]})
    for i, t in enumerate(geo.trees):
        mesh("trees", f"tree_{i + 1}", *tree_mesh(t), {"Id": t["id"], "Height": round(t["height"], 2)})
    for kind, items in geo.markings.items():  # paint as meshes, a layer each
        for i, m in enumerate(items):
            mesh(kind, f"{kind}_{i + 1}", m["vertices"], m["faces"], {"Source": "lanes.json"})
    for i, line in enumerate(geo.parcel_lines):
        polyline("plot", f"plot_{i + 1}", line)
    for i, line in enumerate(geo.land_lines):
        polyline("parcels", f"parcel_{i + 1}", line)
    polyline("study_area", "study_area", geo.study_area)
    if not model.Write(str(path), 7):
        raise ArchiError(tr("export_site.write_3dm_failed"))
    return stats
