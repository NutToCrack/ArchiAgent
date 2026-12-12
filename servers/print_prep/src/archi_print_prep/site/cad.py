"""Export a site for design software: real size, metres, georeferenced.

Unlike build_site (a printable model in millimetres on a base), this writes the site as it is:
terrain surface, road surfaces, context buildings and the plot outline, in metres.

Coordinates are local: x = E - E0, y = N - N0 with (E0, N0) the area centre rounded to whole metres
in EPSG:2180, and z the true height (PL-KRON86-NH). CAD programs misbehave hundreds of kilometres from
their origin (Revit warns beyond about 30 km), so the offset is stored instead: in the IFC as an
IfcMapConversion, and in a README next to the files.

Formats:
- IFC4: terrain as IfcGeographicElement (TERRAIN), roads and bridge decks as IfcCivilElement, buildings as
  IfcBuildingElementProxy, plot outline as IfcAnnotation. Opens in Revit, Archicad, FreeCAD, Bonsai.
- DXF (R12): 3DFACE entities on layers TERRAIN, ROADS, BRIDGES, BUILDINGS, plot outline as a 3D polyline.

Bridge decks span the gaps the elevation model (bare ground) has under bridges, as in the printed model
(see bridges.py), but at their real size and without the piers a print needs.
- OBJ + MTL: one group per kind, z up. Opens in Blender, Rhino, SketchUp, FreeCAD.
- CSV: terrain points x, y, z, for terrain tools that build from survey points.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import manifold3d as mf
import numpy as np
import shapely
import shapely.affinity
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator
from shapely.geometry import Polygon, box

from ..config import ArchiError
from ..i18n import tr
from . import bridges as bridge_shapes
from . import roads as road_shapes
from .build import SiteInput

FORMATS = ("ifc", "dxf", "obj", "csv")
MAX_TERRAIN_POINTS = 250_000
BUILDING_SINK_M = 0.3  # buildings start a little below the lowest ground under them, so none float
SMOOTHING_M = 0.7
DECK_CLEARANCE_M = 1.0  # a bridge whose deck nowhere clears the ground by this much is left to the terrain
CUT_BLOCK = 16  # grid cells per side of the blocks the road outline is split into before triangles are clipped
SNAP_M = 1e-4  # clipped road edges are snapped to this grid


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
        X, Y = np.meshgrid(xs, ys)
        self.grid_points = np.column_stack([X.ravel(), Y.ravel(), h.ravel()])
        self.ground = RegularGridInterpolator((ys, xs), h, bounds_error=False, fill_value=None)
        ny, nx = h.shape
        idx = np.arange(nx * ny).reshape(ny, nx)
        a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
        tris = np.vstack([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
        self.bridges, on_ground = self._bridges(site, RegularGridInterpolator((ys, xs), h, bounds_error=False,
                                                                              fill_value=np.nan), xs, ys)
        road = road_shapes.carriageways(site.roads + on_ground) if site.roads else Polygon()
        # clipped a metre past the grid, so no outline runs along the grid's own border
        road = shapely.affinity.translate(road, -self.E0, -self.N0).intersection(
            box(xs[0] - 1.0, ys[0] - 1.0, xs[-1] + 1.0, ys[-1] + 1.0))
        self.terrain_vertices, self.terrain_faces, self.road_faces = cut_along(
            self.grid_points, tris, (nx - 1) * (ny - 1), (xs, ys), road)
        self.buildings = self._buildings(site)
        self.parcel_lines = self._parcel(site)

    def local(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float64)
        return np.column_stack([pts[:, 0] - self.E0, pts[:, 1] - self.N0])

    def _buildings(self, site: SiteInput) -> list[dict[str, Any]]:
        out = []
        for b in site.buildings:
            rings = [self.local(np.array(b["footprint"]))] + [self.local(np.array(h)) for h in b.get("holes", [])]
            cs = mf.CrossSection(rings, mf.FillRule.EvenOdd)
            if cs.is_empty() or cs.area() < 1.0:
                continue
            pts = np.vstack(rings)
            ground = float(np.min(self.ground(np.column_stack([pts[:, 1], pts[:, 0]]))))
            base = min(ground, b["base_h"]) - BUILDING_SINK_M
            mesh = cs.extrude(b["top_h"] - base).translate([0.0, 0.0, base]).to_mesh()
            out.append({"id": b["id"], "height_m": round(b["top_h"] - b["base_h"], 2), "source": b.get("source", ""),
                        "vertices": np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3],
                        "faces": np.asarray(mesh.tri_verts, dtype=np.int64)})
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


def _plane_z(tri: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Heights of points on the planes of triangles: tri (n, 3, 3), xy (n, k, 2) -> (n, k)."""
    p0 = tri[:, None, 0]
    v1, v2 = tri[:, None, 1] - p0, tri[:, None, 2] - p0
    d = xy - p0[..., :2]
    den = v1[..., 0] * v2[..., 1] - v2[..., 0] * v1[..., 1]
    l1 = (d[..., 0] * v2[..., 1] - v2[..., 0] * d[..., 1]) / den
    l2 = (v1[..., 0] * d[..., 1] - d[..., 0] * v1[..., 1]) / den
    return p0[..., 2] + l1 * v1[..., 2] + l2 * v2[..., 2]


def cut_along(points: np.ndarray, tris: np.ndarray, ncell: int, axes: tuple[np.ndarray, np.ndarray], shape: Any
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A grid's triangles split along an outline: (vertices, triangles outside it, triangles inside it).

    The grid has two triangles per cell, the first `ncell` of `tris` one per cell row by row, then the second.
    Triangles wholly on one side keep their vertices; those the outline crosses are clipped against it and
    triangulated again, each new vertex on its triangle's plane, so the surface keeps its shape and the outline
    becomes a run of edges instead of a staircase of whole triangles.
    """
    if shape.is_empty:
        return points, tris, np.zeros((0, 3), dtype=np.int64)
    xs, ys = axes
    nxc, nyc = len(xs) - 1, len(ys) - 1
    dx, dy = float(xs[1] - xs[0]), float(ys[1] - ys[0])
    edge = shapely.get_coordinates(shapely.segmentize(shape.boundary, min(dx, dy) / 4))
    crossed = np.zeros((nyc, nxc), dtype=bool)
    crossed[np.clip(((edge[:, 1] - ys[0]) / dy).astype(int), 0, nyc - 1),
            np.clip(((edge[:, 0] - xs[0]) / dx).astype(int), 0, nxc - 1)] = True
    crossed = ndimage.binary_dilation(crossed)  # a triangle can meet the outline at a corner of its cell
    cell = np.arange(len(tris)) % ncell
    cut = crossed.ravel()[cell]
    shapely.prepare(shape)
    centre = points[tris].mean(axis=1)
    inside = shapely.contains_xy(shape, centre[:, 0], centre[:, 1])
    out_faces, in_faces = [tris[~cut & ~inside]], [tris[~cut & inside]]

    t_cut = np.flatnonzero(cut)
    rows, cols = cell[t_cut] // nxc, cell[t_cut] % nxc
    nbx = nxc // CUT_BLOCK + 1
    block = (rows // CUT_BLOCK) * nbx + cols // CUT_BLOCK
    pieces = {}
    for b in np.unique(block):  # the outline cut into blocks first, so each triangle meets a small piece of it
        r0, c0 = (b // nbx) * CUT_BLOCK, (b % nbx) * CUT_BLOCK
        r1, c1 = min(r0 + CUT_BLOCK, nyc), min(c0 + CUT_BLOCK, nxc)
        pieces[b] = shape.intersection(box(xs[c0] - dx, ys[r0] - dy, xs[c1] + dx, ys[r1] + dy))
    tri = points[tris[t_cut]]
    polys = shapely.polygons(np.concatenate([tri[:, :, :2], tri[:, :1, :2]], axis=1))
    piece = np.array([pieces[b] for b in block], dtype=object)
    new_points, base = [], len(points)
    for side, faces in ((shapely.difference(polys, piece), out_faces), (shapely.intersection(polys, piece), in_faces)):
        # on a 0.1 mm grid, so a point where the outline crosses a shared edge is the same point in both triangles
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
        faces.append(base + np.arange(len(verts)).reshape(-1, 3))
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

    return uniq, whole(np.vstack(out_faces)), whole(np.vstack(in_faces))


# ----------------------------------------------------------------------------- writers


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

    def element(cls: str, name: str, vertices: np.ndarray, faces: np.ndarray, predefined: str | None = None):
        el = root.create_entity(f, ifc_class=cls, name=name, predefined_type=predefined)
        rep = geometry.add_mesh_representation(f, context=body, vertices=[vertices.round(4).tolist()],
                                               faces=[faces.tolist()])
        geometry.assign_representation(f, product=el, representation=rep)
        geometry.edit_object_placement(f, product=el)
        spatial.assign_container(f, products=[el], relating_structure=site_el)
        return el

    def compact(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        used, inverse = np.unique(faces, return_inverse=True)
        return geo.terrain_vertices[used], inverse.reshape(faces.shape)

    element("IfcGeographicElement", "Terrain", *compact(geo.terrain_faces), predefined="TERRAIN")
    roads = 0
    if len(geo.road_faces):
        element("IfcCivilElement", "Roads", *compact(geo.road_faces))
        roads = 1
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
        el = element("IfcBuildingElementProxy", f"Context building {b['id'][-12:]}", b["vertices"], b["faces"])
        ps = pset.add_pset(f, product=el, name="Archi_ContextBuilding")
        pset.edit_pset(f, pset=ps, properties={"Height": b["height_m"], "Source": b["source"]})
    for i, line in enumerate(geo.parcel_lines):
        ann = root.create_entity(f, ifc_class="IfcAnnotation", name=f"Plot boundary {i + 1}")
        pts = [f.createIfcCartesianPoint([float(v) for v in p]) for p in line.round(3)]
        curve = f.createIfcPolyline(pts)
        rep = f.createIfcShapeRepresentation(body, "Annotation", "Curve3D", [curve])
        ann.Representation = f.createIfcProductDefinitionShape(None, None, [rep])
        geometry.edit_object_placement(f, product=ann)
        spatial.assign_container(f, products=[ann], relating_structure=site_el)
    f.write(str(path))
    return {"terrain": 1, "roads": roads, "bridge_decks": len(geo.bridges), "buildings": len(geo.buildings),
            "plot_outlines": len(geo.parcel_lines)}


def write_dxf(geo: SiteGeometry, path: Path) -> None:
    """R12 ASCII DXF: 3DFACE per triangle, the plot outline as a 3D polyline."""
    out = ["0", "SECTION", "2", "ENTITIES"]

    def faces(layer: str, verts: np.ndarray, tris: np.ndarray) -> None:
        for t in tris:
            a, b, c = verts[t]
            out.extend(["0", "3DFACE", "8", layer])
            for k, p in enumerate((a, b, c, c)):
                out.extend([str(10 + k), f"{p[0]:.3f}", str(20 + k), f"{p[1]:.3f}", str(30 + k), f"{p[2]:.3f}"])

    faces("TERRAIN", geo.terrain_vertices, geo.terrain_faces)
    faces("ROADS", geo.terrain_vertices, geo.road_faces)
    for b in geo.bridges:
        faces("BRIDGES", b["vertices"], b["faces"])
    for b in geo.buildings:
        faces("BUILDINGS", b["vertices"], b["faces"])
    for line in geo.parcel_lines:
        out.extend(["0", "POLYLINE", "8", "PLOT", "66", "1", "70", "8"])
        for p in line:
            out.extend(["0", "VERTEX", "8", "PLOT", "10", f"{p[0]:.3f}", "20", f"{p[1]:.3f}", "30", f"{p[2]:.3f}",
                        "70", "32"])
        out.extend(["0", "SEQEND", "8", "PLOT"])
    out.extend(["0", "ENDSEC", "0", "EOF"])
    path.write_text("\n".join(out) + "\n", encoding="ascii")


def write_obj(geo: SiteGeometry, path: Path) -> None:
    mtl = path.with_suffix(".mtl")
    mtl.write_text("\n".join([
        "newmtl terrain", "Kd 0.72 0.74 0.62",
        "newmtl roads", "Kd 0.35 0.35 0.37",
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
    if len(geo.road_faces):
        block("roads", "roads", geo.terrain_vertices, geo.road_faces)
    for i, b in enumerate(geo.bridges):
        block(f"bridge_{i + 1}", "bridges", b["vertices"], b["faces"])
    for i, b in enumerate(geo.buildings):
        block(f"building_{i + 1}", "buildings", b["vertices"], b["faces"])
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
    path.write_text(tr("cad.readme", label=label, written=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      e=float(geo.E0), n=float(geo.N0), res=float(geo.resolution), smooth=float(SMOOTHING_M),
                      buildings=len(geo.buildings), bridges=len(geo.bridges), deck=bridge_shapes.DECK_M,
                      files=", ".join(files), sources=src), encoding="utf-8")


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
        files.append("site.dxf")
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
        "bridge_decks": len(geo.bridges),
        "buildings": len(geo.buildings),
        "plot_outlines": len(geo.parcel_lines),
        "files": files + ["README.txt"],
        **({"ifc_elements": counts} if counts else {}),
    }
