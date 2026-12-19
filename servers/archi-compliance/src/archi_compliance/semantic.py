"""What a check needs to know about the model, read once: storeys, walls and which of them are external, the
openings in them and what fills them, spaces with their areas and heights, the plan outline, the top.

The meshes come from the core server's reader (one tessellation, cached per file); the properties an export
carries (`Pset_WallCommon.IsExternal`, space quantities) are read straight from the IFC without tessellating
anything more. Where an export has no property, the geometry decides and says so: a wall is external when
enough of its outline lies on the building's plan outline.

A massing model (blocks and no walls) is recognised as such, so the interior rules can say "massing: not
checked" instead of failing on rooms that were never drawn.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import ifcopenshell
import ifcopenshell.geom
import ifcopenshell.util.element as ue
import ifcopenshell.util.shape as us
import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon

from archi.config import ArchiError, Deadline, Limits
from archi.model.ifc_reader import Element, IfcModel, Storey, assign_storeys_by_height, load_model
from archi.site import project as placing

# left out of the building's top: WT § 6 measures to the highest roof element, not to what stands on it
TOP_EXCLUDED = frozenset({"IfcRailing", "IfcChimney", "IfcFurnishingElement", "IfcDistributionElement",
                          "IfcFlowTerminal", "IfcFlowSegment", "IfcAnnotation"})
# what makes a storey's floor area: its structure, not its furniture
FLOOR_AREA = frozenset({"IfcWall", "IfcSlab", "IfcColumn", "IfcBeam", "IfcCurtainWall", "IfcBuildingElementProxy",
                        "IfcStair", "IfcRamp", "IfcPlate", "IfcMember", "IfcCovering", "IfcDoor", "IfcWindow"})
EXTERNAL_SHARE = 0.3  # share of a wall's outline on the plan outline that makes it external
EDGE_TOL_M = 0.1
MIN_OPENING_M = 0.5  # an unfilled opening this big counts as a window or a door, smaller is a duct


def hull_xy(verts: np.ndarray) -> Polygon | None:
    xy = np.unique(np.round(np.asarray(verts)[:, :2], 3), axis=0)
    if len(xy) < 3:
        return None
    hull = shapely.convex_hull(shapely.MultiPoint(xy))
    return hull if isinstance(hull, Polygon) and hull.area > 1e-6 else None


def _longest_side(poly: Polygon) -> float:
    rect = poly.minimum_rotated_rectangle
    pts = np.asarray(rect.exterior.coords)[:-1]
    if len(pts) < 2:
        return 0.0
    return float(max(np.linalg.norm(pts[i] - pts[(i + 1) % len(pts)]) for i in range(len(pts))))


@dataclass
class Opening:
    guid: str
    host_guid: str | None
    filling: str | None  # IfcDoor, IfcWindow, another class, or None when nothing fills it
    poly: Polygon
    width_m: float
    z0: float
    z1: float

    @property
    def is_door(self) -> bool:
        return self.filling == "IfcDoor"

    @property
    def counts(self) -> bool:
        """A window or a door in the sense of the distance rules; a small unfilled hole is a duct."""
        if self.filling in ("IfcDoor", "IfcWindow"):
            return True
        return self.filling is None and self.width_m >= MIN_OPENING_M and (self.z1 - self.z0) >= MIN_OPENING_M


@dataclass
class Wall:
    guid: str
    name: str
    ifc_class: str
    storey_guid: str | None
    poly: Polygon
    z0: float
    z1: float
    external: bool | None
    external_source: str  # property | outline | unknown
    openings: list[Opening] = field(default_factory=list)

    @property
    def has_openings(self) -> bool:
        return any(o.counts for o in self.openings)

    def label(self) -> str:
        return f"{self.ifc_class} '{self.name}'" if self.name else f"{self.ifc_class} ({self.guid})"


@dataclass
class Space:
    guid: str
    name: str
    storey_guid: str | None
    poly: Polygon | None
    area_m2: float | None
    area_source: str  # quantity | geometry | none
    height_m: float | None
    height_source: str


@dataclass
class SemanticModel:
    path: Path
    name: str
    ifc: IfcModel
    storeys: list[Storey]
    walls: list[Wall]
    spaces: list[Space]
    footprint: Polygon | MultiPolygon
    footprint_m2: float
    bottom_z: float
    top_z: float
    top_left_out: list[str]
    storey_areas: dict[str, float]
    is_massing: bool
    blocks: list[dict[str, Any]]
    counts: dict[str, int]

    def external_walls(self) -> list[Wall]:
        return [w for w in self.walls if w.external]

    def external_doors(self) -> list[Opening]:
        return [o for w in self.external_walls() for o in w.openings if o.is_door]

    def outlines(self) -> list[Polygon]:
        return placing.element_outlines(self.ifc.elements)

    def storey_name(self, guid: str | None) -> str:
        return next((s.name for s in self.storeys if s.guid == guid), "")


def _is_external_property(entity) -> bool | None:
    try:
        value = ue.get_pset(entity, "Pset_WallCommon", "IsExternal")
    except Exception:  # noqa: BLE001 - a broken property set is not the wall's fault
        return None
    return bool(value) if isinstance(value, (bool, int)) and not isinstance(value, str) else None


def _on_outline(poly: Polygon, footprint: Polygon | MultiPolygon) -> bool:
    edge = footprint.boundary.buffer(EDGE_TOL_M)
    boundary = poly.boundary
    if boundary.length <= 0:
        return False
    return boundary.intersection(edge).length / boundary.length >= EXTERNAL_SHARE


def _quantity(entity, names: tuple[str, ...]) -> float | None:
    try:
        qtos = ue.get_psets(entity, qtos_only=True)
    except Exception:  # noqa: BLE001
        return None
    for qto in qtos.values():
        for name in names:
            value = qto.get(name)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
                return float(value)
    return None


def _space_mesh(f, entity) -> np.ndarray | None:
    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    try:
        shape = ifcopenshell.geom.create_shape(settings, entity)
    except Exception:  # noqa: BLE001 - a space with no body is common
        return None
    verts = np.asarray(us.get_vertices(shape.geometry), dtype=np.float64).reshape(-1, 3)
    return verts if len(verts) >= 3 else None


def _storey_of_space(entity, storeys: list[Storey]) -> str | None:
    node, seen = entity, 0
    while node is not None and seen < 10:
        seen += 1
        if node.is_a("IfcBuildingStorey"):
            return node.GlobalId
        node = ue.get_aggregate(node) or ue.get_container(node)
    return None


def read(path: Path, limits: Limits, deadline: Deadline) -> SemanticModel:
    ifc = load_model(path, limits, deadline)
    if not ifc.elements:
        raise ArchiError(f"{path.name} has no geometry to check.")
    assign_storeys_by_height(ifc)
    f = ifcopenshell.open(str(path))
    unit = ifc.length_unit_m

    outlines = placing.element_outlines(ifc.elements)
    footprint = placing.footprint(outlines, np.eye(2), np.zeros(2))

    walls: dict[str, Wall] = {}
    for el in ifc.elements:
        if "IfcWall" not in el.class_chain or el.ifc_class not in ("IfcWall", "IfcWallStandardCase", "IfcWallElementedCase"):
            continue
        poly = hull_xy(el.verts)
        if poly is None:
            continue
        entity = f.by_guid(el.guid)
        external = _is_external_property(entity)
        source = "property"
        if external is None:
            external, source = _on_outline(poly, footprint), "outline"
        walls[el.guid] = Wall(guid=el.guid, name=el.name, ifc_class=el.ifc_class, storey_guid=el.storey_guid,
                              poly=poly, z0=float(el.verts[:, 2].min()), z1=float(el.verts[:, 2].max()),
                              external=external, external_source=source)

    for op in ifc.openings:
        poly = hull_xy(op.verts)
        if poly is None or op.host_guid not in walls:
            continue
        # the cutting body usually sticks out past both wall faces so that it cuts cleanly; the opening itself ends
        # at the faces, and so does the measure
        clipped = poly.intersection(walls[op.host_guid].poly)
        if isinstance(clipped, Polygon) and clipped.area > 1e-4:
            poly = clipped
        filling = None
        try:
            rels = f.by_guid(op.guid).HasFillings or []
            if rels:
                filling = rels[0].RelatedBuildingElement.is_a()
        except Exception:  # noqa: BLE001
            filling = None
        walls[op.host_guid].openings.append(Opening(
            guid=op.guid, host_guid=op.host_guid, filling=filling, poly=poly, width_m=round(_longest_side(poly), 3),
            z0=float(op.verts[:, 2].min()), z1=float(op.verts[:, 2].max())))

    spaces = []
    for sp in f.by_type("IfcSpace"):
        deadline.check()
        area = _quantity(sp, ("NetFloorArea", "GrossFloorArea"))
        height = _quantity(sp, ("Height", "ClearHeight", "FinishCeilingHeight"))
        area_source = "quantity" if area is not None else "none"
        height_source = "quantity" if height is not None else "none"
        if area is not None:
            area *= unit * unit
        if height is not None:
            height *= unit
        poly = None
        verts = _space_mesh(f, sp)
        if verts is not None:
            poly = hull_xy(verts)
            if poly is not None and area is None:
                area, area_source = float(poly.area), "geometry"
            if height is None:
                height, height_source = float(verts[:, 2].max() - verts[:, 2].min()), "geometry"
        spaces.append(Space(guid=sp.GlobalId, name=sp.Name or sp.LongName or "", storey_guid=_storey_of_space(sp, ifc.storeys),
                            poly=poly, area_m2=round(area, 2) if area is not None else None, area_source=area_source,
                            height_m=round(height, 3) if height is not None else None, height_source=height_source))

    storey_areas: dict[str, float] = {}
    by_storey: dict[str, list[Polygon]] = {}
    for el in ifc.elements:
        if not (el.class_chain & FLOOR_AREA):
            continue
        if "IfcRoof" in el.class_chain or (el.ifc_class == "IfcSlab" and (el.predefined_type or "").upper() == "ROOF"):
            continue
        poly = hull_xy(el.verts)
        if poly is not None:
            by_storey.setdefault(el.storey_guid or "", []).append(poly)
    for guid, polys in by_storey.items():
        storey_areas[guid] = round(float(shapely.union_all(polys).buffer(0).area), 2)

    proxies = [el for el in ifc.elements if "IfcBuildingElementProxy" in el.class_chain]
    is_massing = not walls and bool(proxies) and len(proxies) >= 0.8 * len(ifc.elements)
    blocks = []
    if is_massing:
        for el in proxies:
            poly = hull_xy(el.verts)
            if poly is not None:
                blocks.append({"name": el.name or el.guid, "area_m2": round(float(poly.area), 2),
                               "height_m": round(float(el.verts[:, 2].max() - el.verts[:, 2].min()), 2)})

    tops = [float(el.verts[:, 2].max()) for el in ifc.elements if not (el.class_chain & TOP_EXCLUDED)]
    left_out = sorted({el.ifc_class for el in ifc.elements if el.class_chain & TOP_EXCLUDED})
    top_z = max(tops) if tops else max(float(el.verts[:, 2].max()) for el in ifc.elements)
    bottom_z = min(float(el.verts[:, 2].min()) for el in ifc.elements)

    return SemanticModel(path=path, name=path.stem, ifc=ifc, storeys=list(ifc.storeys), walls=list(walls.values()),
                         spaces=spaces, footprint=footprint, footprint_m2=round(float(footprint.area), 2),
                         bottom_z=bottom_z, top_z=top_z, top_left_out=left_out, storey_areas=storey_areas,
                         is_massing=is_massing, blocks=blocks, counts=dict(ifc.counts_by_class))
