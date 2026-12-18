"""The building, built from what the sheets said: walls between storey levels, openings cut, rooms as spaces.

A plan gives a wall's position and thickness and nothing at all about its height; a section gives the heights
and says nothing about where the walls are. The model is the two put together, so every height in it comes
from a section the architect confirmed or from the architect directly, and is written into the file as such.
Each element carries where it came from (`source: drawing <sheet>`) and what about it was guessed, as
properties, the same way the site export marks a guessed building height — a model that cannot be checked is
worth less than no model.

The IFC is written as walls that Archicad and Revit treat as walls: `IfcWallStandardCase` with an axis and a
swept-solid body in the wall's own coordinates, openings as `IfcOpeningElement` voids with doors and windows
filling them, rooms as `IfcSpace`. The same model goes out as DXF and OBJ through Archi's own writers, and
into the print chain unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

DEFAULT_STOREY_M = 3.0
DEFAULT_SILL_M = 0.9
DEFAULT_HEAD_M = 2.2
DEFAULT_DOOR_M = 2.05
SLAB_M = 0.25
GUESSED_HEIGHT = "wall height"
GUESSED_SILL = "window sill and head"
GUESSED_DOOR = "door head"


@dataclass
class Storey:
    """One level of the building, from a sheet."""

    name: str
    sheet: str
    elevation_m: float
    height_m: float
    height_source: str = "given"  # section | given | default


@dataclass
class Building:
    """Everything the model holds, in metres, before it is written to a file."""

    name: str
    storeys: list[Storey]
    walls: list[dict[str, Any]] = field(default_factory=list)  # storey, axis, thickness, bearing, openings
    rooms: list[dict[str, Any]] = field(default_factory=list)
    stairs: list[dict[str, Any]] = field(default_factory=list)
    guesses: list[str] = field(default_factory=list)

    @property
    def counts(self) -> dict[str, int]:
        return {"storeys": len(self.storeys), "walls": len(self.walls), "rooms": len(self.rooms),
                "stairs": len(self.stairs),
                "doors": sum(1 for w in self.walls for o in w["openings"] if o["kind"] == "door"),
                "windows": sum(1 for w in self.walls for o in w["openings"] if o["kind"] == "window")}

    @property
    def height_m(self) -> float:
        return max((s.elevation_m + s.height_m for s in self.storeys), default=0.0)


def assemble(name: str, storeys: Sequence[Storey], read: dict[str, Any]) -> Building:
    """Put the recognized sheets together into one building.

    `read` maps a sheet's name to what `recognize.read_plan` found on it. A storey takes its walls from the
    sheet it names; a storey whose sheet nobody read has no walls, and the report says so rather than
    repeating the storey below.
    """
    out = Building(name, list(storeys))
    for storey in out.storeys:
        found = read.get(storey.sheet)
        if not found:
            out.guesses.append(f"storey {storey.name}: no sheet was read for it")
            continue
        if storey.height_source != "section":
            out.guesses.append(f"storey {storey.name}: {GUESSED_HEIGHT} {storey.height_m:.2f} m "
                               f"({storey.height_source})")
        for index, wall in enumerate(found["walls"]):
            openings = []
            for o in found["openings"]:
                if o["wall"] != index:
                    continue
                sill, head, source = _opening_heights(o["kind"], storey.height_m)
                openings.append({**o, "sill_m": sill, "head_m": head, "height_source": source})
            out.walls.append({"storey": storey.name, "axis": wall["axis"], "thickness_m": wall["thickness_m"],
                              "bearing": wall["bearing"], "openings": openings, "sheet": storey.sheet})
        for room in found["rooms"]:
            out.rooms.append({**room, "storey": storey.name, "sheet": storey.sheet})
        for stair in found["stairs"]:
            out.stairs.append({**stair, "storey": storey.name, "sheet": storey.sheet})
    if any(o["height_source"] == "default" for w in out.walls for o in w["openings"]):
        out.guesses.append(f"{GUESSED_SILL}: the standard 0.9 m and 2.2 m, because no elevation gave them")
    return out


def _opening_heights(kind: str, storey_height: float) -> tuple[float, float, str]:
    """Where an opening starts and ends. A plan never says, so these are the conventional heights, marked."""
    if kind == "door":
        return 0.0, min(DEFAULT_DOOR_M, storey_height - 0.1), "default"
    if kind == "window":
        return DEFAULT_SILL_M, min(DEFAULT_HEAD_M, storey_height - 0.3), "default"
    return 0.0, min(DEFAULT_HEAD_M, storey_height - 0.1), "default"


# --- solids ------------------------------------------------------------------------------------------------


def wall_solids(building: Building) -> dict[str, Any]:
    """The model as meshes, one per storey, for the OBJ, the DXF and the print chain.

    Built with manifold3d, the same library the print chain uses, so what comes out is already a closed solid
    rather than a set of surfaces an architect has to repair.
    """
    import manifold3d as mf

    from archi.model import mfx

    levels: dict[str, Any] = {}
    for storey in building.storeys:
        parts: list[Any] = []
        base = storey.elevation_m
        for wall in building.walls:
            if wall["storey"] != storey.name:
                continue
            solid = _wall_solid(mf, wall, base, storey.height_m)
            for opening in wall["openings"]:
                solid -= _opening_solid(mf, wall, opening, base)
            parts.append(solid)
        floor = storey_slab(building, storey.name)
        if floor is not None:
            for ring in _rings(floor):
                parts.append(_slab_solid(mf, ring, base))
        parts = [p for p in parts if not p.is_empty()]  # an empty part would empty the whole union
        if parts:
            levels[storey.name] = mfx.simplify(mf.Manifold.batch_boolean(parts, mf.OpType.Add), 0.001)
    return levels


def storey_slab(building: Building, storey: str) -> Any | None:
    """The floor of one storey: the rooms on it, reaching out under the walls around them.

    A slab that stops at the rooms' clear edges meets the walls along a line and not a face, which is two
    bodies rather than a building; the floor of a storey goes under its walls, as a floor does.
    """
    rooms = [Polygon(np.asarray(r["outline"], dtype=float)) for r in building.rooms if r["storey"] == storey]
    walls_here = [w for w in building.walls if w["storey"] == storey]
    if not rooms or not walls_here:
        return None
    thickest = max(float(w["thickness_m"]) for w in walls_here)
    bodies = unary_union([LineString(np.asarray(w["axis"], dtype=float))
                          .buffer(float(w["thickness_m"]) / 2, cap_style=2, join_style=2) for w in walls_here])
    inside = unary_union([r for r in rooms if r.is_valid])
    reach = inside.buffer(thickest, join_style=2)
    return unary_union([inside, reach.intersection(bodies)])


def _rings(shape: Any) -> list[np.ndarray]:
    """The outer rings of a shape, as point arrays. Holes are left to the walls that make them."""
    parts = list(getattr(shape, "geoms", [shape]))
    return [np.asarray(p.exterior.coords)[:-1] for p in parts if isinstance(p, Polygon) and p.area > 0.01]


def _wall_solid(mf: Any, wall: dict[str, Any], base: float, height: float) -> Any:
    axis = np.asarray(wall["axis"], dtype=float)
    length = float(np.hypot(*(axis[1] - axis[0])))
    angle = math.degrees(math.atan2(*(axis[1] - axis[0])[::-1]))
    box = mf.Manifold.cube([length, wall["thickness_m"], height], center=True)
    box = box.translate([0.0, 0.0, height / 2]).rotate([0.0, 0.0, angle])
    middle = (axis[0] + axis[1]) / 2
    return box.translate([float(middle[0]), float(middle[1]), base])


def _opening_solid(mf: Any, wall: dict[str, Any], opening: dict[str, Any], base: float) -> Any:
    axis = np.asarray(wall["axis"], dtype=float)
    u = (axis[1] - axis[0]) / max(float(np.hypot(*(axis[1] - axis[0]))), 1e-9)
    angle = math.degrees(math.atan2(u[1], u[0]))
    depth = wall["thickness_m"] + 0.2  # through the wall, so the cut leaves no skin
    tall = max(opening["head_m"] - opening["sill_m"], 0.05)
    box = mf.Manifold.cube([opening["width_m"], depth, tall], center=True)
    box = box.translate([0.0, 0.0, tall / 2]).rotate([0.0, 0.0, angle])
    at = axis[0] + u * opening["at_m"]
    return box.translate([float(at[0]), float(at[1]), base + opening["sill_m"]])


def _slab_solid(mf: Any, outline: Sequence[Sequence[float]], base: float) -> Any:
    pts = np.asarray(outline, dtype=float)
    if _area(pts) < 0:  # a cross section fills an anticlockwise ring; polygonize hands them out either way
        pts = pts[::-1]
    cs = mf.CrossSection([[(float(x), float(y)) for x, y in pts]])
    return cs.extrude(SLAB_M).translate([0.0, 0.0, base - SLAB_M])


def _area(pts: np.ndarray) -> float:
    """Signed area of a ring: positive anticlockwise."""
    x, y = pts[:, 0], pts[:, 1]
    return float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0


# --- the files ----------------------------------------------------------------------------------------------


def write_ifc(building: Building, path: Path) -> dict[str, int]:
    """The model as IFC4: storeys, walls with axes and bodies, openings filled by doors and windows, spaces."""
    import ifcopenshell.api.aggregate as aggregate
    import ifcopenshell.api.context as context
    import ifcopenshell.api.feature as feature
    import ifcopenshell.api.geometry as geometry
    import ifcopenshell.api.project as project
    import ifcopenshell.api.pset as pset
    import ifcopenshell.api.root as root
    import ifcopenshell.api.spatial as spatial
    import ifcopenshell.api.unit as unit

    f = project.create_file(version="IFC4")
    proj = root.create_entity(f, ifc_class="IfcProject", name=building.name)
    unit.assign_unit(f, length={"is_metric": True, "raw": "METERS"})
    model = context.add_context(f, context_type="Model")
    body = context.add_context(f, context_type="Model", context_identifier="Body", target_view="MODEL_VIEW",
                               parent=model)
    axis_ctx = context.add_context(f, context_type="Plan", context_identifier="Axis", target_view="GRAPH_VIEW",
                                   parent=model)
    site = root.create_entity(f, ifc_class="IfcSite", name="Site")
    built = root.create_entity(f, ifc_class="IfcBuilding", name=building.name)
    aggregate.assign_object(f, products=[site], relating_object=proj)
    aggregate.assign_object(f, products=[built], relating_object=site)
    for el in (site, built):
        geometry.edit_object_placement(f, product=el)
    counts: dict[str, int] = {}

    def note(el: Any, source: str, guessed: Sequence[str] = ()) -> None:
        """Where this element came from and what about it is a guess, as properties the architect can read."""
        props = pset.add_pset(f, product=el, name="Archi_Source")
        pset.edit_pset(f, pset=props, properties={"Source": source, "Guessed": ", ".join(guessed) or "nothing"})

    def tally(kind: str) -> None:
        counts[kind] = counts.get(kind, 0) + 1

    storeys: dict[str, Any] = {}
    for storey in building.storeys:
        el = root.create_entity(f, ifc_class="IfcBuildingStorey", name=storey.name)
        el.Elevation = float(storey.elevation_m)
        aggregate.assign_object(f, products=[el], relating_object=built)
        geometry.edit_object_placement(f, product=el,
                                       matrix=_matrix(np.array([0.0, 0.0, storey.elevation_m])))
        note(el, f"drawing {storey.sheet}",
             () if storey.height_source == "section" else (f"{GUESSED_HEIGHT} ({storey.height_source})",))
        storeys[storey.name] = el
        tally("storeys")

    heights = {s.name: s.height_m for s in building.storeys}
    for storey in building.storeys:
        floor = storey_slab(building, storey.name)
        storey_el = storeys.get(storey.name)
        if floor is None or storey_el is None:
            continue
        for index, ring in enumerate(_rings(floor), start=1):
            slab = root.create_entity(f, ifc_class="IfcSlab", name=f"Floor {storey.name} {index}",
                                      predefined_type="FLOOR")
            geometry.edit_object_placement(f, product=slab,
                                           matrix=_matrix(np.array([0.0, 0.0, storey.elevation_m - SLAB_M])))
            solid = f.createIfcExtrudedAreaSolid(
                _profile(f, ring), f.createIfcAxis2Placement3D(f.createIfcCartesianPoint([0.0, 0.0, 0.0]),
                                                               None, None),
                f.createIfcDirection([0.0, 0.0, 1.0]), float(SLAB_M))
            slab.Representation = f.createIfcProductDefinitionShape(
                None, None, [f.createIfcShapeRepresentation(body, "Body", "SweptSolid", [solid])])
            spatial.assign_container(f, products=[slab], relating_structure=storey_el)
            note(slab, f"drawing {storey.sheet}", (f"slab thickness {SLAB_M:.2f} m",))
            tally("slabs")
    for index, wall in enumerate(building.walls, start=1):
        storey_el = storeys.get(wall["storey"])
        if storey_el is None:
            continue
        axis = np.asarray(wall["axis"], dtype=float)
        length = float(np.hypot(*(axis[1] - axis[0])))
        if length <= 0:
            continue
        direction = (axis[1] - axis[0]) / length
        el = root.create_entity(f, ifc_class="IfcWallStandardCase", name=f"Wall {index}")
        el.ObjectType = "load-bearing" if wall["bearing"] else "partition"
        geometry.edit_object_placement(f, product=el, matrix=_matrix(np.array([axis[0][0], axis[0][1], 0.0]),
                                                                    direction))
        height = heights.get(wall["storey"], DEFAULT_STOREY_M)
        profile = f.createIfcRectangleProfileDef(
            "AREA", None, f.createIfcAxis2Placement2D(f.createIfcCartesianPoint([length / 2, 0.0]), None),
            float(length), float(wall["thickness_m"]))
        solid = f.createIfcExtrudedAreaSolid(
            profile, f.createIfcAxis2Placement3D(f.createIfcCartesianPoint([0.0, 0.0, 0.0]), None, None),
            f.createIfcDirection([0.0, 0.0, 1.0]), float(height))
        reps = [f.createIfcShapeRepresentation(body, "Body", "SweptSolid", [solid]),
                f.createIfcShapeRepresentation(
                    axis_ctx, "Axis", "Curve2D",
                    [f.createIfcPolyline([f.createIfcCartesianPoint([0.0, 0.0]),
                                          f.createIfcCartesianPoint([float(length), 0.0])])])]
        el.Representation = f.createIfcProductDefinitionShape(None, None, reps)
        spatial.assign_container(f, products=[el], relating_structure=storey_el)
        note(el, f"drawing {wall['sheet']}", (f"{GUESSED_HEIGHT}",))
        tally("walls")
        for opening in wall["openings"]:
            _write_opening(f, feature, geometry, root, spatial, pset, body, el, storey_el, wall, opening, note)
            tally(opening["kind"] + "s")

    for index, room in enumerate(building.rooms, start=1):
        storey_el = storeys.get(room["storey"])
        if storey_el is None:
            continue
        space = root.create_entity(f, ifc_class="IfcSpace", name=room.get("name") or f"Room {index}")
        space.PredefinedType = "SPACE"
        profile = _profile(f, np.asarray(room["outline"], dtype=float))
        solid = f.createIfcExtrudedAreaSolid(
            profile, f.createIfcAxis2Placement3D(f.createIfcCartesianPoint([0.0, 0.0, 0.0]), None, None),
            f.createIfcDirection([0.0, 0.0, 1.0]), float(heights.get(room["storey"], DEFAULT_STOREY_M)))
        geometry.edit_object_placement(f, product=space)
        space.Representation = f.createIfcProductDefinitionShape(
            None, None, [f.createIfcShapeRepresentation(body, "Body", "SweptSolid", [solid])])
        # a space is part of the storey, not something standing in it: IFC aggregates it
        aggregate.assign_object(f, products=[space], relating_object=storey_el)
        props = pset.add_pset(f, product=space, name="Archi_Source")
        pset.edit_pset(f, pset=props, properties={
            "Source": f"drawing {room['sheet']}", "Guessed": "nothing",
            "DrawnArea": float(room["area_m2"]),
            "LabelledArea": float(room["label_area_m2"]) if room.get("label_area_m2") else 0.0})
        tally("spaces")

    f.write(str(path))
    return counts


def _write_opening(f: Any, feature: Any, geometry: Any, root: Any, spatial: Any, pset: Any, body: Any,
                   wall_el: Any, storey_el: Any, wall: dict[str, Any], opening: dict[str, Any],
                   note: Any) -> None:
    """A void in the wall, and the door or window that fills it."""
    width = float(opening["width_m"])
    tall = float(max(opening["head_m"] - opening["sill_m"], 0.05))
    depth = float(wall["thickness_m"] + 0.2)
    void = root.create_entity(f, ifc_class="IfcOpeningElement", name=f"Opening {opening['kind']}")
    void.PredefinedType = "OPENING"
    at = np.array([float(opening["at_m"]), 0.0, float(opening["sill_m"])])
    geometry.edit_object_placement(f, product=void, matrix=_matrix(at), is_si=True)
    profile = f.createIfcRectangleProfileDef(
        "AREA", None, f.createIfcAxis2Placement2D(f.createIfcCartesianPoint([0.0, 0.0]), None), width, depth)
    solid = f.createIfcExtrudedAreaSolid(
        profile, f.createIfcAxis2Placement3D(f.createIfcCartesianPoint([0.0, 0.0, 0.0]), None, None),
        f.createIfcDirection([0.0, 0.0, 1.0]), tall)
    void.Representation = f.createIfcProductDefinitionShape(
        None, None, [f.createIfcShapeRepresentation(body, "Body", "SweptSolid", [solid])])
    feature.add_feature(f, feature=void, element=wall_el)
    if opening["kind"] not in ("door", "window"):
        note(void, f"drawing {wall['sheet']}", ("what kind of opening it is",))
        return
    cls = "IfcDoor" if opening["kind"] == "door" else "IfcWindow"
    el = root.create_entity(f, ifc_class=cls, name=f"{opening['kind'].title()} {width:.2f} m")
    el.OverallWidth, el.OverallHeight = width, tall
    geometry.edit_object_placement(f, product=el, matrix=_matrix(at), is_si=True)
    el.Representation = f.createIfcProductDefinitionShape(
        None, None, [f.createIfcShapeRepresentation(body, "Body", "SweptSolid", [solid])])
    feature.add_filling(f, opening=void, element=el)
    spatial.assign_container(f, products=[el], relating_structure=storey_el)
    guessed = [GUESSED_SILL] if opening.get("height_source") == "default" else []
    if opening["kind"] == "door" and not opening.get("swing"):
        guessed.append("which way the door opens")
    note(el, f"drawing {wall['sheet']}", guessed)


def _profile(f: Any, pts: np.ndarray) -> Any:
    """A closed profile from a ring of points, as IFC wants it: the first point repeated at the end."""
    ring = [f.createIfcCartesianPoint([float(x), float(y)]) for x, y in pts]
    return f.createIfcArbitraryClosedProfileDef("AREA", None, f.createIfcPolyline(ring + ring[:1]))


def _matrix(at: np.ndarray, direction: np.ndarray | None = None) -> np.ndarray:
    """A placement matrix at a point, with X along `direction` where one is given."""
    m = np.eye(4)
    if direction is not None:
        x = np.array([float(direction[0]), float(direction[1]), 0.0])
        n = np.linalg.norm(x)
        if n > 0:
            x = x / n
            m[:3, 0] = x
            m[:3, 1] = np.array([-x[1], x[0], 0.0])
    m[:3, 3] = at
    return m
