"""Build small IFC4 reference models for tests.

The models use millimetre project units, like most Archicad and Revit exports,
so the tests also cover unit conversion. Run directly to write them to a folder:

    python tests/fixtures/make_models.py out_dir
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import ifcopenshell
import ifcopenshell.api.aggregate as aggregate
import ifcopenshell.api.context as context
import ifcopenshell.api.feature as feature
import ifcopenshell.api.geometry as geometry
import ifcopenshell.api.material as material
import ifcopenshell.api.project as project
import ifcopenshell.api.pset as pset
import ifcopenshell.api.root as root
import ifcopenshell.api.spatial as spatial
import ifcopenshell.api.unit as unit
import numpy as np


class Builder:
    def __init__(self, name: str):
        self.f = project.create_file(version="IFC4")
        f = self.f
        self.project = root.create_entity(f, ifc_class="IfcProject", name=name)
        unit.assign_unit(f)  # millimetres
        model = context.add_context(f, context_type="Model")
        self.body = context.add_context(
            f, context_type="Model", context_identifier="Body", target_view="MODEL_VIEW", parent=model
        )
        self.site = root.create_entity(f, ifc_class="IfcSite", name="Site")
        self.building = root.create_entity(f, ifc_class="IfcBuilding", name="Building")
        aggregate.assign_object(f, products=[self.site], relating_object=self.project)
        aggregate.assign_object(f, products=[self.building], relating_object=self.site)
        for p in (self.site, self.building):
            geometry.edit_object_placement(f, product=p)

    def storey(self, name: str, elevation_m: float):
        s = root.create_entity(self.f, ifc_class="IfcBuildingStorey", name=name)
        s.Elevation = elevation_m * 1000.0
        aggregate.assign_object(self.f, products=[s], relating_object=self.building)
        m = np.eye(4)
        m[2, 3] = elevation_m
        geometry.edit_object_placement(self.f, product=s, matrix=m)
        return s

    @staticmethod
    def _matrix(x: float, y: float, z: float, angle: float = 0.0) -> np.ndarray:
        c, s = math.cos(angle), math.sin(angle)
        m = np.eye(4)
        m[:2, :2] = [[c, -s], [s, c]]
        m[:3, 3] = [x, y, z]
        return m

    def _place(self, el, storey, matrix):
        geometry.edit_object_placement(self.f, product=el, matrix=matrix)
        spatial.assign_container(self.f, products=[el], relating_structure=storey)

    def wall(self, storey, p0, p1, z, height, thickness, name="Wall", cls="IfcWall", layers=True, qto=False):
        """Wall centred on the line p0 -> p1, extended by half its thickness at both ends."""
        f = self.f
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        length = math.hypot(dx, dy)
        ang = math.atan2(dy, dx)
        ux, uy = dx / length, dy / length
        start = (p0[0] - ux * thickness / 2, p0[1] - uy * thickness / 2)
        w = root.create_entity(f, ifc_class=cls, name=name)
        rep = geometry.add_wall_representation(
            f, context=self.body, length=length + thickness, height=height, thickness=thickness, offset=-thickness / 2
        )
        geometry.assign_representation(f, product=w, representation=rep)
        self._place(w, storey, self._matrix(start[0], start[1], z, ang))
        if layers:
            mat = material.add_material(f, name=f"Masonry {thickness * 1000:.0f}")
            layer_set = material.add_material_set(f, name=f"Wall {thickness * 1000:.0f}", set_type="IfcMaterialLayerSet")
            layer = material.add_layer(f, layer_set=layer_set, material=mat)
            material.edit_layer(f, layer=layer, attributes={"LayerThickness": thickness * 1000.0})
            material.assign_material(f, products=[w], type="IfcMaterialLayerSet", material=layer_set)
        if qto:
            q = pset.add_qto(f, product=w, name="Qto_WallBaseQuantities")
            pset.edit_qto(f, qto=q, properties={"Width": thickness * 1000.0, "Height": height * 1000.0})
        return w, (start, ang, length + thickness)

    def opening(self, wall_info, storey, wall, along: float, sill: float, width: float, height: float,
                thickness: float, filling: str | None = None):
        f = self.f
        start, ang, _ = wall_info
        ux, uy = math.cos(ang), math.sin(ang)
        x, y = start[0] + ux * along, start[1] + uy * along
        op = root.create_entity(f, ifc_class="IfcOpeningElement", name="Opening")
        rep = geometry.add_wall_representation(
            f, context=self.body, length=width, height=height, thickness=thickness + 0.2, offset=-(thickness + 0.2) / 2
        )
        geometry.assign_representation(f, product=op, representation=rep)
        geometry.edit_object_placement(f, product=op, matrix=self._matrix(x, y, sill, ang))
        feature.add_feature(f, feature=op, element=wall)
        if filling:
            fill = root.create_entity(f, ifc_class=filling, name=filling[3:])
            frep = geometry.add_wall_representation(
                f, context=self.body, length=width, height=height, thickness=0.05, offset=-0.025
            )
            geometry.assign_representation(f, product=fill, representation=frep)
            self._place(fill, storey, self._matrix(x, y, sill, ang))
            feature.add_filling(f, opening=op, element=fill)
        return op

    def slab(self, storey, polyline, z_top, depth, name="Slab", predefined="FLOOR"):
        f = self.f
        s = root.create_entity(f, ifc_class="IfcSlab", name=name, predefined_type=predefined)
        rep = geometry.add_slab_representation(f, context=self.body, depth=depth, polyline=polyline)
        geometry.assign_representation(f, product=s, representation=rep)
        self._place(s, storey, self._matrix(0, 0, z_top - depth))
        mat = material.add_material(f, name=f"Concrete {depth * 1000:.0f}")
        layer_set = material.add_material_set(f, name=f"Slab {depth * 1000:.0f}", set_type="IfcMaterialLayerSet")
        layer = material.add_layer(f, layer_set=layer_set, material=mat)
        material.edit_layer(f, layer=layer, attributes={"LayerThickness": depth * 1000.0})
        material.assign_material(f, products=[s], type="IfcMaterialLayerSet", material=layer_set)
        return s

    def box(self, storey, cls, x, y, z, sx, sy, sz, name=None):
        """An axis-aligned box element (furniture, columns, proxies)."""
        f = self.f
        el = root.create_entity(f, ifc_class=cls, name=name or cls[3:])
        rep = geometry.add_wall_representation(f, context=self.body, length=sx, height=sz, thickness=sy)
        geometry.assign_representation(f, product=el, representation=rep)
        self._place(el, storey, self._matrix(x, y, z))
        return el

    def space(self, storey, x, y, z, sx, sy, sz):
        f = self.f
        sp = root.create_entity(f, ifc_class="IfcSpace", name="Room")
        rep = geometry.add_wall_representation(f, context=self.body, length=sx, height=sz, thickness=sy)
        geometry.assign_representation(f, product=sp, representation=rep)
        geometry.edit_object_placement(f, product=sp, matrix=self._matrix(x, y, z))
        aggregate.assign_object(f, products=[sp], relating_object=storey)
        return sp

    def write(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f.write(str(path))
        return path


def _ring(b: Builder, storey, w: float, d: float, z: float, height: float, thickness: float, qto=False):
    corners = [(0, 0), (w, 0), (w, d), (0, d)]
    walls = []
    for i in range(4):
        walls.append(b.wall(storey, corners[i], corners[(i + 1) % 4], z, height, thickness,
                            name=f"Exterior {i + 1}", qto=qto))
    return walls


def build_house(path: Path) -> Path:
    """One storey, 10 x 8 m: exterior walls 300 mm, an 80 mm partition, door, windows, furniture, railing."""
    b = Builder("House")
    s0 = b.storey("Ground Floor", 0.0)
    w, d, h = 10.0, 8.0, 3.0
    b.slab(s0, [(-0.15, -0.15), (w + 0.15, -0.15), (w + 0.15, d + 0.15), (-0.15, d + 0.15)], 0.0, 0.25, name="Ground slab")
    walls = _ring(b, s0, w, d, 0.0, h, 0.30, qto=True)
    south, south_info = walls[0]
    b.opening(south_info, s0, south, along=1.0, sill=0.0, width=1.0, height=2.1, thickness=0.30, filling="IfcDoor")
    b.opening(south_info, s0, south, along=4.0, sill=0.9, width=1.5, height=1.4, thickness=0.30, filling="IfcWindow")
    b.opening(south_info, s0, south, along=7.0, sill=0.9, width=1.5, height=1.4, thickness=0.30, filling="IfcWindow")
    b.wall(s0, (5.0, 0.15), (5.0, d - 0.15), 0.0, h, 0.08, name="Partition 80")
    b.box(s0, "IfcFurniture", 1.0, 5.0, 0.0, 2.0, 0.9, 0.75, name="Table")
    b.space(s0, 0.2, 0.2, 0.0, 4.6, 7.6, 3.0)
    b.slab(s0, [(-0.15, -0.15), (w + 0.15, -0.15), (w + 0.15, d + 0.15), (-0.15, d + 0.15)], h + 0.30, 0.30,
           name="Roof slab", predefined="ROOF")
    b.wall(s0, (0.0, 0.0), (w, 0.0), h + 0.30, 1.0, 0.05, name="Roof railing", cls="IfcRailing", layers=False)
    return b.write(path)


def build_tower(path: Path, storeys: int = 4, storey_height: float = 3.0) -> Path:
    """A building of several storeys, 12 x 9 m, with columns and a thin partition on each floor."""
    b = Builder("Tower")
    w, d, slab = 12.0, 9.0, 0.25
    outline = [(-0.125, -0.125), (w + 0.125, -0.125), (w + 0.125, d + 0.125), (-0.125, d + 0.125)]
    for i in range(storeys):
        z = i * storey_height
        s = b.storey(f"Level {i}", z)
        b.slab(s, outline, z, slab, name=f"Floor {i}")
        _ring(b, s, w, d, z, storey_height - slab, 0.25)
        b.wall(s, (6.0, 0.125), (6.0, d - 0.125), z, storey_height - slab, 0.10, name=f"Partition {i}")
        for cx in (3.0, 9.0):
            b.box(s, "IfcColumn", cx - 0.15, 4.35, z, 0.3, 0.3, storey_height - slab, name="Column 300")
    roof = b.storey("Roof", storeys * storey_height)
    b.slab(roof, outline, storeys * storey_height, 0.3, name="Roof", predefined="ROOF")
    return b.write(path)


def build_massing(path: Path) -> Path:
    """Ten massing blocks as building element proxies, the way urban studies often arrive."""
    b = Builder("Massing")
    s0 = b.storey("Site level", 0.0)
    rng = np.random.default_rng(7)
    for i in range(10):
        x, y = (i % 5) * 22.0, (i // 5) * 30.0
        sx, sy, sz = rng.uniform(10, 18), rng.uniform(12, 22), rng.uniform(9, 30)
        b.box(s0, "IfcBuildingElementProxy", x, y, 0.0, float(sx), float(sy), float(sz), name=f"Block {i + 1}")
    return b.write(path)


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "reference-models")
    for name, fn in (("house.ifc", build_house), ("tower.ifc", build_tower), ("massing.ifc", build_massing)):
        print(fn(out / name))
