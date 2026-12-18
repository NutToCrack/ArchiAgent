"""Read an IFC export: storeys, elements with world-space meshes, thickness parameters.

The file is opened for reading only. Nothing here writes to the source.
Geometry comes out of IfcOpenShell in metres, in world coordinates.
"""

from __future__ import annotations

import multiprocessing
import threading
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import ifcopenshell
import ifcopenshell.geom
import ifcopenshell.util.element as ue
import ifcopenshell.util.placement as up
import ifcopenshell.util.shape as us
import ifcopenshell.util.unit as uu
import numpy as np

from ..config import ALWAYS_SKIP, ArchiError, Deadline, Limits


@dataclass
class Storey:
    guid: str
    name: str
    elevation_m: float  # world z of the storey placement


@dataclass
class Element:
    guid: str
    step_id: int
    ifc_class: str
    name: str
    class_chain: frozenset[str]  # own class, its supertypes, and the classes of aggregate parents
    storey_guid: str | None
    verts: np.ndarray  # (n, 3) float64, metres, world
    faces: np.ndarray  # (m, 3) int64
    param_thickness_m: float | None = None
    param_source: str | None = None
    predefined_type: str | None = None
    host_guid: str | None = None  # openings only: the element the opening cuts
    geom_thickness_m: float | None = field(default=None, repr=False)  # filled in by analysis

    @property
    def bbox(self) -> tuple[np.ndarray, np.ndarray]:
        return self.verts.min(axis=0), self.verts.max(axis=0)

    def label(self) -> str:
        name = f" '{self.name}'" if self.name else ""
        return f"{self.ifc_class}{name} ({self.guid})"


@dataclass
class IfcModel:
    path: Path
    schema: str
    length_unit_m: float
    storeys: list[Storey]
    elements: list[Element]  # every product with body geometry, minus ALWAYS_SKIP
    openings: list[Element]
    counts_by_class: dict[str, int]  # all products with a representation
    no_geometry: list[str]  # products that had a representation but produced no mesh
    triangles: int

    def storey_by_guid(self) -> dict[str, Storey]:
        return {s.guid: s for s in self.storeys}

    def bounds(self, elements: list[Element] | None = None) -> tuple[np.ndarray, np.ndarray]:
        els = self.elements if elements is None else elements
        if not els:
            raise ArchiError("The model has no printable geometry left. Check drop_classes and the storeys filter.")
        lo = np.min([e.verts.min(axis=0) for e in els], axis=0)
        hi = np.max([e.verts.max(axis=0) for e in els], axis=0)
        return lo, hi


def _class_chain(schema: ifcopenshell.ifcopenshell_wrapper.schema_definition, cls: str) -> set[str]:
    out = set()
    decl = schema.declaration_by_name(cls)
    while decl is not None:
        out.add(decl.name())
        decl = decl.supertype()
    return out


def _storey_of(el, storey_ids: set[int]):
    """Walk containment and aggregation up to a storey, if there is one."""
    node, seen = el, 0
    while node is not None and seen < 20:
        seen += 1
        if node.id() in storey_ids:
            return node
        container = ue.get_container(node)
        if container is not None:
            node = container
            continue
        node = ue.get_aggregate(node) or ue.get_nest(node)
    return None


def _ancestor_classes(el) -> list[str]:
    out, node, seen = [], ue.get_aggregate(el) or ue.get_nest(el), 0
    while node is not None and seen < 20 and node.is_a("IfcElement"):
        out.append(node.is_a())
        node = ue.get_aggregate(node) or ue.get_nest(node)
        seen += 1
    return out


def _param_thickness(el, unit: float) -> tuple[float | None, str | None]:
    try:
        mat = ue.get_material(el, should_skip_usage=True)
    except Exception:  # noqa: BLE001 - broken material assignments are common in exports
        mat = None
    if mat is not None and mat.is_a("IfcMaterialLayerSet"):
        total = sum(float(layer.LayerThickness or 0) for layer in mat.MaterialLayers)
        if total > 0:
            return total * unit, "material layers"
    if el.is_a("IfcWall"):
        for qto_name, qto in ue.get_psets(el, qtos_only=True).items():
            width = qto.get("Width")
            if isinstance(width, (int, float)) and width > 0:
                return float(width) * unit, f"{qto_name}.Width"
    return None, None


def _load(path: Path, limits: Limits, deadline: Deadline) -> IfcModel:
    try:
        f = ifcopenshell.open(str(path))
    except Exception as exc:  # noqa: BLE001
        raise ArchiError(f"IfcOpenShell could not read {path.name}: {exc}. Re-export the model as IFC4 or IFC2x3.") from exc
    schema_def = ifcopenshell.ifcopenshell_wrapper.schema_by_name(f.schema)
    unit = uu.calculate_unit_scale(f)

    storeys = []
    for s in f.by_type("IfcBuildingStorey"):
        try:
            z = float(up.get_local_placement(s.ObjectPlacement)[2, 3]) * unit
        except Exception:  # noqa: BLE001
            z = float(s.Elevation or 0) * unit
        storeys.append(Storey(guid=s.GlobalId, name=s.Name or s.LongName or f"#{s.id()}", elevation_m=z))
    storeys.sort(key=lambda s: s.elevation_m)
    storey_ids = {f.by_guid(s.guid).id() for s in storeys}

    products = [p for p in f.by_type("IfcProduct") if getattr(p, "Representation", None)]
    counts = Counter(p.is_a() for p in products)
    wanted = [p for p in products if not any(p.is_a(c) for c in ALWAYS_SKIP) or p.is_a("IfcOpeningElement")]

    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    settings.set("apply-default-materials", False)

    by_id = {p.id(): p for p in wanted}
    meshes: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    triangles = 0
    if wanted:
        it = ifcopenshell.geom.iterator(settings, f, max(1, multiprocessing.cpu_count() - 1), include=wanted)
        if it.initialize():
            while True:
                deadline.check()
                shape = it.get()
                verts = np.asarray(us.get_vertices(shape.geometry), dtype=np.float64).reshape(-1, 3)
                faces = np.asarray(us.get_faces(shape.geometry), dtype=np.int64).reshape(-1, 3)
                if len(faces):
                    meshes[shape.id] = (verts, faces)
                    triangles += len(faces)
                    if triangles > limits.max_triangles:
                        raise ArchiError(
                            f"The model has more than {limits.max_triangles:,} triangles. Export a simpler view "
                            "(no furniture, coarse detail level), fewer storeys, or raise ARCHI_MAX_TRIANGLES."
                        )
                if not it.next():
                    break

    elements, openings, no_geometry = [], [], []
    for pid, p in by_id.items():
        if pid not in meshes:
            if not p.is_a("IfcOpeningElement"):
                no_geometry.append(f"{p.is_a()} ({p.GlobalId})")
            continue
        verts, faces = meshes[pid]
        chain = _class_chain(schema_def, p.is_a())
        for anc in _ancestor_classes(p):
            chain |= _class_chain(schema_def, anc)
        storey = _storey_of(p, storey_ids)
        el = Element(
            guid=p.GlobalId,
            step_id=pid,
            ifc_class=p.is_a(),
            name=p.Name or "",
            class_chain=frozenset(chain),
            storey_guid=storey.GlobalId if storey is not None else None,
            verts=verts,
            faces=faces,
        )
        if p.is_a("IfcOpeningElement"):
            voids = getattr(p, "VoidsElements", None) or []
            el.host_guid = voids[0].RelatingBuildingElement.GlobalId if voids else None
            openings.append(el)
            continue
        el.param_thickness_m, el.param_source = _param_thickness(p, unit)
        try:
            el.predefined_type = ue.get_predefined_type(p)
        except Exception:  # noqa: BLE001
            el.predefined_type = None
        elements.append(el)

    elements.sort(key=lambda e: e.step_id)
    return IfcModel(
        path=path,
        schema=f.schema,
        length_unit_m=unit,
        storeys=storeys,
        elements=elements,
        openings=openings,
        counts_by_class=dict(sorted(counts.items())),
        no_geometry=sorted(no_geometry),
        triangles=triangles,
    )


_cache: dict[tuple[str, int, int], IfcModel] = {}
_cache_lock = threading.Lock()


def load_model(path: Path, limits: Limits, deadline: Deadline) -> IfcModel:
    """Load and tessellate once per file version. Keeps the two most recent models in memory."""
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    with _cache_lock:
        if key in _cache:
            return _cache[key]
    model = _load(path, limits, deadline)
    with _cache_lock:
        _cache[key] = model
        while len(_cache) > 2:
            _cache.pop(next(iter(_cache)))
    return model


def assign_storeys_by_height(model: IfcModel) -> None:
    """Elements with no storey go to the storey whose elevation is just below their base."""
    if not model.storeys:
        return
    elevations = np.array([s.elevation_m for s in model.storeys])
    for el in model.elements:
        if el.storey_guid is None:
            zmin = float(el.verts[:, 2].min())
            idx = int(np.searchsorted(elevations, zmin + 0.05, side="right") - 1)
            el.storey_guid = model.storeys[max(idx, 0)].guid
