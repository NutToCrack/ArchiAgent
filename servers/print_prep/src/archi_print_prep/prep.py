"""Planning and preparation: which elements print, which are too thin, where storeys split.

Coordinates: element meshes arrive in metres, world space. The plan picks an origin
(centre of the kept geometry in XY, its lowest point in Z) and a factor k = 1000 / scale,
so model millimetres = (world metres - origin) * k.
"""

from __future__ import annotations

import json
import math
import re
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import manifold3d as mf
import numpy as np
import trimesh

from . import layout
from .config import (MAX_SCALE, MIN_SCALE, SUPPORTED_SCALES, ArchiError, Deadline, printer_profile, scale_defaults,
                     standard_scale_at_most)
from .ifc_reader import Element, IfcModel, Storey, assign_storeys_by_height
from .meshutil import element_thickness, fit_on_bed

BED_MARGIN_MM = 5.0
THIN_POLICIES = ("thicken", "drop", "keep")


# ----------------------------------------------------------------------------- options


@dataclass
class Options:
    scale: int
    profile: dict[str, Any]
    split_by_storey: bool
    drop_classes: list[str]
    drop_guids: list[str]
    storeys: list[str] | None
    thin_policy: str
    base_mm: float
    base_margin_mm: float = 3.0
    defaults_from: str = ""  # the preset whose defaults fill options left out, e.g. "1:200"

    @classmethod
    def build(
        cls,
        scale: int,
        printer_profile_id: str,
        split_by_storey: bool | None = None,
        drop_classes: list[str] | None = None,
        drop_guids: list[str] | None = None,
        storeys: list[str] | None = None,
        thin_policy: str | None = None,
        base_mm: float = 3.0,
    ) -> "Options":
        defaults = scale_defaults(scale)
        profile = printer_profile(printer_profile_id)
        policy = thin_policy or defaults["thin_policy"]
        if policy not in THIN_POLICIES:
            raise ArchiError(f"thin_policy must be one of {', '.join(THIN_POLICIES)}, not '{policy}'.")
        classes = list(defaults["drop_classes"] if drop_classes is None else drop_classes)
        bad = [c for c in classes if not re.fullmatch(r"Ifc[A-Za-z]+", c)]
        if bad:
            raise ArchiError(f"drop_classes must be IFC class names like IfcFurniture; got {', '.join(bad)}.")
        if not 0 <= base_mm <= 20:
            raise ArchiError(f"base_mm must be between 0 and 20 mm, not {base_mm}. Use 0 for no base.")
        return cls(
            scale=int(scale),
            profile=profile,
            split_by_storey=defaults["split_by_storey"] if split_by_storey is None else split_by_storey,
            drop_classes=classes,
            drop_guids=list(drop_guids or []),
            storeys=list(storeys) if storeys else None,
            thin_policy=policy,
            base_mm=float(base_mm),
            defaults_from=defaults["preset"],
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "scale": self.scale,
            "defaults_from": self.defaults_from,
            "printer_profile": self.profile["id"],
            "split_by_storey": self.split_by_storey,
            "drop_classes": self.drop_classes,
            "drop_guids": self.drop_guids,
            "storeys": self.storeys,
            "thin_policy": self.thin_policy,
            "base_mm": self.base_mm,
        }


# ----------------------------------------------------------------------------- plan


@dataclass
class ThinItem:
    el: Element
    storey: str
    thickness_m: float
    model_mm: float
    source: str
    action: str  # thicken | drop | keep
    reason: str = "thin"  # thin | tiny


@dataclass
class PartPlan:
    index: int
    name: str
    storey_names: list[str]
    z0_mm: float | None  # cut below this part; None for the bottom part
    z1_mm: float | None  # cut above; None for the top part
    size_mm: list[float] = field(default_factory=list)
    fit: dict[str, Any] = field(default_factory=dict)
    # the part's footprint corners and height in metres, so its fit can be checked at any scale
    footprint_m: np.ndarray | None = None
    height_m: float = 0.0


@dataclass
class Plan:
    options: Options
    model: IfcModel
    kept: list[Element]
    dropped_by_class: Counter
    dropped_by_guid: int
    origin_m: np.ndarray
    k: float
    size_mm: list[float]
    thin: list[ThinItem]
    parts: list[PartPlan]
    narrow_openings: list[dict[str, Any]]
    issues: list[str]

    @property
    def printable(self) -> list[Element]:
        dropped = {t.el.guid for t in self.thin if t.action == "drop"}
        return [e for e in self.kept if e.guid not in dropped]


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:30] or "part"


def thickness_of(el: Element) -> tuple[float | None, str]:
    if el.param_thickness_m:
        return el.param_thickness_m, el.param_source or "parameters"
    if el.geom_thickness_m is None:
        el.geom_thickness_m = element_thickness(el.verts, el.faces) or 0.0
    return (el.geom_thickness_m or None), "geometry"


def select(model: IfcModel, opts: Options) -> tuple[list[Element], Counter, int]:
    assign_storeys_by_height(model)
    by_guid = model.storey_by_guid()
    wanted_storeys: set[str] | None = None
    if opts.storeys:
        wanted_storeys = set()
        names = {s.name.lower(): s.guid for s in model.storeys}
        for s in opts.storeys:
            if s in by_guid:
                wanted_storeys.add(s)
            elif s.lower() in names:
                wanted_storeys.add(names[s.lower()])
            else:
                listed = ", ".join(st.name for st in model.storeys) or "none"
                raise ArchiError(f"No storey called '{s}'. The model's storeys are: {listed}.")
    drop_guids = set(opts.drop_guids)
    kept, by_class, by_guid_count = [], Counter(), 0
    for el in model.elements:
        if wanted_storeys is not None and el.storey_guid not in wanted_storeys:
            continue
        if el.guid in drop_guids:
            by_guid_count += 1
            continue
        hit = next((c for c in opts.drop_classes if c in el.class_chain), None)
        if hit:
            by_class[hit] += 1
            continue
        kept.append(el)
    return kept, by_class, by_guid_count


def is_roof(el: Element) -> bool:
    return "IfcRoof" in el.class_chain or ("IfcSlab" in el.class_chain and el.predefined_type == "ROOF")


def _storey_cuts(kept: list[Element], storeys: list[Storey], origin_z: float, k: float) -> list[tuple[str, float]]:
    """(label, cut height in model mm) for each storey that has kept elements, lowest first.

    A storey starts at the underside of its floor slab, so each part sits on its own slab
    and the storey below prints open at the top, which is what makes floors lift off.
    A roof in the top storey gets a cut of its own, so it prints as a lid.
    """
    groups: dict[str, list[Element]] = {}
    for el in kept:
        groups.setdefault(el.storey_guid or "", []).append(el)
    result: list[tuple[str, float]] = []
    top_group: list[Element] = []
    for s in storeys:
        els = groups.get(s.guid)
        if not els:
            continue
        top_group = els
        floor_slabs = []
        for el in els:
            if "IfcSlab" not in el.class_chain or is_roof(el) and len(els) > 1:
                continue
            lo, hi = el.bbox
            if abs(hi[2] - s.elevation_m) <= 1.0:
                floor_slabs.append(((hi[0] - lo[0]) * (hi[1] - lo[1]), lo[2]))
        z = max(floor_slabs)[1] if floor_slabs else s.elevation_m
        result.append((s.name, (z - origin_z) * k))
    roofs = [el for el in top_group if is_roof(el)]
    if roofs and result:
        z_roof = (min(float(el.verts[:, 2].min()) for el in roofs) - origin_z) * k
        if z_roof > result[-1][1] + 1.0:
            result.append(("Roof", z_roof))
    return result


def make_plan(model: IfcModel, opts: Options, deadline: Deadline) -> Plan:
    kept, by_class, by_guid = select(model, opts)
    if not kept:
        raise ArchiError(
            "Nothing is left to print after the filters. Check the storeys list and drop_classes "
            f"(dropped by class: {dict(by_class) or 'none'})."
        )
    lo, hi = model.bounds(kept)
    origin = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    k = 1000.0 / opts.scale
    size_mm = ((hi - lo) * k).round(1).tolist()
    prof = opts.profile
    storey_names = {s.guid: s.name for s in model.storeys}

    thin: list[ThinItem] = []
    for el in kept:
        deadline.check()
        t, source = thickness_of(el)
        if t is None:
            continue
        model_mm = t * k
        elo, ehi = el.bbox
        largest_mm = float((ehi - elo).max() * k)
        storey = storey_names.get(el.storey_guid or "", "no storey")
        if largest_mm < 2 * prof["min_wall_mm"]:
            action = "keep" if opts.thin_policy == "keep" else "drop"
            thin.append(ThinItem(el, storey, t, model_mm, source, action, reason="tiny"))
        elif model_mm < prof["min_wall_mm"]:
            thin.append(ThinItem(el, storey, t, model_mm, source, opts.thin_policy))
    thin.sort(key=lambda t: t.model_mm)

    issues: list[str] = []
    printable_guids = {e.guid for e in kept} - {t.el.guid for t in thin if t.action == "drop"}
    printable = [e for e in kept if e.guid in printable_guids]

    # storey parts
    if opts.split_by_storey and model.storeys:
        cuts = _storey_cuts(printable, model.storeys, origin[2], k)
    else:
        cuts = []
    parts: list[PartPlan] = []
    if len(cuts) <= 1:
        parts.append(PartPlan(1, "part-01-" + (_slug(cuts[0][0]) if cuts else "model"),
                              [c[0] for c in cuts] or ["whole model"], None, None))
    else:
        for i, (label, z) in enumerate(cuts):
            z0 = None if i == 0 else z
            z1 = cuts[i + 1][1] if i + 1 < len(cuts) else None
            parts.append(PartPlan(i + 1, f"part-{i + 1:02d}-{_slug(label)}", [label], z0, z1))
        # a cut that leaves less than a millimetre is merged into the part below
        merged: list[PartPlan] = []
        for p in parts:
            if merged and p.z0_mm is not None and merged[-1].z0_mm is not None and p.z0_mm - merged[-1].z0_mm < 1.0:
                merged[-1].storey_names += p.storey_names
                merged[-1].z1_mm = p.z1_mm
                continue
            merged.append(p)
        parts = merged
        for i, p in enumerate(parts):
            p.index = i + 1
            p.name = f"part-{i + 1:02d}-{_slug(p.storey_names[0])}"

    # estimated part sizes from element bounding boxes
    bed = tuple(prof["bed_mm"])
    boxes = [(((e.bbox[0] - origin) * k), ((e.bbox[1] - origin) * k)) for e in printable]
    for p in parts:
        z0 = -np.inf if p.z0_mm is None else p.z0_mm
        z1 = np.inf if p.z1_mm is None else p.z1_mm
        sel = [(a, b) for a, b in boxes if a[2] < z1 and b[2] > z0]
        if not sel:
            p.size_mm, p.fit = [0, 0, 0], {"fits": True, "rotation_deg": 0.0}
            continue
        a = np.min([s[0] for s in sel], axis=0)
        b = np.max([s[1] for s in sel], axis=0)
        zlo, zhi = max(a[2], z0), min(b[2], z1)
        pts = np.array([[x, y] for s0, s1 in sel for x in (s0[0], s1[0]) for y in (s0[1], s1[1])])
        p.footprint_m, p.height_m = pts / k, float(zhi - zlo) / k
        p.fit = part_fit(p, k, opts)
        p.size_mm = [round(v, 1) for v in (*p.fit["size_xy"], p.fit["height_mm"])]
        if not p.fit["fits"]:
            issues.append(
                f"{p.name} ({', '.join(p.storey_names)}) is {p.size_mm[0]:.0f} x {p.size_mm[1]:.0f} x "
                f"{p.size_mm[2]:.0f} mm and does not fit the {bed[0]} x {bed[1]} x {bed[2]} mm bed of "
                f"{prof['name']}. Print at a smaller scale or on a larger printer."
            )

    # openings that will close up
    narrow = []
    kept_by_guid = {e.guid: e for e in printable}
    for op in model.openings:
        host = kept_by_guid.get(op.host_guid or "")
        if host is None:
            continue
        ext = np.sort(trimesh.bounds.oriented_bounds(op.verts)[1])
        host_t, _ = thickness_of(host)
        dims = list(ext)
        if host_t:
            j = int(np.argmin([abs(d - host_t) for d in dims]))
            if abs(dims[j] - host_t) <= 0.3 * host_t + 0.25:
                dims.pop(j)
        gap_m = float(min(dims)) if dims else float(ext[1])
        if gap_m * k < prof["min_gap_mm"]:
            narrow.append({"guid": op.guid, "host": host.label(), "width_m": round(gap_m, 3),
                           "model_mm": round(gap_m * k, 2)})

    n_thicken = sum(t.action == "thicken" for t in thin)
    n_drop = sum(t.action == "drop" for t in thin)
    n_keep = sum(t.action == "keep" for t in thin)
    if n_thicken:
        issues.append(f"{n_thicken} elements are thinner than {prof['min_wall_mm']} mm at 1:{opts.scale} "
                      f"and will be thickened to {prof['target_wall_mm']} mm.")
    if n_drop:
        issues.append(f"{n_drop} elements are too small or too thin to print and will be left out.")
    if n_keep:
        issues.append(f"{n_keep} thin elements are kept as they are and will likely fail to print.")
    if narrow:
        issues.append(f"{len(narrow)} openings are narrower than the {prof['min_gap_mm']} mm minimum gap "
                      "and will close up in the print.")
    if model.no_geometry:
        issues.append(f"{len(model.no_geometry)} elements produced no geometry in IfcOpenShell and are missing.")

    return Plan(opts, model, kept, by_class, by_guid, origin, k, size_mm, thin, parts, narrow, issues)


def part_fit(p: PartPlan, k: float, opts: Options) -> dict[str, Any]:
    """Whether a planned part fits the bed at k = 1000 / scale; the bottom part carries the base."""
    if p.footprint_m is None:
        return {"fits": True, "rotation_deg": 0.0, "size_xy": [0.0, 0.0], "height_mm": 0.0}
    pts, height = p.footprint_m * k, p.height_m * k
    if p.index == 1 and opts.base_mm > 0:
        height += opts.base_mm
        m = opts.base_margin_mm
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        pts = np.vstack([pts, [lo[0] - m, lo[1] - m], [hi[0] + m, hi[1] + m]])
    return {**fit_on_bed(pts, height, tuple(opts.profile["bed_mm"]), BED_MARGIN_MM), "height_mm": height}


def fits_bed_at(plan: Plan, scale: int) -> bool:
    k = 1000.0 / scale
    return all(part_fit(p, k, plan.options)["fits"] for p in plan.parts)


def largest_scale_on_bed(plan: Plan) -> int | None:
    """The smallest denominator (biggest model) at which every part of this plan fits the bed, one per plate.

    Sizes shrink as the denominator grows, so a binary search finds it. None when nothing up to MAX_SCALE fits.
    The parts are the ones planned at the plan's own scale; storey cuts closer than 1 mm merge at small sizes.
    """
    if not fits_bed_at(plan, MAX_SCALE):
        return None
    lo, hi = MIN_SCALE, MAX_SCALE
    while lo < hi:
        mid = (lo + hi) // 2
        if fits_bed_at(plan, mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def scale_for_size(plan: Plan, target_mm: float) -> int:
    """The scale at which the model's longest horizontal side is at most target_mm."""
    lo, hi = plan.model.bounds(plan.kept)
    longest_m = float(max(hi[0] - lo[0], hi[1] - lo[1]))
    return min(max(math.ceil(longest_m * 1000.0 / target_mm - 1e-9), MIN_SCALE), MAX_SCALE)


def scale_choice(plan: Plan, how: str) -> dict[str, Any]:
    """The plan's scale, how it was chosen, and the scales nearby worth offering."""
    s = plan.options.scale
    on_bed = largest_scale_on_bed(plan)
    std = standard_scale_at_most(s)
    std_on_bed = standard_scale_at_most(on_bed) if on_bed else None
    return {
        "scale": s,
        "how": how,
        "defaults_from": plan.options.defaults_from,
        "standard_scale": std,
        "largest_scale_on_bed": on_bed,
        "largest_standard_scale_on_bed": std_on_bed,
    }


def other_scales(plan: Plan) -> dict[str, Any]:
    """How the same model fares at the presets and the useful scales around it: thin elements, size, bed fit."""
    out = {}
    lo, hi = plan.model.bounds(plan.kept)
    on_bed = largest_scale_on_bed(plan)
    wanted = {*SUPPORTED_SCALES, plan.options.scale}
    for s in (standard_scale_at_most(plan.options.scale), on_bed, standard_scale_at_most(on_bed) if on_bed else None):
        if s:
            wanted.add(s)
    for s in sorted(wanted):
        k = 1000.0 / s
        thin = 0
        for el in plan.kept:
            t, _ = thickness_of(el)
            if t and t * k < plan.options.profile["min_wall_mm"]:
                thin += 1
        out[f"1:{s}"] = {"thin_elements": thin, "size_mm": ((hi - lo) * k).round(0).tolist(),
                         "fits_bed": fits_bed_at(plan, s)}
    return out


# ----------------------------------------------------------------------------- solids


def _manifold(verts: np.ndarray, faces: np.ndarray) -> mf.Manifold | None:
    mesh = mf.Mesh(vert_properties=np.ascontiguousarray(verts, dtype=np.float32),
                   tri_verts=np.ascontiguousarray(faces, dtype=np.uint32))
    mesh.merge()
    man = mf.Manifold(mesh)
    if man.status() != mf.Error.NoError or man.is_empty() or man.volume() <= 0:
        return None
    return man


def element_solid(verts_mm: np.ndarray, faces: np.ndarray) -> tuple[mf.Manifold | None, str]:
    """A closed solid for one element: as exported, repaired, or as a last resort its convex hull."""
    tm = trimesh.Trimesh(vertices=verts_mm, faces=faces, process=True, validate=True)
    if len(tm.faces) == 0:
        return None, "empty"
    if tm.is_watertight:
        trimesh.repair.fix_normals(tm)
        man = _manifold(tm.vertices, tm.faces)
        if man is not None:
            return man, "ok"
    trimesh.repair.fill_holes(tm)
    trimesh.repair.fix_normals(tm)
    man = _manifold(tm.vertices, tm.faces)
    if man is not None:
        return man, "repaired"
    try:
        hull = mf.Manifold.hull_points(np.asarray(tm.vertices, dtype=np.float64))
        if not hull.is_empty() and hull.volume() > 0:
            return hull, "hull"
    except Exception:  # noqa: BLE001
        pass
    return None, "failed"


def thicken(man: mf.Manifold, verts_mm: np.ndarray, t_mm: float, target_mm: float) -> tuple[mf.Manifold, str]:
    """Grow a thin element to target_mm.

    Box-like elements (straight walls, slabs, columns) are scaled about their centre along
    the thin axes of their oriented bounding box, which keeps openings and length intact.
    Other shapes (curved or L-shaped walls) get a uniform offset instead.
    """
    to_origin, extents = trimesh.bounds.oriented_bounds(verts_mm)
    e_min = float(np.min(extents))
    if abs(e_min - t_mm) <= max(0.25 * t_mm, 0.05) or man.num_tri() > 4000:
        scale = np.ones(4)
        thin_axes = extents < target_mm
        scale[:3][thin_axes] = target_mm / np.maximum(extents[thin_axes], 1e-3)
        m = np.linalg.inv(to_origin) @ np.diag(scale) @ to_origin
        return man.transform(m[:3, :]), "scaled across its thickness"
    radius = max((target_mm - t_mm) / 2, 0.01)
    return man.minkowski_sum(mf.Manifold.sphere(radius, 8)), f"offset by {radius:.2f} mm"


TOUCH_OVERLAP_MM = 0.02


def overlap(man: mf.Manifold) -> mf.Manifold:
    """Grow an element by 0.01 mm per side, so elements that only touch (a column on a slab)
    fuse into one body in the union instead of staying separate shells."""
    bb = np.asarray(man.bounding_box(), dtype=np.float64)
    lo, hi = bb[:3], bb[3:]
    ext = np.maximum(hi - lo, 1e-6)
    s = (ext + TOUCH_OVERLAP_MM) / ext
    c = (lo + hi) / 2
    m = np.eye(4)
    m[:3, :3] = np.diag(s)
    m[:3, 3] = c - s * c
    return man.transform(m[:3, :])


def manifold_to_trimesh(man: mf.Manifold) -> trimesh.Trimesh:
    mesh = man.to_mesh()
    verts = np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3]
    return trimesh.Trimesh(vertices=verts, faces=np.asarray(mesh.tri_verts, dtype=np.int64), process=False)


def _clear_outputs(prep: Path) -> None:
    """Remove files an earlier prepare_model run wrote. Only Archi's own outputs are touched."""
    for pattern in ("part-*.stl", "plate-*.3mf"):
        for p in prep.glob(pattern):
            p.unlink()
    for name in ("manifest.json", "report.md", "printability.json"):
        (prep / name).unlink(missing_ok=True)
    if (prep / "previews").is_dir():
        shutil.rmtree(prep / "previews")


def build(plan: Plan, prep: Path, deadline: Deadline) -> dict[str, Any]:
    """Make the solids, cut them into parts, add the base, write STL files. Returns manifest data."""
    prof, opts, k = plan.options.profile, plan.options, plan.k
    target = float(prof["target_wall_mm"])
    thin_by_guid = {t.el.guid: t for t in plan.thin}
    solids: list[tuple[float, float, mf.Manifold]] = []  # (zmin, zmax) as exported, grown solid
    notes: list[str] = []
    thickened: list[dict[str, Any]] = []

    for el in plan.printable:
        deadline.check()
        verts_mm = (el.verts - plan.origin_m) * k
        man, how = element_solid(verts_mm, el.faces)
        if man is None:
            notes.append(f"Left out {el.label()}: its mesh is not a closed solid and could not be repaired.")
            continue
        if how == "repaired":
            notes.append(f"Closed holes in the mesh of {el.label()}.")
        elif how == "hull":
            notes.append(f"Used the convex hull of {el.label()}, because its mesh is open. Check it in the preview.")
        item = thin_by_guid.get(el.guid)
        if item is not None and item.action == "thicken":
            man, method = thicken(man, verts_mm, item.model_mm, target)
            thickened.append({
                "guid": el.guid, "name": el.name, "ifc_class": el.ifc_class, "storey": item.storey,
                "from_mm": round(item.model_mm, 2), "to_mm": target, "method": method,
            })
        solids.append((float(verts_mm[:, 2].min()), float(verts_mm[:, 2].max()), overlap(man)))

    if not solids:
        raise ArchiError("No element produced a closed solid. Re-export the model with a coarser level of detail.")

    # Each part is the union of the elements that reach into its height range, trimmed at the cuts.
    # Membership uses the exported heights, so a slab that only touches a cut from above never
    # leaves a skin over the rooms of the storey below.
    pieces: list[tuple[PartPlan, mf.Manifold]] = []
    for p in plan.parts:
        deadline.check()
        z0 = -np.inf if p.z0_mm is None else p.z0_mm
        z1 = np.inf if p.z1_mm is None else p.z1_mm
        members = [m for lo, hi, m in solids if min(hi, z1) - max(lo, z0) > 0.05]
        if not members:
            pieces.append((p, mf.Manifold()))
            continue
        piece = mf.Manifold.batch_boolean(members, mf.OpType.Add)
        if p.z0_mm is not None:
            piece = piece.trim_by_plane((0.0, 0.0, 1.0), float(p.z0_mm))
        if p.z1_mm is not None:
            piece = piece.trim_by_plane((0.0, 0.0, -1.0), -float(p.z1_mm))
        pieces.append((p, piece))

    if opts.base_mm > 0 and pieces:
        boxes = np.array([m.bounding_box() for _, m in pieces if not m.is_empty()], dtype=np.float64)
        lo, hi = boxes[:, :3].min(axis=0), boxes[:, 3:].max(axis=0)
        m = opts.base_margin_mm
        base = mf.Manifold.cube([hi[0] - lo[0] + 2 * m, hi[1] - lo[1] + 2 * m, opts.base_mm + 0.05])
        base = base.translate([lo[0] - m, lo[1] - m, lo[2] - opts.base_mm])
        first_plan, first = pieces[0]
        pieces[0] = (first_plan, mf.Manifold.batch_boolean([first, base], mf.OpType.Add))

    _clear_outputs(prep)
    parts_out = []
    bed = tuple(prof["bed_mm"])
    for pp, man in pieces:
        deadline.check()
        if man.is_empty():
            notes.append(f"{pp.name} ({', '.join(pp.storey_names)}) came out empty and was skipped.")
            continue
        tm = manifold_to_trimesh(man)
        z_offset = float(tm.bounds[0][2])
        tm.apply_translation([0.0, 0.0, -z_offset])
        path = prep / f"{pp.name}.stl"
        tm.export(path)
        size = (tm.bounds[1] - tm.bounds[0]).tolist()
        fit = fit_on_bed(tm.vertices[:, :2], size[2], bed, BED_MARGIN_MM)
        parts_out.append({
            "name": pp.name,
            "file": path.name,
            "storeys": pp.storey_names,
            "size_mm": [round(v, 1) for v in size],
            "triangles": int(len(tm.faces)),
            "volume_cm3": round(float(man.volume()) / 1000.0, 2),
            "bodies": len(man.decompose()),
            "z_offset_mm": round(z_offset, 3),
            "fits_bed": bool(fit["fits"]),
            "bed_rotation_deg": fit["rotation_deg"],
        })
        if not fit["fits"]:
            notes.append(f"{pp.name} is {size[0]:.0f} x {size[1]:.0f} x {size[2]:.0f} mm and does not fit the "
                         f"{bed[0]} x {bed[1]} x {bed[2]} mm bed. Print at a smaller scale or on a larger printer.")
    return {"parts": parts_out, "thickened": thickened, "notes": notes}


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
