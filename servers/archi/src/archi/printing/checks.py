"""Printability checks on prepared parts."""

from __future__ import annotations

from typing import Any

import numpy as np
import trimesh

from ..i18n import tr
from ..model.meshutil import face_gap, face_thickness, sample_faces
from ..render import CRITICAL, GAP, MODEL, NOT_MEASURED, WARNING

THIN_FAIL_AREA_MM2 = 2.0  # thin patches larger than this fail the part
OVERHANG_WARN_AREA_MM2 = 50.0
OVERHANG_COS = np.cos(np.radians(45))  # faces steeper than 45 degrees past vertical, facing down
BED_CONTACT_MM = 0.3
SOLID_WARN_MM3 = 20000.0  # 20 cm3: above this, printing a part solid in resin is worth saying something about


def check_part(mesh: trimesh.Trimesh, profile: dict[str, Any], fits_bed: bool, site: bool = False
               ) -> tuple[dict[str, Any], np.ndarray]:
    """Return the result for one part and per-face colours for the thickness map.

    site: the part is a site model tile, so the advice names build_site's options, not prepare_model's.
    """
    min_wall, target, min_gap = profile["min_wall_mm"], profile["target_wall_mm"], profile["min_gap_mm"]
    # Resin fails differently from filament. Nothing is extruded, so a narrow gap does not fuse: it holds resin
    # that will not drain and webs as it cures. And a part is printed tilted on supports, so a downward face is
    # the normal case rather than a warning; what matters instead is that a big solid block shrinks, warps and
    # wastes resin, and wants hollowing with drain holes.
    resin = profile.get("technology", "fdm") == "sla"
    notes: list[str] = []
    watertight = bool(mesh.is_watertight)
    volume_ok = bool(mesh.is_volume)

    # connected pieces by face adjacency (scipy), which also works on meshes that aren't closed
    bodies = trimesh.graph.connected_components(mesh.face_adjacency, nodes=np.arange(len(mesh.faces)),
                                                min_len=1, engine="scipy")
    floating = [b for b in bodies if mesh.vertices[mesh.faces[b].ravel()][:, 2].min() > BED_CONTACT_MM]

    idx = sample_faces(mesh)
    eps = 1e-4
    thick = face_thickness(mesh, idx, eps, open_sides=site)  # a tile's cut sides are not walls
    gap = face_gap(mesh, idx, eps, open_sides=site)
    areas = mesh.area_faces[idx]
    finite_t = np.isfinite(thick)
    thin = finite_t & (thick < min_wall * 0.95)
    below_target = finite_t & ~thin & (thick < target * 0.95)
    narrow = np.isfinite(gap) & (gap < min_gap * 0.95)

    centers = mesh.triangles_center[idx]
    down = mesh.face_normals[idx][:, 2] < -OVERHANG_COS
    overhang = down & (centers[:, 2] > BED_CONTACT_MM)

    colors = np.tile(MODEL, (len(mesh.faces), 1))
    if len(idx) < len(mesh.faces):
        colors[:] = np.array(NOT_MEASURED) / 255
        colors[idx] = MODEL
    colors[idx[below_target]] = np.array(WARNING) / 255
    colors[idx[narrow]] = np.array(GAP) / 255
    colors[idx[thin]] = np.array(CRITICAL) / 255

    thin_area = float(areas[thin].sum())
    gap_area = float(areas[narrow].sum())
    overhang_area = float(areas[overhang].sum())
    min_t = float(thick[finite_t].min()) if finite_t.any() else None

    status = "pass"
    if not watertight or not volume_ok:
        status = "fail"
        notes.append(tr("check.not_closed_site" if site else "check.not_closed"))
    if not fits_bed:
        status = "fail"
        notes.append(tr("check.not_fit"))
    if thin_area > THIN_FAIL_AREA_MM2:
        status = "fail"
        notes.append(tr("check.thin_fail_site" if site else "check.thin_fail", area=float(thin_area),
                        min=float(min_wall)))
    elif thin_area > 0:
        status = "warn" if status == "pass" else status
        notes.append(tr("check.thin_warn", area=float(thin_area), min=float(min_wall)))
    if gap_area > 0:
        status = "warn" if status == "pass" else status
        notes.append(tr("check.gap_resin" if resin else "check.gap", area=float(gap_area), gap=float(min_gap)))
    if floating:
        status = "warn" if status == "pass" else status
        notes.append(tr("check.floating", n=len(floating)))
    if overhang_area > OVERHANG_WARN_AREA_MM2 and not resin:
        status = "warn" if status == "pass" else status
        notes.append(tr("check.overhang", area=float(overhang_area)))
    solid_mm3 = float(mesh.volume) if volume_ok else 0.0
    if resin and solid_mm3 > SOLID_WARN_MM3:
        status = "warn" if status == "pass" else status
        notes.append(tr("check.resin_solid", volume=round(solid_mm3 / 1000, 1), wall=float(target)))

    result = {
        "status": status,
        "watertight": watertight,
        "is_volume": volume_ok,
        "bodies": len(bodies),
        "floating_bodies": len(floating),
        "min_thickness_mm": round(min_t, 2) if min_t is not None else None,
        "thin_area_mm2": round(thin_area, 2),
        "below_target_area_mm2": round(float(areas[below_target].sum()), 2),
        "narrow_gap_area_mm2": round(gap_area, 2),
        "overhang_area_mm2": round(overhang_area, 1),
        **({"solid_volume_cm3": round(solid_mm3 / 1000, 1)} if resin else {}),
        "faces_measured": int(len(idx)),
        "faces_total": int(len(mesh.faces)),
        "notes": notes,
    }
    return result, colors
