"""Printability checks on prepared parts."""

from __future__ import annotations

from typing import Any

import numpy as np
import trimesh

from .meshutil import face_gap, face_thickness, sample_faces
from .render import CRITICAL, GAP, MODEL, NOT_MEASURED, WARNING

THIN_FAIL_AREA_MM2 = 2.0  # thin patches larger than this fail the part
OVERHANG_WARN_AREA_MM2 = 50.0
OVERHANG_COS = np.cos(np.radians(45))  # faces steeper than 45 degrees past vertical, facing down
BED_CONTACT_MM = 0.3


def check_part(mesh: trimesh.Trimesh, profile: dict[str, Any], fits_bed: bool) -> tuple[dict[str, Any], np.ndarray]:
    """Return the result for one part and per-face colours for the thickness map."""
    min_wall, target, min_gap = profile["min_wall_mm"], profile["target_wall_mm"], profile["min_gap_mm"]
    notes: list[str] = []
    watertight = bool(mesh.is_watertight)
    volume_ok = bool(mesh.is_volume)

    # connected pieces by face adjacency (scipy), which also works on meshes that aren't closed
    bodies = trimesh.graph.connected_components(mesh.face_adjacency, nodes=np.arange(len(mesh.faces)),
                                                min_len=1, engine="scipy")
    floating = [b for b in bodies if mesh.vertices[mesh.faces[b].ravel()][:, 2].min() > BED_CONTACT_MM]

    idx = sample_faces(mesh)
    eps = 1e-4
    thick = face_thickness(mesh, idx, eps)
    gap = face_gap(mesh, idx, eps)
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
        notes.append("The mesh is not a closed solid. Run prepare_model again; if it repeats, re-export the model.")
    if not fits_bed:
        status = "fail"
        notes.append("The part does not fit the bed. Print at a smaller scale or on a larger printer.")
    if thin_area > THIN_FAIL_AREA_MM2:
        status = "fail"
        notes.append(f"{thin_area:.1f} mm² of surface is thinner than {min_wall} mm (red in the map). "
                     "Use thin_policy 'thicken', or print at a larger scale.")
    elif thin_area > 0:
        status = "warn" if status == "pass" else status
        notes.append(f"Small thin spots, {thin_area:.1f} mm² in total, below {min_wall} mm.")
    if gap_area > 0:
        status = "warn" if status == "pass" else status
        notes.append(f"{gap_area:.1f} mm² faces a gap narrower than {min_gap} mm (blue). Those openings will fuse.")
    if floating:
        status = "warn" if status == "pass" else status
        notes.append(f"{len(floating)} piece(s) do not touch the bed and need supports or gluing.")
    if overhang_area > OVERHANG_WARN_AREA_MM2:
        status = "warn" if status == "pass" else status
        notes.append(f"{overhang_area:.0f} mm² faces downward above the bed (window heads, cantilevers). "
                     "Short spans bridge; enable supports for cantilevers.")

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
        "faces_measured": int(len(idx)),
        "faces_total": int(len(mesh.faces)),
        "notes": notes,
    }
    return result, colors
