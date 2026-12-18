"""The six tools as plain functions. server.py wraps them for MCP; tests call them directly.

Each returns ToolOutput: structured data, a one-line summary, and any preview images.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PIL import Image

from . import render
from .printing import checks, layout, pack, prep
from .config import ArchiError, Deadline, env_limits
from .i18n import t, tr
from .model.ifc_reader import load_model
from .jobs import (
    PREP_DIR,
    ensure_job_for_source,
    find_exports,
    job_dir,
    job_id_for_source,
    jobs_dir,
    prep_dir,
    read_manifest,
    require_ifc,
    sha256,
)
from .printing.report import write_report
from .printing.threemf import write_3mf

PREVIEW_SIZE = (960, 640)
VIEW_NAMES = ("axo", "top", "front", "section", "exploded", "plans")


@dataclass
class ToolOutput:
    data: dict[str, Any]
    summary: str
    images: list[Path] = field(default_factory=list)
    job_id: str | None = None


def _rel(path: Path) -> str:
    try:
        return path.relative_to(jobs_dir()).as_posix()
    except ValueError:
        return str(path)


# ----------------------------------------------------------------------------- inspect


def inspect_model(path: str | None = None) -> ToolOutput:
    limits = env_limits()
    exports = find_exports()
    if path is None:
        if not exports:
            root = jobs_dir()
            return ToolOutput(
                {"found": False, "jobs_dir": str(root), "inbox": str(root / "inbox"), "other_exports": []},
                tr("inspect.none", root=str(root), inbox=str(root / "inbox")),
            )
    src = require_ifc(str(exports[0]) if path is None else path, limits.max_ifc_mb)
    model = load_model(src, limits, Deadline(limits.max_seconds, "inspect_model"))
    per_storey: dict[str, int] = {}
    for el in model.elements:
        per_storey[el.storey_guid or ""] = per_storey.get(el.storey_guid or "", 0) + 1
    if model.elements:
        lo, hi = model.bounds()
        size = (hi - lo).round(2).tolist()
    else:
        size = [0.0, 0.0, 0.0]
    data = {
        "found": True,
        "path": _rel(src),
        "job_id": job_id_for_source(src),
        "file_mb": round(src.stat().st_size / 1e6, 2),
        "ifc_schema": model.schema,
        "length_unit_m": model.length_unit_m,
        "storeys": [{"name": s.name, "guid": s.guid, "elevation_m": round(s.elevation_m, 3),
                     "elements": per_storey.get(s.guid, 0)} for s in model.storeys],
        "elements_without_storey": per_storey.get("", 0),
        "counts_by_class": model.counts_by_class,
        "size_m": size,
        "triangles": model.triangles,
        "no_geometry": model.no_geometry[:20],
        "other_exports": [_rel(p) for p in exports if p != src][:5],
    }
    summary = tr("inspect.summary", name=src.name, schema=model.schema,
                storeys=tr("n.storeys", n=len(model.storeys)), n_storeys=len(model.storeys),
                elements=tr("n.elements", n=len(model.elements)), n_elements=len(model.elements),
                x=float(size[0]), y=float(size[1]), z=float(size[2]))
    return ToolOutput(data, summary, job_id=data["job_id"])


# ----------------------------------------------------------------------------- plan


def _options(scale, printer_profile, split_by_storey, drop_classes, drop_guids, storeys, thin_policy, base_mm):
    return prep.Options.build(scale, printer_profile, split_by_storey, drop_classes, drop_guids, storeys,
                              thin_policy, base_mm)


MIN_TARGET_MM, MAX_TARGET_MM = 20.0, 3000.0


def _choose_scale(make, scale: int | None, target_mm: float | None):
    """The plan at a given scale, at the scale for a target size, or at the largest scale that fits the bed.

    Which elements are kept and whether storeys split depend on the scale's preset, and the fit depends on
    those, so the search re-plans until the scale stops moving (two or three rounds at most).
    """
    if scale is not None and target_mm is not None:
        raise ArchiError("Give either scale or target_mm, not both.")
    if scale is not None:
        return make(scale), "given"
    if target_mm is not None:
        if not MIN_TARGET_MM <= target_mm <= MAX_TARGET_MM:
            raise ArchiError(f"target_mm is the model's longest side in mm, between {MIN_TARGET_MM:g} and "
                             f"{MAX_TARGET_MM:g}; got {target_mm:g}.")
        plan = make(200)
        for _ in range(4):
            s = prep.scale_for_size(plan, target_mm)
            if s == plan.options.scale:
                break
            plan = make(s)
        return plan, f"longest side {target_mm:g} mm"
    plan = make(200)
    for _ in range(4):
        s = prep.largest_scale_on_bed(plan)
        if s is None:
            raise ArchiError(f"Part of the model doesn't fit {plan.options.profile['name']} even at 1:{prep.MAX_SCALE}. "
                             "Print fewer storeys, or give a scale and let the plan list what doesn't fit.")
        if s == plan.options.scale:
            break
        plan = make(s)
    return plan, "largest that fits the bed"


def plan_print(path: str, scale: int | None = None, printer_profile: str | None = None,
               split_by_storey: bool | None = None, drop_classes: list[str] | None = None,
               drop_guids: list[str] | None = None, storeys: list[str] | None = None,
               thin_policy: str | None = None, base_mm: float = 3.0, target_mm: float | None = None) -> ToolOutput:
    limits = env_limits()
    src = require_ifc(path, limits.max_ifc_mb)
    dl = Deadline(limits.max_seconds, "plan_print")
    model = load_model(src, limits, dl)

    def make(s: int) -> prep.Plan:
        return prep.make_plan(model, _options(s, printer_profile, split_by_storey, drop_classes, drop_guids, storeys,
                                              thin_policy, base_mm), dl)

    plan, how = _choose_scale(make, scale, target_mm)
    opts = plan.options
    scale = opts.scale
    prof = opts.profile
    placements, too_big = layout.pack(
        [(p.name, *(p.fit.get("size_xy_rotated") or p.fit["size_xy"])) for p in plan.parts], tuple(prof["bed_mm"][:2])
    )
    by_class: dict[str, dict[str, Any]] = {}
    for t in plan.thin:
        c = by_class.setdefault(t.el.ifc_class, {"count": 0, "min_model_mm": t.model_mm})
        c["count"] += 1
        c["min_model_mm"] = round(min(c["min_model_mm"], t.model_mm), 2)
    fix_text = {
        "thicken": f"thicken to {prof['target_wall_mm']} mm",
        "drop": "leave out",
        "keep": "keep as is (will likely not print)",
    }
    data = {
        "path": _rel(src),
        "scale": scale,
        "printer_profile": prof["id"],
        "bed_mm": prof["bed_mm"],
        "model_size_mm": plan.size_mm,
        "options": opts.as_dict(),
        "parts": [{"name": p.name, "storeys": p.storey_names, "size_mm": p.size_mm, "fits_bed": bool(p.fit["fits"]),
                   "rotation_deg": p.fit.get("rotation_deg", 0.0)} for p in plan.parts],
        "plates_needed": layout.plate_count(placements),
        "parts_too_big": too_big,
        "thin_total": len(plan.thin),
        "thin_by_class": by_class,
        "thin_elements": [
            {"guid": t.el.guid, "name": t.el.name, "ifc_class": t.el.ifc_class, "storey": t.storey,
             "thickness_m": round(t.thickness_m, 4), "model_mm": round(t.model_mm, 2), "source": t.source,
             "reason": t.reason, "fix": fix_text[t.action]}
            for t in plan.thin[:100]
        ],
        "narrow_openings": plan.narrow_openings[:50],
        "dropped_by_class": dict(plan.dropped_by_class),
        "dropped_by_guid": plan.dropped_by_guid,
        "scale_choice": prep.scale_choice(plan, how),
        "other_scales": prep.other_scales(plan),
        "issues": plan.issues,
        "ready": not too_big and all(p.fit["fits"] for p in plan.parts),
    }
    choice = data["scale_choice"]
    if not data["ready"] and choice["largest_scale_on_bed"]:
        data["issues"].append(tr("plan.fits_from", scale=choice["largest_scale_on_bed"],
                                standard=choice["largest_standard_scale_on_bed"]))
    x, y, z = plan.size_mm
    thin_txt = (tr("plan.thin", n=len(plan.thin), mm=float(prof["min_wall_mm"])) if plan.thin
                else tr("plan.no_thin"))
    if how == "given":
        chosen = ""
    elif target_mm is not None:
        chosen = tr("plan.chosen.target", mm=float(target_mm))
    else:
        chosen = tr("plan.chosen.bed")
    n_parts, n_plates = len(plan.parts), data["plates_needed"]
    summary = (tr("plan.summary", scale=scale, chosen=chosen, x=float(x), y=float(y), z=float(z),
                 parts=tr("n.parts", n=n_parts), n_parts=n_parts, plates=tr("n.plates", n=n_plates),
                 n_plates=n_plates, printer=prof["name"], thin=thin_txt)
               + ("" if data["ready"] else tr("plan.not_ready")))
    return ToolOutput(data, summary, job_id=job_id_for_source(src))


# ----------------------------------------------------------------------------- prepare


def prepare_model(source_path: str, scale: int, printer_profile: str | None = None, split_by_storey: bool | None = None,
                  drop_classes: list[str] | None = None, drop_guids: list[str] | None = None,
                  storeys: list[str] | None = None, thin_policy: str | None = None,
                  base_mm: float = 3.0) -> ToolOutput:
    limits = env_limits()
    src = require_ifc(source_path, limits.max_ifc_mb)
    dl = Deadline(limits.max_seconds, "prepare_model")
    opts = _options(scale, printer_profile, split_by_storey, drop_classes, drop_guids, storeys, thin_policy, base_mm)
    digest = sha256(src)
    job_id, job_src = ensure_job_for_source(src, digest)
    plan = prep.make_plan(load_model(src, limits, dl), opts, dl)
    out = job_dir(job_id) / PREP_DIR
    out.mkdir(parents=True, exist_ok=True)
    replaced = None
    if (out / "manifest.json").is_file():
        old = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        if old.get("options") != opts.as_dict():
            replaced = tr("prepare.replaced", scale=old.get("scale"), created=old.get("created"))
    built = prep.build(plan, out, dl)
    unchanged = sha256(src) == digest and sha256(job_src) == digest
    if not unchanged:
        raise ArchiError(f"The source {src.name} changed while it was being prepared. Export it again and retry.")

    issues = plan.issues + built["notes"] + ([replaced] if replaced else [])
    manifest = {
        "job_id": job_id,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {"path": _rel(job_src), "sha256": digest, "schema": plan.model.schema, "unchanged": unchanged},
        "scale": scale,
        "printer_profile": opts.profile,
        "options": opts.as_dict(),
        "origin_m": plan.origin_m.round(4).tolist(),
        "mm_per_m": plan.k,
        "cuts_mm": [round(p.z0_mm, 3) for p in plan.parts if p.z0_mm is not None],
        "parts": built["parts"],
        "thickened": built["thickened"],
        "thin_dropped": sum(t.action == "drop" for t in plan.thin),
        "thin_kept": sum(t.action == "keep" for t in plan.thin),
        "dropped_by_class": dict(plan.dropped_by_class),
        "dropped_by_guid": plan.dropped_by_guid,
        "narrow_openings": plan.narrow_openings,
        "issues": issues,
    }
    prep.write_json(out / "manifest.json", manifest)
    report = write_report(out)
    parts = [{"name": p["name"], "path": _rel(out / p["file"]), "size_mm": p["size_mm"], "fits_bed": p["fits_bed"]}
             for p in built["parts"]]
    data = {
        "job_id": job_id,
        "parts": parts,
        "issues": issues,
        "report_path": _rel(report),
        "thickened": len(built["thickened"]),
        "dropped_by_class": dict(plan.dropped_by_class),
        "source_unchanged": unchanged,
    }
    n_thick = len(built["thickened"])
    summary = tr("prepare.summary", job=job_id, scale=scale, report=data["report_path"],
                parts=tr("n.parts", n=len(parts)), n_parts=len(parts),
                thickened=tr("n.elements", n=n_thick), n_thickened=n_thick,
                issues=tr("n.issues", n=len(issues)), n_issues=len(issues))
    return ToolOutput(data, summary, job_id=job_id)


# ----------------------------------------------------------------------------- shared loading


def _load_parts(job_id: str) -> tuple[dict[str, Any], list[tuple[dict[str, Any], trimesh.Trimesh]]]:
    manifest = read_manifest(job_id)
    out = prep_dir(job_id)
    parts = []
    for p in manifest["parts"]:
        mesh = trimesh.load_mesh(out / p["file"], process=True)
        parts.append((p, mesh))
    if not parts:
        raise ArchiError(f"Job {job_id} has no part files. Run prepare_model again.")
    return manifest, parts


def _side_by_side(parts: list[trimesh.Trimesh], gap: float = 12.0, per_row: int = 3) -> list[trimesh.Trimesh]:
    """Lay parts out in rows for an axonometric view. Rows sit far enough apart that a tall part
    in front doesn't hide the one behind it."""
    tallest = max(float(m.bounds[1][2] - m.bounds[0][2]) for m in parts)
    placed, x, y, row_h = [], 0.0, 0.0, 0.0
    for i, mesh in enumerate(parts):
        if i and i % per_row == 0:
            x, y, row_h = 0.0, y - row_h - gap - tallest, 0.0
        lo, hi = mesh.bounds
        m = mesh.copy()
        m.apply_translation([x - lo[0], y - hi[1], -lo[2]])
        placed.append(m)
        x += (hi[0] - lo[0]) + gap
        row_h = max(row_h, hi[1] - lo[1])
    return placed


def _save(img: Image.Image, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG", optimize=True)
    return path


# ----------------------------------------------------------------------------- check


CHECK_COLORS = "check-colors.npz"  # per-face colours of the last check, next to its thickness map


def save_check_colors(prep: Path, names: list[str], colors: list[np.ndarray]) -> None:
    """Keep a check's per-face colours (0..1 floats) so the viewer can colour the model the same way."""
    path = prep / "previews" / CHECK_COLORS
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{n: np.clip(np.round(np.asarray(c) * 255), 0, 255).astype(np.uint8)
                                 for n, c in zip(names, colors)})


def check_printability(job_id: str) -> ToolOutput:
    manifest, parts = _load_parts(job_id)
    prof = manifest["printer_profile"]
    dl = Deadline(env_limits().max_seconds, "check_printability")
    results, layers_in = [], []
    for p, mesh in parts:
        dl.check()
        res, colors = checks.check_part(mesh, prof, p["fits_bed"], site=manifest.get("kind") == "site")
        results.append({"name": p["name"], **res})
        layers_in.append((mesh, colors))
    order = ["pass", "warn", "fail"]
    overall = max((r["status"] for r in results), key=order.index)
    placed = _side_by_side([m for m, _ in layers_in])
    layers = [render.Layer(pm, colors) for pm, (_, colors) in zip(placed, layers_in)]
    legend = [(render.CRITICAL, tr("map.under", mm=float(prof["min_wall_mm"]))),
              (render.WARNING, tr("map.under", mm=float(prof["target_wall_mm"]))),
              (render.GAP, tr("map.gap", mm=float(prof["min_gap_mm"])))]
    img = render.draw_meshes(layers, "axo", PREVIEW_SIZE, f"{tr('map.title')} · {job_id}",
                             tr("map.sub", scale=manifest["scale"], printer=prof["name"]),
                             legend=legend)
    out = prep_dir(job_id)
    heatmap = _save(img, out / "previews" / "thickness-map.png")
    save_check_colors(out, [p["name"] for p, _ in parts], [c for _, c in layers_in])
    data = {"job_id": job_id, "overall": overall, "parts": results, "heatmap_path": _rel(heatmap),
            "checked": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    prep.write_json(out / "printability.json", data)
    write_report(out)
    counts = {s: sum(r["status"] == s for r in results) for s in order}
    summary = tr("check.summary", overall=tr(f"status.{overall}"), n_pass=counts["pass"], n_warn=counts["warn"],
                n_fail=counts["fail"], n=len(results), parts=tr("n.parts", n=len(results)))
    return ToolOutput(data, summary, images=[heatmap], job_id=job_id)


# ----------------------------------------------------------------------------- preview


def _assembled(parts: list[tuple[dict[str, Any], trimesh.Trimesh]], explode: float = 0.0) -> list[trimesh.Trimesh]:
    out = []
    for i, (p, mesh) in enumerate(parts):
        m = mesh.copy()
        m.apply_translation([0.0, 0.0, p["z_offset_mm"] + i * explode])
        out.append(m)
    return out


def render_preview(job_id: str, views: list[str] | None = None) -> ToolOutput:
    views = list(views or ["axo", "top", "section"])
    bad = [v for v in views if v not in VIEW_NAMES]
    if bad:
        raise ArchiError(f"Unknown view(s) {', '.join(bad)}. Use any of: {', '.join(VIEW_NAMES)}.")
    manifest, parts = _load_parts(job_id)
    k = manifest["mm_per_m"]
    sub = tr("preview.sub", scale=manifest["scale"], parts=tr("n.parts", n=len(parts)), n_parts=len(parts),
            printer=manifest["printer_profile"]["name"])
    out = prep_dir(job_id) / "previews"
    images: list[Path] = []
    records = []
    for view in views:
        if view in ("axo", "top", "front"):
            layers = [render.Layer(m) for m in _assembled(parts)]
            img = render.draw_meshes(layers, view, PREVIEW_SIZE, f"{tr('view.' + view)} · {job_id}", sub,
                                     mm_per_m=k if view in ("top", "front") else None)
        elif view == "exploded":
            gap = 0.6 * max(p["size_mm"][2] for p, _ in parts)
            layers = [render.Layer(m) for m in _assembled(parts, explode=gap)]
            img = render.draw_meshes(layers, "axo", PREVIEW_SIZE, f"{tr('view.exploded')} · {job_id}", sub)
        elif view == "section":
            assembled = _assembled(parts)
            lo = np.min([m.bounds[0] for m in assembled], axis=0)
            hi = np.max([m.bounds[1] for m in assembled], axis=0)
            cy = float((lo[1] + hi[1]) / 2)
            halves = []
            for m in assembled:
                man = render.mesh_to_manifold(m).trim_by_plane((0.0, 1.0, 0.0), cy)
                if not man.is_empty():
                    halves.append(render.Layer(render.manifold_mesh(man)))
            img = render.draw_meshes(halves, "front", PREVIEW_SIZE, f"{tr('view.section')} · {job_id}",
                                     f"{sub} · {tr('preview.cut_faces')}", mm_per_m=k,
                                     poche_plane=(np.array([0.0, 1.0, 0.0]), cy))
        else:  # plans
            panels = []
            origin = manifest.get("origin_m")
            for p, mesh in parts:
                z = float(mesh.bounds[1][2]) * 0.5  # mid-height, about window height in a storey part
                cs = render.mesh_to_manifold(mesh).slice(z)
                loops = [np.asarray(lp) for lp in cs.to_polygons()]
                b = mesh.bounds
                if manifest.get("kind") == "site" or not origin:
                    # a site model's height isn't linear in real height (base, vertical exaggeration)
                    label = tr("preview.cut_at_model", name=p["name"], z=z)
                else:
                    # the level in the model's own height system, the one its storey elevations use
                    level = float(origin[2]) + (float(p.get("z_offset_mm", 0.0)) + z) / k
                    label = tr("preview.cut_at", name=p["name"], level=level)
                panels.append((label, loops, (b[0][0], b[0][1], b[1][0], b[1][1])))
            img = render.draw_sections(panels, PREVIEW_SIZE, f"{tr('view.plans')} · {job_id}", sub, k)
        path = _save(img, out / f"{view}.png")
        images.append(path)
        records.append({"view": view, "path": _rel(path), "width": PREVIEW_SIZE[0], "height": PREVIEW_SIZE[1]})
    return ToolOutput({"job_id": job_id, "images": records},
                      tr("preview.summary", previews=tr("n.previews", n=len(records)), n=len(records), job=job_id,
                        views=", ".join(views)),
                      images=images, job_id=job_id)


# ----------------------------------------------------------------------------- export


def export_job(job_id: str) -> ToolOutput:
    manifest, parts = _load_parts(job_id)
    prof = manifest["printer_profile"]
    bed = prof["bed_mm"]
    meshes: dict[str, trimesh.Trimesh] = {}
    footprints = []
    for p, mesh in parts:
        m = mesh.copy()
        if p.get("bed_rotation_deg"):
            m.apply_transform(trimesh.transformations.rotation_matrix(np.radians(-p["bed_rotation_deg"]), [0, 0, 1]))
        lo, hi = m.bounds
        m.apply_translation(-lo)
        meshes[p["name"]] = m
        footprints.append((p["name"], hi[0] - lo[0], hi[1] - lo[1]))
    placements, too_big = layout.pack(footprints, (bed[0], bed[1]))
    if too_big:
        raise ArchiError(f"{', '.join(too_big)} do not fit the {bed[0]} x {bed[1]} mm bed of {prof['name']}. "
                         "Prepare the model at a smaller scale or pick a larger printer.")
    out = prep_dir(job_id)
    for old in out.glob("plate-*.3mf"):
        old.unlink()
    plates = []
    for n in range(1, layout.plate_count(placements) + 1):
        objects = []
        for pl in (q for q in placements if q.plate == n):
            m = meshes[pl.part].copy()
            if pl.rotated:
                m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 0, 1]))
                m.apply_translation(-m.bounds[0])
            m.apply_translation([pl.x, pl.y, 0.0])
            objects.append((pl.part, m))
        path = out / f"plate-{n}.3mf"
        write_3mf(path, objects, f"{job_id} plate {n}")
        plates.append({"index": n, "file": path.name, "path": _rel(path), "parts": [o[0] for o in objects]})
    # where each part sits on its plate, for the viewer's picture of the beds
    manifest["plates"] = [{**pl, "placements": [{"part": q.part, "x": round(q.x, 3), "y": round(q.y, 3),
                                                 "rotated": q.rotated} for q in placements if q.plate == pl["index"]]}
                          for pl in plates]
    prep.write_json(out / "manifest.json", manifest)
    write_report(out)
    return ToolOutput({"job_id": job_id, "plates": plates, "bed_mm": bed},
                      tr("export.summary", parts=tr("n.parts", n=len(parts)), n_parts=len(parts),
                        plates=tr("n.plates", n=len(plates)), n_plates=len(plates),
                        files=", ".join(p["path"] for p in plates)), job_id=job_id)


def make_print_pack(job_id: str, copies: int = 1, material: str | None = None, finish: str | None = None,
                    note: str = "", service: str | None = None) -> ToolOutput:
    """Everything a print bureau needs for this model, in a folder and a zip to send."""
    folder, archive, data = pack.make_print_pack(job_id, copies, material, finish, note, service)
    out = {**data, "folder": _rel(folder), "zip": _rel(archive), "sheet": _rel(data["sheet"]), "issues": []}
    if not data["checked"]:
        out["issues"].append(t("pack.unchecked"))
    return ToolOutput(out, t("pack.summary", job=job_id, n_parts=len(data["parts"]), copies=copies,
                             scale=data["scale"], volume=data["volume_cm3"], folder=out["folder"],
                             zip=out["zip"]), job_id=job_id)


# ----------------------------------------------------------------------------- resources


def job_report(job_id: str) -> str:
    path = job_dir(job_id) / PREP_DIR / "report.md"
    if not path.is_file():
        raise ArchiError(f"Job {job_id} has no report yet. Run prepare_model first.")
    return path.read_text(encoding="utf-8")


def png_bytes(path: Path) -> bytes:
    buf = io.BytesIO()
    Image.open(path).save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def dumps(data: Any) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False)
