"""The three calls: what is installed, slice the plates, prepare the resin parts.

The division of labour is deliberate. Archi arranges the parts on the bed and writes the plate files; the
slicer turns them into machine code with the profile the architect has tuned; and nothing in between invents a
profile, a temperature or an exposure. What Archi adds is that the call is repeatable, that the figures come
back as the slicer's own, and that a resin printer gets geometry prepared properly instead of a shrug.
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from archi.config import ArchiError, env_limits, jobs_dir, printer_profile
from archi.core import ToolOutput, _rel
from archi.i18n import tr
from archi.jobs import append_log, job_dir, read_manifest, resolve_inside_jobs

from . import gcode, resin, slicers

SLICE_DIR = "03-slice"
RESIN_DIR = "03-resin"
DEFAULT_TIMEOUT_S = 900


def find_slicers(check: bool = True) -> ToolOutput:
    """What Archi can drive on this computer, and what each one needs pointed at it."""
    found = slicers.installed(check)
    answered = [s for s in found if s.get("answered")]
    data = {"slicers": found, "ready": [s["id"] for s in answered],
            "known": [{"id": s.id, "name": s.name, "family": s.family, "config_kind": s.config_kind}
                      for s in slicers.KNOWN],
            "issues": [tr("slicer.silent", name=s["name"], path=s["path"]) for s in found
                       if not s.get("answered")]}
    if not found:
        data["issues"].append(tr("slicer.none"))
    summary = (tr("slicer.found", n=len(answered), names=", ".join(s["name"] for s in answered))
               if answered else tr("slicer.none"))
    return ToolOutput(data, summary)


def _prepared(job_id: str) -> tuple[Path, dict[str, Any]]:
    manifest = read_manifest(job_id)
    return job_dir(job_id) / "02-prep", manifest


def _pick(slicer_id: str | None) -> dict[str, Any]:
    found = slicers.installed(check=True)
    ready = [s for s in found if s.get("answered")]
    if slicer_id:
        for s in found:
            if s["id"] == slicer_id:
                return s
        raise ArchiError(f"No {slicer_id} on this computer. find_slicers lists what is here: "
                         f"{', '.join(s['id'] for s in found) or 'nothing Archi knows'}.")
    if not ready:
        raise ArchiError("No slicer Archi can drive is installed. Install OrcaSlicer, PrusaSlicer, Bambu "
                         "Studio, Creality Print or Cura, or slice the plate files by hand — they are plain "
                         "3MF and every slicer opens them.")
    return ready[0]


def slice_plates(job_id: str, slicer: str | None = None, config: str | None = None,
                 plates: list[int] | None = None, settings: list[str] | None = None,
                 timeout_s: int | None = None) -> ToolOutput:
    """Slice a job's plate files in the architect's own slicer, with the architect's own profile."""
    out_dir_name = SLICE_DIR
    prep, manifest = _prepared(job_id)
    profile = manifest.get("printer_profile") or {}
    if profile.get("technology") == "sla":
        raise ArchiError(tr("slicer.resin_route", name=profile.get("name", "this printer")))
    found = sorted(prep.glob("plate-*.3mf"))
    if not found:
        raise ArchiError(f"Job {job_id} has no plate files. Run export_job first.")
    if plates:
        wanted = {int(p) for p in plates}
        found = [p for p in found if int(p.stem.split("-")[1]) in wanted]
        if not found:
            raise ArchiError(f"No plate {', '.join(str(p) for p in sorted(wanted))} in job {job_id}.")
    chosen = _pick(slicer)
    kind = slicers.by_id(chosen["id"])
    settings_path: Path | None = None
    if config:
        settings_path = resolve_inside_jobs(config)
        if not settings_path.is_file():
            raise ArchiError(f"No file at {settings_path}. {kind.name} needs {kind.config_kind}; export it "
                             f"from the program into the Archi folder.")
        if kind.config_suffixes and settings_path.suffix.lower() not in kind.config_suffixes:
            raise ArchiError(f"{kind.name} needs {kind.config_kind} "
                             f"({', '.join(kind.config_suffixes)}), not {settings_path.suffix}.")
    elif kind.family in ("prusa", "cura"):
        raise ArchiError(tr("slicer.needs_config", name=kind.name, kind=kind.config_kind))
    out = job_dir(job_id) / out_dir_name
    out.mkdir(parents=True, exist_ok=True)
    limit = int(timeout_s or env_limits().max_seconds or DEFAULT_TIMEOUT_S)
    results: list[dict[str, Any]] = []
    issues: list[str] = []
    for plate in found:
        source = _as_slicer_input(plate, kind.family, out)
        args, target = slicers.command(kind, Path(chosen["path"]), source, out, settings_path,
                                       settings or [])
        try:
            done = subprocess.run(args, capture_output=True, text=True, timeout=limit,  # noqa: S603
                                  check=False)
        except subprocess.TimeoutExpired:
            raise ArchiError(f"{kind.name} did not finish {plate.name} within {limit} s. Raise "
                             f"timeout_s, or slice this plate in the program.") from None
        except OSError as exc:
            raise ArchiError(f"{kind.name} could not be started ({exc.strerror or exc}).") from exc
        tail = ((done.stderr or "") + (done.stdout or "")).strip().splitlines()[-3:]
        if not target.is_file():
            issues.append(tr("slicer.failed", plate=plate.name, name=kind.name, code=done.returncode,
                             detail=" ".join(tail)[:300] or "no message"))
            continue
        results.append({"plate": plate.name, "gcode": _rel(target), "exit_code": done.returncode,
                        **gcode.estimates(target)})
    if not results:
        raise ArchiError(" ".join(issues) or f"{kind.name} wrote no G-code.")
    (out / "slice.json").write_text(json.dumps({
        "job_id": job_id, "slicer": {k: chosen[k] for k in ("id", "name", "family", "path", "version")},
        "config": _rel(settings_path) if settings_path else None, "settings": settings or [],
        "sliced": datetime.now(timezone.utc).isoformat(timespec="seconds"), "plates": results,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    append_log(job_id, {"tool": "slice_plates", "slicer": chosen["id"], "plates": len(results)})
    total = sum(r.get("seconds", 0) for r in results)
    data = {"job_id": job_id, "slicer": chosen["name"], "slicer_version": chosen.get("version", ""),
            "config": _rel(settings_path) if settings_path else None,
            "plates": results, "total_time": gcode.human(total) if total else "",
            "filament_g": round(sum(r.get("filament_g", 0.0) for r in results), 1) or None,
            "folder": _rel(out), "issues": issues}
    summary = tr("slicer.sliced", n=len(results), name=chosen["name"],
                 time=data["total_time"] or tr("slicer.no_estimate"))
    return ToolOutput(data, summary, job_id=job_id)


def _as_slicer_input(plate: Path, family: str, out: Path) -> Path:
    """The plate in a form this family reads. Orca and PrusaSlicer open 3MF; the Cura engine wants a mesh."""
    if family != "cura":
        return plate
    import trimesh

    scene = trimesh.load(plate, force="scene")
    merged = trimesh.util.concatenate([g for g in scene.dump()]) if hasattr(scene, "dump") else scene
    target = out / f"{plate.stem}.stl"
    merged.export(target)
    return target


def prepare_resin(job_id: str, tilt_deg: float = resin.TILT_DEG, wall_mm: float = 2.0, hole_mm: float = 3.0,
                  holes: int = 2, parts: list[str] | None = None) -> ToolOutput:
    """Tilt, hollow and drain a job's parts for a resin slicer, and say what to set there."""
    import manifold3d as mf
    import trimesh

    from archi.model import mfx

    prep, manifest = _prepared(job_id)
    profile = manifest.get("printer_profile") or {}
    if profile.get("technology", "fdm") != "sla":
        raise ArchiError(tr("slicer.fdm_route", name=profile.get("name", "this printer")))
    found = sorted(prep.glob("part-*.stl"))
    if parts:
        wanted = {p.lower() for p in parts}
        found = [p for p in found if p.stem.lower() in wanted or p.name.lower() in wanted]
    if not found:
        raise ArchiError(f"Job {job_id} has no prepared parts. Run prepare_model (or build_site) first.")
    out = job_dir(job_id) / RESIN_DIR
    out.mkdir(parents=True, exist_ok=True)
    prepared: list[resin.Prepared] = []
    issues: list[str] = []
    for path in found:
        # an STL keeps a vertex per triangle corner; process=True welds them, which a solid needs
        mesh = trimesh.load_mesh(path, process=True)
        solid = mfx.from_mesh(mf.Mesh(vert_properties=np.asarray(mesh.vertices, dtype=np.float32),
                                      tri_verts=np.ascontiguousarray(mesh.faces, dtype=np.uint32)))
        if solid.is_empty():
            issues.append(tr("slicer.part_open", part=path.stem))
            continue
        before = float(solid.volume()) / 1000.0
        turned = resin.tilt(solid, float(tilt_deg))
        try:
            shell, cavity = resin.hollow(turned, float(wall_mm))
        except ArchiError as exc:
            issues.append(f"{path.stem}: {exc}")
            shell, cavity = turned, None
        count = 0
        if cavity is not None:
            shell, count = resin.drain_holes(shell, cavity, float(hole_mm), int(holes))
        target = out / f"{path.stem}-resin.stl"
        mesh_out = shell.to_mesh()
        trimesh.Trimesh(vertices=np.asarray(mesh_out.vert_properties)[:, :3].copy(),
                        faces=np.asarray(mesh_out.tri_verts).copy(), process=False).export(target)
        prepared.append(resin.Prepared(path.stem, float(tilt_deg), float(wall_mm), count, float(hole_mm),
                                       before, float(shell.volume()) / 1000.0))
    if not prepared:
        raise ArchiError(" ".join(issues) or "No part could be prepared.")
    rules = resin.settings(profile, prepared)
    (out / "resin.md").write_text("# " + tr("slicer.resin_title", name=profile.get("name", "resin printer"))
                                  + "\n\n" + "\n".join(f"- {line}" for line in rules) + "\n",
                                  encoding="utf-8")
    append_log(job_id, {"tool": "prepare_resin", "parts": len(prepared)})
    data = {"job_id": job_id, "printer": profile.get("name", ""), "parts": [p.as_dict() for p in prepared],
            "resin_cm3": round(sum(p.volume_after_cm3 for p in prepared), 1),
            "saved_cm3": round(sum(p.volume_before_cm3 - p.volume_after_cm3 for p in prepared), 1),
            "settings": rules, "folder": _rel(out), "notes_path": _rel(out / "resin.md"), "issues": issues}
    summary = tr("slicer.resin_ready", n=len(prepared), wall=float(wall_mm), tilt=float(tilt_deg),
                 volume=data["resin_cm3"])
    return ToolOutput(data, summary, job_id=job_id)
