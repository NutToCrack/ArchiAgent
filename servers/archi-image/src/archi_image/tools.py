"""The two calls: read a set of drawings, then build the model they describe.

One gate sits between them, the same shape as the site route's gates. `read_drawings` says what it understood
and what it could not — the scale and the evidence for it, which sheet is which, how many walls, rooms, doors
and windows it found — and changes nothing about the building. `build_model` is where the architect's answers
go in: which sheet is which storey, how high each storey is, what the walls are. Nothing is built before that,
because a model built on a guessed scale looks exactly like one built on a measured scale.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from archi.config import ArchiError, env_limits, jobs_dir, slugify
from archi.core import ToolOutput, _rel
from archi.i18n import tr
from archi.jobs import append_log, resolve_inside_jobs, sha256

from . import dxfread, recognize, rebuild, sheets, vectorize

IMAGES_DIR = "00-images"
VECTORS_DIR = "01-vectors"
MODEL_DIR = "02-model"
CAD_DIR = "cad"
DRAWING_FILE = "drawing.json"
MAX_SHEETS = 40


def _job_dir(job_id: str) -> Path:
    path = jobs_dir() / job_id
    if not (path / VECTORS_DIR / DRAWING_FILE).is_file():
        raise ArchiError(f"Job {job_id} has no drawings read yet. Run read_drawings first.")
    return path


def _inputs(files: Sequence[str] | None, folder: str | None) -> list[Path]:
    if not files and not folder:
        raise ArchiError("Give files (a list of drawings) or folder (a folder of them), inside the Archi folder.")
    found: list[Path] = []
    for one in files or []:
        path = resolve_inside_jobs(one)
        if not path.is_file():
            raise ArchiError(f"No file at {path}.")
        found.append(path)
    if folder:
        base = resolve_inside_jobs(folder)
        if not base.is_dir():
            raise ArchiError(f"{base} is not a folder.")
        found += sorted(p for p in base.iterdir()
                        if p.is_file() and p.suffix.lower() in vectorize.READABLE)
    if not found:
        raise ArchiError(f"No drawings to read. Archi reads {', '.join(sorted(vectorize.READABLE))}.")
    if len(found) > MAX_SHEETS:
        raise ArchiError(f"{len(found)} sheets at once; Archi reads up to {MAX_SHEETS}. Split the set.")
    return found


def _scale_note(code: str, sheet: str) -> str:
    """What a scale's doubt reads as, in the user's language. Each code says a different thing, so each has
    its own sentence rather than one with a hole in it."""
    head, _, detail = code.partition(":")
    if head == "dimensions-disagree":
        return tr("image.dimensions_disagree", sheet=sheet)
    if head == "title-differs":
        return tr("image.title_differs", sheet=sheet, stated=detail)
    if head == "title-not-cross-checked":
        return tr("image.title_only", sheet=sheet)
    if head == "scale-not-on-the-sheet":
        return tr("image.scale_given", sheet=sheet)
    if head == "no-scale":
        return tr("image.no_scale", sheet=sheet)
    return ""


def read_drawings(files: list[str] | None = None, folder: str | None = None, scale: int | None = None,
                  kinds: dict[str, str] | None = None, units: str = "auto") -> ToolOutput:
    """Read a set of drawings: vectors, scale, what kind of sheet each is, and what is on the plans."""
    found = _inputs(files, folder)
    digest = sha256(found[0])
    job_id = f"{slugify(found[0].stem, 'drawings')}-{digest[:8]}"
    job = jobs_dir() / job_id
    (job / IMAGES_DIR).mkdir(parents=True, exist_ok=True)
    out_sheets: list[dict[str, Any]] = []
    read: dict[str, Any] = {}
    issues: list[str] = []
    for source in found:
        kept = job / IMAGES_DIR / source.name
        if source.resolve() != kept.resolve():  # the drawing is copied, never changed
            kept.write_bytes(source.read_bytes())
        made = vectorize.to_vectors(kept, job / VECTORS_DIR)
        entities, info = dxfread.read(made["dxf"])
        found_scale = sheets.resolve(entities, scale, units)
        name = source.stem
        got = recognize.read_plan(entities, found_scale.to_m)
        kind, kind_source = sheets.classify(entities, len(got.rooms), len(got.walls),
                                           (kinds or {}).get(name))
        sheet = {"name": name, "file": _rel(kept), "vectors": _rel(made["dxf"]), "route": made["route"],
                 "seconds": made["seconds"], "kind": kind, "kind_source": kind_source,
                 "scale": found_scale.as_dict(), "entities": info["entities"],
                 "skipped": info["skipped"], "counts": got.counts if kind == "plan" else {}}
        if kind == "plan":
            read[name] = got.as_dict()
        out_sheets.append(sheet)
        issues += [note for note in (_scale_note(code, name) for code in found_scale.issues) if note]
        if kind == "unknown":
            issues.append(tr("image.kind_unknown", sheet=name))
        if info["skipped"]:
            issues.append(tr("image.skipped", sheet=name,
                             kinds=", ".join(f"{k} x{v}" for k, v in info["skipped"].items())))
    (job / VECTORS_DIR).mkdir(parents=True, exist_ok=True)
    (job / VECTORS_DIR / DRAWING_FILE).write_text(json.dumps({
        "job_id": job_id, "read": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sheets": out_sheets, "plans": read,
        "note": "What Archi understood of the drawings. Edit a sheet's kind or scale here and read again, or "
                "pass kinds= and scale= to read_drawings; the images in 00-images are never changed.",
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    append_log(job_id, {"tool": "read_drawings", "sheets": len(out_sheets)})
    plans = [s for s in out_sheets if s["kind"] == "plan"]
    totals = {k: sum(s["counts"].get(k, 0) for s in plans)
              for k in ("walls", "rooms", "doors", "windows", "stairs", "named_rooms")}
    data = {"job_id": job_id, "sheets": [{k: v for k, v in s.items() if k != "skipped"} for s in out_sheets],
            "totals": totals, "traced": any(s["route"] == "traced" for s in out_sheets),
            "scale_sources": sorted({s["scale"]["source"] for s in out_sheets}),
            "drawing_file": _rel(job / VECTORS_DIR / DRAWING_FILE), "issues": issues}
    summary = tr("image.read", n=len(out_sheets), plans=len(plans), walls=totals["walls"],
                 rooms=totals["rooms"], doors=totals["doors"], windows=totals["windows"])
    return ToolOutput(data, summary, job_id=job_id)


def _drawing(job_id: str) -> dict[str, Any]:
    return json.loads((_job_dir(job_id) / VECTORS_DIR / DRAWING_FILE).read_text(encoding="utf-8"))


def build_model(job_id: str, storeys: list[dict[str, Any]], name: str | None = None,
                formats: list[str] | None = None) -> ToolOutput:
    """Build the building the sheets describe, with the storeys and heights the architect confirmed."""
    drawing = _drawing(job_id)
    job = jobs_dir() / job_id
    plans = {s["name"]: s for s in drawing["sheets"] if s["kind"] == "plan"}
    if not plans:
        raise ArchiError(f"Job {job_id} has no sheet read as a plan. Say which sheet is a plan with "
                         f"kinds={{\"<sheet>\": \"plan\"}} and read the drawings again.")
    if not storeys:
        raise ArchiError("storeys takes one entry per level: {\"sheet\": ..., \"name\": ..., "
                         "\"elevation_m\": ..., \"height_m\": ...}.")
    levels: list[rebuild.Storey] = []
    for index, raw in enumerate(storeys, start=1):
        sheet = str(raw.get("sheet") or "")
        if sheet not in plans:
            raise ArchiError(f"Storey {index} names the sheet '{sheet}', which is not one of the plans "
                             f"({', '.join(sorted(plans))}).")
        height = float(raw.get("height_m") or rebuild.DEFAULT_STOREY_M)
        if not 1.8 <= height <= 12.0:
            raise ArchiError(f"A storey {height:.2f} m high is not a storey. Give height_m between 1.8 and 12.")
        levels.append(rebuild.Storey(
            name=str(raw.get("name") or f"Storey {index}"), sheet=sheet,
            elevation_m=float(raw.get("elevation_m") or 0.0), height_m=height,
            height_source=str(raw.get("height_source") or "given")))
    building = rebuild.assemble(name or job_id, levels, drawing["plans"])
    if not building.walls:
        raise ArchiError("None of the storeys found a wall. Check the sheet names and the scale "
                         "(drawing.json holds both).")
    out = job / CAD_DIR
    out.mkdir(parents=True, exist_ok=True)
    (job / MODEL_DIR).mkdir(parents=True, exist_ok=True)
    wanted = [f.lower() for f in (formats or ["ifc", "dxf", "obj"])]
    unknown = [f for f in wanted if f not in ("ifc", "dxf", "obj")]
    if unknown:
        raise ArchiError(f"Archi writes the model as ifc, dxf and obj, not {', '.join(unknown)}.")
    written: dict[str, str] = {}
    counts = rebuild.write_ifc(building, out / "model.ifc") if "ifc" in wanted else {}
    if "ifc" in wanted:
        written["ifc"] = _rel(out / "model.ifc")
    solids = rebuild.wall_solids(building)
    if "obj" in wanted or "dxf" in wanted:
        meshes = _meshes(solids)
        if "obj" in wanted:
            _write_obj(meshes, out / "model.obj")
            written["obj"] = _rel(out / "model.obj")
        if "dxf" in wanted:
            _write_dxf(building, meshes, out / "model.dxf")
            written["dxf"] = _rel(out / "model.dxf")
    report = _write_report(building, drawing, job / MODEL_DIR / "report.md")
    (job / MODEL_DIR / "model.json").write_text(json.dumps({
        "name": building.name, "storeys": [s.__dict__ for s in building.storeys], "walls": building.walls,
        "rooms": building.rooms, "stairs": building.stairs, "guesses": building.guesses,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    append_log(job_id, {"tool": "build_model", "walls": len(building.walls)})
    volume = round(sum(float(s.volume()) for s in solids.values()), 2)
    data = {"job_id": job_id, "name": building.name, "counts": {**building.counts, **counts},
            "height_m": round(building.height_m, 2), "volume_m3": volume, "files": written,
            "report_path": _rel(report), "guesses": building.guesses,
            "issues": [tr("image.draft")]}
    summary = tr("image.built", name=building.name, storeys=len(building.storeys),
                 walls=len(building.walls), rooms=len(building.rooms), height=building.height_m)
    return ToolOutput(data, summary + " " + tr("image.draft"), job_id=job_id)


def _meshes(solids: dict[str, Any]) -> dict[str, Any]:
    import trimesh

    out = {}
    for storey, solid in solids.items():
        mesh = solid.to_mesh()
        out[storey] = trimesh.Trimesh(vertices=np.asarray(mesh.vert_properties)[:, :3].copy(),
                                      faces=np.asarray(mesh.tri_verts).copy(), process=False)
    return out


def _write_obj(meshes: dict[str, Any], path: Path) -> None:
    lines: list[str] = ["# Archi: a building read from its drawings. Metres, Z up."]
    offset = 1
    for storey, mesh in meshes.items():
        lines.append(f"g {slugify(storey, 'storey')}")
        lines += [f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}" for v in mesh.vertices]
        lines += [f"f {a + offset} {b + offset} {c + offset}" for a, b, c in mesh.faces]
        offset += len(mesh.vertices)
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def _write_dxf(building: rebuild.Building, meshes: dict[str, Any], path: Path) -> None:
    """The model in 3D, and the plan of each storey on its own layers, in one file."""
    from archi.site.dxf import Dxf

    dxf = Dxf()
    dxf.layer("MODEL", 7, 0.35)
    dxf.layer("WALLS", 7, 0.5)
    dxf.layer("OPENINGS", 3, 0.25)
    dxf.layer("ROOMS", 4, 0.13)
    for mesh in meshes.values():
        dxf.mesh("MODEL", np.asarray(mesh.vertices), np.asarray(mesh.faces))
    for wall in building.walls:
        axis = np.asarray(wall["axis"], dtype=float)
        dxf.polyline("WALLS", axis)
        u = (axis[1] - axis[0]) / max(float(np.hypot(*(axis[1] - axis[0]))), 1e-9)
        for opening in wall["openings"]:
            at = axis[0] + u * opening["at_m"]
            half = u * opening["width_m"] / 2
            dxf.polyline("OPENINGS", np.array([at - half, at + half]))
            if opening["kind"] == "door" and opening.get("swing"):
                start = np.degrees(np.arctan2(u[1], u[0]))
                hinge = at - half if opening["swing"] == "left" else at + half
                dxf.arc("OPENINGS", hinge, opening["width_m"], start, start + 90.0)
    for room in building.rooms:
        ring = np.asarray(room["outline"], dtype=float)
        dxf.polyline("ROOMS", ring, closed=True)
        if room.get("name"):
            dxf.text("ROOMS", ring.mean(axis=0), 0.25, room["name"])
    dxf.write(path)


def _write_report(building: rebuild.Building, drawing: dict[str, Any], path: Path) -> Path:
    """Every guess in one place: what the drawings said, and what Archi had to fill in."""
    lines = [f"# {building.name}", "",
             "A **draft of the existing state**, read from drawings. Every value below that is marked as a "
             "guess was not on the drawings; check it before anyone builds from this.", ""]
    lines += ["## Sheets", "", "| Sheet | Kind | Scale | From | Walls | Rooms |", "|---|---|---|---|---|---|"]
    for sheet in drawing["sheets"]:
        sc = sheet["scale"]
        counts = sheet.get("counts") or {}
        scale = f"1:{sc['scale']}" if sc.get("scale") else "real size"
        lines.append(f"| {sheet['name']} | {sheet['kind']} ({sheet['kind_source']}) | {scale} | "
                     f"{sc['source']} | {counts.get('walls', '')} | {counts.get('rooms', '')} |")
    lines += ["", "## Storeys", "", "| Storey | Sheet | Level | Height | Height from |", "|---|---|---|---|---|"]
    for storey in building.storeys:
        lines.append(f"| {storey.name} | {storey.sheet} | {storey.elevation_m:.2f} m | "
                     f"{storey.height_m:.2f} m | {storey.height_source} |")
    lines += ["", "## Guessed", ""]
    lines += [f"- {g}" for g in building.guesses] or ["- nothing"]
    lines += ["", "## Rooms", "", "| Room | Storey | Drawn area | Area on the drawing |", "|---|---|---|---|"]
    for room in building.rooms:
        stated = f"{room['label_area_m2']:.2f} m²" if room.get("label_area_m2") else "-"
        lines.append(f"| {room.get('name') or '-'} | {room['storey']} | {room['area_m2']:.2f} m² | {stated} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
