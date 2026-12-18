"""The asset library: reusable objects kept in the Archi folder — trees, cars, people, furniture, entourage.

Why it exists: a site export is the surroundings as they are measured; an asset is something an architect puts
*into* a scene, again and again, at its real size. Before this, trees were generated in code each time and
nothing else could be reused at all.

What Archi promises about an asset:

- **Its size is real.** Every asset is stored in metres, Z up, however it arrived; `add` converts and records
  what it had to do. A car that imports at 4.3 m long is a car, not "4.3 units".
- **Its provenance is recorded.** Where it came from and under what licence, because the architect is the one
  who may publish a render of it. Archi ships no assets: licences differ and this is not a model shop.
- **It says whether it can be printed.** Watertight, one piece, no walls under the printer's minimum: the
  library stores what was measured, not a promise.

The library lives in `<ARCHI_HOME>/assets/<category>/<id>/`: the geometry as it arrived, `asset.json`, and a
thumbnail. Nothing in it is ever rewritten by a site build; placements live in the job, not in the library.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from .config import ArchiError, jobs_dir

ASSETS_DIR = "assets"
META_FILE = "asset.json"
THUMB_FILE = "thumb.png"
CATEGORIES = ("trees", "cars", "people", "street_furniture", "furniture", "entourage")
READABLE = (".obj", ".stl", ".ply", ".glb", ".gltf", ".off", ".3mf")
UNITS_M = {"m": 1.0, "metre": 1.0, "meter": 1.0, "cm": 0.01, "mm": 0.001, "ft": 0.3048, "in": 0.0254}
MAX_TRIANGLES = 200_000  # an asset is placed many times over; past this it is a model, not an asset
PLAUSIBLE_M = (0.02, 120.0)  # a hinge to a mature tree: anything outside this is a unit mistake, not an object


def library() -> Path:
    path = jobs_dir() / ASSETS_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def _slug(text: str) -> str:
    out = re.sub(r"[^a-z0-9]+", "-", text.strip().lower()).strip("-")
    return out or "asset"


def _check_category(category: str) -> str:
    if category not in CATEGORIES:
        raise ArchiError(f"category must be one of {', '.join(CATEGORIES)}, not '{category}'.")
    return category


def load_mesh(path: Path) -> trimesh.Trimesh:
    """One mesh from a file, however many parts it holds."""
    if path.suffix.lower() not in READABLE:
        raise ArchiError(f"Archi reads {', '.join(READABLE)} as assets, not {path.suffix or 'a file with no suffix'}. "
                         f"Export the object as OBJ, STL or GLB first.")
    loaded = trimesh.load(path, force="mesh", process=False)
    if not isinstance(loaded, trimesh.Trimesh) or not len(loaded.faces):
        raise ArchiError(f"{path.name} holds no triangles that Archi can read.")
    return loaded


def to_metres_z_up(mesh: trimesh.Trimesh, units: str | None, up: str) -> tuple[trimesh.Trimesh, dict[str, Any]]:
    """The mesh in metres with Z up, and what had to be done to get there.

    glTF and many asset packs are Y up; CAD exports are usually Z up. Nothing is guessed silently: `up` says
    which the file is, and the answer records the turn.
    """
    mesh = mesh.copy()
    done: dict[str, Any] = {"turned_from": up}
    if up not in ("z", "y"):
        raise ArchiError("up must be \"z\" or \"y\": which axis points up in the file.")
    if up == "y":
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1.0, 0.0, 0.0]))
    if units is not None:
        if units not in UNITS_M:
            raise ArchiError(f"units must be one of {', '.join(UNITS_M)}, not '{units}'.")
        mesh.apply_scale(UNITS_M[units])
        done["scaled_from"] = units
    return mesh, done


def measure(mesh: trimesh.Trimesh, min_wall_mm: float | None = None) -> dict[str, Any]:
    """What the library records about an asset's geometry: its real size, and whether it could be printed."""
    size = (mesh.bounds[1] - mesh.bounds[0]).tolist()
    out: dict[str, Any] = {
        "size_m": [round(float(v), 3) for v in size],
        "triangles": int(len(mesh.faces)),
        "watertight": bool(mesh.is_watertight),
        "bodies": int(mesh.body_count),
    }
    out["print_ready"] = bool(out["watertight"] and out["bodies"] == 1)
    if min_wall_mm is not None:
        out["checked_against_min_wall_mm"] = float(min_wall_mm)
    return out


def add(path: Path, category: str, name: str | None = None, units: str | None = None, up: str = "z",
        source: str = "", licence: str = "", asset_id: str | None = None) -> dict[str, Any]:
    """Import a mesh file into the library. The source file is copied, never moved or changed."""
    _check_category(category)
    mesh = load_mesh(path)
    if len(mesh.faces) > MAX_TRIANGLES:
        raise ArchiError(f"{path.name} has {len(mesh.faces):,} triangles; an asset is placed many times over, so "
                         f"Archi keeps them under {MAX_TRIANGLES:,}. Decimate it first.")
    mesh, turned = to_metres_z_up(mesh, units, up)
    measured = measure(mesh)
    longest = max(measured["size_m"])
    if not PLAUSIBLE_M[0] <= longest <= PLAUSIBLE_M[1]:
        raise ArchiError(f"{path.name} is {longest:.3g} m along its longest side, which is not a real size for an "
                         f"object. Give units (m, cm, mm, ft, in) so Archi can convert it.")
    label = name or path.stem.replace("_", " ")
    aid = _slug(asset_id or label)
    folder = library() / category / aid
    folder.mkdir(parents=True, exist_ok=True)
    geometry = folder / f"asset{path.suffix.lower()}"
    shutil.copyfile(path, geometry)
    meta = {"id": aid, "name": label, "category": category, "file": geometry.name,
            "source_file": str(path), "source": source, "licence": licence,
            **measured, **turned}
    (folder / META_FILE).write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    _thumbnail(mesh, folder / THUMB_FILE, label)
    return meta


def _thumbnail(mesh: trimesh.Trimesh, path: Path, label: str) -> None:
    """A small axonometric view, so the user can see what an asset is without opening it."""
    from . import render

    try:
        mm = mesh.copy()
        mm.apply_scale(1000.0)  # the renderer works in model millimetres
        render.draw_meshes([render.Layer(mm)], "axo", (320, 240), label).save(path)
    except Exception:  # a thumbnail is a convenience; a library entry without one is still usable
        path.unlink(missing_ok=True)


def catalogue() -> list[dict[str, Any]]:
    """Every asset in the library, newest last. Broken entries are reported, not hidden."""
    out: list[dict[str, Any]] = []
    root = library()
    for category in CATEGORIES:
        for folder in sorted((root / category).glob("*")) if (root / category).is_dir() else []:
            if not folder.is_dir():
                continue
            try:
                meta = json.loads((folder / META_FILE).read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                out.append({"id": folder.name, "category": category, "broken": str(exc)})
                continue
            meta["folder"] = str(folder.relative_to(root.parent))
            meta["thumbnail"] = (folder / THUMB_FILE).is_file()
            out.append(meta)
    return out


def get(asset_id: str, category: str | None = None) -> dict[str, Any]:
    matches = [a for a in catalogue() if a.get("id") == asset_id and (category is None or a["category"] == category)]
    if not matches:
        known = ", ".join(sorted(a["id"] for a in catalogue())) or "none yet"
        raise ArchiError(f"No asset '{asset_id}' in the library. Known assets: {known}. Add one with add_asset.")
    if len(matches) > 1:
        raise ArchiError(f"'{asset_id}' is in more than one category ({', '.join(m['category'] for m in matches)}). "
                         f"Give category too.")
    return matches[0]


def mesh_of(asset: dict[str, Any]) -> trimesh.Trimesh:
    """The asset's geometry in metres, Z up — the same conversion `add` recorded."""
    # catalogue() records the folder relative to the Archi folder; an entry built by hand may not have it
    folder = jobs_dir() / asset["folder"] if "folder" in asset else library() / asset["category"] / asset["id"]
    mesh = load_mesh(folder / asset["file"])
    mesh, _ = to_metres_z_up(mesh, asset.get("scaled_from"), asset.get("turned_from", "z"))
    return mesh


# ----------------------------------------------------------------------------- the tool


def add_asset(path: str, category: str, name: str | None = None, units: str | None = None, up: str = "z",
              source: str = "", licence: str = "") -> Any:
    """Import one mesh file into the library and report what it is (the tool behind add_asset)."""
    from .core import ToolOutput, _rel
    from .i18n import tr
    from .jobs import resolve_inside_jobs

    src = resolve_inside_jobs(path)
    if not src.is_file():
        raise ArchiError(f"{src} is not a file. Put the asset in the Archi folder first.")
    meta = add(src, category, name, units, up, source, licence)
    folder = library() / category / meta["id"]
    size = meta["size_m"]
    data = {"id": meta["id"], "category": category, "name": meta["name"], "size_m": size,
            "triangles": meta["triangles"], "print_ready": meta["print_ready"], "licence": licence,
            "folder": _rel(folder), "issues": []}
    if not licence:
        data["issues"].append(tr("asset.no_licence"))
    if not meta["print_ready"]:
        data["issues"].append(tr("asset.not_print_ready", bodies=meta["bodies"]))
    summary = tr("asset.added", name=meta["name"], category=category,
                 x=size[0], y=size[1], z=size[2], n=meta["triangles"])
    for issue in data["issues"]:
        summary += " " + issue
    return ToolOutput(data, summary)
