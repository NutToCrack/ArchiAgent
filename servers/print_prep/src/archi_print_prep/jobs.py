"""Job folders, path checks and the per-job call log.

Layout under ARCHI_JOBS_DIR:

    inbox/                 optional drop folder for fresh exports
    <job_id>/01-export/    the exported model, never changed
    <job_id>/02-prep/      parts, report, previews
    <job_id>/log.jsonl     one line per tool call
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import ArchiError, jobs_dir

JOB_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,79}$")
EXPORT_DIR = "01-export"
PREP_DIR = "02-prep"
RESERVED = {"inbox"}


def resolve_inside_jobs(path_str: str) -> Path:
    """Resolve a user path and refuse anything outside ARCHI_JOBS_DIR."""
    root = jobs_dir()
    raw = Path(path_str).expanduser()
    candidate = (raw if raw.is_absolute() else root / raw).resolve()
    if not candidate.is_relative_to(root):
        raise ArchiError(
            f"{path_str} is outside the jobs folder {root}. Move the export into "
            f"{root / 'inbox'} or into a job's {EXPORT_DIR} folder."
        )
    return candidate


def require_ifc(path_str: str, max_mb: float) -> Path:
    path = resolve_inside_jobs(path_str)
    if not path.is_file():
        raise ArchiError(f"No file at {path}. Export IFC from Archicad or Revit into {jobs_dir() / 'inbox'} first.")
    if path.suffix.lower() != ".ifc":
        raise ArchiError(f"{path.name} is not an .ifc file. Export the model as IFC (IFC4 preferred).")
    size_mb = path.stat().st_size / 1e6
    if size_mb > max_mb:
        raise ArchiError(
            f"{path.name} is {size_mb:.0f} MB, over the {max_mb:.0f} MB limit. Export only the storeys "
            "or the view you want to print, or raise ARCHI_MAX_IFC_MB."
        )
    return path


def find_exports() -> list[Path]:
    """All .ifc files under the jobs folder, newest first, skipping generated folders.

    An inbox export that prepare_model already copied into a job is listed once, as the job copy.
    """
    root = jobs_dir()
    found: dict[tuple[str, int, int], Path] = {}
    for p in root.rglob("*.ifc"):
        rel = p.relative_to(root).parts
        if len(rel) >= 2 and rel[1] != EXPORT_DIR and rel[0] not in RESERVED:
            continue
        st = p.stat()
        key = (p.name, st.st_size, st.st_mtime_ns // 1_000_000_000)
        if key not in found or job_id_for_source(p.resolve()):
            found[key] = p
    return sorted(found.values(), key=lambda p: p.stat().st_mtime, reverse=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def job_id_for_source(path: Path) -> str | None:
    """The job a source belongs to, if it already sits in <job_id>/01-export/."""
    root = jobs_dir()
    rel = path.relative_to(root).parts
    if len(rel) >= 3 and rel[1] == EXPORT_DIR and JOB_ID_RE.match(rel[0]):
        return rel[0]
    return None


def _slug(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:40] or "model"


def ensure_job_for_source(path: Path, digest: str) -> tuple[str, Path]:
    """Return (job_id, source inside the job). Copies inbox exports into a new job folder."""
    existing = job_id_for_source(path)
    if existing:
        return existing, path
    job_id = f"{_slug(path.stem)}-{digest[:8]}"
    export_dir = jobs_dir() / job_id / EXPORT_DIR
    export_dir.mkdir(parents=True, exist_ok=True)
    target = export_dir / path.name
    if not target.exists():
        shutil.copy2(path, target)
        target.chmod(0o444)  # the export stays as it was exported
    elif sha256(target) != digest:
        raise ArchiError(
            f"Job {job_id} already holds a different {path.name}. Rename the new export before preparing it."
        )
    return job_id, target


def job_dir(job_id: str) -> Path:
    if not JOB_ID_RE.match(job_id) or job_id in RESERVED:
        raise ArchiError(f"'{job_id}' is not a valid job id. Use the job_id that prepare_model returned.")
    path = jobs_dir() / job_id
    if not path.is_dir():
        raise ArchiError(f"No job '{job_id}' in {jobs_dir()}. Run prepare_model first.")
    return path


def prep_dir(job_id: str) -> Path:
    path = job_dir(job_id) / PREP_DIR
    if not (path / "manifest.json").is_file():
        raise ArchiError(f"Job {job_id} has no prepared parts yet. Run prepare_model first.")
    return path


def read_manifest(job_id: str) -> dict[str, Any]:
    return json.loads((prep_dir(job_id) / "manifest.json").read_text(encoding="utf-8"))


def append_log(job_id: str | None, entry: dict[str, Any]) -> None:
    """One JSON line per tool call, in the job folder when there is one."""
    try:
        root = jobs_dir()
    except ArchiError:
        return
    target = root / job_id / "log.jsonl" if job_id and (root / job_id).is_dir() else root / "log.jsonl"
    line = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), **entry}
    with target.open("a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")
