"""Projects: what a job folder cannot say — that this site, this model and this print are the same building.

A job is one piece of work on one thing: a site fetched, a model prepared. Nothing joins them, so a session
that starts tomorrow has to be told everything again: which parcel, which IFC, which scale, what the plan
allows. A project is the thread between them. It holds no geometry and copies nothing; it is a name, a few
links into the jobs folder, and the notes an architect would otherwise have to repeat.

What it is deliberately not: a database, or a second place where the truth lives. Every number on the glance
page is read from the job folders when the page is written, so a project that points at a job that was deleted
says so rather than remembering a model that is gone.
"""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import ArchiError, jobs_dir, slugify
from .i18n import tr

PROJECTS_DIR = "projects"
META_FILE = "project.json"
GLANCE_FILE = "glance.html"
MAX_NOTES = 50


def folder() -> Path:
    path = jobs_dir() / PROJECTS_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def _slug(text: str) -> str:
    return slugify(text, "project")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read(project_id: str) -> dict[str, Any]:
    path = folder() / project_id / META_FILE
    if not path.is_file():
        raise ArchiError(f"No project '{project_id}'. open_project creates one.")
    return json.loads(path.read_text(encoding="utf-8"))


def write(meta: dict[str, Any]) -> Path:
    path = folder() / meta["id"]
    path.mkdir(parents=True, exist_ok=True)
    meta["updated"] = _now()
    (path / META_FILE).write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def listing() -> list[dict[str, Any]]:
    """Every project, most recently changed first. A broken one is reported, not hidden."""
    out = []
    for path in sorted(folder().glob("*/" + META_FILE)):
        try:
            out.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError) as exc:
            out.append({"id": path.parent.name, "name": path.parent.name, "broken": str(exc)})
    return sorted(out, key=lambda m: m.get("updated", ""), reverse=True)


def find(name: str) -> dict[str, Any] | None:
    """A project by id, by name, or by a word of its name — how a person refers to their own work."""
    want = name.strip().lower()
    all_of = listing()
    for meta in all_of:
        if meta["id"] == want or meta.get("name", "").lower() == want:
            return meta
    slug = _slug(want)
    for meta in all_of:
        if meta["id"] == slug:
            return meta
    near = [m for m in all_of if want in m.get("name", "").lower() or want in m["id"]]
    return near[0] if len(near) == 1 else None


# ----------------------------------------------------------------------------- what is actually there


def _site_state(job_id: str) -> dict[str, Any]:
    """What the site job holds, read from the folder now — never remembered."""
    job = jobs_dir() / job_id  # not job_dir: a project may point at a job the user has since deleted
    gis, out = job / "00-gis", {"job_id": job_id, "exists": False}
    if not (gis / "site.json").is_file():
        out["gone"] = True
        return out
    site = json.loads((gis / "site.json").read_text(encoding="utf-8"))
    out.update(exists=True, label=site.get("label", job_id), size_m=site.get("size_m"),
               fetched=site.get("fetched"), layers=site.get("layers", []))
    placed = gis / "project.json"
    if placed.is_file():
        meta = json.loads(placed.read_text(encoding="utf-8"))
        p = meta.get("placement", meta)  # the placement sits under its own key since the file got a footprint
        out["model_placed"] = {"name": p.get("name", ""), "source": p.get("source") or "given",
                               "rotation_deg": p.get("rotation_deg")}
    assets = gis / "assets.json"
    if assets.is_file():
        raw = json.loads(assets.read_text(encoding="utf-8"))
        out["assets"] = len(raw.get("instances", raw) if isinstance(raw, dict) else raw)
    out["exports"] = sorted(p.name for p in (job / "cad").glob("*")) if (job / "cad").is_dir() else []
    out["maps"] = sorted(p.name for p in (job / "map").glob("*.pdf")) if (job / "map").is_dir() else []
    manifest = job / "02-prep" / "manifest.json"
    if manifest.is_file():
        m = json.loads(manifest.read_text(encoding="utf-8"))
        out["print"] = {"scale": m.get("scale"), "parts": len(m.get("parts", [])),
                        "printer": (m.get("printer_profile") or {}).get("name"),
                        "issues": len(m.get("issues", []))}
    return out


def _job_of(path: Path) -> str | None:
    """The job this export was prepared in, if there is one — without hashing the file again.

    The print chain names a job `<file>-<digest>` and keeps the export inside it, so the model either sits in a
    job already or has one named after it. Nothing is created here: a model nobody has prepared yet has no job,
    which is a true answer and the glance page says so.
    """
    from .jobs import job_id_for_source

    try:
        inside = job_id_for_source(path)
    except ValueError:  # not under the Archi folder at all
        return None
    if inside:
        return inside
    stem = _slug(path.stem)
    jobs = [d for d in jobs_dir().glob(f"{stem}-*") if (d / "01-export" / path.name).is_file()]
    return max(jobs, key=lambda d: d.stat().st_mtime).name if jobs else None


def _model_state(path_str: str) -> dict[str, Any]:
    """What the architect's own model is, and how far through the print chain it has been taken."""
    from .jobs import job_dir

    path = Path(path_str)
    out: dict[str, Any] = {"file": path_str, "exists": path.is_file()}
    if not path.is_file():
        return out
    out["size_mb"] = round(path.stat().st_size / 1e6, 1)
    job_id = _job_of(path)
    if not job_id:
        return out
    out["job_id"] = job_id
    manifest = job_dir(job_id) / "02-prep" / "manifest.json"
    if manifest.is_file():
        m = json.loads(manifest.read_text(encoding="utf-8"))
        out["print"] = {"scale": m.get("scale"), "parts": len(m.get("parts", [])),
                        "printer": (m.get("printer_profile") or {}).get("name"),
                        "issues": len(m.get("issues", []))}
    return out


def state(meta: dict[str, Any]) -> dict[str, Any]:
    """The project as it stands right now, read from the job folders, with the next step to offer."""
    out: dict[str, Any] = {"id": meta["id"], "name": meta.get("name", meta["id"]),
                           "created": meta.get("created"), "updated": meta.get("updated"),
                           "notes": meta.get("notes", []), "limits": meta.get("limits") or {}}
    if meta.get("site_job"):
        out["site"] = _site_state(meta["site_job"])
    if meta.get("model"):
        out["model"] = _model_state(meta["model"])
    out["next"] = _next_step(out)
    return out


def _next_step(s: dict[str, Any]) -> str:
    """One thing to do next, from what is missing. Advice, never an action."""
    site, model = s.get("site"), s.get("model")
    if not site or not site.get("exists"):
        return tr("project.next_site")
    if model and model.get("exists") and "model_placed" not in site:
        return tr("project.next_place")
    if not site.get("exports"):
        return tr("project.next_export")
    if not model:
        return tr("project.next_model")
    if not model.get("print") and not site.get("print"):
        return tr("project.next_print")
    return tr("project.next_done")


# ----------------------------------------------------------------------------- the glance page


def glance(s: dict[str, Any]) -> Path:
    """A page the architect can open without a model running, so looking at a project costs nothing.

    Written whenever the project changes. It is a view of the job folders, not a second copy of them: every
    line on it was read from disk when it was written, and the time it says so is on it.
    """
    rows: list[tuple[str, str]] = []
    site = s.get("site")
    if site and site.get("exists"):
        rows.append((tr("project.site"), f"{site['label']} — {site['size_m'][0]:.0f} x {site['size_m'][1]:.0f} m"))
        if site.get("model_placed"):
            rows.append((tr("project.placed"), tr(f"place.from.{site['model_placed']['source']}")))
        if site.get("assets"):
            rows.append((tr("project.assets"), str(site["assets"])))
        if site.get("exports"):
            rows.append((tr("project.exports"), ", ".join(site["exports"][:12])))
        if site.get("maps"):
            rows.append((tr("project.maps"), ", ".join(site["maps"])))
        if site.get("print"):
            p = site["print"]
            rows.append((tr("project.print"), f"1:{p['scale']} · {p['parts']} · {p['printer'] or ''}"))
    elif site:
        rows.append((tr("project.site"), tr("project.site_gone", job=site["job_id"])))
    model = s.get("model")
    if model:
        rows.append((tr("project.model"), model["file"] if model["exists"]
                     else tr("project.model_gone", file=model["file"])))
        if model.get("print"):
            p = model["print"]
            rows.append((tr("project.model_print"), f"1:{p['scale']} · {p['parts']} · {p['printer'] or ''}"))
    for key, value in (s.get("limits") or {}).items():
        rows.append((html.escape(str(key)), html.escape(str(value))))
    notes = "".join(f"<li><span>{html.escape(n.get('at', '')[:10])}</span> {html.escape(n.get('text', ''))}</li>"
                    for n in reversed(s.get("notes", [])))
    body = "".join(f"<tr><th>{html.escape(k)}</th><td>{html.escape(v)}</td></tr>" for k, v in rows)
    page = PAGE.format(
        title=html.escape(s["name"]), rows=body or f"<tr><td class='empty'>{tr('project.empty')}</td></tr>",
        next=html.escape(s["next"]), notes=f"<ul class='notes'>{notes}</ul>" if notes else "",
        notes_label=tr("project.notes") if notes else "",
        written=tr("project.written", at=datetime.now().strftime("%Y-%m-%d %H:%M")))
    path = folder() / s["id"] / GLANCE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return path


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<style>
 :root {{ color-scheme: light dark; }}
 body {{ font: 15px/1.5 system-ui, sans-serif; margin: 0; padding: 2.5rem 1.5rem; display: flex;
         justify-content: center; }}
 main {{ width: min(46rem, 100%); }}
 h1 {{ font-size: 1.4rem; margin: 0 0 1.5rem; }}
 table {{ border-collapse: collapse; width: 100%; }}
 th, td {{ text-align: left; padding: .55rem .4rem; border-bottom: 1px solid rgba(128,128,128,.25);
           vertical-align: top; }}
 th {{ width: 11rem; font-weight: 600; opacity: .75; }}
 td.empty {{ opacity: .6; }}
 .next {{ margin: 1.5rem 0 0; padding: .9rem 1rem; border-radius: .5rem; background: rgba(128,128,128,.12); }}
 .notes {{ margin: 1.5rem 0 0; padding-left: 1.1rem; }}
 .notes span {{ opacity: .6; margin-right: .4rem; }}
 footer {{ margin-top: 2rem; opacity: .55; font-size: .85rem; }}
</style></head>
<body><main>
<h1>{title}</h1>
<table>{rows}</table>
<p class="next">{next}</p>
<h2 style="font-size:1rem;margin:1.5rem 0 0">{notes_label}</h2>
{notes}
<footer>{written}</footer>
</main></body></html>
"""


# ----------------------------------------------------------------------------- the tools


def open_project(name: str, site_job: str | None = None, model: str | None = None) -> Any:
    """Open a project by name, or start one. The tool behind open_project."""
    from .core import ToolOutput, _rel

    meta = find(name)
    created = meta is None
    if created:
        meta = {"id": _slug(name), "name": name.strip(), "created": _now(), "notes": []}
        if (folder() / meta["id"] / META_FILE).is_file():  # two names, one slug
            meta["id"] = f"{meta['id']}-{datetime.now().strftime('%H%M%S')}"
    if site_job:
        meta["site_job"] = site_job
    if model:
        meta["model"] = str(_model_path(model))
    write(meta)
    s = state(meta)
    page = glance(s)
    data = {**s, "created_now": created, "glance": _rel(page), "folder": _rel(folder() / meta["id"])}
    summary = (tr("project.started", name=s["name"]) if created
               else tr("project.opened", name=s["name"], since=(s.get("updated") or "")[:10]))
    return ToolOutput(data, summary + " " + s["next"])


def update_project(project: str, name: str | None = None, site_job: str | None = None,
                   model: str | None = None, note: str | None = None,
                   limits: dict[str, Any] | None = None) -> Any:
    """Record what this project now has: its site, its model, its limits, a note. The tool behind
    update_project."""
    from .core import ToolOutput, _rel

    meta = find(project)
    if meta is None:
        raise ArchiError(f"No project '{project}'. open_project starts one.")
    if name:
        meta["name"] = name.strip()
    if site_job:
        meta["site_job"] = site_job
    if model:
        meta["model"] = str(_model_path(model))
    if limits:
        meta["limits"] = {**(meta.get("limits") or {}), **limits}
    if note:
        meta.setdefault("notes", []).append({"at": _now(), "text": note.strip()})
        meta["notes"] = meta["notes"][-MAX_NOTES:]
    write(meta)
    s = state(meta)
    page = glance(s)
    data = {**s, "glance": _rel(page), "folder": _rel(folder() / meta["id"])}
    return ToolOutput(data, tr("project.updated", name=s["name"]) + " " + s["next"])


def _model_path(path_str: str) -> Path:
    from .jobs import resolve_inside_jobs

    path = resolve_inside_jobs(path_str)
    if not path.is_file():
        raise ArchiError(f"{path} is not a file. Put the model in the Archi folder first.")
    return path
