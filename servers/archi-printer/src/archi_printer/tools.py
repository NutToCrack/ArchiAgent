"""The four calls: what the printer is doing, put the files on it, start one, stop it.

Upload and start stay apart on purpose, and the split is not ceremony. A file sitting on a printer costs
nothing and can be deleted; a print that starts while nobody is in the room can weld a model to the bed, bury
a nozzle, or run twenty hours of filament into a tangle. So this module will upload all day, and starts only
when it is asked to start, by name, with the printer's own state checked first.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from archi.config import ArchiError, _setting, jobs_dir, printer_profile
from archi.core import ToolOutput, _rel
from archi.i18n import tr
from archi.jobs import append_log, job_dir

from . import firmware
from .firmware import Printer, Status

SLICE_DIR = "03-slice"
UPLOADS_FILE = "uploads.json"
BUSY = {"printing", "paused", "busy"}


def _address(url: str | None = None, api_key: str | None = None) -> tuple[str, str | None]:
    """The printer's address: the one given here, else the one set in the settings app or the plugin."""
    address = (url or _setting("ARCHI_PRINTER_URL")).strip()
    if not address:
        raise ArchiError(tr("printer.no_address"))
    if not address.startswith(("http://", "https://")):
        raise ArchiError(tr("printer.bad_address", url=address))
    return address.rstrip("/"), (api_key or _setting("ARCHI_PRINTER_API_KEY") or None)


def _connect(url: str | None = None, api_key: str | None = None) -> Printer:
    address, key = _address(url, api_key)
    return firmware.identify(address, key)


def _state_line(p: Printer, s: Status) -> str:
    if s.state == "printing" and s.file:
        done = f"{s.progress * 100:.0f}" if s.progress is not None else "?"
        left = tr("printer.minutes", n=round(s.remaining_s / 60)) if s.remaining_s else tr("printer.unknown_left")
        return tr("printer.printing", name=p.name, file=s.file, percent=done, left=left)
    return tr("printer.state", name=p.name, state=tr(f"printer.state_{s.state}"), text=s.state_text)


def _gcode_files(job_id: str) -> list[Path]:
    folder = job_dir(job_id) / SLICE_DIR
    files = sorted(p for p in folder.glob("*.gcode") if p.is_file()) if folder.is_dir() else []
    files += sorted(p for p in folder.glob("*.bgcode") if p.is_file()) if folder.is_dir() else []
    if not files:
        raise ArchiError(tr("printer.not_sliced", job_id=job_id))
    return files


def _remote_name(job_id: str, file: Path) -> str:
    """The name the file takes on the printer. The job id goes in front, so a plate found on the printer's
    screen three days later can still be traced back to a model."""
    stem = file.stem if file.stem.startswith(job_id) else f"{job_id}-{file.stem}"
    return f"{stem}{file.suffix}"


def _uploads(job_id: str) -> tuple[Path, dict[str, Any]]:
    path = job_dir(job_id) / SLICE_DIR / UPLOADS_FILE
    try:
        return path, json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return path, {}


def printer_status(url: str | None = None, api_key: str | None = None) -> ToolOutput:
    """What the machine says it is doing."""
    p = _connect(url, api_key)
    s = firmware.status(p)
    profile = printer_profile()
    data = {"printer": {"kind": p.kind, "name": p.name, "version": p.version, "url": p.url, **p.extras},
            "profile": profile.get("id"), "technology": profile.get("technology", "fdm"), **s.as_dict()}
    issues = []
    if s.state == "error" and s.message:
        issues.append(s.message)
    if s.state == "offline":
        issues.append(tr("printer.offline_hint"))
    return ToolOutput({**data, "issues": issues}, _state_line(p, s))


def upload_job(job_id: str, plates: Sequence[int] | None = None, url: str | None = None,
               api_key: str | None = None) -> ToolOutput:
    """Put a sliced job's G-code on the printer. Starts nothing."""
    p = _connect(url, api_key)
    files = _gcode_files(job_id)
    if plates:
        wanted = {int(n) for n in plates}
        files = [f for f in files if any(f.stem.endswith(f"plate-{n}") or f"plate-{n}." in f.name
                                        for n in wanted)]
        if not files:
            raise ArchiError(tr("printer.no_such_plate", plates=", ".join(str(n) for n in sorted(wanted)),
                                job_id=job_id))
    path, record = _uploads(job_id)
    sent: list[dict[str, Any]] = []
    for file in files:
        name = _remote_name(job_id, file)
        remote = firmware.upload(p, file, name)
        sent.append({"file": _rel(file), "name": remote, "mb": round(file.stat().st_size / 1e6, 1)})
        record[name] = {"remote": remote, "printer": p.kind, "url": p.url, "local": _rel(file),
                        "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    append_log(job_id, {"tool": "upload_job", "printer": p.kind, "files": [s["name"] for s in sent]})
    total = sum(s["mb"] for s in sent)
    return ToolOutput({"job_id": job_id, "printer": p.name, "uploaded": sent, "next": sent[0]["name"],
                       "issues": []},
                      tr("printer.uploaded", n=len(sent), name=p.name, mb=total, first=sent[0]["name"]),
                      job_id=job_id)


def start_print(job_id: str, name: str | None = None, url: str | None = None,
                api_key: str | None = None) -> ToolOutput:
    """Start a print that was uploaded. Ask the user first: this moves a real machine."""
    p = _connect(url, api_key)
    _, record = _uploads(job_id)
    if not record:
        raise ArchiError(tr("printer.nothing_uploaded", job_id=job_id))
    if name is None and len(record) > 1:
        raise ArchiError(tr("printer.which_file", files=", ".join(sorted(record))))
    key = name or next(iter(record))
    entry = record.get(key) or next((v for k, v in record.items() if k.endswith(key) or v["remote"] == key),
                                    None)
    if entry is None:
        raise ArchiError(tr("printer.not_uploaded", name=key, files=", ".join(sorted(record))))
    before = firmware.status(p)
    if before.state in BUSY:
        raise ArchiError(tr("printer.busy", state=tr(f"printer.state_{before.state}"),
                            file=before.file or tr("printer.a_file")))
    if before.state in ("error", "offline"):
        raise ArchiError(tr("printer.not_ready", name=p.name, text=before.state_text))
    firmware.start(p, entry["remote"])
    after = firmware.status(p)
    append_log(job_id, {"tool": "start_print", "printer": p.kind, "file": entry["remote"]})
    return ToolOutput({"job_id": job_id, "printer": p.name, "file": entry["remote"],
                       "state": after.state, "state_text": after.state_text,
                       "issues": [] if after.state in ("printing", "busy") else [tr("printer.not_printing_yet")]},
                      tr("printer.started", file=entry["remote"], name=p.name), job_id=job_id)


def cancel_print(url: str | None = None, api_key: str | None = None, confirm: bool = False) -> ToolOutput:
    """Stop the print that is running. The part is lost; that is what stopping means."""
    p = _connect(url, api_key)
    before = firmware.status(p)
    if before.state not in ("printing", "paused"):
        raise ArchiError(tr("printer.nothing_printing", state=tr(f"printer.state_{before.state}")))
    if not confirm:
        raise ArchiError(tr("printer.confirm_cancel", file=before.file or tr("printer.a_file"),
                            percent=f"{(before.progress or 0) * 100:.0f}"))
    firmware.cancel(p)
    after = firmware.status(p)
    return ToolOutput({"printer": p.name, "was_printing": before.file, "state": after.state,
                       "state_text": after.state_text, "issues": []},
                      tr("printer.cancelled", file=before.file or tr("printer.a_file"), name=p.name))
