"""The three local printer interfaces an architect's machine is likely to be running, behind one shape.

Moonraker is Klipper's API, which is what a Creality K1 or K2 with Klipper, a Voron, a Ratrig and most
self-built machines answer on. PrusaLink runs on the printer itself on an MK4S, an XL or a Core One. OctoPrint
sits in front of anything with a USB port, which is how an older Ender or a Prusa MK3 gets on the network.

Three vocabularies for the same four questions, so each adapter answers them and nothing above this module
knows which machine it is talking to. What each one says about itself is reported as it said it: a printer's
own "printer is printing" is a better message than anything written here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from archi.config import ArchiError

from . import http

# What the three firmwares call a state, mapped onto the five words a person uses about a printer.
STATES = {
    "moonraker": {"standby": "ready", "printing": "printing", "paused": "paused", "complete": "ready",
                  "cancelled": "ready", "error": "error", "ready": "ready", "startup": "busy",
                  "shutdown": "error"},
    "prusalink": {"IDLE": "ready", "READY": "ready", "PRINTING": "printing", "PAUSED": "paused",
                  "FINISHED": "ready", "STOPPED": "ready", "ERROR": "error", "ATTENTION": "error",
                  "BUSY": "busy", "OFFLINE": "offline"},
    "octoprint": {"operational": "ready", "printing": "printing", "paused": "paused", "pausing": "printing",
                  "cancelling": "printing", "error": "error", "closedorerror": "offline", "offline": "offline",
                  "connecting": "busy", "ready": "ready"},
}
NAMES = {"moonraker": "Moonraker (Klipper)", "prusalink": "PrusaLink", "octoprint": "OctoPrint"}


@dataclass
class Printer:
    """A machine that answered, and what it said it was."""

    kind: str
    name: str
    version: str
    url: str
    key: str | None = None
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class Status:
    """The same answer from every firmware. A figure the printer did not state stays None, never a zero."""

    state: str
    state_text: str
    file: str | None = None
    progress: float | None = None
    elapsed_s: float | None = None
    remaining_s: float | None = None
    nozzle_c: float | None = None
    nozzle_target_c: float | None = None
    bed_c: float | None = None
    bed_target_c: float | None = None
    message: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v is not None and v != ""}


def _f(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out


def identify(url: str, key: str | None = None) -> Printer:
    """Ask the address what it is. `/api/version` answers on PrusaLink and OctoPrint and says which; Moonraker
    has no such route and is asked its own."""
    try:
        info = http.get_json(url, "/api/version", key, timeout=http.CONNECT_S)
    except http.HttpError as exc:
        if exc.status in (401, 403):
            raise ArchiError(f"{url} refused the API key. Put the printer's own key in the settings app "
                            f"(Printer address and API key); OctoPrint shows it under Settings > API, "
                            f"PrusaLink on the printer's screen.") from exc
        info = None
    if isinstance(info, dict) and info:
        text = str(info.get("text") or info.get("server") or "")
        kind = "prusalink" if "prusa" in text.lower() or info.get("hostname", "").startswith("prusa") \
            else "octoprint" if "octoprint" in text.lower() else ""
        if not kind:  # an API that answers /api/version and names neither is not one of these two
            kind = "octoprint" if "api" in info and "server" in info else ""
        if kind:
            return Printer(kind, NAMES[kind], str(info.get("server") or info.get("api") or ""), url, key,
                           {"text": text, "hostname": str(info.get("hostname", ""))})
    try:
        got = http.get_json(url, "/printer/info", key, timeout=http.CONNECT_S)
    except http.HttpError as exc:
        raise ArchiError(f"{url} answered, but not with an interface Archi knows ({exc.status} at "
                         f"/printer/info). Archi drives Moonraker, PrusaLink and OctoPrint. A Bambu machine "
                         f"on LAN is not one of them: send those prints from Bambu Studio.") from exc
    result = got.get("result", got) if isinstance(got, dict) else {}
    return Printer("moonraker", NAMES["moonraker"], str(result.get("software_version", "")), url, key,
                   {"hostname": str(result.get("hostname", "")),
                    "state_message": str(result.get("state_message", ""))})


# --- Moonraker -------------------------------------------------------------------------------------------


def _moonraker_status(p: Printer) -> Status:
    got = http.get_json(p.url, "/printer/objects/query", p.key,
                        {"print_stats": "", "display_status": "", "extruder": "", "heater_bed": ""})
    s = (got.get("result") or {}).get("status") or {}
    stats, display = s.get("print_stats") or {}, s.get("display_status") or {}
    raw = str(stats.get("state", "")).lower()
    elapsed = _f(stats.get("print_duration"))
    progress = _f(display.get("progress"))
    remaining = None
    if elapsed and progress and 0.01 < progress < 1:  # Klipper states no estimate, so this is arithmetic
        remaining = elapsed * (1 - progress) / progress
    return Status(STATES["moonraker"].get(raw, "busy"), raw or "unknown", stats.get("filename") or None,
                  progress, elapsed, remaining,
                  _f((s.get("extruder") or {}).get("temperature")),
                  _f((s.get("extruder") or {}).get("target")),
                  _f((s.get("heater_bed") or {}).get("temperature")),
                  _f((s.get("heater_bed") or {}).get("target")),
                  str(stats.get("message") or p.extras.get("state_message") or ""))


def _moonraker_upload(p: Printer, file: Path, name: str) -> str:
    got = http.post_file(p.url, "/server/files/upload", file, fields={"root": "gcodes"}, key=p.key, name=name)
    item = (got.get("result") or {}).get("item") or {} if isinstance(got, dict) else {}
    return str(item.get("path") or name)


def _moonraker_start(p: Printer, name: str) -> None:
    http.post_json(p.url, "/printer/print/start", p.key, query={"filename": name})


def _moonraker_cancel(p: Printer) -> None:
    http.post_json(p.url, "/printer/print/cancel", p.key)


# --- PrusaLink -------------------------------------------------------------------------------------------


def _prusalink_status(p: Printer) -> Status:
    got = http.get_json(p.url, "/api/v1/status", p.key)
    printer, job = got.get("printer") or {}, got.get("job") or {}
    raw = str(printer.get("state", "")).upper()
    name = None
    if job:
        try:
            name = ((http.get_json(p.url, "/api/v1/job", p.key).get("file") or {}).get("display_name")
                    or (http.get_json(p.url, "/api/v1/job", p.key).get("file") or {}).get("name"))
        except (http.HttpError, ArchiError):
            name = None
    progress = _f(job.get("progress"))
    return Status(STATES["prusalink"].get(raw, "busy"), raw or "unknown", name,
                  None if progress is None else progress / 100.0,
                  _f(job.get("time_printing")), _f(job.get("time_remaining")),
                  _f(printer.get("temp_nozzle")), _f(printer.get("target_nozzle")),
                  _f(printer.get("temp_bed")), _f(printer.get("target_bed")),
                  str(got.get("message") or ""))


def _prusalink_upload(p: Printer, file: Path, name: str) -> str:
    http.put_file(p.url, f"/api/v1/files/usb/{name}", file, p.key,
                  {"Print-After-Upload": "?0", "Overwrite": "?1"})  # never print on upload: that is its own call
    return name


def _prusalink_start(p: Printer, name: str) -> None:
    http.post_json(p.url, f"/api/v1/files/usb/{name}", p.key)


def _prusalink_cancel(p: Printer) -> None:
    job = http.get_json(p.url, "/api/v1/job", p.key)
    job_id = job.get("id") if isinstance(job, dict) else None
    if job_id is None:
        raise ArchiError("PrusaLink reports no running job to stop.")
    http.delete(p.url, f"/api/v1/job/{job_id}", p.key)


# --- OctoPrint -------------------------------------------------------------------------------------------


def _octoprint_status(p: Printer) -> Status:
    try:
        state = http.get_json(p.url, "/api/printer", p.key)
    except http.HttpError as exc:
        if exc.status == 409:  # OctoPrint is up but has no printer on the other end of the USB cable
            return Status("offline", "not connected", message=exc.body[:200])
        raise
    flags = (state.get("state") or {}).get("flags") or {}
    text = str((state.get("state") or {}).get("text", ""))
    raw = next((k for k in ("printing", "paused", "error", "operational") if flags.get(k)), text.lower())
    temps = state.get("temperature") or {}
    job, progress = {}, {}
    try:
        got = http.get_json(p.url, "/api/job", p.key)
        job, progress = got.get("job") or {}, got.get("progress") or {}
    except (http.HttpError, ArchiError):
        pass
    done = _f(progress.get("completion"))
    return Status(STATES["octoprint"].get(raw.replace(" ", ""), "busy"), text or raw,
                  ((job.get("file") or {}).get("name")) or None,
                  None if done is None else done / 100.0,
                  _f(progress.get("printTime")), _f(progress.get("printTimeLeft")),
                  _f((temps.get("tool0") or {}).get("actual")), _f((temps.get("tool0") or {}).get("target")),
                  _f((temps.get("bed") or {}).get("actual")), _f((temps.get("bed") or {}).get("target")))


def _octoprint_upload(p: Printer, file: Path, name: str) -> str:
    got = http.post_file(p.url, "/api/files/local", file, fields={"select": "false", "print": "false"},
                         key=p.key, name=name)
    local = ((got.get("files") or {}).get("local") or {}) if isinstance(got, dict) else {}
    return str(local.get("path") or local.get("name") or name)


def _octoprint_start(p: Printer, name: str) -> None:
    http.post_json(p.url, f"/api/files/local/{name}", p.key, {"command": "select", "print": True})


def _octoprint_cancel(p: Printer) -> None:
    http.post_json(p.url, "/api/job", p.key, {"command": "cancel"})


ADAPTERS = {
    "moonraker": (_moonraker_status, _moonraker_upload, _moonraker_start, _moonraker_cancel),
    "prusalink": (_prusalink_status, _prusalink_upload, _prusalink_start, _prusalink_cancel),
    "octoprint": (_octoprint_status, _octoprint_upload, _octoprint_start, _octoprint_cancel),
}


def status(p: Printer) -> Status:
    return ADAPTERS[p.kind][0](p)


def upload(p: Printer, file: Path, name: str) -> str:
    """Put the file on the printer. It never starts anything: that is start()'s own decision."""
    return ADAPTERS[p.kind][1](p, file, name)


def start(p: Printer, name: str) -> None:
    return ADAPTERS[p.kind][2](p, name)


def cancel(p: Printer) -> None:
    return ADAPTERS[p.kind][3](p)
