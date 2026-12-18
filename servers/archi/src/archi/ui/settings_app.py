"""The Archi settings app: a small local page to set the jobs folder, printer, language and printer address.

    archi-settings            opens it in the browser (Windows: Archi-settings.cmd in the repo does this with uvx)

It runs on this computer only (127.0.0.1, a random port, a one-time token in the address) and uses no model, so
changing settings costs no tokens. Choices go to ~/Archi/settings.json (see config.read_settings); the server reads
that file on every call, so a change applies at once. Printers you add go to printers.json in the jobs folder.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import subprocess
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .. import __version__, config, i18n
from ..config import ArchiError

MAX_BODY = 64 * 1024


def _slug(name: str) -> str:
    return config.slugify(name, "printer")


def state() -> dict[str, Any]:
    """Everything the page shows: saved values, what Archi uses now, printers, languages."""
    saved = config.read_settings()
    effective = {"jobs_dir": str(config.jobs_dir()), "printer": config.default_printer_id(), "language": i18n.current()}
    problem = None
    try:
        profiles = config.printers()
    except ArchiError as exc:  # a broken printers.json must not lock the user out of the page
        profiles, problem = {k: dict(v, default=False) for k, v in config._load_json("printers.json").items()}, str(exc)
    return {"version": __version__, "saved": saved, "effective": effective, "printers": profiles,
            "languages": list(i18n.available()), "ui_lang": i18n.current(), "settings_file": str(config.settings_file()),
            "default_jobs_dir": str(config.DEFAULT_JOBS_DIR), "problem": problem,
            "projects": _projects(), "assets": _assets()}


def _projects() -> list[dict[str, Any]]:
    """The projects, as the page shows them: enough to recognise one, nothing that needs a model to work out."""
    from .. import projects

    try:
        out = []
        for meta in projects.listing():
            folder = projects.folder() / meta["id"]
            out.append({"id": meta["id"], "name": meta.get("name", meta["id"]),
                        "updated": (meta.get("updated") or "")[:10], "site": meta.get("site_job", ""),
                        "model": Path(meta["model"]).name if meta.get("model") else "",
                        "notes": len(meta.get("notes", [])),
                        "glance": (folder / projects.GLANCE_FILE).is_file()})
        return out
    except (OSError, ValueError):  # the page must open even when a project file is broken
        return []


def _assets() -> list[dict[str, Any]]:
    """The asset library, as the page shows it."""
    from .. import assets

    try:
        return [{"id": a.get("id", ""), "category": a.get("category", ""), "name": a.get("name", a.get("id", "")),
                 "size_m": a.get("size_m"), "licence": a.get("licence", ""),
                 "print_ready": bool(a.get("print_ready"))} for a in assets.catalogue()]
    except (OSError, ValueError):
        return []


def save(body: dict[str, Any]) -> dict[str, Any]:
    values = {k: body.get(k, "") for k in config.SETTINGS_KEYS}
    for k, v in values.items():
        if not isinstance(v, str):
            raise ArchiError(f"{k} must be text.")
    if values["jobs_dir"].strip():
        folder = Path(values["jobs_dir"].strip()).expanduser()
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ArchiError(f"Can't use {folder} as the jobs folder ({exc.strerror or exc}).") from exc
        values["jobs_dir"] = str(folder.resolve())
    if values["language"].strip():
        values["language"] = i18n.normalize(values["language"])
    if values["printer"].strip() and values["printer"].strip() not in config.printers():
        raise ArchiError(f"Unknown printer '{values['printer']}'. Add it first.")
    url = values["printer_url"].strip()
    if url and not re.match(r"^https?://\S+$", url):
        raise ArchiError("The printer address must start with http:// or https://, for example http://192.168.1.50:7125.")
    config.write_settings(values)
    return state()


def _printers_file() -> tuple[Path, dict[str, Any]]:
    path = config.jobs_dir() / config.USER_PRINTERS_FILE
    if not path.is_file():
        return path, {}
    try:
        own = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ArchiError(f"{path} is not valid JSON ({exc}). Fix or delete it first.") from exc
    if not isinstance(own, dict):
        raise ArchiError(f"{path} must hold an object of printer profiles keyed by id.")
    return path, own


def save_printer(body: dict[str, Any]) -> dict[str, Any]:
    """Add or change one of the user's own printers: a name, the bed in mm, and the nozzle (filament) or the
    screen's pixel (resin)."""
    name = str(body.get("name", "")).strip()
    technology = str(body.get("technology") or "fdm").strip()
    key = "pixel_mm" if technology == "sla" else "nozzle_mm"
    try:
        bed = [float(body["bed_mm"][k]) for k in range(3)]
        size = float(body[key])
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ArchiError("A printer needs a name, the bed as three sizes in mm, and the nozzle in mm "
                         "(or the screen's pixel in mm for a resin printer).") from exc
    bed = [int(v) if v == int(v) else v for v in bed]
    size = int(size) if size == int(size) else size
    pid = str(body.get("id") or "").strip() or _slug(name)
    if pid in config._load_json("printers.json"):
        raise ArchiError(f"'{pid}' is a built-in printer. Use another name.")
    path, own = _printers_file()
    own[pid] = {"name": name, "technology": technology, "bed_mm": bed, key: size}
    config._own_profile(pid, own[pid], path)  # the same checks the server makes
    path.write_text(json.dumps(own, indent=2, ensure_ascii=False), encoding="utf-8")
    return state()


def delete_printer(body: dict[str, Any]) -> dict[str, Any]:
    pid = str(body.get("id", ""))
    path, own = _printers_file()
    if pid not in own:
        raise ArchiError(f"'{pid}' is not one of your own printers.")
    del own[pid]
    path.write_text(json.dumps(own, indent=2, ensure_ascii=False), encoding="utf-8")
    saved = config.read_settings()
    if saved.get("printer") == pid:
        config.write_settings({k: v for k, v in saved.items() if k != "printer"})
    return state()


def open_folder(body: dict[str, Any]) -> dict[str, Any]:
    """Open the jobs folder, or a project's glance page, in whatever the computer opens such things with."""
    from .. import projects

    folder = config.jobs_dir()
    if body.get("what") == "project" and body.get("id"):
        base = projects.folder() / str(body["id"])
        if not base.is_dir():
            raise ArchiError(f"No project '{body['id']}'.")
        page_path = base / projects.GLANCE_FILE
        folder = page_path if page_path.is_file() else base
    if sys.platform == "win32":
        os.startfile(str(folder))  # noqa: S606 - the user's own jobs folder
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(folder)])  # noqa: S603,S607
    else:
        subprocess.Popen(["xdg-open", str(folder)])  # noqa: S603,S607
    return {"opened": str(folder)}


ROUTES = {"/api/save": save, "/api/printer": save_printer, "/api/printer/delete": delete_printer,
          "/api/open": open_folder}


def page() -> str:
    return resources.files("archi").joinpath("data", "settings", "settings.html").read_text(encoding="utf-8")


def make_handler(token: str, port: int) -> type[BaseHTTPRequestHandler]:
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        server_version = "ArchiSettings"

        def log_message(self, *args: Any) -> None:  # quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self' 'unsafe-inline'; img-src 'self' data:")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, data: Any) -> None:
            self._send(code, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _allowed(self) -> bool:
            # the Host check stops DNS rebinding; the token stops other pages in the browser from calling the app
            return self.headers.get("Host", "") in hosts

        def do_GET(self) -> None:  # noqa: N802
            url = urlparse(self.path)
            if not self._allowed():
                return self._json(403, {"error": "forbidden"})
            if url.path == "/":
                if parse_qs(url.query).get("t", [""])[0] != token:
                    return self._send(403, b"Open the settings with the archi-settings command.", "text/plain")
                html = page().replace("__TOKEN__", token).replace("__ARCHI_VERSION__", __version__)
                return self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
            if url.path == "/api/state" and self.headers.get("X-Token") == token:
                return self._json(200, state())
            self._json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            route = ROUTES.get(urlparse(self.path).path)
            if not self._allowed() or self.headers.get("X-Token") != token:
                return self._json(403, {"error": "forbidden"})
            if route is None:
                return self._json(404, {"error": "not found"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 <= length <= MAX_BODY:
                    raise ArchiError("Request too large.")
                body = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(body, dict):
                    raise ArchiError("Expected an object.")
                self._json(200, route(body))
            except ArchiError as exc:
                self._json(400, {"error": str(exc)})
            except (ValueError, OSError) as exc:
                self._json(400, {"error": f"{type(exc).__name__}: {exc}"})

    return Handler


def serve(open_browser: bool = True) -> tuple[ThreadingHTTPServer, str]:
    token = secrets.token_urlsafe(16)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    port = httpd.server_address[1]
    httpd.RequestHandlerClass = make_handler(token, port)
    url = f"http://127.0.0.1:{port}/?t={token}"
    if open_browser:
        threading.Timer(0.3, webbrowser.open, args=(url,)).start()
    return httpd, url


def main() -> None:
    httpd, url = serve()
    print(f"Archi settings: {url}\nClose this window (or press Ctrl+C) when you are done.", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
