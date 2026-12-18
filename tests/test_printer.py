"""Sending a job to a printer, against a stand-in that answers the way each firmware's API is documented to.

No printer is attached to a test machine, and a test must never start one that is. What can be tested is
everything up to the wire: that Archi recognises which interface answered, that it reads each firmware's own
vocabulary into one shape, that an upload starts nothing, and that a start is refused when the machine is
already busy. The stand-in below is a plain HTTP server speaking the documented routes.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from archi.config import ArchiError
from archi_printer import firmware
from archi_printer.tools import cancel_print, printer_status, start_print, upload_job


class Fake:
    """One stand-in printer. `kind` picks which firmware's routes and words it answers with."""

    def __init__(self, kind: str, state: str = "idle") -> None:
        self.kind, self.state = kind, state
        self.uploads: dict[str, int] = {}
        self.started: list[str] = []
        self.cancelled = 0
        self.requests: list[tuple[str, str]] = []

    # what each firmware calls the state it is in
    def _state_word(self) -> str:
        words = {"moonraker": {"idle": "standby", "printing": "printing", "error": "error"},
                 "prusalink": {"idle": "IDLE", "printing": "PRINTING", "error": "ERROR"},
                 "octoprint": {"idle": "Operational", "printing": "Printing", "error": "Error"}}
        return words[self.kind][self.state]

    def answer(self, method: str, path: str, body: bytes) -> tuple[int, dict]:
        self.requests.append((method, path))
        if self.kind not in ("moonraker", "prusalink", "octoprint"):
            return 404, {"error": "no API here"}  # a Bambu's web port, say: answers, knows none of the routes
        if self.kind == "moonraker":
            return self._moonraker(method, path, body)
        if self.kind == "prusalink":
            return self._prusalink(method, path, body)
        return self._octoprint(method, path, body)

    def _moonraker(self, method, path, body):
        if path.startswith("/api/version"):
            return 404, {"error": "not found"}
        if path.startswith("/printer/info"):
            return 200, {"result": {"state": "ready", "hostname": "voron", "software_version": "v0.12.0"}}
        if path.startswith("/printer/objects/query"):
            return 200, {"result": {"status": {
                "print_stats": {"state": self._state_word(), "filename": self.started[-1] if self.started else "",
                                "print_duration": 1800.0, "message": ""},
                "display_status": {"progress": 0.25},
                "extruder": {"temperature": 214.8, "target": 215.0},
                "heater_bed": {"temperature": 59.7, "target": 60.0}}}}
        if path.startswith("/server/files/upload"):
            name = _filename(body)
            self.uploads[name] = len(body)
            return 201, {"result": {"item": {"path": name}}}
        if path.startswith("/printer/print/start"):
            self.started.append(path.split("filename=")[1])
            self.state = "printing"
            return 200, {"result": "ok"}
        if path.startswith("/printer/print/cancel"):
            self.cancelled += 1
            self.state = "idle"
            return 200, {"result": "ok"}
        return 404, {"error": path}

    def _prusalink(self, method, path, body):
        if path.startswith("/api/version"):
            return 200, {"api": "2.0.0", "server": "2.1.2", "text": "PrusaLink", "hostname": "prusa-mk4s"}
        if path.startswith("/api/v1/status"):
            return 200, {"printer": {"state": self._state_word(), "temp_nozzle": 215.0, "target_nozzle": 215.0,
                                     "temp_bed": 60.0, "target_bed": 60.0},
                         "job": {"id": 7, "progress": 25.0, "time_printing": 1800, "time_remaining": 5400}
                         if self.state == "printing" else {}}
        if path.startswith("/api/v1/job"):
            if method == "DELETE":
                self.cancelled += 1
                self.state = "idle"
                return 204, {}
            return 200, {"id": 7, "file": {"name": self.started[-1] if self.started else "none.gcode"}}
        if path.startswith("/api/v1/files/usb/"):
            name = path.rsplit("/", 1)[1]
            if method == "PUT":
                self.uploads[name] = len(body)
                return 201, {"name": name}
            self.started.append(name)
            self.state = "printing"
            return 204, {}
        return 404, {"error": path}

    def _octoprint(self, method, path, body):
        if path.startswith("/api/version"):
            return 200, {"api": "0.1", "server": "1.9.3", "text": "OctoPrint 1.9.3"}
        if path.startswith("/api/printer"):
            flags = {"printing": self.state == "printing", "paused": False, "error": self.state == "error",
                     "operational": self.state != "error"}
            return 200, {"state": {"text": self._state_word(), "flags": flags},
                         "temperature": {"tool0": {"actual": 215.0, "target": 215.0},
                                         "bed": {"actual": 60.0, "target": 60.0}}}
        if path.startswith("/api/job"):
            if method == "POST" and b"cancel" in body:
                self.cancelled += 1
                self.state = "idle"
                return 204, {}
            return 200, {"job": {"file": {"name": self.started[-1] if self.started else None}},
                         "progress": {"completion": 25.0, "printTime": 1800, "printTimeLeft": 5400}}
        if path == "/api/files/local":
            name = _filename(body)
            self.uploads[name] = len(body)
            return 201, {"files": {"local": {"name": name, "path": name}}}
        if path.startswith("/api/files/local/"):
            self.started.append(path.rsplit("/", 1)[1])
            self.state = "printing"
            return 204, {}
        return 404, {"error": path}


def _filename(body: bytes) -> str:
    marker = b'filename="'
    start = body.index(marker) + len(marker)
    return body[start:body.index(b'"', start)].decode()


@pytest.fixture
def printer(request):
    """A stand-in printer of the requested kind, serving on a port the operating system picks."""
    fake = Fake(getattr(request, "param", "moonraker"))

    class Handler(BaseHTTPRequestHandler):
        def _go(self, method):
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            status, payload = fake.answer(method, self.path, body)
            raw = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        do_GET = lambda self: self._go("GET")        # noqa: E731
        do_POST = lambda self: self._go("POST")      # noqa: E731
        do_PUT = lambda self: self._go("PUT")        # noqa: E731
        do_DELETE = lambda self: self._go("DELETE")  # noqa: E731

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)  # port 0: never collide with anything running here
    threading.Thread(target=server.serve_forever, daemon=True).start()
    fake.url = f"http://127.0.0.1:{server.server_address[1]}"
    yield fake
    server.shutdown()


@pytest.fixture
def sliced(jobs):
    """A job with G-code in 03-slice, as the slicer would leave it."""
    from archi.core import export_job, prepare_model

    import shutil

    job = prepare_model("inbox/house.ifc", scale=200).data["job_id"]
    export_job(job)
    folder = jobs / job / "03-slice"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    (folder / "plate-1.gcode").write_text("; fake\nG1 X1 Y1\n" * 100, encoding="utf-8")
    return job


# --- which interface answered ----------------------------------------------------------------------------


@pytest.mark.parametrize("printer, kind", [("moonraker", "moonraker"), ("prusalink", "prusalink"),
                                           ("octoprint", "octoprint")], indirect=["printer"])
def test_each_interface_is_recognised_by_what_it_answers(printer, kind):
    p = firmware.identify(printer.url)
    assert p.kind == kind and p.name == firmware.NAMES[kind]
    assert p.version


@pytest.mark.parametrize("printer", ["moonraker", "prusalink", "octoprint"], indirect=True)
def test_every_firmware_reports_the_same_shape(printer):
    out = printer_status(url=printer.url).data
    assert out["state"] == "ready"
    assert out["nozzle_c"] == pytest.approx(215.0, abs=0.3) and out["bed_c"] == pytest.approx(60.0, abs=0.3)
    assert out["technology"] in ("fdm", "sla")


@pytest.mark.parametrize("printer", ["moonraker", "prusalink", "octoprint"], indirect=True)
def test_a_running_print_comes_back_with_its_progress(printer, sliced):
    upload_job(sliced, url=printer.url)
    start_print(sliced, url=printer.url)
    out = printer_status(url=printer.url).data
    assert out["state"] == "printing"
    assert out["progress"] == pytest.approx(0.25)
    assert out["remaining_s"] and out["remaining_s"] > 0  # stated, or worked out from the progress


def test_an_address_that_is_not_one_of_the_three_says_so(printer):
    printer.kind = "bambu"  # answers nothing Archi knows
    with pytest.raises(ArchiError, match="Bambu Studio"):
        printer_status(url=printer.url)


def test_a_dead_address_says_what_to_check(jobs):
    with pytest.raises(ArchiError, match="same network"):
        printer_status(url="http://127.0.0.1:9")


def test_no_address_at_all_points_at_the_settings(jobs, monkeypatch):
    monkeypatch.delenv("ARCHI_PRINTER_URL", raising=False)
    monkeypatch.setenv("ARCHI_SETTINGS_FILE", str(jobs / "none.json"))
    with pytest.raises(ArchiError, match="settings app"):
        printer_status()
    with pytest.raises(ArchiError, match="http://"):
        printer_status(url="192.168.1.50")


# --- upload, then start, never both ----------------------------------------------------------------------


@pytest.mark.parametrize("printer", ["moonraker", "prusalink", "octoprint"], indirect=True)
def test_uploading_sends_the_file_and_starts_nothing(printer, sliced, jobs):
    out = upload_job(sliced, url=printer.url).data
    assert len(out["uploaded"]) == 1
    name = out["uploaded"][0]["name"]
    assert name.startswith(sliced) and name.endswith(".gcode")  # traceable on the printer's screen
    assert printer.uploads[name] > 0
    assert printer.started == []  # the whole point
    record = json.loads((jobs / sliced / "03-slice" / "uploads.json").read_text(encoding="utf-8"))
    assert record[name]["printer"] == printer.kind


def test_a_job_with_no_gcode_is_sent_to_the_slicer(printer, jobs):
    from archi.core import prepare_model

    job = prepare_model("inbox/massing.ifc", scale=500).data["job_id"]
    with pytest.raises(ArchiError, match="archi-slicer"):
        upload_job(job, url=printer.url)


def test_starting_needs_an_upload_first(printer, sliced):
    with pytest.raises(ArchiError, match="sent to a printer"):
        start_print(sliced, url=printer.url)


def test_starting_prints_the_uploaded_file(printer, sliced):
    upload_job(sliced, url=printer.url)
    out = start_print(sliced, url=printer.url).data
    assert printer.started and out["file"] in printer.started[-1]
    assert out["state"] == "printing"


def test_a_printer_already_printing_is_not_interrupted(printer, sliced):
    upload_job(sliced, url=printer.url)
    printer.state = "printing"
    with pytest.raises(ArchiError, match="interrupt"):
        start_print(sliced, url=printer.url)
    assert printer.started == []


def test_a_printer_in_error_is_not_started(printer, sliced):
    upload_job(sliced, url=printer.url)
    printer.state = "error"
    with pytest.raises(ArchiError, match="not ready"):
        start_print(sliced, url=printer.url)


def test_several_plates_make_the_caller_name_one(printer, sliced, jobs):
    (jobs / sliced / "03-slice" / "plate-2.gcode").write_text("; fake\n", encoding="utf-8")
    upload_job(sliced, url=printer.url)
    with pytest.raises(ArchiError, match="which one"):
        start_print(sliced, url=printer.url)
    out = start_print(sliced, name=f"{sliced}-plate-2.gcode", url=printer.url).data
    assert out["file"].endswith("plate-2.gcode")


def test_one_plate_can_be_sent_on_its_own(printer, sliced, jobs):
    (jobs / sliced / "03-slice" / "plate-2.gcode").write_text("; fake\n", encoding="utf-8")
    out = upload_job(sliced, plates=[2], url=printer.url).data
    assert [u["name"] for u in out["uploaded"]] == [f"{sliced}-plate-2.gcode"]
    with pytest.raises(ArchiError, match="plate 3"):
        upload_job(sliced, plates=[3], url=printer.url)


# --- stopping --------------------------------------------------------------------------------------------


def test_stopping_asks_before_throwing_the_part_away(printer, sliced):
    upload_job(sliced, url=printer.url)
    start_print(sliced, url=printer.url)
    with pytest.raises(ArchiError, match="throws away"):
        cancel_print(url=printer.url)
    assert printer.cancelled == 0
    out = cancel_print(url=printer.url, confirm=True).data
    assert printer.cancelled == 1 and out["state"] == "ready"


def test_stopping_nothing_says_nothing_is_printing(printer):
    with pytest.raises(ArchiError, match="Nothing is printing"):
        cancel_print(url=printer.url, confirm=True)
