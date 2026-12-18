"""The settings app: a file that wins over the plugin settings, and the local page that writes it."""

import json
import threading
import urllib.error
import urllib.request

import pytest

from archi import config, i18n
from archi.ui import settings_app


def test_file_wins_over_plugin_setting(tmp_path, monkeypatch):
    monkeypatch.setenv("ARCHI_PRINTER", "creality-k2-pro-0.4")
    monkeypatch.setenv("ARCHI_LANGUAGE", "pl")
    monkeypatch.setenv("ARCHI_HOME", str(tmp_path / "env"))
    assert config.default_printer_id() == "creality-k2-pro-0.4" and i18n.current() == "pl"
    own = tmp_path / "mine"
    config.write_settings({"printer": "creality-k2-0.4", "language": "en", "jobs_dir": str(own)})
    assert config.default_printer_id() == "creality-k2-0.4" and i18n.current() == "en"
    assert config.jobs_dir() == own.resolve()
    config.write_settings({})  # empty values fall back to the plugin settings
    assert config.default_printer_id() == "creality-k2-pro-0.4" and config.jobs_dir() == (tmp_path / "env").resolve()


def test_broken_settings_file_is_ignored(monkeypatch):
    config.settings_file().write_text("{not json", encoding="utf-8")
    assert config.read_settings() == {}
    config.settings_file().write_text('["x"]', encoding="utf-8")
    assert config.read_settings() == {}


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("ARCHI_HOME", str(tmp_path / "jobs"))
    httpd, url = settings_app.serve(open_browser=False)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base, token = url.split("/?t=")
    yield base, token
    httpd.shutdown()
    httpd.server_close()


def call(base, token, path, body=None, headers=None):
    h = {"X-Token": token, **(headers or {})}
    data = None if body is None else json.dumps(body).encode()
    if data:
        h["Content-Type"] = "application/json"
    req = urllib.request.Request(base + path, data=data, headers=h)
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_page_needs_the_token(app):
    base, token = app
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(base + "/")
    assert e.value.code == 403
    html = urllib.request.urlopen(f"{base}/?t={token}").read().decode()
    assert token in html and "__TOKEN__" not in html
    assert call(base, "wrong", "/api/state")[0] == 404 or call(base, "wrong", "/api/state")[0] == 403


def test_foreign_host_refused(app):
    base, token = app
    code, _ = call(base, token, "/api/state", headers={"Host": "evil.example"})
    assert code == 403


def test_save_and_printers(app, tmp_path):
    base, token = app
    code, st = call(base, token, "/api/state")
    assert code == 200 and "creality-k2-0.4" in st["printers"]
    code, st = call(base, token, "/api/printer", {"name": "Ender 3 V3", "bed_mm": ["220", "220", "250"], "nozzle_mm": "0.4"})
    assert code == 200 and st["printers"]["ender-3-v3"]["own"] is True
    code, st = call(base, token, "/api/save", {"printer": "ender-3-v3", "language": "Polish", "printer_url": "http://10.0.0.5:7125"})
    assert code == 200 and st["effective"]["printer"] == "ender-3-v3" and st["effective"]["language"] == "pl"
    assert json.loads(config.settings_file().read_text())["language"] == "pl"
    assert call(base, token, "/api/save", {"printer": "nope"})[0] == 400
    assert call(base, token, "/api/save", {"printer_url": "ftp://x"})[0] == 400
    assert call(base, token, "/api/printer", {"name": "Bad", "bed_mm": ["0", "1", "1"], "nozzle_mm": "0.4"})[0] == 400
    assert call(base, token, "/api/printer", {"name": "x", "id": "creality-k2-0.4", "bed_mm": [1, 1, 1], "nozzle_mm": 0.4})[0] == 400
    code, st = call(base, token, "/api/printer/delete", {"id": "ender-3-v3"})
    assert code == 200 and "ender-3-v3" not in st["printers"] and st["effective"]["printer"] == "creality-k2-0.4"


def test_post_without_token_refused(app):
    base, token = app
    assert call(base, "wrong", "/api/save", {})[0] == 403


def test_the_page_lists_projects_and_assets(app, tmp_path):
    from archi.projects import open_project

    base, token = app
    code, st = call(base, token, "/api/state")
    assert code == 200 and st["projects"] == [] and st["assets"] == []
    open_project("Mokotów house")
    code, st = call(base, token, "/api/state")
    assert [p["id"] for p in st["projects"]] == ["mokotow-house"]
    assert st["projects"][0]["glance"] is True
    # the page itself must know how to show them
    html = urllib.request.urlopen(f"{base}/?t={token}").read().decode()
    assert 'id="projects"' in html and 'id="assets"' in html


def test_opening_an_unknown_project_is_refused(app):
    base, token = app
    assert call(base, token, "/api/open", {"what": "project", "id": "nope"})[0] == 400
