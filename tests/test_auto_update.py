"""The automatic update: at most one check a day, never in the way of starting a session."""

import importlib.util
import json
import sys

import pytest

from conftest import REPO

spec = importlib.util.spec_from_file_location("auto_update", REPO / "scripts" / "auto_update.py")
au = importlib.util.module_from_spec(spec)
spec.loader.exec_module(au)

DAY = 24 * 3600


@pytest.fixture
def env(tmp_path, monkeypatch):
    claude = tmp_path / "claude"
    data = tmp_path / "data"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude))
    monkeypatch.setenv("CLAUDE_PLUGIN_DATA", str(data))
    monkeypatch.delenv("ARCHI_AUTO_UPDATE", raising=False)
    monkeypatch.delenv("CLAUDE_PLUGIN_ROOT", raising=False)
    spawned = []
    monkeypatch.setattr(au, "spawn_worker", lambda: spawned.append(1))

    def install(version):
        (claude / "plugins").mkdir(parents=True, exist_ok=True)
        (claude / "plugins" / "installed_plugins.json").write_text(
            json.dumps({"plugins": {au.PLUGIN: [{"version": version}]}}), encoding="utf-8")

    def running(version):
        monkeypatch.setenv("CLAUDE_PLUGIN_ROOT", str(claude / "plugins" / "cache" / "archi-tools" / "archi" / version))

    return data, install, running, spawned


def test_checks_once_a_day(env):
    data, install, running, spawned = env
    install("1.0.0")
    running("1.0.0")
    assert au.hook(now=1000.0) is None
    assert spawned == [1]
    au.hook(now=1000.0 + DAY - 60)  # a second session the same day
    assert spawned == [1]
    au.hook(now=1000.0 + DAY + 1)
    assert spawned == [1, 1]


def test_clock_set_back_does_not_block_forever(env):
    data, install, running, spawned = env
    install("1.0.0")
    au.hook(now=5 * DAY)
    au.hook(now=1 * DAY)  # last check lies in the future
    assert len(spawned) == 2


def test_says_once_per_session_that_a_newer_version_waits(env):
    data, install, running, spawned = env
    install("1.1.0")
    running("1.0.0")
    out = au.hook(now=1.0)
    assert "1.1.0" in out["systemMessage"] and "1.0.0" in out["systemMessage"]
    assert out["hookSpecificOutput"]["hookEventName"] == "SessionStart"
    running("1.1.0")
    assert au.hook(now=2.0) is None


def test_off_switches(env, monkeypatch):
    data, install, running, spawned = env
    install("1.0.0")
    monkeypatch.setenv("ARCHI_AUTO_UPDATE", "0")
    assert au.hook(now=1.0) is None and spawned == []
    monkeypatch.delenv("ARCHI_AUTO_UPDATE")
    data.mkdir(parents=True)
    (data / "auto-update.off").write_text("", encoding="utf-8")
    assert au.hook(now=1.0) is None and spawned == []


def test_not_installed_from_the_marketplace_does_nothing(env):
    data, install, running, spawned = env  # no installed_plugins.json: a --plugin-dir session
    assert au.hook(now=1.0) is None and spawned == []


def test_worker_records_result_and_new_version(env, monkeypatch):
    data, install, running, spawned = env
    install("1.0.0")
    monkeypatch.setattr(au, "find_claude", lambda: "claude")

    def fake_update(cli):
        install("1.1.0")
        return True, "Updated"
    monkeypatch.setattr(au, "run_update", fake_update)
    assert au.worker() == 0
    state = json.loads((data / "state.json").read_text(encoding="utf-8"))
    assert state["last_result"] == "ok" and state["updated_from"] == "1.0.0" and state["updated_to"] == "1.1.0"


def test_worker_without_cli_fails_quietly(env, monkeypatch):
    data, install, running, spawned = env
    install("1.0.0")
    monkeypatch.setattr(au, "find_claude", lambda: None)
    assert au.worker() == 1
    assert json.loads((data / "state.json").read_text(encoding="utf-8"))["last_result"] == "failed"


def test_run_update_calls_both_commands_and_stops_on_failure(monkeypatch):
    calls = []

    class R:
        def __init__(self, code):
            self.returncode, self.stdout, self.stderr = code, "done\n", ""

    def fake_run(cmd, **kw):
        calls.append(cmd[1:])
        return R(1 if len(calls) == 1 else 0)
    monkeypatch.setattr(au.subprocess, "run", fake_run)
    ok, note = au.run_update("claude")
    assert not ok and len(calls) == 1 and "exited 1" in note
    calls.clear()
    monkeypatch.setattr(au.subprocess, "run", lambda cmd, **kw: (calls.append(cmd[1:]), R(0))[1])
    assert au.run_update("claude")[0] and calls == [["plugin", "marketplace", "update", "archi-tools"],
                                                      ["plugin", "update", "archi@archi-tools"]]


def test_hook_file_points_at_the_script():
    hooks = json.loads((REPO / "hooks" / "hooks.json").read_text(encoding="utf-8"))
    entry = hooks["hooks"]["SessionStart"][0]
    assert entry["matcher"] == "startup"  # once per start, not on resume, clear or compact
    assert "scripts/auto_update.py" in entry["hooks"][0]["command"]
    assert (REPO / "scripts" / "auto_update.py").is_file()
