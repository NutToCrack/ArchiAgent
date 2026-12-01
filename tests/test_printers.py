"""The user's printer: the plugin setting, own profiles in printers.json, and the default the tools fall back to."""

import json

import pytest

from conftest import REPO
from fixtures.make_models import build_house


@pytest.fixture
def own_jobs(monkeypatch, tmp_path):
    """An empty jobs folder of its own, so printers.json here doesn't leak into other tests."""
    monkeypatch.setenv("ARCHI_JOBS_DIR", str(tmp_path))
    monkeypatch.delenv("ARCHI_PRINTER", raising=False)
    return tmp_path


def _write_own(jobs, profiles):
    (jobs / "printers.json").write_text(json.dumps(profiles), encoding="utf-8")


@pytest.mark.parametrize("value", [None, "", "${user_config.printer}", "no-such-printer"])
def test_builtin_k2_is_the_default_when_the_setting_is_empty_or_unknown(own_jobs, monkeypatch, value):
    from archi_print_prep import config

    if value is not None:
        monkeypatch.setenv("ARCHI_PRINTER", value)
    assert config.default_printer_id() == "creality-k2-0.4"
    assert [pid for pid, p in config.printers().items() if p["default"]] == ["creality-k2-0.4"]


def test_the_setting_picks_the_default_printer(own_jobs, monkeypatch):
    from archi_print_prep import config

    monkeypatch.setenv("ARCHI_PRINTER", "creality-k2-pro-0.4")
    prof = config.printer_profile()
    assert prof["id"] == "creality-k2-pro-0.4" and prof["bed_mm"] == [300, 300, 300]
    assert "default" not in prof  # the flag describes the setting, not the profile; it stays out of manifests


def test_own_printer_gets_limits_from_its_nozzle(own_jobs, monkeypatch):
    from archi_print_prep import config

    _write_own(own_jobs, {
        "ender-3-v3-0.6": {"name": "Ender 3 V3, 0.6 mm", "bed_mm": [220, 220, 250], "nozzle_mm": 0.6},
        "k2-tuned": {"name": "K2 after a test print", "bed_mm": [260, 260, 260], "nozzle_mm": 0.4,
                     "min_wall_mm": 0.7, "calibrated": True},
    })
    monkeypatch.setenv("ARCHI_PRINTER", "ender-3-v3-0.6")
    profiles = config.printers()
    assert {"creality-k2-0.4", "creality-k2-pro-0.4", "ender-3-v3-0.6", "k2-tuned"} <= set(profiles)
    ender = config.printer_profile()
    assert ender["id"] == "ender-3-v3-0.6" and ender["own"] is True and ender["calibrated"] is False
    assert (ender["min_wall_mm"], ender["target_wall_mm"], ender["min_gap_mm"]) == (1.2, 1.8, 0.75)
    tuned = config.printer_profile("k2-tuned")
    assert (tuned["min_wall_mm"], tuned["target_wall_mm"], tuned["calibrated"]) == (0.7, 1.2, True)


@pytest.mark.parametrize("content, message", [
    ("{not json", "not valid JSON"),
    (json.dumps(["a list"]), "object of printer profiles"),
    (json.dumps({"x": {"bed_mm": [220, 220, 250], "nozzle_mm": 0.4}}), "needs a name"),
    (json.dumps({"x": {"name": "X", "bed_mm": [220, 220], "nozzle_mm": 0.4}}), "bed_mm must be three sizes"),
    (json.dumps({"x": {"name": "X", "bed_mm": [220, 220, 250], "nozzle_mm": 4}}), "nozzle_mm must be"),
])
def test_a_broken_printers_file_says_what_to_fix(own_jobs, content, message):
    from archi_print_prep import config
    from archi_print_prep.config import ArchiError

    (own_jobs / "printers.json").write_text(content, encoding="utf-8")
    with pytest.raises(ArchiError, match=message):
        config.printers()


def test_unknown_profile_points_at_printers_file(own_jobs):
    from archi_print_prep import config
    from archi_print_prep.config import ArchiError

    with pytest.raises(ArchiError, match="printers.json in the jobs folder"):
        config.printer_profile("ender-3")


def test_plan_print_uses_an_own_printer_bed(own_jobs):
    from archi_print_prep import core

    build_house(own_jobs / "inbox" / "house.ifc")
    _write_own(own_jobs, {"tiny": {"name": "Tiny bed", "bed_mm": [60, 60, 60], "nozzle_mm": 0.4}})
    on_k2 = core.plan_print("inbox/house.ifc", 200, "creality-k2-0.4").data
    on_tiny = core.plan_print("inbox/house.ifc", 200, "tiny").data
    assert on_tiny["printer_profile"] == "tiny" and on_tiny["bed_mm"] == [60, 60, 60]
    assert on_tiny["parts_too_big"] or on_tiny["plates_needed"] > on_k2["plates_needed"]


def test_plugin_passes_the_printer_setting_to_the_server():
    plugin = json.loads((REPO / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    assert "printer" in plugin["userConfig"]
    assert plugin["mcpServers"]["archi-print-prep"]["env"]["ARCHI_PRINTER"] == "${user_config.printer}"
