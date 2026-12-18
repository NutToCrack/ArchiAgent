"""Resin printers: profiles of their own, and checks that fail the way resin fails, not the way filament does."""

from __future__ import annotations

import json

import numpy as np
import pytest
import trimesh

from archi.config import ArchiError


@pytest.fixture
def own_jobs(monkeypatch, tmp_path):
    monkeypatch.setenv("ARCHI_HOME", str(tmp_path))
    monkeypatch.delenv("ARCHI_PRINTER", raising=False)
    return tmp_path


def test_the_catalogue_holds_both_technologies():
    from archi import config

    profiles = config.printers()
    kinds = {p.get("technology") for p in profiles.values()}
    assert kinds == {"fdm", "sla"}, "every built-in profile says which technology it is"
    resin = {k: p for k, p in profiles.items() if p["technology"] == "sla"}
    assert len(resin) >= 3 and all("pixel_mm" in p for p in resin.values())
    assert all("nozzle_mm" in p for p in profiles.values() if p["technology"] == "fdm")
    # every profile is a guess from the maker's own figures until a test print says otherwise
    assert all(p["calibrated"] is False and p.get("source") for p in profiles.values())


def test_an_own_resin_printer_takes_the_resin_defaults(own_jobs, monkeypatch):
    from archi import config

    (own_jobs / "printers.json").write_text(json.dumps({
        "mars-5": {"name": "Mars 5", "technology": "sla", "bed_mm": [153, 77, 165], "pixel_mm": 0.018}}),
        encoding="utf-8")
    monkeypatch.setenv("ARCHI_PRINTER", "mars-5")
    prof = config.printer_profile()
    assert prof["technology"] == "sla" and prof["own"] is True
    assert (prof["min_wall_mm"], prof["target_wall_mm"], prof["min_gap_mm"]) == (0.5, 0.8, 0.3)


def test_a_resin_printer_without_a_pixel_is_refused(own_jobs):
    from archi import config

    (own_jobs / "printers.json").write_text(json.dumps({
        "mars-5": {"name": "Mars 5", "technology": "sla", "bed_mm": [153, 77, 165]}}), encoding="utf-8")
    with pytest.raises(ArchiError, match="pixel_mm"):
        config.printers()


def test_an_unknown_technology_is_refused(own_jobs):
    from archi import config

    (own_jobs / "printers.json").write_text(json.dumps({
        "odd": {"name": "Odd", "technology": "sintering", "bed_mm": [100, 100, 100], "nozzle_mm": 0.4}}),
        encoding="utf-8")
    with pytest.raises(ArchiError, match="technology"):
        config.printers()


def _profile(technology: str) -> dict:
    from archi import config

    return config.printer_profile("elegoo-saturn-4-ultra" if technology == "sla" else "creality-k2-0.4")


def _block() -> trimesh.Trimesh:
    """A solid 40 mm block: 64 cm3 of resin, which is worth saying something about."""
    return trimesh.creation.box(extents=(40, 40, 40), transform=trimesh.transformations.translation_matrix((0, 0, 20)))


def test_resin_asks_for_hollowing_and_drain_holes():
    from archi.printing.checks import check_part

    resin, _ = check_part(_block(), _profile("sla"), fits_bed=True)
    assert resin["status"] == "warn" and resin["solid_volume_cm3"] == 64.0
    assert any("drain holes" in n for n in resin["notes"]), resin["notes"]

    fdm, _ = check_part(_block(), _profile("fdm"), fits_bed=True)
    assert fdm["status"] == "pass" and "solid_volume_cm3" not in fdm
    assert not any("drain" in n for n in fdm["notes"]), fdm["notes"]


def test_a_downward_face_is_normal_on_resin_and_a_warning_on_filament():
    """A resin part prints tilted on supports, so a downward face says nothing; on filament it needs bridging."""
    from archi.printing.checks import check_part

    slab = trimesh.creation.box(extents=(40, 40, 2),
                                transform=trimesh.transformations.translation_matrix((0, 0, 20)))
    fdm, _ = check_part(slab, _profile("fdm"), fits_bed=True)
    resin, _ = check_part(slab, _profile("sla"), fits_bed=True)
    assert any("downward" in n for n in fdm["notes"]), fdm["notes"]
    assert not any("downward" in n for n in resin["notes"]), resin["notes"]
    # both still report the measurement itself
    assert fdm["overhang_area_mm2"] == resin["overhang_area_mm2"] > 0


def test_a_narrow_gap_is_described_as_resin_behaves():
    from archi.printing.checks import check_part

    gap = 0.15
    left = trimesh.creation.box(extents=(10, 10, 10), transform=trimesh.transformations.translation_matrix((-5 - gap / 2, 0, 5)))
    right = trimesh.creation.box(extents=(10, 10, 10), transform=trimesh.transformations.translation_matrix((5 + gap / 2, 0, 5)))
    pair = trimesh.util.concatenate([left, right])
    resin, _ = check_part(pair, _profile("sla"), fits_bed=True)
    fdm, _ = check_part(pair, _profile("fdm"), fits_bed=True)
    assert any("will fuse" in n for n in fdm["notes"]), fdm["notes"]
    assert any("not drain" in n for n in resin["notes"]), resin["notes"]


def test_the_settings_app_adds_a_resin_printer(own_jobs):
    from archi.ui import settings_app

    state = settings_app.save_printer({"name": "Saturn of my own", "technology": "sla",
                                       "bed_mm": ["218.88", "122.88", "220"], "pixel_mm": "0.019"})
    saved = json.loads((own_jobs / "printers.json").read_text(encoding="utf-8"))
    assert saved["saturn-of-my-own"]["technology"] == "sla"
    assert saved["saturn-of-my-own"]["pixel_mm"] == 0.019 and "nozzle_mm" not in saved["saturn-of-my-own"]
    assert state["printers"]["saturn-of-my-own"]["min_wall_mm"] == 0.5
