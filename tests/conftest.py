"""Shared fixtures: a jobs folder with the three reference models in its inbox."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from fixtures.make_models import build_house, build_massing, build_tower

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _own_settings_file(tmp_path, monkeypatch):
    """Never read the developer's real ~/Archi/settings.json, or the pre-0.9.0 folder variable."""
    monkeypatch.setenv("ARCHI_SETTINGS_FILE", str(tmp_path / "settings.json"))
    monkeypatch.delenv("ARCHI_JOBS_DIR", raising=False)


@pytest.fixture(scope="session")
def jobs(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("jobs")
    inbox = root / "inbox"
    build_house(inbox / "house.ifc")
    build_tower(inbox / "tower.ifc")
    build_massing(inbox / "massing.ifc")
    old = os.environ.get("ARCHI_HOME")
    os.environ["ARCHI_HOME"] = str(root)
    yield root
    if old is None:
        os.environ.pop("ARCHI_HOME", None)
    else:
        os.environ["ARCHI_HOME"] = old


@pytest.fixture(scope="session")
def prepared(jobs):
    """Each reference model prepared once with the defaults: name -> prepare_model output data."""
    from archi import core

    out = {}
    for name, scale in (("house", 200), ("tower", 200), ("massing", 500)):
        out[name] = core.prepare_model(f"inbox/{name}.ifc", scale, "creality-k2-0.4").data
    return out
