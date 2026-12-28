"""Exports of real sites and of whole towns: sources Archi has no name for, and work that must not grow with the
square of the number of elements."""

from __future__ import annotations

import json

import ifcopenshell
import ifcopenshell.util.element
import numpy as np
import pytest
import trimesh

from archi.site import cad, services
from archi.site.tools import build_site, export_site_model
from fixtures.make_site import write_green_site, write_site


@pytest.fixture(scope="module")
def sourced_job(jobs):
    """A site with bridge deck heights from the surface model, and a source no catalog has a name for."""
    job = "site-synthetic-sources-0000"
    write_site(jobs / job)
    path = jobs / job / "00-gis" / "sources.json"
    sources = json.loads(path.read_text(encoding="utf-8"))
    sources["deck_heights"] = {**services.SOURCES["deck_heights"], "fetched": "2026-12-18"}
    sources["brand_new_layer"] = {"source": "a new service", "licence": "test", "fetched": "2026-12-18"}
    path.write_text(json.dumps(sources), encoding="utf-8")
    return job


@pytest.mark.parametrize("lang, name", [("en", "bridge deck heights (surface model)"),
                                        ("pl", "wysokości pomostów mostów")])
def test_the_export_names_deck_heights_and_survives_an_unnamed_source(jobs, sourced_job, monkeypatch, lang, name):
    monkeypatch.setenv("ARCHI_LANGUAGE", lang)
    folder = jobs / sourced_job / "cad"
    for f in ("README.txt", "export.json"):
        (folder / f).unlink(missing_ok=True)
    export_site_model(sourced_job, ["csv"])
    readme = (folder / "README.txt").read_text(encoding="utf-8")
    assert name in readme and "brand new layer" in readme and "a new service" in readme
    assert (folder / "export.json").is_file()


def test_the_print_report_survives_an_unnamed_source(jobs, sourced_job):
    build_site(sourced_job, 1000, "creality-k2-0.4")
    report = (jobs / sourced_job / "02-prep" / "report.md").read_text(encoding="utf-8")
    assert "bridge deck heights (surface model)" in report and "brand new layer" in report


def test_elements_are_put_into_the_site_in_one_call(jobs, monkeypatch):
    """A call per element rewrites the site's whole list each time, which kept a town of 47,000 from ever ending."""
    import ifcopenshell.api.spatial as spatial

    job = "site-synthetic-green-scale"
    write_green_site(jobs / job)
    calls, assign = [], spatial.assign_container
    monkeypatch.setattr(spatial, "assign_container", lambda *a, **k: calls.append(1) or assign(*a, **k))
    export_site_model(job, ["ifc"])
    assert len(calls) == 1
    f = ifcopenshell.open(str(jobs / job / "cad" / "site.ifc"))
    site = f.by_type("IfcSite")[0]
    elements = f.by_type("IfcElement") + f.by_type("IfcAnnotation")
    assert len(elements) > 5 and any(e.ObjectType == "Tree" for e in elements)
    for e in elements:
        assert ifcopenshell.util.element.get_container(e) == site
        assert e.ObjectPlacement.PlacementRelTo == site.ObjectPlacement


def _cube() -> np.ndarray:  # four points on each face: Qhull has to split them into triangles
    return np.array([[x, y, z] for x in (0.0, 2.0) for y in (0.0, 2.0) for z in (0.0, 2.0)])


@pytest.mark.parametrize("points", [np.random.default_rng(k).normal(size=(60, 3)) + [500.0, -900.0, 120.0]
                                    for k in range(5)] + [_cube()])
def test_a_crown_is_the_same_hull_as_trimeshs(points):
    vertices, faces = cad._hull(points)
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    assert mesh.is_watertight and mesh.is_winding_consistent
    assert mesh.volume == pytest.approx(trimesh.convex.convex_hull(points).volume)  # positive: it faces out


def test_a_flat_crown_is_refused_or_has_no_volume():
    """The export leaves out a tree whose scan is flat; the hull must raise for it as trimesh's did, not invent one."""
    flat = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0.5, 0.5, 0]])

    def volume(hull):
        try:
            v, f = hull(flat)
        except Exception:
            return None
        return trimesh.Trimesh(v, f, process=False).volume

    def old(points):
        m = trimesh.convex.convex_hull(points)
        return m.vertices, m.faces

    assert volume(cad._hull) == pytest.approx(volume(old), abs=1e-6)
