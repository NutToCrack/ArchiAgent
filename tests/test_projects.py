"""Projects: the thread between a site, a model and a print, read from the folders rather than remembered."""

from __future__ import annotations

import json

import pytest

from archi.config import ArchiError


@pytest.fixture(autouse=True)
def clean(jobs):
    """Each test sees an empty projects folder: a project is a file, and files outlive a test."""
    import shutil

    shutil.rmtree(jobs / "projects", ignore_errors=True)
    return jobs / "projects"


def test_a_project_starts_and_is_found_again_by_name(jobs):
    from archi.projects import open_project

    out = open_project("Mokotów house").data
    assert out["created_now"] is True and out["id"] == "mokotow-house"
    assert (jobs / "projects" / "mokotow-house" / "project.json").is_file()
    assert out["next"] and "fetch_site_data" in out["next"]
    again = open_project("mokotów HOUSE").data
    assert again["created_now"] is False and again["id"] == "mokotow-house"
    by_word = open_project("mokotów").data  # how a person refers to their own work
    assert by_word["id"] == "mokotow-house" and by_word["created_now"] is False


def test_the_glance_page_is_written_and_says_when(jobs):
    from archi.projects import open_project

    out = open_project("Glance test").data
    page = (jobs / "projects" / "glance-test" / "glance.html").read_text(encoding="utf-8")
    assert "Glance test" in page and "Archi" in page
    assert out["glance"].endswith("glance.html")


def test_a_project_reports_the_site_as_it_is_on_disk(jobs):
    from archi.projects import open_project, update_project
    from archi.site.tools import export_site_model
    from fixtures.make_site import write_site

    job = "site-synthetic-project-0000"
    write_site(jobs / job)
    open_project("Marki plot")
    out = update_project("Marki plot", site_job=job).data
    assert out["site"]["exists"] is True and out["site"]["exports"] == []
    assert "export_site_model" in out["next"]
    export_site_model(job, formats=["obj"])
    after = open_project("Marki plot").data
    assert "site.obj" in after["site"]["exports"]
    page = (jobs / "projects" / "marki-plot" / "glance.html").read_text(encoding="utf-8")
    assert "site.obj" in page


def test_a_job_that_was_deleted_is_reported_gone(jobs):
    import shutil

    from archi.projects import open_project, update_project
    from fixtures.make_site import write_site

    job = "site-synthetic-gone-0000"
    write_site(jobs / job)
    open_project("Gone test", site_job=job)
    shutil.rmtree(jobs / job)
    out = open_project("Gone test").data
    assert out["site"]["gone"] is True and out["site"]["exists"] is False
    assert "fetch_site_data" in out["next"]  # not "remember what used to be there"


def test_notes_and_limits_are_kept(jobs):
    from archi.projects import open_project, update_project

    open_project("Notes test")
    update_project("Notes test", note="Client wants the garden kept.", limits={"height_m": 12})
    out = update_project("Notes test", limits={"coverage": 0.3}).data
    assert out["limits"] == {"height_m": 12, "coverage": 0.3}
    assert out["notes"][0]["text"] == "Client wants the garden kept."
    page = (jobs / "projects" / "notes-test" / "glance.html").read_text(encoding="utf-8")
    assert "Client wants the garden kept." in page and "height_m" in page


def test_an_unknown_project_is_refused_rather_than_invented(jobs):
    from archi.projects import update_project

    with pytest.raises(ArchiError, match="No project"):
        update_project("never started", note="x")


def test_the_listing_is_newest_first(jobs):
    from archi.projects import listing, open_project, update_project

    open_project("First one")
    open_project("Second one")
    update_project("First one", note="touched")
    assert [m["id"] for m in listing()][:2] == ["first-one", "second-one"]
    assert all("name" in m for m in listing())
