"""The print pack: what an architect sends to a bureau when the model is bigger than their own printer."""

from __future__ import annotations

import zipfile

import pytest

from archi.config import ArchiError
from archi.core import check_printability, export_job, make_print_pack, prepare_model


@pytest.fixture
def job(jobs):
    out = prepare_model("inbox/house.ifc", scale=200).data["job_id"]
    export_job(out)
    return out


def test_the_pack_holds_the_parts_the_plates_and_a_sheet(jobs, job):
    out = make_print_pack(job, copies=2).data
    folder = jobs / out["folder"]
    assert (folder / "print-order.md").is_file()
    assert sorted(p.name for p in (folder / "parts").iterdir()) == sorted(p["file"] for p in out["parts"])
    assert (folder / "plates").is_dir() and out["plates"]
    assert out["copies"] == 2 and out["scale"] == 200
    archive = jobs / out["zip"]
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
    assert any(n.endswith("print-order.md") for n in names)
    assert all(n.startswith(f"{job}-print-pack/") for n in names)  # unzips into its own folder, not over theirs


def test_the_sheet_states_the_scale_the_rules_and_the_assembly(jobs, job):
    sheet = (jobs / make_print_pack(job, copies=3, note="Model for the Tuesday review.").data["sheet"]
             ).read_text(encoding="utf-8")
    assert "1:200" in sheet
    assert "100 %" in sheet  # do not rescale: the commonest way a bureau ruins a scale model
    assert "Tuesday review" in sheet
    for part in ("## The parts", "## What the print has to hold", "## How it goes together"):
        assert part in sheet
    # no invented commercial figures: the only mention of a price is the line disclaiming one
    assert "states no price" in sheet
    for forbidden in ("PLN", "EUR", "€", "$", " h of printing"):
        assert forbidden not in sheet


def test_the_material_follows_the_printer_unless_it_is_given(jobs, monkeypatch):
    monkeypatch.setenv("ARCHI_PRINTER", "elegoo-saturn-4-ultra")
    resin_job = prepare_model("inbox/tower.ifc", scale=500).data["job_id"]
    assert "resin" in make_print_pack(resin_job).data["material"]
    assert make_print_pack(resin_job, material="clear resin").data["material"] == "clear resin"


def test_an_unchecked_model_is_packed_but_says_so(jobs, job):
    out = make_print_pack(job).data
    assert out["checked"] is False
    assert any("printability" in i for i in out["issues"])
    sheet = (jobs / out["sheet"]).read_text(encoding="utf-8")
    assert "has not been through" in sheet


def test_a_checked_model_carries_its_result_into_the_sheet(jobs, job):
    check_printability(job)
    out = make_print_pack(job).data
    assert out["checked"] is True
    sheet = (jobs / out["sheet"]).read_text(encoding="utf-8")
    assert "Checked on" in sheet
    assert (jobs / out["folder"] / "printability.json").is_file()


def test_a_model_that_was_never_prepared_cannot_be_packed(jobs):
    with pytest.raises(ArchiError, match="no job|No job|not a job|unknown"):
        make_print_pack("not-a-job-00000000")


def test_the_quantity_is_bounded(jobs, job):
    with pytest.raises(ArchiError, match="copies"):
        make_print_pack(job, copies=0)
    with pytest.raises(ArchiError, match="copies"):
        make_print_pack(job, copies=99)


def test_the_sheet_is_written_in_the_language_of_the_setting(jobs, job, monkeypatch):
    monkeypatch.setenv("ARCHI_LANGUAGE", "pl")
    sheet = (jobs / make_print_pack(job).data["sheet"]).read_text(encoding="utf-8")
    assert "Zlecenie druku" in sheet and "Drukować w 100 %" in sheet
    assert "57,5" in sheet  # a decimal comma, the way a Polish bureau reads a dimension
