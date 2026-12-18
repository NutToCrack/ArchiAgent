"""Drawings to a building model: what the sheets say, what was measured, and what had to be guessed."""

from __future__ import annotations

import json

import numpy as np
import pytest

from archi.config import ArchiError
from archi_image import dxfread, recognize, sheets, vectorize
from fixtures.make_drawing import write_plan


@pytest.fixture
def plan(jobs):
    """A plan in the Archi folder's inbox, drawn at 1:50 with its dimensions."""
    path = jobs / "inbox" / "rzut-parteru.dxf"
    write_plan(path, scale=50, dimensions=True, title="RZUT PARTERU SKALA 1:50")
    return path


# --- reading the file ---------------------------------------------------------------------------------


def test_the_reader_reads_what_a_drawing_is_made_of(jobs):
    path = write_plan(jobs / "inbox" / "plain.dxf")
    entities, info = dxfread.read(path)
    kinds = {e.kind for e in entities}
    assert kinds == {"line", "arc", "circle", "text"}
    assert info["skipped"] == {}  # the format's own scaffolding is not a drawn thing
    assert "WALLS" in info["layers"]
    walls = [e for e in entities if e.layer == "WALLS"]
    assert all(e.weight_mm == 0.5 for e in walls)  # the pen weight is on the layer, and is read from there
    thin = [e for e in entities if e.layer == "THIN"]
    assert thin and all(e.weight_mm == 0.13 for e in thin)


def test_an_arc_measures_and_draws_as_an_arc(jobs):
    entities, _ = dxfread.read(write_plan(jobs / "inbox" / "arc.dxf"))
    arc = next(e for e in entities if e.kind == "arc")
    assert arc.radius == pytest.approx(0.9)
    assert arc.length == pytest.approx(0.9 * np.pi / 2, rel=1e-3)
    points = arc.as_polyline()
    assert len(points) > 5 and np.allclose(np.hypot(*(points - np.array(arc.centre)).T), 0.9)


# --- the scale ----------------------------------------------------------------------------------------


def test_the_scale_comes_from_the_dimensions_and_is_cross_checked(plan):
    entities, _ = dxfread.read(plan)
    found = sheets.resolve(entities)
    assert found.source == "dimensions" and found.scale == 50
    assert found.samples >= 2 and found.spread == pytest.approx(0.0, abs=1e-6)
    assert found.issues == []


def test_the_title_block_is_used_only_when_nothing_can_be_measured(jobs):
    entities, _ = dxfread.read(write_plan(jobs / "inbox" / "titled.dxf", scale=100,
                                          title="RZUT PARTERU SKALA 1:100"))
    found = sheets.resolve(entities)
    assert found.source == "title" and found.scale == 100
    assert "title-not-cross-checked" in found.issues  # a photocopy at 94 % keeps its title block


def test_a_sheet_with_no_scale_at_all_says_so(jobs):
    entities, _ = dxfread.read(write_plan(jobs / "inbox" / "bare.dxf", labels=False))
    found = sheets.resolve(entities)
    assert found.source == "real_units" and "no-scale" in found.issues
    given = sheets.resolve(entities, given=50)
    assert given.source == "given" and given.scale == 50 and "scale-not-on-the-sheet" in given.issues


def test_dimension_strings_are_read_in_the_unit_they_are_written_in():
    assert sheets._number("3,60") == pytest.approx(3.6)  # metres
    assert sheets._number("360") == pytest.approx(3.6)  # centimetres
    assert sheets._number("3600") == pytest.approx(3.6)  # millimetres
    assert sheets._number("7") is None  # a room number, not a dimension
    assert sheets._number("POKOJ") is None


def test_the_kind_of_sheet_comes_from_its_title_then_its_geometry(jobs):
    titled, _ = dxfread.read(write_plan(jobs / "inbox" / "k1.dxf", title="PRZEKROJ A-A"))
    assert sheets.classify(titled)[0] == "section"
    plain, _ = dxfread.read(write_plan(jobs / "inbox" / "k2.dxf", labels=False))
    found = recognize.read_plan(plain, 1.0)
    assert sheets.classify(plain, len(found.rooms), len(found.walls)) == ("plan", "geometry")
    assert sheets.classify([], 0, 0) == ("unknown", "nothing")


# --- what is on the plan -------------------------------------------------------------------------------


def test_walls_are_read_as_pairs_of_strokes_with_a_thickness(jobs):
    entities, _ = dxfread.read(write_plan(jobs / "inbox" / "w.dxf"))
    found = recognize.read_plan(entities, 1.0)
    assert len(found.walls) == 5
    outer = [w for w in found.walls if w.thickness_m == pytest.approx(0.24, abs=0.005)]
    assert len(outer) == 4 and all(w.bearing for w in outer)
    partition = [w for w in found.walls if w.thickness_m == pytest.approx(0.12, abs=0.005)]
    assert len(partition) == 1 and not partition[0].bearing
    assert {round(w.length_m, 1) for w in outer} == {4.0, 6.0}


def test_the_grid_axis_is_not_mistaken_for_a_wall(jobs):
    entities, _ = dxfread.read(write_plan(jobs / "inbox" / "ax.dxf"))
    found = recognize.read_plan(entities, 1.0)
    assert [a["label"] for a in found.axes] == ["A"]
    # the axis runs 12 cm from the outer face, which is a partition's thickness
    assert all(abs(w.axis[0][0] - 0.06) > 0.01 for w in found.walls)


def test_a_door_a_window_and_a_plain_opening_are_told_apart(jobs):
    entities, _ = dxfread.read(write_plan(jobs / "inbox" / "o.dxf"))
    found = recognize.read_plan(entities, 1.0)
    kinds = sorted(o.kind for o in found.openings)
    assert kinds == ["door", "opening", "window"]
    door = next(o for o in found.openings if o.kind == "door")
    assert door.width_m == pytest.approx(0.9, abs=0.01) and door.swing in ("left", "right")
    window = next(o for o in found.openings if o.kind == "window")
    assert window.width_m == pytest.approx(1.5, abs=0.01)
    plain = next(o for o in found.openings if o.kind == "opening")
    assert plain.guessed == ["kind"]  # it says it does not know, rather than calling it a door


def test_rooms_are_the_clear_area_and_keep_their_name(jobs):
    entities, _ = dxfread.read(write_plan(jobs / "inbox" / "r.dxf"))
    found = recognize.read_plan(entities, 1.0)
    assert sorted(r.name for r in found.rooms) == ["KUCHNIA", "POKOJ"]
    room = next(r for r in found.rooms if r.name == "POKOJ")
    assert room.label_area_m2 == pytest.approx(9.7)
    # the drawn area is the clear one, between the wall faces, which is what the label states
    assert room.area_m2 == pytest.approx(9.7, rel=0.01)
    assert found.notes == []  # within 3 %, so nothing to flag


def test_a_stair_is_read_and_its_treads_are_not_walls(jobs):
    entities, _ = dxfread.read(write_plan(jobs / "inbox" / "s.dxf"))
    found = recognize.read_plan(entities, 1.0)
    assert len(found.stairs) == 1
    stair = found.stairs[0]
    assert stair["steps"] == 8 and stair["tread_m"] == pytest.approx(0.28, abs=0.01)
    assert stair["width_m"] == pytest.approx(1.0, abs=0.01)


def test_the_same_plan_at_a_scale_reads_the_same_metres(jobs):
    real, _ = dxfread.read(write_plan(jobs / "inbox" / "real.dxf"))
    sheet, _ = dxfread.read(write_plan(jobs / "inbox" / "at50.dxf", scale=50, dimensions=True))
    a = recognize.read_plan(real, 1.0)
    b = recognize.read_plan(sheet, sheets.resolve(sheet).to_m)
    assert a.counts == b.counts
    assert sorted(round(w.thickness_m, 3) for w in a.walls) == sorted(round(w.thickness_m, 3) for w in b.walls)


# --- the two tools --------------------------------------------------------------------------------------


def test_read_drawings_writes_vectors_and_changes_no_drawing(jobs, plan):
    from archi_image.tools import read_drawings

    before = plan.read_bytes()
    out = read_drawings(files=["inbox/rzut-parteru.dxf"])
    job = jobs / out.job_id
    assert (job / "00-images" / "rzut-parteru.dxf").is_file()
    assert (job / "01-vectors" / "rzut-parteru.dxf").is_file()
    assert plan.read_bytes() == before
    assert out.data["totals"]["walls"] == 5 and out.data["sheets"][0]["kind"] == "plan"
    assert out.data["traced"] is False and out.data["scale_sources"] == ["dimensions"]
    drawing = json.loads((job / "01-vectors" / "drawing.json").read_text(encoding="utf-8"))
    assert drawing["plans"]["rzut-parteru"]["walls"]


def test_read_drawings_refuses_what_it_cannot_read(jobs):
    from archi_image.tools import read_drawings

    (jobs / "inbox" / "notes.txt").write_text("not a drawing", encoding="utf-8")
    with pytest.raises(ArchiError, match="reads"):
        read_drawings(files=["inbox/notes.txt"])
    with pytest.raises(ArchiError, match="files"):
        read_drawings()


def test_a_scan_without_the_tracer_says_what_to_install(jobs, monkeypatch):
    from archi_image.tools import read_drawings

    (jobs / "inbox" / "scan.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 64)
    monkeypatch.setattr(vectorize, "available", lambda: False)
    with pytest.raises(ArchiError, match="scans"):
        read_drawings(files=["inbox/scan.png"])


def test_build_model_writes_a_building_and_lists_its_guesses(jobs, plan):
    import ifcopenshell

    from archi_image.tools import build_model, read_drawings

    job = read_drawings(files=["inbox/rzut-parteru.dxf"]).job_id
    out = build_model(job, [{"sheet": "rzut-parteru", "name": "Parter", "elevation_m": 0.0, "height_m": 2.8}],
                      name="Kamienica").data
    assert out["counts"]["walls"] == 5 and out["counts"]["spaces"] == 2
    assert out["height_m"] == pytest.approx(2.8) and out["volume_m3"] > 10
    assert any("wall height" in g for g in out["guesses"])
    assert set(out["files"]) == {"ifc", "dxf", "obj"}
    model = ifcopenshell.open(str(jobs / out["files"]["ifc"]))
    assert len(model.by_type("IfcWallStandardCase")) == 5
    assert len(model.by_type("IfcDoor")) == 1 and len(model.by_type("IfcWindow")) == 1
    assert len(model.by_type("IfcOpeningElement")) == 3 and len(model.by_type("IfcSlab")) == 1
    names = {s.Name for s in model.by_type("IfcSpace")}
    assert names == {"POKOJ", "KUCHNIA"}
    wall = model.by_type("IfcWallStandardCase")[0]
    reps = {r.RepresentationIdentifier for r in wall.Representation.Representations}
    assert reps == {"Body", "Axis"}  # Archicad and Revit edit a wall that has both
    props = [p for d in wall.IsDefinedBy for p in [d.RelatingPropertyDefinition]
             if d.is_a("IfcRelDefinesByProperties")]
    assert any(p.Name == "Archi_Source" for p in props)
    report = (jobs / out["report_path"]).read_text(encoding="utf-8")
    assert "draft" in report.lower() and "Guessed" in report and "POKOJ" in report


def test_build_model_refuses_a_storey_that_names_no_plan(jobs, plan):
    from archi_image.tools import build_model, read_drawings

    job = read_drawings(files=["inbox/rzut-parteru.dxf"]).job_id
    with pytest.raises(ArchiError, match="not one of the plans"):
        build_model(job, [{"sheet": "nope", "name": "Parter", "height_m": 2.8}])
    with pytest.raises(ArchiError, match="storey"):
        build_model(job, [{"sheet": "rzut-parteru", "name": "Parter", "height_m": 0.5}])
    with pytest.raises(ArchiError, match="one entry per level"):
        build_model(job, [])


def test_the_model_goes_into_the_print_chain_unchanged(jobs, plan):
    from archi.core import inspect_model
    from archi_image.tools import build_model, read_drawings

    job = read_drawings(files=["inbox/rzut-parteru.dxf"]).job_id
    out = build_model(job, [{"sheet": "rzut-parteru", "name": "Parter", "elevation_m": 0.0, "height_m": 2.8}],
                      formats=["ifc"]).data
    seen = inspect_model(out["files"]["ifc"]).data
    assert seen["size_m"][0] == pytest.approx(6.0, abs=0.3)
    assert any("Wall" in cls for cls in seen["counts_by_class"])
    assert seen["triangles"] > 0 and [s["name"] for s in seen["storeys"]] == ["Parter"]


# --- the sketch route ------------------------------------------------------------------------------------


def test_a_sketch_closes_its_corners_and_scales_by_one_length(jobs):
    from archi_image import sketch
    from fixtures.make_drawing import write_sketch

    entities, _ = dxfread.read(write_sketch(jobs / "inbox" / "szkic.dxf"))
    faces = sketch.outlines(entities)
    assert len(faces) == 2  # the corners miss by a little, as a hand's do
    to_m = sketch.scale_from_reference(faces, "width", 36.0, 1)
    blocks = sketch.blocks(entities, to_m, storeys=1, storey_height_m=3.0)
    assert [b.storeys for b in blocks] == [4, 2]  # the number written inside the block
    assert all(b.storeys_source == "written" for b in blocks)
    assert blocks[0].height_m == pytest.approx(12.0)
    assert blocks[0].area_m2 == pytest.approx(241, rel=0.05)


def test_a_sketch_with_nothing_closed_is_refused(jobs):
    from archi.site.dxf import Dxf
    from archi_image import sketch

    dxf = Dxf()
    dxf.layer("SKETCH", 7, 0.5)
    dxf.polyline("SKETCH", np.array([[0.0, 0.0], [5.0, 1.0]]))
    dxf.write(jobs / "inbox" / "open.dxf")
    entities, _ = dxfread.read(jobs / "inbox" / "open.dxf")
    with pytest.raises(ArchiError, match="closed"):
        sketch.scale_from_reference(sketch.outlines(entities), "width", 20.0, 1)


def test_read_sketch_writes_massing_and_calls_it_a_concept(jobs):
    import ifcopenshell

    from archi_image.tools import read_sketch
    from fixtures.make_drawing import write_sketch

    write_sketch(jobs / "inbox" / "koncepcja.dxf")
    out = read_sketch("inbox/koncepcja.dxf", reference="width", metres=36.0, name="Koncepcja").data
    assert len(out["blocks"]) == 2 and out["size_m"][0] == pytest.approx(36.0, abs=0.5)
    assert out["volume_m3"] > 1000 and out["footprint_m2"] == pytest.approx(337, rel=0.05)
    assert out["scale_from"] == "width = 36 m"
    assert any("concept" in i for i in out["issues"])
    model = ifcopenshell.open(str(jobs / out["files"]["ifc"]))
    proxies = model.by_type("IfcBuildingElementProxy")
    assert len(proxies) == 2 and all(p.ObjectType == "massing" for p in proxies)
    report = (jobs / out["report_path"]).read_text(encoding="utf-8")
    assert "concept, not a building" in report and "width = 36 m" in report


def test_a_courtyard_in_a_sketch_stays_a_hole(jobs):
    from archi_image.tools import read_sketch
    from fixtures.make_drawing import write_sketch

    write_sketch(jobs / "inbox" / "dziedziniec.dxf", courtyard=True)
    out = read_sketch("inbox/dziedziniec.dxf", reference="width", metres=36.0).data
    with_hole = [b for b in out["blocks"] if b["holes"]]
    assert with_hole, "the courtyard should be a hole, not a block of its own"
    assert with_hole[0]["area_m2"] < 241  # the yard is taken out of the footprint


def test_read_sketch_checks_what_it_is_given(jobs):
    from archi_image.tools import read_sketch
    from fixtures.make_drawing import write_sketch

    write_sketch(jobs / "inbox" / "check.dxf")
    with pytest.raises(ArchiError, match="storeys"):
        read_sketch("inbox/check.dxf", storeys=99)
    with pytest.raises(ArchiError, match="storey_height_m"):
        read_sketch("inbox/check.dxf", storey_height_m=20.0)
    with pytest.raises(ArchiError, match="reference"):
        read_sketch("inbox/check.dxf", reference="vibes")
    with pytest.raises(ArchiError, match="No file"):
        read_sketch("inbox/missing.dxf")
