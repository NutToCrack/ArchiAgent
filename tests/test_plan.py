import pytest

from archi_print_prep import core
from archi_print_prep.config import ArchiError
from archi_print_prep.meshutil import element_thickness


def test_thin_partition_flagged_at_1_200(jobs):
    out = core.plan_print("inbox/house.ifc", 200, "creality-k2-0.4")
    d = out.data
    assert d["thin_total"] == 1
    thin = d["thin_elements"][0]
    assert thin["name"] == "Partition 80"
    assert thin["model_mm"] == pytest.approx(0.4)
    assert thin["fix"].startswith("thicken")
    assert d["other_scales"]["1:100"]["thin_elements"] == 0
    assert d["ready"] is True
    # defaults for 1:200 leave out furniture, windows, doors and railings
    assert d["dropped_by_class"] == {"IfcWindow": 2, "IfcDoor": 1, "IfcFurnishingElement": 1, "IfcRailing": 1}


def test_storeys_and_roof_become_parts(jobs):
    d = core.plan_print("inbox/house.ifc", 200, "creality-k2-0.4").data
    assert [p["storeys"] for p in d["parts"]] == [["Ground Floor"], ["Roof"]]
    d = core.plan_print("inbox/tower.ifc", 200, "creality-k2-0.4").data
    assert [p["name"] for p in d["parts"]] == [
        "part-01-level-0", "part-02-level-1", "part-03-level-2", "part-04-level-3", "part-05-roof"]
    d = core.plan_print("inbox/tower.ifc", 200, "creality-k2-0.4", split_by_storey=False).data
    assert len(d["parts"]) == 1


def test_storey_filter(jobs):
    d = core.plan_print("inbox/tower.ifc", 200, "creality-k2-0.4", storeys=["Level 1", "level 2"]).data
    assert [p["storeys"] for p in d["parts"]] == [["Level 1"], ["Level 2"]]
    with pytest.raises(ArchiError, match="No storey called"):
        core.plan_print("inbox/tower.ifc", 200, "creality-k2-0.4", storeys=["Level 9"])


def test_bed_fit(jobs):
    d = core.plan_print("inbox/massing.ifc", 200, "creality-k2-0.4").data
    assert d["ready"] is False and d["parts_too_big"]
    assert any("does not fit" in i for i in d["issues"])
    assert core.plan_print("inbox/massing.ifc", 500, "creality-k2-0.4").data["ready"] is True


def test_errors_say_what_to_change(jobs):
    with pytest.raises(ArchiError, match="Unknown printer profile"):
        core.plan_print("inbox/house.ifc", 200, "ender-3")
    with pytest.raises(ArchiError, match=r"Scale 1:10 is out of range\. Use 1:20 to 1:5000"):
        core.plan_print("inbox/house.ifc", 10, "creality-k2-0.4")
    with pytest.raises(ArchiError, match="either scale or target_mm"):
        core.plan_print("inbox/house.ifc", 200, "creality-k2-0.4", target_mm=300)
    with pytest.raises(ArchiError, match="outside the jobs folder"):
        core.plan_print("../outside.ifc", 200, "creality-k2-0.4")
    with pytest.raises(ArchiError, match="No file"):
        core.plan_print("inbox/missing.ifc", 200, "creality-k2-0.4")


def test_inspect_finds_newest_export(jobs):
    d = core.inspect_model().data
    assert d["found"] is True and d["path"].endswith(".ifc")
    d = core.inspect_model("inbox/tower.ifc").data
    assert len(d["storeys"]) == 5 and d["counts_by_class"]["IfcColumn"] == 8


def test_element_thickness_of_box():
    import trimesh

    box = trimesh.creation.box(extents=[5.0, 0.2, 3.0])
    assert element_thickness(box.vertices, box.faces) == pytest.approx(0.2, abs=1e-6)
    column = trimesh.creation.box(extents=[0.3, 0.3, 3.0])
    assert element_thickness(column.vertices, column.faces) == pytest.approx(0.3, abs=1e-6)
