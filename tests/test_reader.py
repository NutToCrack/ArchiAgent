from archi_print_prep.config import Deadline, env_limits
from archi_print_prep.ifc_reader import load_model


def _load(jobs, name):
    return load_model(jobs / "inbox" / name, env_limits(), Deadline(120, "test"))


def test_units_and_storeys(jobs):
    m = _load(jobs, "tower.ifc")
    assert m.length_unit_m == 0.001  # millimetre project, geometry in metres
    assert [s.name for s in m.storeys] == ["Level 0", "Level 1", "Level 2", "Level 3", "Roof"]
    assert [round(s.elevation_m, 3) for s in m.storeys] == [0.0, 3.0, 6.0, 9.0, 12.0]
    lo, hi = m.bounds()
    assert round(hi[0] - lo[0], 2) == 12.25
    assert round(hi[2] - lo[2], 2) == 12.25


def test_openings_are_cut_and_listed(jobs):
    m = _load(jobs, "house.ifc")
    assert len(m.openings) == 3
    south = next(e for e in m.elements if e.name == "Exterior 1")
    assert len(south.faces) > 12  # three openings cut into the box
    assert all(o.host_guid == south.guid for o in m.openings)


def test_thickness_parameters(jobs):
    m = _load(jobs, "house.ifc")
    partition = next(e for e in m.elements if e.name == "Partition 80")
    assert partition.param_source == "material layers"
    assert abs(partition.param_thickness_m - 0.08) < 1e-9
    assert "IfcBuildingElement" in partition.class_chain or "IfcBuiltElement" in partition.class_chain


def test_skipped_classes_are_not_elements(jobs):
    m = _load(jobs, "house.ifc")
    classes = {e.ifc_class for e in m.elements}
    assert "IfcSpace" not in classes and "IfcOpeningElement" not in classes
    assert m.counts_by_class["IfcSpace"] == 1
