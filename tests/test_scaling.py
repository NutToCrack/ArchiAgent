"""Dynamic scaling: any scale in range, the largest scale that fits the bed, and a scale from a target size."""

import pytest

from archi_print_prep import config, core
from archi_print_prep.config import ArchiError
from fixtures.make_models import build_house, build_massing


@pytest.fixture(scope="module")
def own_jobs(tmp_path_factory):
    """Its own jobs folder, so preparing at odd scales doesn't replace the shared house job."""
    root = tmp_path_factory.mktemp("scaling-jobs")
    build_house(root / "inbox" / "house.ifc")
    build_massing(root / "inbox" / "massing.ifc")
    return root


@pytest.fixture
def in_own_jobs(own_jobs, monkeypatch):
    monkeypatch.setenv("ARCHI_JOBS_DIR", str(own_jobs))
    monkeypatch.delenv("ARCHI_PRINTER", raising=False)
    return own_jobs


@pytest.mark.parametrize("scale, preset", [(20, 100), (50, 100), (141, 100), (150, 200), (250, 200),
                                           (316, 200), (317, 500), (1000, 500), (5000, 500)])
def test_any_scale_takes_the_nearest_presets_defaults(scale, preset):
    assert config.preset_for(scale) == preset
    assert config.scale_defaults(scale)["preset"] == f"1:{preset}"


def test_standard_scales():
    assert config.standard_scale_at_most(137) == 200
    assert config.standard_scale_at_most(200) == 200
    assert config.standard_scale_at_most(201) == 250
    assert config.standard_scale_at_most(5000) == 5000
    assert config.standard_scale_at_most(5001) is None


@pytest.mark.parametrize("bad", [19, 5001, 150.5, "200", True])
def test_scale_out_of_range_or_not_whole(bad):
    with pytest.raises(ArchiError, match="Scale"):
        config.check_scale(bad)


def test_plan_at_a_free_scale(in_own_jobs):
    at_200 = core.plan_print("inbox/house.ifc", 200).data
    at_150 = core.plan_print("inbox/house.ifc", 150).data
    assert at_150["scale"] == 150 and at_150["options"]["defaults_from"] == "1:200"
    assert at_150["scale_choice"]["how"] == "given" and at_150["scale_choice"]["standard_scale"] == 200
    # 1:150 is 4/3 the size of 1:200
    assert at_150["model_size_mm"][0] == pytest.approx(at_200["model_size_mm"][0] * 200 / 150, abs=0.2)
    # the partition that is 0.4 mm at 1:200 is 0.53 mm at 1:150: still under the 0.8 mm minimum wall
    assert at_150["thin_elements"][0]["model_mm"] == pytest.approx(0.53, abs=0.01)
    assert "1:150" in at_150["other_scales"] and "1:200" in at_150["other_scales"]
    assert core.plan_print("inbox/house.ifc", 75).data["options"]["defaults_from"] == "1:100"


def test_plan_picks_the_largest_scale_that_fits_the_bed(in_own_jobs):
    assert core.plan_print("inbox/massing.ifc", 200).data["ready"] is False
    d = core.plan_print("inbox/massing.ifc").data
    choice = d["scale_choice"]
    s = d["scale"]
    assert choice["how"] == "largest that fits the bed" and choice["largest_scale_on_bed"] == s
    assert d["ready"] is True and 200 < s <= 500
    assert choice["largest_standard_scale_on_bed"] == config.standard_scale_at_most(s)
    # one step bigger no longer fits, with the same options
    same = {k: d["options"][k] for k in ("split_by_storey", "drop_classes", "thin_policy", "base_mm")}
    assert core.plan_print("inbox/massing.ifc", s - 1, **same).data["ready"] is False
    assert core.plan_print("inbox/massing.ifc", s, **same).data["ready"] is True


def test_a_plan_that_does_not_fit_says_where_it_would(in_own_jobs):
    d = core.plan_print("inbox/massing.ifc", 200).data
    on_bed = d["scale_choice"]["largest_scale_on_bed"]
    assert on_bed and any(f"from 1:{on_bed}" in i for i in d["issues"])
    assert d["other_scales"][f"1:{on_bed}"]["fits_bed"] is True


def test_plan_from_a_target_size(in_own_jobs):
    d = core.plan_print("inbox/house.ifc", target_mm=150).data
    s = d["scale"]
    longest = max(d["model_size_mm"][:2])
    assert d["scale_choice"]["how"] == "longest side 150 mm"
    assert longest <= 150.05 and longest * s / (s - 1) > 150  # the biggest whole scale under 150 mm
    with pytest.raises(ArchiError, match="target_mm"):
        core.plan_print("inbox/house.ifc", target_mm=5)


def test_prepare_at_a_free_scale(in_own_jobs):
    out = core.prepare_model("inbox/house.ifc", 150).data
    check = core.check_printability(out["job_id"]).data
    assert check["parts"] and all(p["status"] in ("pass", "warn") for p in check["parts"])
    assert "Scale: 1:150" in core.job_report(out["job_id"])
