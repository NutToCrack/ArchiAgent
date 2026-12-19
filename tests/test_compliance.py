"""Compliance checks: rules as data, three outcomes, the gate, and the site and limits families on the generated
house placed on the synthetic site."""

from __future__ import annotations

import json

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon, box

from archi import projects
from archi.config import ArchiError, Deadline, env_limits
from archi.site.tools import place_model_on_site
from archi_compliance import facts as gate
from archi_compliance import fit, semantic, sitedata
from archi_compliance import rules as ruleset
from archi_compliance.checks import REGISTRY
from archi_compliance.tools import check_compliance, describe_rules, rules_overview
from fixtures.make_models import Builder, _ring
from fixtures.make_site import E0, N0, write_site

PLOT_W, PLOT_S = E0 - 45, N0 - 45  # the synthetic plot's south-west corner; the plot is 40 x 22 m
PLOT_AREA = 40.0 * 22.0
HOUSE_FOOTPRINT = 10.3 * 8.3  # the slab outline, 15 cm past the wall axes
HOUSE_CENTROID_NORTH_OF_SOUTH_FACE = 4.15


@pytest.fixture
def site_job(jobs, request):
    job = f"site-compliance-{abs(hash(request.node.name)) % 10000:04d}"
    write_site(jobs / job)
    return job


def place_house(jobs, site_job, south_gap_m: float, path=None, rotation: float = 0.0):
    """Stand the house so that its south face, the one with the door and the windows, is `south_gap_m` from the
    plot's south boundary, in the middle of the plot east to west."""
    at = [PLOT_W + 20.0, PLOT_S + south_gap_m + HOUSE_CENTROID_NORTH_OF_SOUTH_FACE]
    return place_model_on_site(site_job, path=str(path or jobs / "inbox" / "house.ifc"), at=at, rotation=rotation)


def finding(data: dict, rule_suffix: str) -> dict:
    return next(f for f in data["findings"] if f["rule"].endswith(rule_suffix))


# ----------------------------------------------------------------------------- rules as data


def test_rule_files_are_valid_and_every_check_exists():
    used = set()
    for edition in ruleset.editions():
        rules = ruleset.load(edition)
        assert rules, edition
        for r in rules:
            assert r.check in REGISTRY, (r.id, r.check)
            assert r.source.get("ref") and r.title.get("en") and r.title.get("pl"), r.id
            used.add(r.check)
    assert used == set(REGISTRY), "a check nobody names, or a rule naming no check"
    assert ruleset.editions()[0] == ruleset.DEFAULT_EDITION == "pl-wt-2026"


def test_an_unverified_rule_can_only_warn():
    rule = next(r for r in ruleset.load() if r.check == "site.boundary_distance")
    assert not rule.verified
    assert rule.cap("fail") == ("warn", True)
    assert rule.cap("pass") == ("pass", False)
    verified = ruleset.Rule(**{**rule.__dict__, "status": {"state": "verified", "verified_on": "2026-12-19", "by": "test"}})
    assert verified.cap("fail") == ("fail", False)


def test_unknown_editions_rules_and_families_are_refused():
    with pytest.raises(ArchiError):
        ruleset.load("pl-wt-1994")
    with pytest.raises(ArchiError):
        ruleset.select(ruleset.load(), ["plumbing"])
    with pytest.raises(ArchiError):
        describe_rules(family="plumbing")


# ----------------------------------------------------------------------------- the semantic reader


def test_the_house_reads_as_external_walls_openings_and_an_outline(jobs):
    limits = env_limits()
    model = semantic.read(jobs / "inbox" / "house.ifc", limits, Deadline(60, "test"))
    external = model.external_walls()
    assert len(external) == 4 and all(w.external_source == "outline" for w in external)
    assert len([w for w in model.walls if not w.external]) == 1  # the partition
    south = next(w for w in external if w.has_openings)
    fillings = sorted(o.filling for o in south.openings)
    assert fillings == ["IfcDoor", "IfcWindow", "IfcWindow"]
    assert abs(model.footprint_m2 - HOUSE_FOOTPRINT) < 0.5
    assert abs(model.top_z - 3.3) < 0.01 and "IfcRailing" in model.top_left_out  # the roof slab top; the railing is not the top
    assert len(model.spaces) == 1 and model.spaces[0].area_source == "geometry"
    assert abs(model.spaces[0].area_m2 - 4.6 * 7.6) < 0.2
    assert not model.is_massing


def test_a_massing_model_is_recognised(jobs):
    model = semantic.read(jobs / "inbox" / "massing.ifc", env_limits(), Deadline(60, "test"))
    assert model.is_massing and len(model.blocks) == 10 and not model.walls


# ----------------------------------------------------------------------------- K0: no site, no facts


def test_without_a_site_nothing_fails_and_the_site_rules_name_what_is_missing(jobs):
    out = check_compliance(path="inbox/house.ifc", detail="full")
    data = out.data
    statuses = {f["status"] for f in data["findings"]}
    assert statuses <= {"pass", "warn", "unchecked"}, statuses
    site_rules = [f for f in data["findings"] if f["family"] in ("site", "limits")]
    assert site_rules and all(f["status"] == "unchecked" and f["missing"] == "site" for f in site_rules)
    assert data["counts"]["unchecked"] == len(site_rules) and data["counts"]["fail"] == 0
    assert data["edition"] == "pl-wt-2026" and data["edition_assumed"]
    assert any("pl-wt-2026" in t for t in data["to_confirm"])
    assert (jobs / data["report"]).is_file() and (jobs / data["issues_file"]).is_file()
    assert "verdict" in out.summary or "orzeczenie" in out.summary
    assert out.summary.startswith("Checked") or out.summary.startswith("Sprawdzono")


def test_facts_are_kept_in_the_job_and_merged(jobs):
    first = check_compliance(path="inbox/house.ifc", facts={"edition": "pl-wt-2002", "building_kind": "jednorodzinny",
                                                             "colour": "red"}).data
    assert first["edition"] == "pl-wt-2002" and not first["edition_assumed"]
    assert any("colour" in n for n in first["notes"])
    assert not any("pl-wt-2026" in t for t in first["to_confirm"])
    second = check_compliance(path="inbox/house.ifc").data
    assert second["edition"] == "pl-wt-2002" and second["facts"]["building_kind"] == "jednorodzinny"
    kept = json.loads((jobs / second["job_id"] / "05-checks" / "facts.json").read_text(encoding="utf-8"))
    assert kept["facts"]["edition"] == "pl-wt-2002"
    third = check_compliance(path="inbox/house.ifc", facts={"edition": "pl-wt-2026"}).data
    assert third["superseded"] and third["edition"] == "pl-wt-2026"


# ----------------------------------------------------------------------------- K1: the site family


def test_a_house_too_close_with_a_window_fails_the_openings_rule_but_only_warns_unverified(jobs, site_job):
    place_house(jobs, site_job, south_gap_m=3.2)
    data = check_compliance(path="inbox/house.ifc", site_job=site_job, detail="full").data
    assert data["placed"] and data["site_job"] == site_job
    f = finding(data, "site.boundary_distance")
    assert f["status"] == "warn" and f["capped"], f
    assert abs(f["measured"] - 3.2) < 0.06 and f["required"] == 4.0
    assert "Exterior 1" in f["where"]
    assert data["counts"]["fail"] == 0
    assert data["plan"] and (jobs / data["plan"]).is_file()
    issues = json.loads((jobs / data["issues_file"]).read_text(encoding="utf-8"))
    details = next(x for x in issues["findings"] if x["rule"].endswith("site.boundary_distance"))["details"]
    assert len(details) == 4 and sum(not d["ok"] for d in details) == 1
    blind = [d for d in details if d["kind"] == "blind"]
    assert len(blind) == 3 and all(d["faces_boundary"] and d["measured_m"] >= 10 for d in blind), blind


def test_the_same_house_fails_once_the_rule_is_verified(jobs, site_job, monkeypatch):
    place_house(jobs, site_job, south_gap_m=3.2)
    monkeypatch.setattr(ruleset.Rule, "verified", property(lambda self: True))
    data = check_compliance(path="inbox/house.ifc", site_job=site_job, detail="full").data
    f = finding(data, "site.boundary_distance")
    assert f["status"] == "fail" and not f.get("capped")
    assert data["counts"]["fail"] >= 1 and data["worst"][0]["rule"].endswith("site.boundary_distance")


def test_a_blind_wall_at_the_same_spot_passes(jobs, site_job):
    b = Builder("Blind")
    s0 = b.storey("Ground Floor", 0.0)
    b.slab(s0, [(-0.15, -0.15), (10.15, -0.15), (10.15, 8.15), (-0.15, 8.15)], 0.0, 0.25, name="Ground slab")
    _ring(b, s0, 10.0, 8.0, 0.0, 3.0, 0.30)
    b.slab(s0, [(-0.15, -0.15), (10.15, -0.15), (10.15, 8.15), (-0.15, 8.15)], 3.3, 0.30, name="Roof", predefined="ROOF")
    path = b.write(jobs / "inbox" / "blind.ifc")
    place_house(jobs, site_job, south_gap_m=3.2, path=path)
    data = check_compliance(path="inbox/blind.ifc", site_job=site_job, detail="full").data
    f = finding(data, "site.boundary_distance")
    assert f["status"] == "pass" and abs(f["measured"] - 3.2) < 0.06 and f["required"] == 3.0


def test_the_2002_edition_measures_from_the_wall_face(jobs, site_job):
    place_house(jobs, site_job, south_gap_m=3.9)
    data = check_compliance(path="inbox/house.ifc", site_job=site_job, edition="pl-wt-2002", detail="full").data
    f = finding(data, "wt2002.site.boundary_distance")
    assert f["status"] == "warn" and abs(f["measured"] - 3.9) < 0.06  # the wall face, as in 2002


def test_frontage_edges_are_left_to_the_road_rule(jobs, site_job):
    gis = jobs / site_job / "00-gis"
    land = json.loads((gis / "parcels.json").read_text(encoding="utf-8"))
    # a road parcel pressed against the plot's north edge (N0 - 23), 12 m deep
    ring = [[PLOT_W - 5, N0 - 23], [PLOT_W + 45, N0 - 23], [PLOT_W + 45, N0 - 11], [PLOT_W - 5, N0 - 11], [PLOT_W - 5, N0 - 23]]
    land.append({"id": "146510_8.0000.7", "number": "7", "precinct": "0000", "commune": "test", "uses": ["dr"],
                 "area_m2": None, "polygons": [[ring]]})
    (gis / "parcels.json").write_text(json.dumps(land), encoding="utf-8")
    ctx = sitedata.load(gis)
    assert len(ctx.frontage) == 1
    (x0, y0), (x1, y1) = list(ctx.frontage[0].coords)
    assert abs(y0 - (N0 - 23)) < 1e-6 and abs(y1 - (N0 - 23)) < 1e-6
    assert ctx.neighbour_boundary.length == pytest.approx(40 + 22 + 22, abs=1e-6)
    # a house whose north wall is 2 m from that edge is not measured against it
    place_house(jobs, site_job, south_gap_m=22 - 8.3 - 2.0)
    data = check_compliance(path="inbox/house.ifc", site_job=site_job, detail="full").data
    details = json.loads((jobs / data["issues_file"]).read_text(encoding="utf-8"))
    boundary = next(x for x in details["findings"] if x["rule"].endswith("site.boundary_distance"))
    north = next(d for d in boundary["details"] if d["wall"].endswith("'Exterior 3'"))
    assert north["ok"] and not north["faces_boundary"] and north["measured_m"] is None
    east_west = [d for d in boundary["details"] if d["wall"][-2] in "24"]
    assert all(d["faces_boundary"] and d["measured_m"] > 14 for d in east_west), east_west


def test_narrow_plot_square_agrees_with_a_linear_programme():
    roomy = box(0, 0, 40, 22)
    narrow = box(0, 0, 40, 14)
    assert fit.fits(roomy, 16)[0] and not fit.fits(narrow, 16)[0]
    assert fit.min_width(narrow) == 14.0 and fit.min_width(roomy) == 22.0
    # an L whose arms are 14 m wide holds no 16 m square; with 20 m arms it does
    thin_l = Polygon([(0, 0), (40, 0), (40, 14), (14, 14), (14, 40), (0, 40)])
    wide_l = Polygon([(0, 0), (40, 0), (40, 20), (20, 20), (20, 40), (0, 40)])
    assert not fit.fits(thin_l, 16)[0] and fit.fits(wide_l, 16)[0]
    assert abs(fit.largest_square(thin_l) - 14.0) <= 0.1  # to the bisection's precision
    # a diamond: a 16 m square fits only turned, which the sweep must find
    diamond = shapely.affinity.rotate(box(0, 0, 17, 17), 45)
    assert fit.fits(diamond, 16)[0] and not fit.fits(diamond, 17.5)[0]
    # cross-check against an LP: for a convex polygon and a fixed turn, the centre c satisfies
    # n_i . (c + R v_k) <= b_i for every edge i and corner k
    from scipy.optimize import LinearConstraint, milp
    from shapely.geometry.polygon import orient

    def lp_fits(poly: Polygon, side: float, angle_deg: float) -> bool:
        pts = np.asarray(orient(poly).exterior.coords)[:-1]
        normals, offsets = [], []
        for a, b in zip(pts, np.roll(pts, -1, axis=0)):
            d = b - a
            n = np.array([d[1], -d[0]]) / np.linalg.norm(d)  # outward for a counter-clockwise ring
            normals.append(n)
            offsets.append(n @ a)
        corners = fit._corners(side, angle_deg)
        A = np.vstack([n for n in normals for _ in corners])
        ub = np.array([b - n @ c for n, b in zip(normals, offsets) for c in corners])
        res = milp(c=np.zeros(2), constraints=LinearConstraint(A, -np.inf, ub), integrality=np.zeros(2))
        return res.status == 0

    for poly in (roomy, narrow, diamond):
        for side in (12.0, 16.0, 17.5):
            for angle in (0.0, 15.0, 45.0):
                ours = fit.centres(poly, side, angle).area > fit.TOL_M2
                assert ours == lp_fits(poly, side, angle), (poly.bounds, side, angle)


def test_the_narrow_plot_relaxes_the_blind_wall_rule(jobs, site_job):
    gis = jobs / site_job / "00-gis"
    # shrink the plot to 40 x 14 m, keeping its south edge: no 16 m square fits any more
    ring = [[PLOT_W, PLOT_S], [PLOT_W + 40, PLOT_S], [PLOT_W + 40, PLOT_S + 14], [PLOT_W, PLOT_S + 14], [PLOT_W, PLOT_S]]
    parcel = json.loads((gis / "parcel.json").read_text(encoding="utf-8"))
    parcel["polygons"] = [[ring]]
    (gis / "parcel.json").write_text(json.dumps(parcel), encoding="utf-8")
    b = Builder("Blind")
    s0 = b.storey("Ground Floor", 0.0)
    b.slab(s0, [(-0.15, -0.15), (10.15, -0.15), (10.15, 8.15), (-0.15, 8.15)], 0.0, 0.25, name="Ground slab")
    _ring(b, s0, 10.0, 8.0, 0.0, 3.0, 0.30)
    path = b.write(jobs / "inbox" / "blind-narrow.ifc")
    place_house(jobs, site_job, south_gap_m=1.6, path=path)  # 1.6 m south, 14 - 8.3 - 1.6 = 4.1 m north
    data = check_compliance(path="inbox/blind-narrow.ifc", site_job=site_job, detail="full").data
    narrow = finding(data, "site.narrow_plot")
    assert narrow["status"] == "pass" and narrow["measured"] < 16
    f = finding(data, "site.boundary_distance")
    assert f["status"] == "pass" and any("1.5" in n or "1,5" in n for n in f["notes"]), f


# ----------------------------------------------------------------------------- K1: the limits family


def test_coverage_intensity_and_height_match_a_hand_calculation(jobs, site_job):
    place_house(jobs, site_job, south_gap_m=6.0)
    data = check_compliance(path="inbox/house.ifc", site_job=site_job, detail="full").data
    coverage = finding(data, "limits.site_coverage")
    expected = 100 * HOUSE_FOOTPRINT / PLOT_AREA
    assert coverage["status"] == "pass" and abs(coverage["measured"] - expected) / expected < 0.01
    assert coverage["required"] == 30.0 and any("plan" in n for n in coverage["notes"])
    intensity = finding(data, "limits.intensity")
    assert intensity["status"] == "pass" and abs(intensity["measured"] - HOUSE_FOOTPRINT / PLOT_AREA) < 0.002
    height = finding(data, "limits.height")
    placement = json.loads((jobs / site_job / "00-gis" / "project.json").read_text(encoding="utf-8"))
    ctx = sitedata.load(jobs / site_job / "00-gis")
    # the door sits 1 m along the south wall; the ground there is where the height starts
    door_e, door_n = PLOT_W + 20 - 5.0 + 1.0, PLOT_S + 6.0
    expected_h = placement["top_h"] - ctx.ground_at(door_e, door_n)
    # the railing (1 m above the roof) is not the top, but top_h in the placement includes it
    assert abs(height["measured"] - (expected_h - 1.0)) < 0.35, (height["measured"], expected_h)
    assert height["status"] == "pass" and "N" in height["message"]
    bio = finding(data, "limits.biologically_active")
    assert bio["status"] == "unchecked" and bio["missing"] == "biologically_active_m2"
    assert abs(bio["measured"] - (100 - expected)) < 0.1


def test_limits_from_the_project_win_over_the_plan_and_the_check_is_recorded(jobs, site_job):
    place_house(jobs, site_job, south_gap_m=6.0)
    projects.open_project("Compliance house", site_job=site_job, model="inbox/house.ifc")
    projects.update_project("Compliance house", limits={"max_height_m": 3.0, "coverage_pct": 5.0})
    data = check_compliance(project="Compliance house", detail="full").data
    height = finding(data, "limits.height")
    assert height["required"] == 3.0 and height["status"] == "warn" and height["capped"]
    coverage = finding(data, "limits.site_coverage")
    assert coverage["required"] == 5.0 and coverage["status"] == "warn"
    meta = projects.find("Compliance house")
    assert meta["last_check"]["job"] == data["job_id"] and meta["last_check"]["counts"]["warn"] >= 2


def test_a_given_biologically_active_area_settles_the_share(jobs, site_job):
    place_house(jobs, site_job, south_gap_m=6.0)
    data = check_compliance(path="inbox/house.ifc", site_job=site_job, facts={"biologically_active_m2": 500},
                            detail="full").data
    bio = finding(data, "limits.biologically_active")
    assert bio["status"] == "pass" and abs(bio["measured"] - 100 * 500 / PLOT_AREA) < 0.1
    low = check_compliance(path="inbox/house.ifc", site_job=site_job, facts={"biologically_active_m2": 100},
                           detail="full").data
    assert finding(low, "limits.biologically_active")["status"] == "warn"  # a failure, capped


def test_a_massing_model_on_the_site_measures_only_site_and_limits(jobs, site_job):
    place_model_on_site(site_job, path=str(jobs / "inbox" / "massing.ifc"), at=[PLOT_W + 20, PLOT_S + 11])
    data = check_compliance(path="inbox/massing.ifc", site_job=site_job, detail="full").data
    assert any("Massing" in n or "Bryła" in n for n in data["notes"])
    boundary = finding(data, "site.boundary_distance")
    assert boundary["status"] == "unchecked"
    intensity = finding(data, "limits.intensity")
    assert intensity["status"] in ("pass", "warn") and intensity["measured"] > 0


# ----------------------------------------------------------------------------- describe_rules and the resource


def test_describe_rules_lists_the_edition_and_a_rule_in_detail():
    out = describe_rules().data
    assert out["edition"] == "pl-wt-2026" and set(out["editions"]) == {"pl-wt-2026", "pl-wt-2002"}
    assert out["verified"] == 0 and out["unverified"] == len(out["rules"]) >= 8
    site = describe_rules(family="site").data
    assert all(r["family"] == "site" for r in site["rules"]) and "params" not in site["rules"][0]
    one = describe_rules(rule="wt2026.site.boundary_distance").data
    assert one["rules"][0]["params"]["with_openings_m"] == 4.0 and one["rules"][0]["note"]
    overview = rules_overview()
    assert overview["default"] == "pl-wt-2026" and len(overview["editions"]) == 2
    assert all(e["verified"] == 0 for e in overview["editions"])


def test_the_gate_derives_what_it_can(jobs):
    model = semantic.read(jobs / "inbox" / "house.ifc", env_limits(), Deadline(60, "test"))
    derived = gate.derive(model, 3.3)
    assert derived["height_group"] == "N" and derived["building_kind_guess"] == "jednorodzinny"
    assert derived["rooms_unknown"] == ["Room"]
    assert gate.room_class("Pokój dzienny") == "pobyt_staly" and gate.room_class("Łazienka") == "pomocnicze"
    assert gate.room_class("Garage") == "techniczne" and gate.room_class("") is None
    assert gate.height_group(12.0) == "N" and gate.height_group(12.1) == "SW" and gate.height_group(60) == "WW"
