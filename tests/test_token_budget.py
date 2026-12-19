"""Tool results stay small. The plan (A1) promised this test for every tool; it starts with the compliance tools,
whose budgets are in docs/compliance-checks-design.md. Tokens are estimated as the plan does: text length over
3.5, plus width x height over 750 per image."""

from __future__ import annotations

import json

import pytest

from archi.core import ToolOutput
from archi.site.tools import place_model_on_site
from archi_compliance import rules as ruleset
from archi_compliance.tools import check_compliance, describe_rules
from fixtures.make_site import E0, N0, write_site

BUDGETS = {"check_compliance": 600, "describe_rules": 300}


def tokens(out: ToolOutput) -> float:
    text = out.summary + json.dumps(out.data, ensure_ascii=False)
    images = 0.0
    for path in out.images:
        from PIL import Image

        with Image.open(path) as img:
            images += img.width * img.height / 750
    return len(text) / 3.5 + images


@pytest.fixture
def placed_site(jobs):
    job = "site-budget"
    write_site(jobs / job)
    place_model_on_site(job, path=str(jobs / "inbox" / "house.ifc"), at=[E0 - 25, N0 - 45 + 3.2 + 4.15])
    return job


def test_check_compliance_fits_its_budget_with_and_without_a_site(jobs, placed_site):
    without = check_compliance(path="inbox/house.ifc")
    assert tokens(without) <= BUDGETS["check_compliance"], tokens(without)
    with_site = check_compliance(path="inbox/house.ifc", site_job=placed_site)
    assert tokens(with_site) <= BUDGETS["check_compliance"], tokens(with_site)


@pytest.mark.parametrize("family", sorted({r.family for r in ruleset.load()}))
def test_describe_rules_fits_its_budget_per_family(family):
    out = describe_rules(family=family)
    assert tokens(out) <= BUDGETS["describe_rules"], tokens(out)
