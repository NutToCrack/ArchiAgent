"""archi-compliance: a local stdio MCP server that checks a building model against Polish building regulations.

A check is a measurement compared with a limit, so the core of this server is plain geometry, and the rules it
compares against are data files with a paragraph and a verification state each. It has three outcomes rather than
two, because a plan does not carry a fire class or an occupant count, and a tool that answers yes or no where it
has no data is worse than none. It never says "compliant": the designer's statement stays the designer's.
"""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp_types import CallToolResult, ToolAnnotations
from pydantic import BaseModel, Field

from archi.server import _run  # one implementation of "run a tool safely" for every Archi server

from . import __version__

INSTRUCTIONS = """\
Checks a building model against Polish building regulations and the plan's limits, and says what it could not
check: check_compliance(path | job | project, site_job?, edition?, facts?, rules?) -> counts with the unchecked
rules first, the worst findings, what to confirm, and 05-checks/<time>/report.md with every rule, its paragraph
and the measured and required values.
Three outcomes, not two: pass, fail, or unchecked with the missing fact named. Every rule ships unverified and
then only warns, even where the measure fails its limit, until an architect has read the paragraph in the
consolidated text; describe_rules says which rules those are and archi://rules counts them. The checks are an
aid, never a verdict: never tell the user the design is compliant; say what was measured, what was not, and where
to look.
Gate K: before the first check on a project, confirm with the user the edition (pl-wt-2026 is in force since
1 Dec 2026; pl-wt-2002 stays for applications filed before that and may be elected until 20 Mar 2028), the
building kind, the fire category and anything in to_confirm, then pass them as facts; they are kept in the job and
not asked again. Site rules need the model placed on a site (archi:place_model_on_site); without that they are
unchecked and the other rules still run.
Summaries and the report follow the language setting (archi://settings in the archi server); talk to the user in
their own language."""

mcp = MCPServer(name="archi-compliance", title="Archi compliance", version=__version__, instructions=INSTRUCTIONS)
READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True,
                            open_world_hint=False)
WRITES_NEW = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True,
                             open_world_hint=False)


class CheckComplianceOut(BaseModel):
    job_id: str
    model: str
    edition: str
    edition_assumed: bool
    site_job: str | None = None
    placed: bool
    counts: dict[str, int] = Field(description="Rules per outcome: unchecked, fail, warn, pass")
    rules: int
    verified_rules: int
    worst: list[dict[str, Any]] = Field(description="The failures and warnings that matter most, with their paragraph")
    unchecked: list[dict[str, Any]] = Field(description="Rules that could not be checked and the fact each needs")
    to_confirm: list[str] = Field(description="What to confirm with the user and pass back as facts")
    facts: dict[str, Any]
    superseded: bool = False
    report: str
    issues_file: str
    plan: str | None = None
    note: str
    notes: list[str] = Field(default_factory=list)
    findings: list[dict[str, Any]] | None = None
    skipped: list[str] | None = None


class DescribeRulesOut(BaseModel):
    edition: str
    editions: list[str]
    in_force: str | None = None
    rules: list[dict[str, Any]]
    verified: int
    unverified: int
    families: list[str]


@mcp.tool(name="check_compliance", title="Check a model against the building regulations", annotations=WRITES_NEW)
async def check_compliance(
    path: Annotated[str | None, Field(description=(
        "The IFC to check, inside the Archi folder. Default: the model of `job` or `project`, else the newest "
        "export"))] = None,
    job: Annotated[str | None, Field(description="A job whose model to check (01-export/*.ifc or cad/model.ifc)")] = None,
    site_job: Annotated[str | None, Field(description=(
        "The site job the model is placed on (place_model_on_site). Default: the project's site, or the job's own"))] = None,
    project: Annotated[str | None, Field(description=(
        "A project: supplies the model, the site and the confirmed limits, and records the check"))] = None,
    edition: Annotated[str | None, Field(description=(
        "pl-wt-2026 (in force since 1 Dec 2026) or pl-wt-2002 (elected, or filed before). Default: the fact "
        "confirmed earlier, else pl-wt-2026, said so in the result"))] = None,
    facts: Annotated[dict[str, Any] | None, Field(description=(
        "What the user confirmed at the gate, kept in the job: edition, building_kind (jednorodzinny | wielorodzinny "
        "| uzytecznosci_publicznej | zamieszkania_zbiorowego | gospodarczy | rekreacji_indywidualnej | inny), "
        "fire_category (ZL I-V, PM, IN), built_up_area (bool), users_per_storey, room_classes {guid: class}, "
        "biologically_active_m2, road_categories {road: gminna | powiatowa | wojewodzka | krajowa}, "
        "rainwater_on_plot (bool)"))] = None,
    rules: Annotated[list[str] | None, Field(description=(
        "Only these rules, by id or by family (site, limits, rooms, stairs, egress, fire, sun). Default: all"))] = None,
    detail: Annotated[Literal["summary", "full"], Field(description=(
        "summary: counts, the worst findings and what to confirm. full: every rule's finding"))] = "summary",
    ctx: Context | None = None,
) -> Annotated[CallToolResult, CheckComplianceOut]:
    """Measure the model against every applicable rule and say what passed, what failed, and what could not be
    checked and why.

    Lead with the unchecked count and the facts to confirm, then the failures with their paragraph. A rule that is
    unverified can only warn, which the result marks as capped: tell the user the measure failed its limit and that
    the paragraph has not been verified in Archi yet. Never call the design compliant; the report is an aid for
    the designer, whose statement it remains."""
    from .tools import check_compliance as fn

    return await _run("check_compliance", {"path": path, "job": job, "site_job": site_job, "project": project,
                                           "edition": edition, "facts": facts, "rules": rules, "detail": detail},
                      fn, CheckComplianceOut, ctx)


@mcp.tool(name="describe_rules", title="What Archi checks, and from where", annotations=READ_ONLY)
async def describe_rules(
    edition: Annotated[str | None, Field(description="pl-wt-2026 (default) or pl-wt-2002")] = None,
    family: Annotated[str | None, Field(description="One family: site, limits, rooms, stairs, egress, fire, sun")] = None,
    rule: Annotated[str | None, Field(description="One rule id, for its parameters and its note")] = None,
    ctx: Context | None = None,
) -> Annotated[CallToolResult, DescribeRulesOut]:
    """List the rules of an edition: id, title, paragraph, and whether an architect has verified it.

    For "what do you check", and for the architect who wants to see the limit and the paragraph before trusting a
    finding. Needs no model."""
    from .tools import describe_rules as fn

    return await _run("describe_rules", {"edition": edition, "family": family, "rule": rule}, fn, DescribeRulesOut, ctx)


@mcp.resource("archi://rules", name="rules", title="Rule sets and how much of them is verified",
              mime_type="application/json",
              description="The WT editions Archi knows, their dates of force, and the verified and unverified "
                          "counts of each, so a session can say how much of the rule set is checked law")
def rules_resource() -> str:
    from .tools import rules_overview

    return json.dumps(rules_overview(), ensure_ascii=False)


def main() -> None:
    mcp.run("stdio")


if __name__ == "__main__":
    main()
