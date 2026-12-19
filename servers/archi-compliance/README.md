# archi-compliance

Checks a building model against Polish building regulations and the plan's limits, and says what it could not
check.

A check is a measurement compared with a limit. The measuring is plain geometry over the model and the site
Archi already has: the walls and their openings against the plot boundary, the outline against the plot area,
the top against the ground at the entrance. The limits are data: one file per WT edition (`pl-wt-2026`, in force
since 1 December 2026; `pl-wt-2002`, still the law for applications filed before that and electable until
20 March 2028) and one for the rules outside the WT (road setbacks, planning limits). Each rule carries the
paragraph it comes from and whether an architect has verified it. **Every rule ships unverified and then only
warns**, even where the measure fails its limit: Claude's recall of a paragraph number is not verification, and
neither is the trade press. The verified counts are in `archi://rules`.

Three outcomes, not two. A rule passes, fails, or **cannot be checked**, with the missing fact named: a plan does
not carry a fire class, an occupant count or a room's function, and a checker that answers yes or no where it has
no data is worse than none. The unchecked count leads every result.

What it never does: say "compliant". The result and the report are an aid for the designer, whose statement under
art. 34 ust. 3d Prawa budowlanego stays their own.

## Tools

- `check_compliance(path | job | project, site_job?, edition?, facts?, rules?, detail?)`: every applicable rule,
  counts with the unchecked first, the worst findings, what to confirm, and `05-checks/<time>/report.md` with
  every rule, its paragraph and its measured value; `issues.json` beside it, and a site plan with the walls
  coloured by their finding where the model is placed on a site.
- `describe_rules(edition?, family?, rule?)`: what Archi would check and from where.
- Resource `archi://rules`: the editions and how much of each is verified.

## Families built so far

- **site**: distance of external walls to the plot boundary (with and without openings; road frontage is left to
  the road rule; narrow plots relax the blind-wall distance), the narrow-plot test (a 16 x 16 m square, exact,
  over a rotation sweep), distance to the forest boundary, setback from a public road by category, and rainwater
  kept on the plot.
- **limits**: site coverage, above-ground intensity, height after WT § 6 and the biologically active share,
  against limits the user confirmed in the project or the general plan's values read at the plot.

Rooms, stairs, egress, fire and sun are designed in `docs/compliance-checks-design.md` and not built yet.

## Gate K

Before the first check on a project, the skill confirms with the user the edition, the building kind, the fire
category and whatever else the result lists under `to_confirm`, and passes them back as `facts`. They are kept in
the job's `05-checks/facts.json` and not asked again; a changed fact supersedes the last check.
