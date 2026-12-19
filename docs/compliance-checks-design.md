# Compliance checks: design

18 Dec 2026 · a fifth server beside the four of [the remodel plan](remodel-plan.md). Takes over the
"against building regulations" halves of C2, C3 and C4 and the [Rules data](implementation-plan.md#rules-data)
section of the implementation plan (30 Nov 2026), which never had a home. Same principles: code first, local
model second, Claude last; verdicts, not data; the job folder is the memory; runs on an 8 GB laptop; people
confirm what can't be undone; few tools, small results.

Sizes as before: **S** about one working session, **M** two or three, **L** four or more.

The request: Archi has a building model (an Archicad or Revit export, or one it built from drawings or a sketch)
and the plot it stands on (parcel, neighbours, roads, zoning). Check the design against Polish building law and
say what is not in order, before the architect does it by hand or the authority does it for them.

## What a check is, and what it is not

A design is checked by measuring it and comparing each measure with a limit. That is rule evaluation over
geometry: plain code, exact, instant. It is **not** an optimization problem, and no solver sits at the centre.
A solver appears in exactly two places, both narrow: checks that are themselves feasibility questions (does a
16 × 16 m square fit on the plot; do the evacuation flows fit the exit widths), and later, repair suggestions
(the smallest move that satisfies a failed rule). Everything else is a predicate.

Three outcomes, not two. A rule **passes**, **fails**, or **cannot be checked**, with the missing fact named.
The third is first-class: a plan carries no fire class, no occupant numbers and often no room functions, and a
checker that answers yes or no where it has no data is worse than none. The count of unchecked rules leads
every result, before the failures.

Honesty line, in every result and every report: *an aid, not a compliance verdict*. The designer's statement
under art. 34 ust. 3d Prawa budowlanego stays the designer's; a rule shipped `unverified` only warns; the
edition assumed is named. The tool never says "compliant".

## Where the code lives

- **New MCP server `archi-compliance`**, package `archi_compliance`, declared in `plugin.json` beside the four,
  depending on `archi` as a library like `archi-slicer` and `archi-printer` do. Not for weight this time:
  shapely, scipy and ifcopenshell are already in `archi`, and scipy's sparse graph routines cover the flows,
  so nothing new is installed. The reason is cadence and authorship. The rules are law, they change on their own clock (WT 2026 in force 1 Dec 2026, WT 2002
  electable until 20 Mar 2028, art. 9 derogations, planning deadlines), their data files need releases and
  tests of their own, and a server whose instructions say "warnings, never verdicts" keeps that sentence
  out of the geometry server's instructions. The alternative, one more tool in `archi`, is in
  [Decisions needed](#decisions-needed).
- **Rules are data, not code**: `rules/pl-wt-2026.json`, `rules/pl-wt-2002.json`, `rules/pl-other.json`
  (road setbacks, planning limits, accessibility, charging points). Code knows how to measure; data says
  which measure, which limit, for which buildings, from which paragraph, and whether anyone has verified it.
- **Geometry comes from `archi`**: `model/ifc_reader.py` for the meshes, `site/project.py` for where the
  model stands on the plot, the `00-gis/` files for the plot, neighbours, roads, greenery and zoning, and
  `render.py` for the plan cuts. The server adds one reader of its own, `semantic.py`: spaces, their names and
  quantities, openings per wall, external walls, storeys, stairs, and the properties an export carries
  (`IsExternal`, `FireRating`, `Pset_SpaceCommon`, `Qto_SpaceBaseQuantities`), through ifcopenshell without
  tessellating what a check does not need.

Job folder, following the existing pattern:

```text
<job_id>/
├── 01-export/  or  cad/              the model, never changed
├── 00-gis/                           the site, when the job is a site job or the model was placed on one
└── 05-checks/
    ├── facts.json                    what the user confirmed at gate K: edition, building kind, classes, users
    └── <timestamp>/
        ├── issues.json               every rule evaluated: id, status, measured, required, where, source
        ├── report.md                 in the user's language, with the facts assumed and the honesty line
        └── plans/<storey>.png        plan cuts with the issues marked, for the viewer and the architect
```

The project (`project.json`) records the last check's job and timestamp, so the glance page shows the lights
and `open_project` says what failed last time.

## Tools

Two tools and one resource. A third tool, `suggest_fix`, comes in K5.

**`check_compliance(path | job, site_job?, project?, edition?, facts?, rules?, detail?)`**

1. **Model.** The IFC at `path`, or the model of `job` (an export in `01-export/`, or `cad/model.ifc` from
   `build_model` or `read_sketch`). Storeys, spaces, walls, openings, stairs through `semantic.py`; meshes
   only for the rules that need them (height above ground, shading, insolation).
2. **Site.** `site_job` when given, else the site job the project names, else the job's own `00-gis/`. The
   model lands on the plot through the placement `place_model_on_site` wrote; with no placement, the model's
   `IfcMapConversion`; with neither, every site rule is **unchecked: place the model on the site first**, and
   the interior rules still run.
3. **Facts.** `facts` given on the call are merged into `05-checks/facts.json` and reused by every later
   call. What is not known is derived where it can be (building height and height group from the geometry,
   room function from a name table) and listed as **to confirm**; what cannot be derived is **unchecked**
   with the fact named.
4. **Edition.** `edition` given, else `facts.edition`, else `pl-wt-2026` with the result saying so. Both WT
   editions are valid law today: an application filed before 1 Dec 2026 stays under 2002, and a new design
   may elect 2002 until 20 Mar 2028, uniformly for the whole design. That choice is the architect's, so the
   gate asks.
5. **Limits.** Planning limits in order of trust: `project.limits` confirmed by the user (gate L of B2), then
   the general plan's values read at the plot in `zoning.json` (`max_height_m`, `max_intensity`,
   `max_site_coverage_pct`, `min_biologically_active_pct`), marked *read from the general plan at the plot,
   check against the plan text*, then nothing, which leaves those rules unchecked. A local plan's limits are
   not machine-readable; B2 or the user types them.
6. **Rules.** Every rule of the edition whose `applies_to` matches the facts, or the `rules` subset (ids, or
   a family: `site`, `rooms`, `stairs`, `egress`, `fire`, `sun`, `limits`). Each rule runs one named check
   with its parameters and returns pass, warn, fail or unchecked with the measured and required values and
   where in the model it was measured.
7. **Result.** Counts per status with unchecked first; the worst five failures with their paragraph, measure
   and limit; the facts assumed; the edition; the report path. `detail: "full"` lists every rule. The viewer
   shows the plan cuts with the issues marked and the 3D model with the failing elements coloured.

**`describe_rules(edition?, family?, rule?)`** — what Archi would check and from where: each rule's id,
title, paragraph, parameters, `applies_to`, status and the date it was verified. For "what do you check" and
for the architect who wants to see the limit before trusting the result. Cheap, no model needed.

**Resource `archi://rules`** — the editions, their dates of force, and the verified and unverified counts of
each, so a session can say how much of the rule set is checked law.

### Gate K (like gates I and L)

Before the first check on a project, Claude confirms, showing only what is flagged or unknown, not every
room:

- the **edition**: 2026, or 2002 by election or by filing date;
- the **building kind** under the definitions of art. 3 Prawa budowlanego (new ones since 20 Sep 2026) and
  WT § 3: mieszkalny jednorodzinny, mieszkalny wielorodzinny, użyteczności publicznej, zamieszkania
  zbiorowego, gospodarczy, rekreacji indywidualnej; derived from the spaces and the storeys, confirmed by the
  user;
- the **fire category** (ZL I–V, PM, IN) and the **height group** (N, SW, W, WW), the group derived from the
  measured height and shown, the category asked;
- **users per storey** for egress, when the egress family is asked for;
- **room functions** the name table could not settle: the table maps Polish and English room names
  (pokój, sypialnia, kuchnia, łazienka, korytarz, garaż, biuro, sala; living, bedroom, kitchen, bath, corridor,
  garage, office, hall) to WT's classes (pobyt stały, pobyt czasowy, pomocnicze, komunikacja, techniczne);
  unmatched names are listed and asked, in batches.

Everything confirmed goes to `facts.json` and is not asked again. A fact the user changes invalidates the
last check, which the result says.

## Rule format

```json
{
  "id": "wt2026.site.boundary_openings",
  "edition": "pl-wt-2026",
  "family": "site",
  "title": {"en": "Wall with openings to the plot boundary", "pl": "Ściana z otworami od granicy działki"},
  "source": {"act": "WT 2026", "ref": "§ 11 ust. 1-2", "note": "measured from the outer edge of the opening"},
  "applies_to": {"kind": ["*"], "site": true},
  "check": "site.boundary_distance",
  "params": {"with_openings_m": 4.0, "blind_m": 3.0, "measure_from": "opening_edge"},
  "severity": "fail",
  "status": {"state": "unverified", "verified_on": null, "by": null}
}
```

- `check` names a function in the `checks/` package; a test asserts every named function exists and every
  function is named by at least one rule.
- `status.state` is `unverified` or `verified`. **An unverified rule can only warn**, whatever its `severity`;
  the report says *unverified against the consolidated text* beside it. Verifying a rule means reading the
  paragraph in the consolidated text, fixing the parameters and the reference, and recording who and when.
  Claude's recall of paragraph numbers is not verification. The architect's reading is.
- `applies_to` is a small predicate over the facts: building kind, fire category, height group, whether a
  site is present, room classes. No rule logic lives in the data beyond that.
- `source.ref` is quoted in every issue, so the architect can open the paragraph instead of trusting the
  tool.

Editions are whole files; a rule that did not change between 2002 and 2026 appears in both with the same
`check` and its own `source.ref`, because the paragraph numbers moved.

## Items

### K0. Server, rule format, semantic reader, the gate · M

- The server skeleton after `archi-slicer`: `server.py`, `tools.py`, one `_run`, the language setting, the
  honesty line in `INSTRUCTIONS`.
- `semantic.py`: storeys, spaces with name, storey, net area and clear height (quantities when the export
  has them, geometry when not), walls with `IsExternal` or derived from the footprint, openings per wall with
  sill and head, stairs with flights, properties as a flat dictionary per element. Tested on generated IFC4,
  on `build_model`'s output and on `read_sketch`'s massing (which must come out as "massing: interior rules
  unchecked", not as errors).
- `rules/` loader with a schema test, the `applies_to` matcher, the status rule (`unverified` caps at warn).
- Gate K: the derivations, the name table, `facts.json`, the result's **to confirm** list.
- `issues.json`, `report.md` through the i18n catalogs in both languages, the token budget test.

Done when: a generated house with no facts given returns every applicable rule as pass, warn or unchecked,
never fail, the unchecked ones each naming the fact, and the result is under 600 tokens.

**Built in 0.9.10 (2026-12-19).** Stairs and the flat property dictionary wait for K2, which is the first
item that reads them. The house without a site comes back with every site and limits rule unchecked, each
naming `site`, and the result measures about 480 tokens with a site and less without.

### K1. Site and limits · M

Rules, every one shipped `unverified`:

| Rule | Measures | Usually cited as |
|---|---|---|
| Wall with openings to the boundary; blind wall to the boundary | distance from the opening edge (2026) or wall face (2002) to the parcel polygon, per external wall | WT 2026 § 11; WT 2002 § 12 |
| Narrow plot | whether a 16 × 16 m square fits inside the parcel in any orientation | WT 2026 § 11 ust. 3 |
| Distance to forest | wall to the nearest `Ls` parcel or woods polygon | WT § 271 (2002) |
| Setback from a public road | wall to the carriageway edge by road class, in and outside built-up areas | ustawa o drogach publicznych art. 43 |
| Site coverage, intensity, biologically active share, height | footprint and above-ground gross floor area against the plot area; height after WT § 6 from the lowest ground level at an entrance to the highest roof element | the plan's limits |
| Rainwater kept on the plot | presence of a retention or soakaway element in the model, else unchecked | WT 2026 § 22 ust. 4 |

- The narrow-plot square is the first solver case: largest inscribed square over orientations, by polygon
  erosion in shapely over a rotation sweep, with the exact answer checked against a tiny MILP in the tests.
  Both agree or the test fails.
- Height is reported with the definition used, because local plans define height their own way; the report
  says *measured after WT § 6, your plan may define it otherwise*.
- Limits from `zoning.json` are reported as read at the plot with the general plan's symbol, never as the
  plan's text.

Done when: the generated house 3.2 m from the boundary with a window fails the openings rule and passes the
blind rule once the window is bricked up in the fixture; a parcel fixture that holds no 16 m square is called
narrow and one that holds it is not, with the MILP agreeing; coverage and intensity match a hand calculation
within 1 %.

**Built in 0.9.10 (2026-12-19).** Two things the table above did not say, learnt from the fixture: a wall is
measured only against the boundary it is turned towards (its outward shadow), because the paragraph speaks of a
building *turned with a wall* towards the boundary and a side wall running square to it would otherwise be
measured at its corner; and an opening is clipped to its wall, because the cutting body in an export sticks out
past both faces. The frontage, where the plot meets a road parcel, is left to the road setback.

### K2. Rooms, doors, stairs · M

| Rule | Measures | Usually cited as |
|---|---|---|
| Clear height of rooms by class | lowest clear height per space, attics by the share over the limit | WT 2002 § 72 |
| Daylight ratio of rooms for permanent stay | glazed area of the room's windows over its floor area, 1 : 8 | WT 2002 § 57 |
| Minimum dwelling area | net area of each dwelling (spaces grouped by the export's zone or by the user) | WT since 2024 |
| Door clear widths: entrance, rooms, bathrooms | opening width per door and where it leads | WT 2002 § 62, § 75 |
| Corridor widths in multi-family and public buildings | narrowest width of each communication space | WT 2002 § 242 |
| Stairs: riser, tread, 2h + s, flight width, headroom | from the stair geometry, per flight | WT 2002 § 68 |
| Accessibility: turning circle in accessible toilets, ramp slopes, level entrance | a 1.5 m circle inside the space polygon; slope of ramps; threshold at the entrance | WT 2002 § 61, § 70, § 86 |

A space without a class is unchecked for the class-bound rules and listed at the gate. Glazing area is the
window opening less a frame share stated in the report, until an export carries the glazed area.

Done when: on a generated model with rooms, the areas match the fixture's room schedule within 1 %, a 2.45 m
living room fails and a 2.2 m attic bedroom warns with the share over the limit, and every door and stair
rule is reported with its measured value.

### K3. Sun · M

The two rules that need ray casting, built once here and used by the context work too:

| Rule | Measures | Usually cited as |
|---|---|---|
| Insolation of rooms for permanent stay | hours of direct sun at the window centre on 21 March, from the sun path (NOAA equations, plain code) and the neighbours and terrain of the site job, 3 h or 1.5 h in dense downtown areas, which is a fact | WT § 60 (2002) |
| Shading by the building of the neighbours' rooms | the same, run from the neighbours' windows where their models have them, else from their facades, reported as a warning only, because neighbours' windows are guessed | WT § 13 and § 60 |
| Daylight obstruction angle | the 60° test from the window, applied in 2026 only to rooms used over 4 h a day | WT 2026; WT 2002 § 13 |

Ray casting with Embree where it loads and trimesh's rtree where it does not, as the thickness checks do, with
the same sample cap. Terrain and neighbours from `00-gis/`, so a model with no site is unchecked here.

Done when: a south window with nothing in front gets the full day on 21 March within 10 minutes; a window
behind a 20 m block at 10 m gets what a hand sun-path construction gives within 15 minutes; the three rules
together cost under 600 tokens without an image.

### K4. Egress and fire separation · L

| Rule | Measures | Usually cited as |
|---|---|---|
| Length of evacuation passage and route | shortest path over the space graph from the farthest point of each space, through doors, to a fire-separated stair or an exit, against the limits by category and route count | WT 2002 § 237, § 256 |
| Exit and stair widths against flows | 0.6 m per 100 users with the minimum widths, users per storey from the facts | WT 2002 § 239, § 242, § 68 |
| Two independent routes where required | two paths with no shared door | WT 2002 § 256 |
| Separation between buildings | distance between external walls of the model and each neighbour by the fire categories of both, 8 m between ZL buildings as the plain case | WT 2002 § 271 |
| Fire zone area | gross area of each zone, zones from the export's fire-rated walls or one zone per building, against the tables by category and height group | WT 2002 § 227, § 228 |

The space graph is built from doors between spaces (space boundaries when the export has them, geometry
when not). The flow check is the second solver case: a max-flow over the graph with door widths as
capacities, in plain code over scipy's sparse graph routines; the result says which door is the bottleneck.
A neighbour's fire category is unknown, so separation is a warning that names the assumption.

Done when: on a generated two-storey office with one stair the route lengths match a hand measurement within
0.5 m, the second-route rule fails until a second stair is added to the fixture, and the bottleneck door is
the one the fixture narrowed.

### K5. Fit and repair · M

**`suggest_fix(job, issue)`** — for the rules that are distances or placements: the smallest translation,
rotation or wall move that satisfies the failed rule without breaking a passing one. A small MILP over the
building's footprint against the parcel polygon, the setbacks, the forest and the neighbours, with
scipy's `milp`; the answer is a vector and a sentence, never a changed model. Rules that are not geometric
(areas, heights, flows) answer *no automatic fix: change the design*, and the tool says which value is short
by how much.

Done when: the house 3.2 m from the boundary is told to move 0.8 m east, and told that no move helps when the
plot is too narrow for both setbacks, with the MILP's infeasibility reported as that sentence.

### K6. Skill, command, viewer · S

- Skill `checking-architectural-designs`, planned in phase C: triggers on "check this against WT / the
  regulations / the plan", "czy to przejdzie", "odległości od granicy", "nasłonecznienie", "ewakuacja" in any
  language; teaches the gate, the three outcomes, the honesty line, and that the result is read before the
  report. One reference file per family, so only the family in use loads.
- Command `/archi:check`, with the family as the argument: `/archi:check site`, `/archi:check rooms`.
- Viewer: the plan cuts with the issues marked ride the existing map-page mechanism; the 3D model coloured by
  issue rides `colors="check"`.
- Trigger evals in `tests/evals/`, at least 9 of 10 per group, as before.

Done when: the skill triggers on the eval set, the command runs a family check end to end on the generated
house, and the viewer shows a plan page with a failing window marked.

### Standing task: verification

A rule stays `unverified` until an architect has read its paragraph in the consolidated text and fixed its
parameters. The README states the verified and unverified counts per edition, as the printer catalogue states
`calibrated: false`. The first verification pass is the WT 2026 site family, because the paragraph numbers
there are new and the trade press, not the Dziennik Ustaw, is what this design quotes.

## Token budgets

| Call | Target |
|---|---|
| `check_compliance` | 600, no image; the plan page on request, 340 |
| `describe_rules` | 300 per family |
| `suggest_fix` | 200 |

Enforced by `tests/test_token_budget.py`, which the implementation plan's A1 promised and the suite still does
not have: K0 adds it, for these three tools first.

## Order

| # | Item | Size | Needs | Status |
|---|---|---|---|---|
| K0 | Server, rule format, semantic reader, gate K | M | — | built in 0.9.10 |
| K1 | Site and limits | M | K0; a site job | built in 0.9.10 |
| K2 | Rooms, doors, stairs | M | K0 | |
| K6 | Skill, command, viewer | S | K1 or K2 | |
| K3 | Sun | M | K1 | |
| K4 | Egress and fire | L | K2 | |
| K5 | Fit and repair | M | K1 | |

K1 and K2 are independent and either makes the server useful on its own. The verification task runs beside
all of them.

## Decisions needed

| Decision | Blocks | Default if there's no answer |
|---|---|---|
| A fifth server, or `check_compliance` as a tool in `archi` | K0 | Fifth server, for the cadence of the rules; the cost is a second parse of the IFC, seconds on a permit-stage model |
| Default edition when no filing date is known | K0 | `pl-wt-2026`, said in the result |
| Who verifies rules, and against which consolidated text | the standing task | The architect, against ISAP's text; Archi ships everything `unverified` |
| A real permit-stage IFC with spaces and doors, for K2 and K4 | K2, K4 done-when | Generated fixtures; real export later |
| Whether the neighbours' windows are guessed for the shading rule | K3 | Guessed from facade and storey heights, reported as a warning only |
| Dwelling grouping when the export has no zones | K2 | The user names the dwellings at the gate |

## Risks

| Risk | Mitigation |
|---|---|
| Wrong paragraph numbers or limits from recall | Every rule `unverified` until an architect reads the paragraph; unverified rules only warn; the reference is quoted in every issue |
| A clean result is read as compliance | The honesty line in every result and report; unchecked rules counted first; the word "compliant" never appears |
| Exports without spaces, boundaries or door placement | The third outcome: unchecked, with the fact named; `build_model`'s IFC carries spaces, so the drawings route is checkable from the start |
| Two WT editions in force at once | Editions are files; the edition is a fact the gate confirms and the result names |
| A plan defines height or intensity its own way | The report names the definition used; confirmed `project.limits` override the general plan's read values |
| Rule sets grow faster than they are verified | The verified count is public in the README; new rules are added only with a reference |
| Sun and egress checks are slow on a big model | Sample caps as in the thickness checks; the semantic reader tessellates only what a rule needs |

## Out of scope

- Energy performance (EP, U-values): the methodology regulation is a calculation of its own, and an IFC rarely
  carries the layers. The report says *not checked here*.
- Acoustic ratings, structural checks against the Eurocodes, MEP.
- Formal verdicts, the compliance statement, filling the permit forms.
- Reading a local plan's text: B2's job, which feeds `project.limits`.
- Rule sets outside Poland: the format allows them, R2 is deferred.
- Changing the model: `suggest_fix` returns a sentence and a vector, never a file.
