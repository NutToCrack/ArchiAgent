# Archi implementation plan

30 Nov 2026 · follows the spec "Archi: specification for a Claude skill and MCP system (model → print)"

> Its framing is superseded by [the remodel plan](remodel-plan.md) (18 Dec 2026): context became the main
> purpose and printing one of three outputs. The items here keep their designs; their order changed.

This plan extends Archi from "model → print" to the whole early design loop: plot, massing, interiors,
elevations and quick visuals. Every stage gets a fast, cheap check. It also sets token budgets, adds optional
local models, and makes everything run on an older gaming laptop.

Each item has a size: **S** is about one working session, **M** two or three, **L** four or more.
"Done when" is the acceptance test; an item isn't finished until it passes.

## Where we are (v0.1, 30 Nov 2026)

| Built | State |
|---|---|
| Skill `printing-architectural-models` | Done |
| MCP server `archi`: 17 tools, 8 resources (was `archi-print-prep`, renamed at 0.9.0) | Done; the suite runs on generated IFC4 models and synthetic site data |
| Plugin manifest (with the MCP server config), marketplace | Done; `claude plugin validate` passes |
| Real Archicad/Revit exports, a real print | Not yet tested |
| `archi-slicer`, `archi-printer` | Built at 0.9.7 and 0.9.8; see the remodel plan's R3b and R3c |
| Site presets, the post-print feedback loop | Not built |

## Principles

1. **Code first, local model second, Claude last.** Geometry, numbers, rules and renders are plain code: exact,
   instant, free. A local model only turns long text into short structured data. Claude runs the workflow,
   the gates and the judgment calls.
2. **Claude sees verdicts, not data.** Tools return numbers and pass/fail by default. Full lists and images
   are on request or when a check fails. The details always sit in files in the project or job folder.
3. **The project folder is the memory, not the chat.** Every stage writes its results to disk, so a new short
   session can pick up where the last one stopped.
4. **It runs on an 8 GB laptop with no graphics card.** Graphics memory and local models make it faster or
   cheaper, but nothing requires them.
5. **People confirm legal numbers and anything that can't be undone.** That covers planning limits from
   documents, the print gates, and changes to printer profiles.
6. **Few tools, small results.** Every new tool must state its token budget, and a test enforces it.

## Order at a glance

| # | Item | Size | Needs | Waiting on |
|---|---|---|---|---|
| A1 | Smaller tool results (token budgets) | S | — | — |
| A2 | Glance watcher: zero-token previews after every export | M | A1 | — |
| A3 | Any machine: hardware check, RAM-scaled limits | S | — | Laptop specs |
| C0 | Projects folder, rename the server to `archi-model` | S | A2 | Approval of the rename |
| C1 | Plot: parcel, terrain, neighbours; site model | L | C0 | — |
| B1 | Local model adapter with fallbacks | S | A3 | — |
| B2 | Planning limits from planning documents | M | B1, C0 | 2–3 planning documents |
| C2 | Massing checks: limits, distances, shadows | L | C1, B2 | Real massing export |
| C3 | Interior checks: rooms, heights, daylight | M | C0 | Real export with rooms |
| C4 | Elevation checks | M | C0 | Real export |
| C5 | Quick visuals: clay renders with sun and context | M | C1 | — |
| D1 | `archi-slicer` | M | — | Printer choice |
| D2 | `archi-printer` (Moonraker) | M | D1 | Printer choice |
| D3 | Feature gauge and calibration | S | D1 | A printer |
| D4 | Post-print feedback loop (spec M5) | L | D2, D3 | — |
| D5 | `.mcpb` builds for Claude chat | M | — | — |
| B3 | Element labelling with a local model | S | B1, C2 | — |

Phase A comes first because it cuts tokens immediately and makes the laptops work. C1 and B2 come before the
massing checks, because those checks compare against the plot and the planning limits. The print chain (D)
waits for the printer decision and can run in parallel with phase C.

---

## Phase A: cheaper and faster

### A1. Smaller tool results · S

Measured today (30 Nov 2026, tower model) in approximate tokens:

| Call | Text | Images |
|---|---|---|
| `inspect_model` | 275 | — |
| `plan_print`, 4 thin elements | 740 | — |
| `plan_print`, 33 thin elements | 2,577 | — |
| `prepare_model` | 313 | — |
| `check_printability` | 503 | 819 |
| `render_preview`, 3 views | 115 | 2,458 |
| A whole print workflow | ~2,000 | ~3,300 |

Work:
- Check what Claude Code passes to the model: `content`, `structuredContent`, or both. If it forwards
  `structuredContent`, drop the duplicate JSON text block, which halves the text cost of every call.
- Add `detail: "summary" | "full"` to `plan_print` and `check_printability`. A summary gives counts per class
  and the worst 5 elements, whatever the model's size. The full list goes into a file whose path is in the result.
- Add `images: "none" | "thumb" | "full"` to `check_printability` and `render_preview`. A thumbnail is
  640 × 400, about 340 tokens. Add `sheet: true` to combine several views into one 1280 × 800 image, about
  1,370 tokens instead of 2,460 for three.
- Restructure the skill:
  - render at the gates only, as thumbnails;
  - ask for full images only to look at a specific problem;
  - recommend `/clear` between stages.
- Add `tests/test_token_budget.py`, which estimates each result's tokens (text length / 3.5, plus
  width × height / 750 per image) and fails above the targets in [Token budgets](#token-budgets).

Done when: the budget test passes, and a whole print workflow costs at most 3,000 tokens of tool output with
default settings.

### A2. Glance watcher · M

A command-line program, `archi-watch`, in the same Python package. Claude is not involved and no tokens are used.

- Polls each project's `inbox/` every 2 seconds. A file counts as a new export once its size stops changing.
- On a new export, it runs the checks for the project's current stage with the project's defaults:
  - inspect and print plan in v1;
  - massing, plans and elevations once those checks exist.
- It writes `projects/<id>/glance/index.html` with:
  - one thumbnail sheet;
  - the key numbers;
  - pass/warn/fail lights;
  - what changed since the previous export (for example "height +0.6 m, coverage 38 % → 41 %").
- The page reloads every 5 seconds. The watcher opens the browser on first start.
- Every run goes into `log.jsonl`, like the tools.
- It can be started from a terminal or added to Windows startup.

Done when: exporting the house into a project inbox updates the page within 10 s on the desktop and 30 s on the
reference laptop, with no Claude session open.

### A3. Any machine · S

- **`archi-doctor` command:** reports RAM, CPU cores, graphics card and its memory (via `nvidia-smi` if
  present), whether Embree loads, whether uv is installed, whether a local model is reachable and which one,
  and the limits and model it will use.
- **Limits scaled to RAM.** Environment variables still override them.

  | RAM | Max IFC | Max triangles |
  |---|---|---|
  | Under 12 GB | 120 MB | 1.5 M |
  | 12–24 GB | 250 MB | 3 M |
  | Over 24 GB | 300 MB | 3 M |
- **Embree-free path tested:** `ARCHI_NO_EMBREE=1` forces trimesh's slower ray casting and the painter's
  renderer. The test suite runs once in each mode.
- **Ray-cast sample cap:** stays scaled to the backend, as today (200,000 rays with Embree, 30,000 without).

Done when: the suite passes in both modes, and on the reference laptop the house goes from inspect to export in
under 60 s.

---

## Phase B: local models (optional)

### B1. Adapter and fallback chain · S

- `llm.py` uses only the standard library's HTTP client. It speaks Ollama's chat API, with a JSON schema in
  `format`, and the OpenAI-compatible API, so LM Studio and llama.cpp's server work too.
- Plugin settings:
  - `llm_url`: off (the default), `http://localhost:11434`, or another machine in the office;
  - `llm_model`: empty means automatic.
- The model is picked by graphics memory:

  | Graphics memory | Model size |
  |---|---|
  | 4 GB | 3–4B |
  | 6–8 GB | 7–8B |
  | 12 GB or more | 12–14B |

  The candidates come from the B2 accuracy test, not from names.
- The input size is capped per tier. Every call has a timeout. Every call is logged without the document text.
- The fallback chain, checked per call:
  1. local model on this machine;
  2. a model on another machine in the office;
  3. a plain-code excerpt for Claude to read;
  4. the user types the values.

Done when: with the model off, every tool behaves exactly as today. With it on, B2 uses it. With the network
cable pulled, the chain falls through to the excerpt with a clear message.

### B2. Planning limits from planning documents · M

Tools: `extract_planning_rules(document, zone, project)` and `confirm_limits(project)`.

1. **Code:** read the text with `pypdf`. A scanned PDF gets a clear "scanned, no text layer" message; OCR comes
   later. Find the section for the zone symbol (for example `1MN`), and the paragraphs that mention height,
   intensity, site coverage, biologically active area, building lines, roof geometry, storeys and parking. The
   result is an excerpt of at most about 3 pages.
2. **Local model**, if available: turn the excerpt into `limits.draft.json`. Each value carries its unit, the
   page, and the quoted sentence it came from.
3. **No model:** return the excerpt, at most 2,500 tokens, for Claude to read.
4. **Gate L:** Claude shows each value with its quote, and the user confirms or corrects it.
   `confirm_limits` writes `limits.json` with the date and "confirmed by user".

Checks use only confirmed values. The candidate models are general 7–8B and 12–14B instruction models plus
Bielik, a Polish-trained model, chosen by measured accuracy.

Done when: on three real planning documents, at least 90 % of fields are correct against a manual reading, every
value has a quote, and the excerpt fallback stays under 2,500 tokens.

### B3. Element labelling · S (after C2)

When a massing export arrives with every element as `IfcBuildingElementProxy`, a local model proposes a role for
each element from its name (block, terrace, garage, hardscape). The glance page shows the proposed roles for
confirmation. Without a model, a name-pattern table in `project.json` does the same job.

---

## Phase C: design stages

### C0. Projects folder and server rename · S

Rename `archi-print-prep` to `archi-model` while it is still unreleased. Tool names stay the same. One process
reads the model for both printing and design checks, so a laptop holds one copy of a big model in memory, not
two. Then add projects next to jobs:

```text
<archi folder>/                     ARCHI_JOBS_DIR today; ARCHI_HOME, with the old name still accepted
├── inbox/                          one-off prints, as today
├── projects/<project_id>/
│   ├── project.json                name, parcel id, zone, stage, default scale and printer
│   ├── inbox/                      exports for this project; the watcher picks them up
│   ├── site/                       parcel, terrain, neighbours, sources.json (00-gis in the spec)
│   ├── limits.draft.json, limits.json
│   ├── checks/<timestamp>/         results of each stage check
│   └── glance/index.html
└── <job_id>/                       print jobs as today; manifest.json records the project
```

Done when: the v0.1 tests pass after the rename, and a project folder is created by the first tool call that
names a project.

### C1. Plot · L

Tools: `fetch_site_data(parcel_id | bbox, layers)` (from the spec) and `build_site(...)` (the spec's terrain
presets).

- **Parcel:** outline from ULDK by parcel number.
- **Terrain:** GUGiK's elevation model (NMT) over WCS, requested as an ASCII grid. The grid parses with numpy,
  so no GDAL is needed and it stays light on laptops.
- **Neighbours:** GUGiK 3D buildings, LoD1 blocks or LoD2 roofs.
- **Coordinates:** everything in EPSG:2180.
- **Sources:** `sources.json` records source, date and licence per file. Data is cached, so re-runs work offline.
- **Online access:** this is the only tool that goes online, so it has `openWorldHint: true`.
- **Glance page:** a site plan (parcel, neighbours, contours) and the numbers: plot area, frontage, terrain
  range and slope.
- **Site model:** `build_site` produces the flat, minimal, contour, exact and from_model presets, with tiles
  and alignment pins, as in the spec.

Done when: for two real parcels the site plan matches Geoportal, and a contour site model passes
`check_printability`.

**Status (30 Nov 2026): prototype built**, ahead of A1–C0 at the user's request. It lives in `archi-print-prep`
for now, with the skill `preparing-site-models`.

What changed from the plan:

- **Terrain:** GUGiK's WCS download hung on every request during testing, so terrain comes from the NMT point
  service. It takes 10,000 points per POST and samples a 1 m grid in a few seconds.
- **Roads:** first BDOT10k carriageways (`OT_SKJZ_L`) with measured widths, because Overpass was at capacity
  twice in one afternoon. Since 0.4.0, OpenStreetMap lines read from OpenFreeMap's vector tiles (no key, no
  query server), with BDOT10k widths and street names matched onto them. Overpass now asks automated tools not to
  use the public servers, and the ohsome API needs a key per user. Only the road layer is pulled out of each
  county package, using HTTP range requests.
- **Streets (0.4.0):** road parcels from GUGiK's national EGiB WFS (parcels whose only land use is "dr") are
  engraved one layer deep, carriageways three layers, with 4 m kerb radii at junctions.
- **Parcels and zoning (0.4.0):** every parcel in the area (EGiB WFS, paged 1,000 at a time), local plans
  (KIMPZP WMS) and general plans adopted or in preparation (POG WMS). The plan services have no WFS, so zoning
  is kept as images; general plan zones are read from their national colour key, and their limits (height,
  intensity, site coverage, biologically active area) from GetFeatureInfo. These limits are a head start for B2.
- **Site map (0.4.0):** `make_site_map` draws the glance page's site plan and zoning pages as a PDF to scale and
  PNG previews, offline.
- **Buildings:** LoD1 county packages (5–50 MB), cached. LoD2 is not used yet; Warsaw's LoD2 dates from 2012.
- **Geometry:** a hybrid. Terrain, grooves and the plot line are a height raster with grey-level morphology for
  printability, meshed as a closed heightfield. Buildings are vector prisms per roof height, nested only
  within groups of buildings closer than the minimum gap (0.3.1). Pure vector booleans left touching shells and
  slivers in dense blocks. Nesting across the whole site grew with the square of the building count and
  stalled a 1,300-building area at 1:2000. A 2.5D raster of the buildings was tried and dropped: it was fast, but
  walls came out striped even at 0.1 mm pixels.

Still open:

- the `from_model` preset (placing the user's own IFC on the site);
- tile alignment pins;
- the glance page (A2); its site plan exists as `make_site_map`;
- a few mm² of thin area at sharp corners and tile seams in dense blocks.

Real-parcel check against Geoportal: not done yet.

### C2. Massing · L

Tool: `check_massing(path, project)`. Numbers by default; the shadow plan image only on request.

- **Per block and in total:**
  - footprint;
  - gross floor area, from slabs, or from height and storey height when only blocks are modelled;
  - height above terrain, taken from the elevation model under the footprint.
- **Against `limits.json`:**
  - site coverage, intensity, biologically active area;
  - maximum height;
  - building lines, entered as coordinates or as offsets from plot edges, since the planning drawings
    aren't machine-readable.
- **Against building regulations:** distance of each facade to the plot boundary. See [Rules data](#rules-data).
- **Sun:**
  - sun position from the NOAA equations, in plain code;
  - a ray-cast shadow plan at chosen dates and hours;
  - hours of sun on the neighbouring facades.

Done when: on the massing reference model and one real massing export, every number matches a manual check
within 1 %, and the result stays under 600 tokens.

### C3. Interiors · M

Tool: `check_plans(path, project)`.

- **Rooms:** taken from `IfcSpace` (Archicad zones, Revit rooms). For each room: name, storey, area, clear height.
- **Windows per room:** from space boundaries when the export has them, otherwise from geometry. This gives the
  window-to-floor ratio.
- **Rules:** room height and daylight ratio. See [Rules data](#rules-data).
- **Plan cuts:** the existing `plans` view, with room names and areas added. Only on request.

Done when: on one real export with rooms, the areas match Archicad's or Revit's room schedule within 1 %.

### C4. Elevations · M

Tool: `check_elevations(path, project)`.

- **One elevation per side:** north, east, south and west, using true north from `IfcSite` or the project.
- **Heights:** eaves and ridge, measured from the terrain.
- **Facades:** window-to-wall ratio per facade.
- **Against limits:** roof slope and height.
- **Images:** on request, as one sheet with four elevations.

Done when: the heights match the model within 1 cm and the opening ratios within 1 %.

### C5. Quick visuals · M

- **Clay renders:** ambient occlusion and sun shadows by ray casting with Embree on the processor, with
  neighbours and terrain from C1.
- **Camera presets:** street-level eye view, bird's-eye, and the existing axonometric.
- **Final renders** stay in Archicad, Twinmotion or Revit. Revit's MCP server can already export views as JPG.

Done when: a 1280 × 800 clay render with sun takes under 10 s on the desktop and under 40 s on the reference
laptop.

### Skill and commands for phase C

- **Second skill:** `checking-architectural-designs`, with a short `SKILL.md` and one reference file per stage,
  so only the current stage loads.
- **Slash commands** for fixed routines with no back-and-forth: `/archi:glance`, `/archi:check massing`,
  `/archi:check plans`, `/archi:check elevations`.
- **Trigger evals:** the 20-request set in `tests/evals/` grows to cover the new skill. It needs at least 9 of 10
  correct decisions per group.

---

## Phase D: the print chain (from the spec)

| # | Item | Notes |
|---|---|---|
| D1 | `archi-slicer`: `slice_job` per plate, through the OrcaSlicer / Creality Print command line | Reports print time and filament. Presets in `profiles/`. Pinned slicer version, with a test that checks `--help` for the expected flags. Decides between one 3MF per plate and the multi-plate project format. |
| D2 | `archi-printer`: `printer_status`, `upload_job`, `start_print`, `cancel_print` | Moonraker. Gate 3. API key in a sensitive setting. Upload and start are always two calls. Printer tools stay "ask before running". |
| D3 | `make_feature_gauge`, `update_print_rules` | Walls 0.4–1.6 mm, columns 0.8–2.0 mm, gaps 0.2–1.0 mm. Calipers confirm. Profiles are versioned, never overwritten. |
| D4 | Post-print feedback loop | As in the spec, including gate 4 and at most two changes per round. A local vision model may only answer "did it finish or fail" from the printer camera; quality judgments use phone photos and Claude. |
| D5 | `.mcpb` desktop extensions | For Claude chat users. Python's native packages must be bundled per platform. |

---

## Token budgets

Approximate tokens of tool output with default settings. Enforced by `tests/test_token_budget.py` from A1 on.

| Call | Today | Target |
|---|---|---|
| `inspect_model` | 275 | 300 |
| `plan_print` | 740–2,600+ (grows with thin elements) | 600, whatever the model size |
| `prepare_model` | 300 | 300 |
| `check_printability` | 500 + 820 image | 300 + 340 thumbnail |
| `render_preview` | 2,460 (3 images) | 1,370 (one sheet), or 340 per thumbnail |
| `check_massing`, `check_plans`, `check_elevations` | — | 600 each, no image |
| `extract_planning_rules` | — | 800 with a local model; 2,500 excerpt without |
| Whole print workflow | ~5,300 | 3,000 |

Habits the skill teaches:
- one short session per stage, with `/clear` between stages;
- a smaller model through `/model` for routine checks;
- full images only to look at a specific problem.

## Hardware tiers

| Machine | Core pipeline | Glance watcher | Local model |
|---|---|---|---|
| Desktop: i7-13700K, 64 GB, RTX 4070 Ti 12 GB | Full limits | Yes | 12–14B on the graphics card; can serve the laptops over the network |
| Gaming laptop, 6 GB graphics (GTX 1660 Ti, RTX 2060/3060) | Full limits at 16 GB RAM | Yes | 7–8B |
| Gaming laptop, 4 GB graphics (GTX 1050 Ti, RTX 3050) | Reduced limits at 8 GB RAM | Yes | 3–4B for short tasks, or the desktop's model |
| No usable graphics card | Reduced limits; slower ray casting if Embree is missing | Yes | Off, or the desktop's model |

The reference laptop for the acceptance tests is still to be chosen. See [Decisions needed](#decisions-needed).

## Rules data

Building-regulation checks read a data file, `rules/pl.json`. Each rule has a source and a status; a rule stays
`unverified`, and its checks only warn, until it is checked against the current consolidated text of the Polish
building regulation (Warunki Techniczne, 2002, as amended). Candidates to verify:

| Rule | Usually cited as |
|---|---|
| Distance of a wall to the plot boundary, with and without windows or doors | WT §12 |
| Obstruction of daylight by neighbouring buildings | WT §13 |
| Sun hours in neighbouring habitable rooms | WT §60 |
| Window-to-floor ratio of habitable rooms | WT §57 |
| Clear height of habitable rooms | WT §72 |

The checks are aids for the architect, not a compliance verdict, and every report says so.

## Testing

- **Unit and integration tests** use generated IFC models, as today, plus new fixtures per stage: a massing
  model on a parcel, a model with rooms, and a model with windows on all sides.
- **Real-model tests** use exports you provide. They live outside the repo if they're confidential, with their
  paths in a local, untracked config.
- **Budget tests** from A1 and **both ray-casting modes** from A3.
- **Manual runs** on the reference laptop at the end of A3, C2 and C5.
- **Skill trigger evals** with `claude plugin eval` before each release.

## Decisions needed

| Decision | Blocks | Default if there's no answer |
|---|---|---|
| Archicad or Revit first | C2 (how massing arrives), real-model tests | Both, through IFC; test Archicad first |
| Which printer | D1–D3 | Creality K2 profile, no printer tools |
| Specs of 1–2 laptops | A3 limits, hardware tiers | Assume 8 GB RAM, 4 GB graphics, no Embree |
| 2–3 planning documents from past projects | B2 acceptance | B2 waits |
| 2–3 real exports (a massing model, a full building) | C2–C4, the first real print test | Generated models only |
| Rename `archi-print-prep` to `archi-model` | C0 | Rename |
| Licence | Sharing the repo or submitting the plugin | — |

## Out of scope

Same as the spec:
- design generation;
- unattended printing;
- resin printing;
- cloud services that need an API key.

Also out of scope:
- photoreal rendering;
- OCR of scanned planning documents (later, if needed);
- machine-readable building lines from planning drawings.

## Risks

| Risk | Mitigation |
|---|---|
| Wrong limits extracted from legal text | A quote per value, gate L confirmation, and checks use only confirmed values |
| Real exports are messier than the generated models | Real-model tests from A1 on; the hull fallback and per-element notes already in v0.1 |
| Small models are weak on Polish legal text | The excerpt fallback always works; models are chosen by measured accuracy |
| Embree won't load on an old processor | The painter's renderer and rtree ray casting, tested in A3 |
| GUGiK services change their interfaces | Cached data with `sources.json`; a service test that fails loudly |
| Token use creeps up as tools grow | Budget tests in the suite |
