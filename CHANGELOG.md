# Changelog

What each Archi version adds or changes. Newest first. The version is in `.claude-plugin/plugin.json` and
`servers/archi/pyproject.toml`; to get a new one, run `/archi:update`.

## 0.9.11 (2026-12-22)

Fixes sites with a bridge that could not be exported.

- Where GUGiK's surface model gave the heights of a bridge's deck, the CAD export and the report of a print
  failed with `KeyError: 'layer.deck_heights'`: the source had no name to be listed under. A site already fetched
  exports as it is, without a new fetch.

## 0.9.10 (2026-12-19)

A first compliance check: the building against the Warunki Techniczne and the plan's limits, as an aid, never a
verdict.

- Adds the fifth server, **`archi-compliance`**, with `check_compliance` (a model, its site job and its project)
  and `describe_rules`, plus the resource `archi://rules`. The design is in `docs/compliance-checks-design.md`;
  this release builds its items K0 and K1.
- **Rules are data, per edition of the regulation**: `pl-wt-2026` (Dz.U. 2026 poz. 1579, in force since
  1 December 2026, the default) and `pl-wt-2002` (for applications filed before that, or where the investor
  elects the old rules until 20 March 2028), plus the shared `pl-other` family for the road act and the plan's
  limits. Which edition applies is the first thing the result asks the user to confirm.
- **Three outcomes, and every rule ships `unverified`.** A rule is pass, fail or unchecked, and an unchecked
  rule names the fact or data it lacks. Until an architect has verified a rule against the consolidated text,
  a failing measure is reported as a **warning**, never a failure; the result says so and repeats that the
  statement under art. 34 ust. 3d stays the designer's.
- The site family: distance from a wall with openings (measured from the opening's edge in 2026, from the wall
  face in 2002) and from a blind wall to the neighbour's boundary, **per wall and only against the boundary the
  wall is turned towards** — a wall running square to the boundary does not face it, and the plot's frontage is
  left to the road setback; the narrow-plot test (whether a 16 m square fits, by exact polygon erosion over a
  rotation sweep, cross-checked against a MILP in the tests); distance to forest; setback from a public road by
  category; rainwater kept on the plot.
- The limits family: site coverage, above-ground intensity, height after WT § 6 (from the ground at the entrance
  door to the highest roof element, railings and chimneys left out) and the biologically active share, against
  the limits confirmed in the project or, failing that, read from the general plan at the plot with its zone
  symbol and whether the plan is adopted or a draft.
- Gate K: the edition, the building kind, the height group (N, SW, W, WW), the fire category and the room
  functions are derived where the model allows and listed under **to confirm**; facts the user gives are kept
  in `05-checks/facts.json` and a later check with changed facts supersedes the earlier one.
- Each check writes `05-checks/<timestamp>/issues.json`, `report.md` in the language setting, and a site plan
  with the walls coloured by result. The result stays under 600 tokens; `tests/test_token_budget.py`, promised
  by the plan since A1, now exists and measures it.
- Fixes `open_project` crashing on a project whose site holds a placed model (it read the placement's source
  from the wrong level of `project.json`).

## 0.9.9 (2026-12-18)

Archi keeps itself up to date.

- At the start of a Claude session, Archi checks for a newer version, **at most once a day**, and installs it in
  the background. Starting Claude never waits for it. A session keeps the version it started with, so the next
  session says once that the newer version is installed and loads when Claude starts again.
- **It never restarts Claude**: that would close every running session. `/archi:update` still does the restart.
- Resuming, clearing or compacting a conversation does not check again.
- Off: set `ARCHI_AUTO_UPDATE=0`, or create an empty file `auto-update.off` in
  `~/.claude/plugins/data/archi-archi-tools/`. A session loaded with `--plugin-dir` is left alone.

## 0.9.8 (2026-12-18)

The print leaves the computer: to your own machine, or to a bureau.

- Adds the fourth server, **`archi-printer`**, which drives the interface a printer already runs: **Moonraker**
  (Klipper, so most Creality and Voron machines), **PrusaLink** (MK4S, XL, Core One) and **OctoPrint** (anything
  with a USB port behind it). It works out for itself which of the three answered at the address.
- **Upload and start are two calls, and stay two.** `upload_job` puts the G-code on the printer and starts
  nothing; `start_print` starts it, and the skill requires an explicit yes in the conversation first — a yes to
  the scale is not a yes to this, and neither is "just print it" in the first message. A machine that is
  already printing, in error or offline is refused with its own state rather than interrupted.
- `printer_status` reports the machine's own words — state, temperatures, progress, the running file — with a
  figure the printer did not state left out instead of shown as a zero. `cancel_print` needs `confirm`, because
  stopping throws the part away.
- Files go over with the job id in front of their name, so a plate found on the printer's screen three days
  later still traces back to a model.
- Bambu over LAN is **not** supported: its protocol is undocumented and could not be tested here, so the server
  says so and points at Bambu Studio instead of guessing.
- Adds **`make_print_pack`** for the architect who owns no printer: `04-pack/` and one zip holding the part
  files, the plate layout, the previews and an order sheet — the scale, the quantity, the thinnest wall and
  narrowest gap the print must hold, and how the parts stack. It states no price, no print time and no machine:
  a bureau quotes its own, and a guess here would only mislead. The sheet is written in the language setting,
  with Polish decimal commas.
- Tested against a stand-in printer that answers each of the three documented APIs. No real machine was driven
  from a test, and none should be.

## 0.9.7 (2026-12-18)

Slicing in the slicer you already have, and resin parts prepared for the one that cannot be driven.

- Adds the third server, **`archi-slicer`**. `find_slicers` looks where each program actually installs and asks
  it for its version, so a slicer that will not answer its own command line is reported as undrivable rather
  than tried and failed later. Five are known, in three command-line families: OrcaSlicer, Creality Print and
  Bambu Studio (Orca), PrusaSlicer, and the Cura engine.
- Adds **`slice_plates`**: runs your slicer on the job's plates and writes one G-code per plate into
  `03-slice/`, with the print time and filament as **the slicer's own estimate**, read back out of the file it
  wrote. The slicer knows your machine's acceleration; Archi does not, and does not pretend to.
- **Archi writes no print profile.** Yours is tuned to your machine, your filament and your room, so
  PrusaSlicer and the Cura engine are given your own exported profile and refuse without one instead of
  guessing. The Orca family can slice a 3MF that already carries its settings.
- Adds **`prepare_resin`** for resin printers, whose slicers have no command line at all: it tilts the parts
  off the plate, hollows them to a wall you state, and cuts the drain holes at the low points *after* the tilt,
  where the resin actually collects. It reports the resin saved and lists what to set in Chitubox or Lychee —
  with their hollowing switched off, because the part already is hollow. Exposure and lift speed depend on the
  resin and the room, so they are listed as settings to enter, not guessed.
- The two routes point at each other: a resin profile is turned away from `slice_plates`, and a filament one
  from `prepare_resin`, each with the reason and the other tool's name.
- Nothing here talks to a printer. The files are the result.

## 0.9.6 (2026-12-18)

Massing from a freehand sketch.

- Adds **`read_sketch`**: a sketch has no dimensions, no title block and no wall pairs, so this route promises
  much less than `read_drawings` and says so. You give one length — the width, the depth, the longest side, or
  one storey's height on an elevation sketch — and everything follows from it. Closed outlines become blocks, a
  number written inside a block is that block's number of storeys, and corners that miss by a little are
  closed, because a hand misses. Out as `massing.ifc` (blocks as `IfcBuildingElementProxy`, marked massing),
  `massing.dxf` and `massing.obj`, with a report that opens by calling it a concept and not a building.
- A sketch whose outlines are not closed gets a refusal with the reason, not an invented shape.
- The massing goes into the print chain and onto a site like any other model.

## 0.9.5 (2026-12-18)

Drawings to a building model: the second server, `archi-image`.

- Adds **`read_drawings`** and **`build_model`**, with one gate between them. A set of drawings — a DXF, a PDF
  drawn in CAD, or a scan — becomes a scaled DXF per sheet and then a building: walls with their real
  thickness, doors told from windows told from plain openings, rooms with the name written inside them and the
  clear area between the wall faces, stairs, grid axes. Out as `model.ifc` with walls as walls
  (`IfcWallStandardCase` with an axis and a body, so Archicad and Revit edit them), `model.dxf` and
  `model.obj`, and the print chain runs on the IFC unchanged.
- **The scale is measured, not taken on trust.** A dimension string is the architect's own statement of a real
  length, so Archi measures the line it belongs to and divides, over every dimension on the sheet, and reports
  the spread; a sheet whose dimensions disagree by more than 2 % is flagged as a bad copy. A title block is
  used only when nothing can be measured, and the result says so — a photocopy at 94 % keeps its title block
  and loses its scale.
- **What a drawing does not say is never invented.** A plan carries no heights at all, so every storey height
  is the architect's or a marked default; each element carries where it came from and what about it was
  guessed, and `02-model/report.md` lists the lot. The tools call the result a draft of the existing state,
  not a survey, in those words.
- Adds the **`modelling-from-drawings`** skill and the **`/archi:drawings`** command.
- Tracing a scan needs a neural network and torch — gigabytes — so it is the **`scans` extra**, not a
  dependency: an architect who only prints models never downloads it, and without it the tool says what to
  install instead of failing. `archi://drawings/tracer` reports whether it is there.

## 0.9.4 (2026-12-18)

The helper layer: Archi remembers which work belongs to which building.

- Adds **projects**. A job is one piece of work on one thing, and nothing joined the site, the model and the
  print of the same building, so every new session had to be told all of it again. `open_project` opens the
  project an architect names — by its name or a word of it — or starts one; `update_project` records what it
  now has: the site job, the model, what the plan allows, a line worth keeping. A project holds no geometry
  and copies nothing: everything it reports is read from the job folders as the call runs, so a job you
  deleted is reported gone rather than remembered. The list is the `archi://projects` resource.
- Each project gets a **glance page** in its folder: where the work stands and the one thing to do next, on a
  page Archi writes itself, so looking at a project costs no tokens. The settings app lists the projects and
  opens them, and now shows the asset library too.
- Adds the commands **`/archi:context`** (surroundings for a place), **`/archi:print`** (a building as a scale
  model), **`/archi:model`** (your model on its real site) and **`/archi:project`** (open or continue one),
  beside `/archi:update`.
- Names with Polish letters now become sensible ids: a project called *Mokotów house* is `mokotow-house`, not
  `mokot-w-house`. Assets too.

## 0.9.3 (2026-12-18)

An asset library: the things that make a site read as a place.

- Adds **`add_asset`**: a mesh file of your own — a tree, a car, a person, a bench, a piece of furniture —
  goes into `~/Archi/assets/` at its real size. Archi ships none: licences differ and this is not a model
  shop. What the library promises is that the size is real (the file's units and up axis are converted on the
  way in and the conversion is recorded), that where it came from and under what licence is written down, and
  that whether it could be printed has been measured rather than assumed. The source file is copied, never
  moved or changed, and an asset whose size is not a plausible real size is turned down with the units to pass.
- Adds **`place_assets`**: copies on a fetched site, standing on the ground, turned as you ask. Each copy is
  a line in the job's `00-gis/assets.json`, which you can edit or delete by hand; the geometry stays in the
  library and the exports instance it when they write, so forty cars cost forty lines rather than forty copies
  of a car. They go into the OBJ, the glb, the 3dm and the DXF on one `ASSETS` layer, which is what an
  architect switches off. Not in `site.ifc`, which is the surroundings as they are measured. A printed site
  model does include them, but only an asset the library measured watertight and in one piece, and only when it
  is big enough at that scale to come out as the thing it is: half a car on a tile seam is worse than no car,
  and `build_site` says which it left out and why.
- The library is a resource, `archi://assets`.

## 0.9.2 (2026-12-18)

Printing on any printer, not only Creality.

- Printer profiles now say which **`technology`** they are: `fdm` (filament) or `sla` (resin). The catalogue
  grows from 2 profiles to 12 — Creality K2, K2 Pro and Ender-3 V3, Bambu Lab A1, P1S and X1 Carbon, Prusa
  MK4S, Core One and XL, and the resin machines architects actually buy: Elegoo Saturn 4 Ultra and Mars 5
  Ultra, Anycubic Photon Mono M5s. Bed sizes come from the makers' own figures and none of them is calibrated;
  check one against your machine before trusting a plan that says a part just fits.
- **The checks read resin the way resin fails.** A narrow gap holds resin that will not drain and webs as it
  cures, rather than fusing. A downward face is the normal case, because the part prints tilted on supports, so
  it is measured but no longer warned about. A part over 20 cm³ is reported as solid, with the shell thickness
  and the drain holes to give it in the slicer.
- A resin printer of your own needs `technology: "sla"`, `bed_mm` and `pixel_mm` (the screen's pixel) instead
  of a nozzle; its wall and gap limits are the resin defaults, which the pixel does not set — the pixel is the
  finest detail the machine draws, while the thinnest wall that survives washing and handling is a property of
  the resin. The settings app can add one.

## 0.9.1 (2026-12-18)

Context first: the surroundings of a particular project, not a patch of city.

- Adds **`place_model_on_site`**: the architect's own IFC on a fetched site. It reads the model's own survey
  point (`IfcMapConversion`) when there is one, or takes a point and a rotation, or puts the model in the
  middle of the plot and says that this is a guess. It reports how far the building stands above the ground
  around it, the cut and the fill its base would need, how much of the footprint lies on the plot, and which
  existing buildings it covers — usually the one being replaced, which stays in the site data until you delete
  it from `00-gis/buildings.json`. The source export is never changed, and deleting `00-gis/project.json`
  takes the model out again.
- The placed model goes into the OBJ, the glb, the 3dm and the DXF on its own layer (`PROJECT_BUILDING`), with
  **the ground under it flat at the building's base** — the floor of the cut, with the terrain around it
  keeping its relief. It is left out of `site.ifc`: the architect already has the building, and it is the site
  that goes into their model. A printed site model does not include it either, and now says so.
- Adds a **glTF export** (`site.glb`), written by default: one object per layer, Y up as Blender, Twinmotion,
  Enscape, Unreal and web viewers expect, and with `texture=true` the orthophoto baked into the file, so
  nothing has to travel beside it.
- Every site export now ends with **one line on what is measured and what is guessed**: where the ground came
  from, and how many building heights are estimates.
- The `building-site-context` skill leads with the design-software route and the map, with the print as one
  more thing the same data can become.

## 0.9.0 (2026-12-18)

Archi is reframed as an architect's helper: the surroundings of a project first, printing as one of three
outputs. See [the remodel plan](docs/remodel-plan.md). Nothing a tool does has changed in this version; what
changed is what things are called.

**Changes you will notice when you update:**

- The **MCP server is now `archi`**, not `archi-print-prep`. Tool ids change with it, so a saved permission
  allowlist that names `archi-print-prep` has to be written again (for example
  `mcp__plugin_archi_archi-print-prep__build_site` becomes `mcp__plugin_archi_archi__build_site`). The tools
  themselves keep their names.
- The skill **`preparing-site-models` is now `building-site-context`**. If you uploaded it to the desktop app,
  upload the new zip and remove the old skill.
- The folder setting's variable is **`ARCHI_HOME`**. `ARCHI_JOBS_DIR` is still read, so an install that hasn't
  been updated keeps working.

Under the hood the Python package is `archi`, with `model/`, `printing/`, `ui/` and `site/` inside it, and the
server folder is `servers/archi/`. Poland stays the only coverage; other countries are deferred, and a site
outside Poland is still turned down with a reason.

## 0.8.1 (2026-12-16)

- Adds the **settings app**: `Archi-settings.cmd` (or `archi-settings`) opens a local page for the jobs folder,
  printer, language and printer address. It needs no model, so it costs no tokens. Choices go to
  `~/Archi/settings.json`, which the server reads on every call, so a change applies at once.
- Adds the `/archi:update` command and `scripts/update-archi.ps1`: pull the newest Archi and restart the Claude
  desktop app so the new server loads.

## 0.8.0 (2026-12-16)

Site models and CAD exports.

- Adds a **diagram** map style: a light olive concept map for boards and presentations.
- Adds a **CAD frame** to the export: your own grid (`crs`, such as PUWG 2000), `origin`, `zero_height` and a
  `clip` outline, so the files fit a model with its own survey point.
- Adds **joining of jobs from a grid** into one CAD export, with each building, tree and parcel once.
- Adds **bridge heights**: crests over water and level railway decks, with deck heights measured from GUGiK's
  surface model.
- Adds **terrain at bridge ends and banks**: flat water with a clean bank edge, terrain diagonals that follow
  slopes, and abutments under the ends of decks.
- Adds **parametric bridges** (sidewalks, railings, piers, pylons, cables, arches) from an editable
  `bridges.json` that marks every guessed parameter.
- Adds a **Rhino 3dm export** with layers, closed building extrusions and user strings, and a separate layer for
  buildings with a guessed height in every 3D format.
- Adds **better guessed heights**: OpenStreetMap `render_height` for register buildings without one, and a
  warning for guessed heights on footprints over 5000 m².
- Adds optional **LoD2 roofs** (`roofs=lod2`) for the CAD export. Buildings GUGiK has no LoD2 model for keep flat
  roofs.
- Adds the GUGiK **orthophoto** as an optional layer and as a texture (`texture=true`) on the terrain and road
  surfaces of the OBJ and 3dm exports.
- Adds **lane markings** as an optional layer: lane lines and zebra crossings from OpenStreetMap lane tags,
  corrected by what the orthophoto shows where it is sharp enough. Stretches the photo hides are kept from
  OpenStreetMap and marked guessed. Edited entries survive a refetch.
- Adds **landmarks** rebuilt from GUGiK's surface model (optional `surface` layer): stepped or meshed roofs,
  spires and open space, in the CAD export.
- Not in 0.8.0: the print model keeps flat roofs, and there is no LiDAR point-cloud input.

## 0.7.2 (2026-12-15)

- Fixes site builds and the CAD export failing on manifold3d 4.0 by keeping it below 4, with a test that every
  manifold3d name Archi uses exists.
- Changes the geometry code to run on manifold3d 4 as well as 3.5.

## 0.7.1 (2026-12-12)

- Fixes buildings missing from site models where GUGiK's 3D models lag behind: they are added from the land
  register, or from OpenStreetMap where it has none, with estimated heights marked as such.

## 0.7.0 (2026-12-12)

- Adds a layer per kind of element to the CAD export: sidewalks split into squares, footpaths and cycleways, and
  car parks, water, slopes, spot heights and buildings on the plot on layers of their own.
- Changes site models to build on flat terrain unless a relief is asked for.

## 0.6.0 (2026-12-12)

- Adds sidewalks, greenery in three levels and scanned trees to site models, maps and CAD exports, with a 2D
  site plan DXF in drawing line weights.
- Fixes print tiles left with open edges or tiny closed pockets where solids touch.

## 0.5.2 (2026-12-09)

- Adds bridges and viaducts to site models, maps and CAD exports; crests over the ways beneath bridge decks,
  placeholder decks for bridges with both ends outside the area, and fills under low decks.
- Adds `datum_h` so jobs of a grid meet flush, and settings for the tile and area limits.
- Fixes slow and runaway site builds by running each tool call in its own process, with a hard stop and a limit
  on parallel calls, and removes empty bodies from site tiles.
- Fixes terrain heights the elevation service skipped past 1000 points per request, dual carriageways merging
  into one, and road edges stepping along the terrain grid in the CAD export.
- Fixes the printability check of site tiles failing on walls near a cut side.

## 0.5.1 (2026-12-03)

- Fixes the viewer in the Claude desktop app by sending its models and map pages with the tool result, and
  offering file paths to copy where it can't open files.
- Adds plates shown on their beds.
- Changes Polish output to architects' vocabulary and names the precinct in parcel labels.

## 0.5.0 (2026-12-03)

- Adds the **Archi viewer**, an MCP App that shows models in 3D, thickness checks, previews, map pages and plates
  in the chat, with buttons that open the files.

## 0.4.1 (2026-12-03)

- Fixes thin building slivers at the site model's edge, site check advice, the plot missing after partial
  refetches, and map sheets overwriting each other.

## 0.4.0 (2026-12-03)

- Adds **site maps** with parcels and zoning, streets from OpenStreetMap and road parcels in site models, and a
  README tutorial.
- Fixes site tiles that broke apart after saving where a groove crossed a seam.

## 0.3.3 (2026-12-02)

- Fixes thin wedges and edges at tile seams by squaring off walls that cross a seam at an angle.

## 0.3.2 (2026-12-02)

- Fixes thin strips along tile seams by trimming buildings and terrain that a cut would leave narrower than a
  wall.

## 0.3.1 (2026-12-02)

- Fixes site builds stalling on dense areas by nesting building prisms only within groups of touching buildings.
- Adds progress updates and cancellation, so long tool calls keep Claude waiting and stop when cancelled.

## 0.3.0 (2026-12-02)

- Adds **language support**: checked Polish translations of reports, previews and messages, and answers in any
  language.

## 0.2.0 (2026-12-01)

- Adds a printer question to the setup prompt and saves the answer as the default printer.
- Adds **dynamic scaling**: prints take any scale from 1:20 to 1:5000, or one picked to fit the bed or a target
  size.

## 0.1.0 (2026-12-01)

- First version: the print-prep MCP server and printing skill that turn Archicad and Revit IFC exports into
  printable parts, site models of places in Poland from GUGiK open data, and the Claude Code plugin packaging.
