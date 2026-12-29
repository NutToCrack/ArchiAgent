# Archi remodel: from print prep to an architect's assistant

18 Dec 2026 · re-frames the implementation plan (30 Nov 2026) and folds in the images design (17 Dec 2026).
Same principles: code first, local model second, Claude last; verdicts, not data; the project folder is the
memory; runs on an 8 GB laptop; people confirm what can't be undone; few tools, small results.

Sizes as before: **S** about one working session, **M** two or three, **L** four or more.

## What the purpose becomes

| | Until now | From here |
|---|---|---|
| One line | Archicad or Revit model → printed scale model on Creality | Claude as the architect's own helper: context, geometry from images, and output in any form |
| Main job | Prepare a model for printing | **Build the surroundings of a project** — terrain, buildings, streets, greenery, zoning — as context for design, drawings and presentation |
| Second job | — | **Make geometry from what the architect already has**: scanned drawings, sketches, photos, reference images; and keep a reusable asset library |
| Third job | The whole product | **Output**: CAD for the architect's software, maps and sheets, and a print on *whatever* printer they own or hire |
| Printing | Creality, two profiles | Any FDM or resin printer, any slicer, or a pack for a print service |
| Coverage | Poland (GUGiK), hard-wired | Poland, at full detail. Other countries later (decided 18 Dec: start small) |

Printing stops being the product and becomes one of three outputs. Nothing already built is thrown away:
the site stack, the writers (IFC, DXF, OBJ, 3dm), the mesh machinery and the viewer are exactly the parts
the new purpose needs. What changes is the framing, the seams, and the order of work.

## Where the code stands against that purpose

| Area | Today | What the remodel needs | Size |
|---|---|---|---|
| Name and packaging | One server `archi-print-prep`, package `archi_print_prep`; "print" in the plugin description, the marketplace, both skills and both READMEs | Rename to a neutral core; a second, optional heavy server for the image routes | S |
| Context models | Four site tools, 10k lines, marked **prototype** in the README; never checked against Geoportal for a real parcel | Promoted to the main flow: the project's own model placed in it, context-first defaults, a verification pass | M |
| Coverage | GUGiK URLs and EPSG:2180 in 16 modules; `in_poland()` gates | Deferred. Poland only; new code must not deepen the coupling | — |
| Drawings and photos | Nothing; ArchiVectorizer is a separate repo, not a dependency | Phase E as designed, plus a freehand-sketch route | L |
| Asset library | Trees are generated in code; nothing reusable | `assets/` in the Archi folder, used by site, CAD and print | M |
| Printers | 2 Creality profiles, FDM assumptions baked into the checks | A catalogue, a `technology` field, resin rules, slicer adapters, printer adapters, a service pack | M–L |
| Helper layer | Jobs folder, settings app, two skills, one command | Projects folder, more commands, the glance page, continuity between sessions | M |

## The new shape

Two servers, one library. The split is forced by weight, not by taste: torch and EasyOCR add gigabytes, and
every existing install has to keep working as it does today.

```text
servers/
├── archi/                     package `archi` — light: numpy, manifold3d, ifcopenshell, PIL
│   └── src/archi/
│       ├── server.py, core.py, config.py, jobs.py, i18n.py, render.py, worker.py   the spine
│       ├── site/              context: terrain, buildings, roads, greenery, zoning, maps, CAD writers
│       ├── model/             reading IFC, mesh and manifold helpers
│       ├── printing/          prep, checks, plates, 3MF, reports
│       └── ui/                viewer, settings app, later the glance page
└── image/                     package `archi_image` — heavy, optional, depends on `archi` as a library
    └── src/archi_image/       drawings (vectorizer), sketches, photos, concept meshes
```

Tool names stay as they are, so installed skills and habits survive; new tools join the same families.
The server id changes, which is the one visible break (see Risks).

---

## R0. Rename and repackage · S · **done 18 Dec 2026**

- Server `archi-print-prep` → `archi`; package `archi_print_prep` → `archi`; subpackages as above. The
  writers stayed in `site/`, where they are used, and `render.py` stayed on the spine, where `site/`,
  `printing/` and `ui/` all reach it — an `io/` package would only have moved them away from their callers.
- Plugin description, marketplace description, both READMEs, both skill descriptions and the CHANGELOG
  restated around context first, printing third.
- `ARCHI_JOBS_DIR` → `ARCHI_HOME`, old name still read (it is in every existing install's config).
- Skill `printing-architectural-models` keeps its name; `preparing-site-models` → `building-site-context`,
  with its description rewritten around context for design, not only for printing.

Done when: the suite passes after the rename, a fresh marketplace install works, and `grep -ri "print prep"`
finds nothing outside the changelog's history.

**Done 18 Dec 2026.** The suite passes (327 tests). Two things turned up on the way: the developer venv's
editable install still pointed at the pre-reorg `3d_tools` path, so the suite could not import the package at
all until it was reinstalled; and with the server named `archi`, the tests' tool-name patterns began matching
the `/archi:update` slash command, which they now exclude. A fresh marketplace install is still unverified.

## R1. Context first · M · **built 18 Dec 2026, not yet verified on real data**

The site stack becomes the main flow, which means finishing the two things that make it usable as context
rather than as a print:

- **`place_model_on_site(job, model, point | parcel, rotation, zero_height)`** — the `from_model` preset,
  still open from C1. The architect's own IFC lands on the terrain, in their own grid, at their own zero.
  Terrain is cut to the building's footprint and the entry level reported against the real ground.
- **glTF/GLB writer** beside the existing four, so context opens in Twinmotion, Enscape, Blender and the web
  without a round trip.
- **Context defaults**: `fetch_site_data` + `export_site_model` become the default path when someone asks for
  context; `build_site` (print) is asked for, not assumed. The skill and the server instructions change with it.
- **Honesty line in every result**: terrain source, its cell size, the share of buildings with a guessed
  height, and the orthophoto's year — one line, not a table.
- **The verification that never happened**: two real parcels against Geoportal, plus one against an architect's
  own survey where we have one. Until that passes, the README keeps saying prototype.

Done when: a context model of a real parcel, with the user's own building placed on it, opens in Archicad,
Rhino and Blender at the right place and height, and the site plan matches Geoportal.

**Built 18 Dec 2026** (0.9.1), with tests on synthetic sites and generated IFC models:

- `place_model_on_site`, with the model's own `IfcMapConversion` as the first choice, a given point second, the
  middle of the plot last and reported as a guess; it reports cut, fill, the share on the plot and the existing
  buildings the footprint covers.
- The placed model on its own layer in the OBJ, the glb, the 3dm and the DXF, with the ground under it flat at
  the building's base — built like the water surface, so the terrain just outside keeps its real height and the
  outline is the face of the cut.
- `site.glb`, written by default, Y up, one object per layer, orthophoto baked in.
- One line in every export result saying where the ground came from and how many heights are guesses.
- The skill leads with the design-software route and the map; the print is one more thing the data can become.

**Not done, and why:**

- *The acceptance test itself.* Nothing here has been opened in Archicad, Rhino or Blender, and no site has been
  checked against Geoportal — both need software and real data this machine does not have. Until then R1 is
  built, not verified, and the README keeps saying prototype.
- *The project model in a printed site.* A raw IFC is not printable until `prepare_model` has been over it, and
  joining prepared parts to a site plinth is its own piece of work. `build_site` now says so rather than
  letting the user assume their building is in the print. Worth doing next to R3.

## R2. Beyond Poland

**29 Dec 2026: Lombardy built (0.10.0), at the user's request.** It is not the provider seam below: a site has
its own grid (`geo.use_site`), `site/lombardy.py` writes the job files a Polish fetch writes, and messages have
`@lombardy` wording. A second Italian region or a third country is when the provider seam pays off. The rest of
this section is the 18 December decision and design.

**Decided 18 Dec 2026: Poland only for now.** The provider seam, UTM and the global terrain tier are not
built. The design below is kept because the argument for doing the seam early does not go away — it only
gets more expensive — but nothing in R2 is scheduled, and no release waits on it.

What holds in the meantime, at no cost:

- New site code goes through `services.py` and `geo.py` rather than reaching for a GUGiK URL or EPSG:2180
  directly, so the seam stays a refactor rather than a rewrite when it is wanted.
- Every result already states its terrain source, cell size and date, which is what a second tier would need.
- `in_poland()` stays an honest gate: a site outside Poland is refused with a reason, not served badly.

Kept for when it is wanted: a `Provider` protocol over terrain, buildings, parcels, roads, greenery, water,
trees, orthophoto and zoning, each declaring cell size, date, licence and extent; `providers/pl_gugik.py` as
today's code moved; UTM from the transverse Mercator already in `geo.py` (k0 = 0.9996 — nearly free); a keyless
global tier from the AWS terrain tiles (~30 m PNG, read with PIL) and the OpenFreeMap tiles already in use,
with no parcels, no zoning and no orthophoto; national 1 m DEMs per country, one module and one fixture test
each, added when someone actually needs that country.

## R3. Printing on any printer · M

- **`technology: "fdm" | "sla"`** in the printer profile, and the checks branch on it. Resin is not a
  detail — at 1:500 it is the only way to get a facade, and its rules are different: no FDM minimum gap,
  hollowing with drain holes, supports and orientation, a thin-wall limit near 0.6 mm, and the LCD area as the bed.
- **A real catalogue** in `printers.json`: Bambu (A1, P1S, X1C, H2D), Prusa (MK4S, XL, Core One), Creality
  (Ender 3 V3, K1, K2 as today), Elegoo and Anycubic FDM, and the resin machines architects actually buy
  (Elegoo Saturn and Mars, Anycubic Photon Mono). Every entry keeps `calibrated: false` and a source URL, as
  today; the user's own `printers.json` still wins.
- **Slicer adapters** (`archi-slicer`, generalized from D1): one interface, per-slicer flags, pinned versions,
  a `--help` test each — OrcaSlicer, Creality Print (an Orca fork), PrusaSlicer, Bambu Studio. Resin slicers
  have no usable command line: for SLA the tool exports oriented, hollowed, drain-holed STLs and the rules to
  set, and says plainly that slicing happens in Chitubox or Lychee.
- **Printer adapters** (`archi-printer`, generalized from D2): Moonraker, Bambu over LAN, PrusaLink,
  OctoPrint. Upload and start stay two separate calls, both "ask before running", as the spec has them.
- **`make_print_pack(job, service?)`**: for the architect who doesn't own a printer — plate files, scale,
  material and finish notes, quantities and an assembly sheet, ready to send to a print bureau.

Done when: the same model prepares, checks and exports correctly for one FDM and one resin profile, a slice
runs headless on two slicers, and the resin path's report lists hollowing, drain holes and orientation.

**R3a done 18 Dec 2026** (0.9.2): the `technology` field, resin checks (gaps that will not drain, downward
faces measured but not warned about, solid parts over 20 cm³ reported with a shell thickness and drain holes),
and a 12-profile catalogue, 3 of them resin. The bed sizes are the makers' published figures, not measured, and
every profile stays `calibrated: false`.

**R3b done 18 Dec 2026** (0.9.7): the third server, `archi-slicer`. Five slicers in three command-line
families (OrcaSlicer, Creality Print, Bambu Studio, PrusaSlicer, the Cura engine), each found by its own
install path and asked for its version, so one that will not answer is reported as undrivable instead of being
tried and failing. `slice_plates` runs the user's slicer on the job's plates and reports the slicer's own time
and filament, read out of the G-code it wrote. **Archi writes no print profile**, which is a deviation worth
naming: the plan said "per-slicer flags, pinned versions", and the pinning turned out to be the wrong idea —
a profile is tuned to a machine, a filament and a room, so PrusaSlicer and Cura are given the architect's own
and refuse without it rather than being handed a guess. Verified on this machine against Creality Slicer
4.8.2's `CuraEngine.exe`: a real headless slice wrote 112 kB of G-code and its own estimate. The resin route is
`prepare_resin`: tilt, a Minkowski hollow to a stated wall, drain holes cut at the low points *after* the tilt,
and the settings to enter in Chitubox or Lychee, which have no command line. R3c (printer adapters, print pack)
is the last of it.

**R3c done 18 Dec 2026** (0.9.8): the fourth server, `archi-printer`, over Moonraker, PrusaLink and OctoPrint,
plus `make_print_pack` in the `archi` server. Upload and start stay two calls, as the spec has them, and
`start_print` refuses a machine that is printing, in error or offline. **Bambu over LAN is not supported** and
that is a deliberate gap in the plan's list: the protocol is MQTT over TLS with an access code, reverse
engineered rather than documented, and nothing here could be tested against a real H2D — shipping code that
claims to drive it would be worse than the sentence that points at Bambu Studio. The three that are supported
were tested against a stand-in answering each documented API, which proves the client and nothing about any
real machine: driving a printer from a test is not something to do. `make_print_pack` writes the parts, the
plate layout, the previews and an order sheet (scale, quantity, the thinnest wall and narrowest gap the print
must hold, how the parts stack) and deliberately quotes nothing.

With R3c in, the whole of R3's "done when" is met except a real print, which only the architect can run.

## R4. Geometry from images · L

Phase E of the images design, in its order (E1 → E2 → E5 → E3 → E4), with one addition and one change:

- **E1 is blocking and lives in the other repo**: ArchiVectorizer needs a `pyproject.toml`, a
  `vectorize(...) -> Drawing` API, and a tagged release with `checkpoints_fill/best.pth` as an asset.
  Nothing in phase R4 can start before it.

  **R4a done** (ArchiVectorizer `863d89d`, release `v0.1.0`): the repo is an installable package with
  `vectorize_image(...) -> VectorizeResult` beside the CLI, a console script, and a release carrying the
  wheel and both checkpoints (`archivectorizer-fill-v1.pth`, `archivectorizer-clean-v1.pth`), which
  `weights.py` fetches into the cache on first use with its SHA-256 pinned. The API is named
  `vectorize_image` and returns a `VectorizeResult` of written files, not a `Drawing`; `archi-image` reads
  the DXF it writes, which is a file an architect wants anyway.
- **New: the sketch route** — `read_sketch(file, reference)`. **Done 18 Dec**, as
  `read_sketch(file, reference, metres, storeys, storey_height_m)`: closed outlines become blocks, a number
  written inside a block is its storeys, corners that miss are closed, and the result and its report call it a
  concept. Nothing is measured and nothing pretends to be. A freehand sketch has no measurable scale and no
  wall pairs, so E2's recognizer does not apply. It traces closed outlines, takes one reference from the user
  (a storey height, a known length, a drawn scale bar) and extrudes massing blocks. Honest output: massing,
  marked as a concept, never an existing state. This is what most architects mean by "from a sketch", and it
  is a fraction of E2's work.
- E2 (measured drawings → IFC), E3 (photos → mesh), E4 (one image → concept mesh) unchanged from the design.
- Everything lands in the `archi-image` server; the print server stays light.

Done when: the design doc's own acceptance tests pass, plus a sketch of a massing becomes a scaled block model
that the print chain and the CAD writers accept unchanged.

**R4b done (18 Dec), on vectors.** The `archi-image` server is built: `read_drawings` (vectors per sheet, the
scale from the dimension strings with its spread, the sheet kind, and walls, openings, rooms, stairs and grid
axes off the plans) and `build_model` (walls between storey levels with their openings cut, a floor per storey,
rooms as spaces, out as IFC with walls as `IfcWallStandardCase`, DXF and OBJ, plus a report of every guess).
The `modelling-from-drawings` skill and `/archi:drawings` lead to it, and the print chain takes `model.ifc`
unchanged.

Four honest limits:

- **Verified on generated plans, not on archival sets.** The recognizer is tested against drawings whose
  conventions are known exactly, so a failure is the recognizer's own. The design's "done when" asks for two
  real archival sets; that waits on having them, and until then the quality on a real photocopy is unknown.
- **The raster route is an extra, not a dependency** (`archi-image[scans]`). The design assumed one fat
  server; a plugin that makes every install download torch is worse than one that says what to install when a
  scan actually turns up. A DXF or a CAD PDF needs none of it.
- **A section is not read for geometry.** Storey heights come in through the gate, marked `section` when the
  architect took them from one. Reading level markers and dimension chains off a section is the next piece.
- **No viewer overlay yet** (E5's second half): the sheet's vectors are written as a DXF the architect can
  open, but the faded-scan overlay the design describes is not drawn, so what was understood is read from the
  result and the report rather than seen.

E3 (photos to a mesh) and E4 (one image to a concept mesh) were never scheduled in the order table below and
are still ahead; so is R4c.

## R5. Asset library · M

Nothing reusable exists today — trees are generated in code each time, and the image routes will produce
objects worth keeping.

- `<ARCHI_HOME>/assets/<category>/<asset>/` with the geometry, a thumbnail and `asset.json`: real-world size,
  source, licence, print-ready flag, LOD.
- Categories an architect reaches for: trees, cars, people, street furniture, interior furniture, entourage.
- Used by `build_site` (library trees instead of the procedural ones, when present), `export_site_model`
  (entourage in the CAD files) and the print chain (scaled, printability-checked).
- Filled by the user's imports and by the E3/E4 outputs. **Archi ships no assets** — licences differ and we are
  not a model shop.

Done when: an asset imported once appears, correctly scaled, in a CAD export and in a print plate, and the
site build uses library trees where they exist and falls back to the generated ones where they don't.

**Done (18 Dec), with one part left out.** `add_asset` imports a mesh into `<ARCHI_HOME>/assets/<category>/<id>/`
in metres and Z up, with its source, licence and a measured print-ready flag; `place_assets` puts instances on a
site as lines in the job's `00-gis/assets.json`, which the exports instance on one `ASSETS` layer of the OBJ,
the glb, the 3dm and the DXF, and which `build_site` prints when the asset is watertight, in one piece and big
enough at that scale, saying which it left out and why. The library is the `archi://assets` resource.

Left out: **library trees in place of the procedural ones.** The generated tree is built to print — trunk never
thinner than the target wall, crown shrunk to keep the minimum gap from buildings, neighbours and tile seams,
coarsened when the triangle budget runs out. A scanned tree at 1:500 is a blob of triangles with none of those
guarantees, and swapping it in would trade a printable model for a prettier one that fails. A library tree is
placed like any other asset instead, where the architect wants that particular tree.

## R6. The helper layer · M

What turns a set of tools into a helper, mostly already planned as A2 and C0:

- **Projects folder** (C0): `projects/<id>/` with `project.json`, its own inbox, site, limits, checks and
  glance page, so a new short session picks up where the last stopped.
- **Glance page** (A2): the watcher writes it with no model involved, so looking costs nothing.
- **Commands**: `/archi:context`, `/archi:print`, `/archi:model`, `/archi:project`, beside `/archi:update`.
- **Settings app → small dashboard**: the local page already exists and costs no tokens; it grows a project
  list, the printer catalogue and the asset library.

Done when: "continue with the Mokotów project" in a fresh session finds the project, its site, its limits and
its last checks without the user naming a path.

**Done (18 Dec).** `open_project` finds a project by its name or a word of it and reports where the work
stands, reading the job folders as it runs; `update_project` records the site job, the model, the limits and
notes. Each project has a glance page in its folder that Archi writes itself, and the settings app lists the
projects, opens them, and shows the asset library. The commands are `/archi:context`, `/archi:print`,
`/archi:model` and `/archi:project`.

Two things differ from the sketch above. There is **no watcher**: the glance page is written whenever a
project tool runs, not by a process in the background, because a background process that watches a folder is a
thing to install and keep alive, and the page is only worth as much as the folders it reads. And a project
keeps **its own inbox out of it**: exports still go to the Archi folder's inbox and the jobs are named after
their contents, so one model used in two projects is not copied twice.

## What waits

Phase B (local models), phase C (massing, interiors, elevations, daylight, quick visuals) and D4 (the
post-print feedback loop) keep their designs and move behind R0–R4. They are checks on a project that Archi
can already set up; the remodel is about being able to set it up at all, anywhere, from anything the
architect has.

## Order

| # | Item | Size | Needs |
|---|---|---|---|
| ~~R0~~ | ~~Rename and repackage~~ | S | done |
| ~~R1~~ | ~~Context first: place the model, glTF, defaults~~ | M | built; verification waits on real data |
| ~~R3a~~ | ~~`technology` field, resin rules, printer catalogue~~ | M | done |
| ~~R4a~~ | ~~ArchiVectorizer packaged (other repo)~~ | S | done, v0.1.0 |
| ~~R4b~~ | ~~`archi-image` server, drawings → IFC~~ | L | done, on vectors |
| ~~R4c~~ | ~~Sketch route~~ | S | done |
| ~~R5~~ | ~~Asset library~~ | M | done, less library trees |
| ~~R6~~ | ~~Projects, glance, commands~~ | M | done |
| ~~R3b~~ | ~~Slicer adapters, resin route~~ | M | done, Cura verified here |
| ~~R3c~~ | ~~Printer adapters, print pack~~ | M | done, less Bambu LAN |

R2 (coverage beyond Poland) is deferred and sits outside this order.

## Decisions needed

| Decision | Blocks | Default if there's no answer |
|---|---|---|
| ~~Global coverage, or Poland only~~ | — | **Decided 18 Dec: Poland only for now; R2 deferred whole** |
| ~~Rename the server (tool ids change for installed users)~~ | — | **Decided 18 Dec: renamed at 0.9.0** |
| ~~Resin in v1, or FDM first~~ | — | **Decided 18 Dec: resin in v1, with its own checks, hollowing and drain holes** |
| ~~Sketch route before or after measured drawings~~ | — | **Decided 18 Dec: after, as `read_sketch`, reusing the same gate** |
| ~~Ship any assets, or user-supplied only~~ | — | **Decided 18 Dec: user-supplied only; Archi ships no meshes** |
| ~~Keep `preparing-site-models` as the skill name~~ | — | **Decided 18 Dec: renamed to `building-site-context`** |

## Risks

| Risk | Mitigation |
|---|---|
| The server rename breaks saved permission allowlists and tool ids in hosts | Do it at 0.9.0, note it at the top of the changelog, keep tool names identical |
| Poland-only limits who Archi is for | Accepted for now; the seam stays a refactor, not a rewrite, so the decision is reversible |
| The printer catalogue is uncalibrated guesswork | `calibrated: false` and a source URL per profile, as today; D3's feature gauge calibrates what the user actually owns |
| Resin rules written without a resin printer | Rules from the machines' own documentation, marked uncalibrated; the first real print corrects them |
| Scope grows faster than it ships | R0–R1 are the smallest version of the new purpose and stand alone; everything after is independently useful |

## Out of scope

- Hosting data or models online, and any cloud reconstruction or generation API.
- Native `.pln`/`.rvt` elements — IFC stays the interchange.
- Selling or shipping third-party assets.
- Presenting any generated geometry as a survey.
