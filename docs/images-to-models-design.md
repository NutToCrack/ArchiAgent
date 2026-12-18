# Images to 3D models: design

17 Dec 2026 · extends the implementation plan (30 Nov 2026) with a new phase E. Follows the plan's
principles: code first, local model second, Claude last; verdicts, not data; the job folder is the memory;
runs on an 8 GB laptop with nothing requiring a GPU; people confirm what can't be undone; few tools, small
results.

The request: put images into Archi and get 3D models that open in architects' programs (Archicad, Revit,
Rhino, Blender). The export side already exists: `site/cad.py` (IFC), `site/dxf.py`, `site/rhino.py` and the
OBJ writer produce georeferenced, layered files that those programs read. What's missing is the front:
images in, geometry out.

## Three kinds of image, three routes

An "image" is one of three different problems, with three different honest outcomes:

| Input | Route | Output | Honest claim |
|---|---|---|---|
| Scanned or photographed **drawings**: plans, sections, elevations (archival sets, old permit drawings, PDFs) | E2: vectorize → recognize → rebuild | IFC with real classes (`IfcWall`, `IfcSlab`, `IfcDoor`, `IfcWindow`, `IfcSpace`, `IfcStair`), plus DXF, OBJ, 3dm | A measured draft of the existing state, every uncertain value marked guessed. The architect checks it; it is not a survey |
| Several **photos** walking around a building or object | E3: photogrammetry → mesh | Scaled, cleaned mesh: OBJ, 3dm, IFC (`IfcBuildingElementProxy`) | Context and reference geometry. True to shape where photos cover it; scale only as good as the reference distance |
| **One photo or reference image** of an object | E4: local generative model → mesh | Mesh: OBJ, 3dm, STL for printing | A concept object. Plausible, not true; never presented as the real thing |

Route E2 is the recommended first build. It is the one architects in Poland need weekly (inventory models
for renovation work), it is deterministic plain code on top of the vectorizer, which is already
production-ready for CAD-plotted sheets, and it runs offline on any machine. E3 is second: well-trodden
tools, clear value for context models and printing existing objects. E4 is last and optional: it needs a
GPU tier and its value is concept-stage only.

## Where the code lives

- **New MCP server `archi-image`**, declared in `plugin.json` beside `archi`, with its own uv
  environment. Reason: torch, EasyOCR and the vectorizer checkpoint add gigabytes; the print server must
  stay light so every install keeps working as today. The server reuses `archi` as a library
  for the writers, jobs, i18n and the viewer.
- **The vectorizer comes in as a dependency** on ArchiVectorizer (github.com/NutToCrack/ArchiVectorizer,
  Apache-2.0), not a copy. The repo needs a `pyproject.toml` and a tagged release first (E1). The trained
  checkpoint (`checkpoints_fill/best.pth`, trained only on the procedural generators and AEC-Bench, so
  distributable) goes up as a release asset and is downloaded on first use into the jobs folder's
  `_cache/`, with its SHA-256 pinned.
- `vectorize_cad_lines.py` and `cad_text.py` (now in ArchiVectorizer's `legacy/`, untracked) are the
  superseded standalone prototype; they don't enter the design and can be deleted or kept as scratch.

Job folder, following the existing pattern:

```text
<job_id>/                         e.g. kamienica-pl-zbawiciela-3f2a91c4
├── 00-images/                    the input images, copied, never changed
├── 01-vectors/                   per sheet: <sheet>.dxf, <sheet>-overlay.png, drawing.json
├── 02-model/                     model.json (the recognized building), report.md
├── cad/                          model.ifc, model.dxf, model.obj, model.3dm
└── 02-prep/                      printable parts, via the existing chain
```

## Phase E items

### E1. ArchiVectorizer as an installable package · S

- `pyproject.toml` in ArchiVectorizer with an `archivectorizer` package and a plain
  `vectorize(image, dpi, scale, …) -> Drawing` API next to the CLI.
- Tagged release with `checkpoints_fill/best.pth` as an asset; download helper with pinned hash.
- CPU inference verified: the U-Net and EasyOCR run without CUDA (minutes per sheet is acceptable; the
  result says how long it took).

Done when: `uv run --with archivectorizer python -c "..."` vectorizes a sample sheet on a machine without
a GPU, with no file from the repo checkout.

### E2. Drawings to a building model · L

The core route. Two tools, one gate between them.

**`read_drawings(files | folder, scale?, kinds?)`** — one call per drawing set.

1. Each image or PDF page is vectorized (vector PDFs read exactly, as the vectorizer already does).
2. **Sheet kind** (plan / section / elevation / detail / site plan) from cheap signals: title-block and
   label text the vectorizer already reads ("RZUT PARTERU", "PRZEKRÓJ A-A", "ELEWACJA"), plus geometry
   (plans have closed rooms; elevations have a ground line and no wall pairs). Unknown kinds are asked
   about at the gate, not guessed silently.
3. **Scale**, in order of trust: dimension strings against measured pixel distance between their
   extension-line ticks (median over every dimension on the sheet; a sheet whose dimensions disagree by
   more than 2 % is flagged), the title block's stated scale with the page size, the user's `scale`
   argument. The chosen source and the cross-check spread go in the result.
4. **Recognition on the vector primitives** (plain code, no model):
   - *Walls*: pairs of parallel heavy strokes 6–60 cm apart at scale, and the hatch/fill bands the
     vectorizer already emits for poché; merged into wall axes with thickness. Load-bearing vs partition
     by thickness.
   - *Openings*: gaps in a wall with a quarter-circle arc hinged on one jamb → door (swing gives the
     side); gaps bridged by thin parallel lines → window; plain gaps stay openings.
   - *Rooms*: closed regions of the wall graph → `IfcSpace`, named by the room label inside (the
     vectorizer reads it), with the drawn area cross-checked against any printed area string.
   - *Stairs*: runs of evenly spaced short parallel lines with a direction line → stair placeholder with
     run direction and count.
   - *Axes*: dash-dot lines ending in circled labels → grid, used to register storeys over each other.
   - *Sections and elevations*: storey heights from level markers and dimension chains; window sill and
     head heights per facade where an elevation is given.
5. Writes `01-vectors/` (the scaled DXF per sheet — already a deliverable architects use as an underlay)
   and `drawing.json`; the result is counts, the scale and its evidence, the sheet kinds, and what it
   could not read. The viewer shows each sheet's overlay (vectors over the faded scan, recognized walls
   coloured) so the user can see what was understood before anything is built.

**Gate I (like gate L for limits):** the user confirms the scale, the sheet-to-storey mapping, storey
heights (offered from the section if one was read, else asked), and default wall heights. Claude shows
only the flagged items, not every wall.

**`build_model(job, storeys, heights, options)`**

- Extrudes walls between storey levels, cuts openings, places door/window objects sized from the plan
  (and from the elevation where E2 read one), lays slabs on room outlines, roof flat by default or from
  the section's profile.
- Multi-storey: plans registered by grid axes, else by best overlap of load-bearing walls; the report
  says which and how far sheets had to shift.
- Writes `cad/model.ifc` (walls as `IfcWallStandardCase` with axis and body so Archicad and Revit edit
  them as walls; every element carries `source: drawing <sheet>` and `guessed: …` properties, as the
  site export marks guesses), `model.dxf`, `model.obj`, `model.3dm` through the existing writers, and
  `02-model/report.md` listing every guess: wall heights, lintel heights, anything recognized with low
  confidence.
- The result stays under the token budget; the details are in the report. The viewer shows the 3D model.
- The output is a normal model, so the whole print chain (`inspect_model`, `plan_print`,
  `prepare_model`, `check_printability`, `export_job`) runs on it unchanged — drawings to a printed
  scale model in one conversation.

Done when: on two real archival plan sets (one masonry tenement plan + section, one single-family house),
wall axes land within two line weights of a manual redraw, every labelled room is found with its name and
area within 3 %, the scale is derived from dimensions correctly on both, and `model.ifc` opens in
Archicad with walls as editable walls and rooms as zones. Result ≤ 600 tokens.

### E3. Photos to a mesh · M

**`build_mesh_from_photos(files | folder, reference?: {points, distance_m})`**

- Pipeline: COLMAP (BSD; CUDA when there is one, CPU otherwise) for poses and dense points, then
  meshing and texturing. OpenMVS (AGPL) is called only as an optional separate executable the user
  installs; without it, Poisson meshing from COLMAP's points. Nothing goes online.
- Scale: photogrammetry has none. The user gives one known distance (two clicked points in a photo shown
  by the viewer, or "the garage door is 2.4 m wide"); without one the mesh exports at unit scale and the
  result says so loudly. Gate: confirm the scale before export.
- Clean-up with the existing mesh machinery (`meshutil.py`, manifold3d): largest component, holes
  closed for printing, decimated to the triangle limits.
- Writes OBJ (with texture), 3dm, IFC as `IfcBuildingElementProxy`, and optionally feeds the print
  chain. Learned reconstruction (MASt3R, VGGT) is kept out of v1: the checkpoints are non-commercial,
  which an architect's work is not.

Done when: 30 phone photos of a detached house give a mesh recognizable against the photos, scaled
within 2 % of a taped reference distance, that opens in Rhino and imports to Archicad as a morph, and a
1:200 print of it passes `check_printability`.

### E4. One image to a concept mesh · M, optional

**`generate_model_from_image(file)`** — off unless a local model is installed.

- TRELLIS (Microsoft, MIT) as the candidate, on the ≥ 12 GB-VRAM tier only; smaller tiers answer "needs
  a GPU with 12 GB or the route stays off". Hunyuan3D is excluded: its licence excludes the EU.
  TripoSR (MIT) as the low-VRAM fallback if its quality turns out to be enough for massing.
- Every output is marked a concept in the report, the file names (`concept-….obj`) and the IFC
  properties. Use cases: entourage, decorative print parts, massing ideas — never the existing state.
- Follows B1's pattern: an adapter, a clear off state, and no behaviour change anywhere when it's off.

Done when: on the desktop (RTX 4070 Ti), a product photo becomes a printable mesh in under 5 min, and
with the model absent every other tool behaves exactly as before.

### E5. Skill and viewer · S

- New skill `modeling-from-images`: triggers on "model from these drawings / photos / this picture" in
  any language, teaches the inbox (`<jobs>/inbox/` takes images too), the gates, and what each route can
  honestly deliver.
- Viewer: the sheet overlay view (E2) and the clicked-reference view (E3) ride the existing MCP App.
- Trigger evals extend `tests/evals/trigger-requests.json`; ≥ 9 of 10 per group, as before.

## Token budgets

| Call | Target |
|---|---|
| `read_drawings` | 600 + one overlay thumbnail per sheet on request |
| `build_model` | 400 + 340 thumbnail |
| `build_mesh_from_photos` | 400 + 340 thumbnail |
| `generate_model_from_image` | 300 + 340 thumbnail |

Enforced by `tests/test_token_budget.py` like the rest.

## Hardware tiers

| Machine | E2 drawings | E3 photos | E4 generative |
|---|---|---|---|
| Desktop, 12 GB GPU | seconds per sheet | CUDA dense, minutes | yes |
| Laptop, 4–6 GB GPU | seconds–minute per sheet | CUDA where VRAM allows, else CPU | off |
| No GPU | minutes per sheet (says so up front) | CPU sparse + Poisson, tens of minutes | off |

## Decisions needed

| Decision | Blocks | Default if no answer |
|---|---|---|
| Separate `archi-image` server vs optional extra of the print server | all of E | Separate server |
| Publish the checkpoint as an ArchiVectorizer release asset | E1 | Publish (provenance allows it) |
| Two real archival drawing sets for the E2 acceptance test | E2 done-when | Generated + one public set; real sets later |
| COLMAP install story (bundle the Windows binary vs ask the user to install) | E3 | Ask, with a one-line install command |
| Order within the phase | — | E1 → E2 → E5 → E3 → E4 |

## Risks

| Risk | Mitigation |
|---|---|
| Wrong scale from misread dimension text | Median over all dimensions, 2 % cross-check flag, gate I confirmation |
| Hand-drawn or poor scans recognize badly | The scaled DXF underlay (01-vectors) is already useful on its own; recognition degrades to "massing only", stated in the report |
| Walls the recognizer misses silently | Overlay view at gate I; unclaimed heavy strokes are counted and reported |
| Torch/EasyOCR bloat breaks the light install | Separate server; print server untouched |
| Photogrammetry fails on glass/blank facades | Report says which views failed to register; no silent holes — the mesh states its coverage |
| Generative model licences or VRAM | MIT-only candidates, EU-safe; hard tier gate; route off by default |

## Out of scope

- Converting to native `.pln`/`.rvt` elements — IFC is the interchange, as everywhere in Archi.
- MEP, structure, materials beyond wall thickness classes.
- Orthorectifying oblique facade photos into drawings (later, if E3 shows the need).
- Cloud reconstruction or generation APIs — against the plan's standing rule.
- Presenting any route's output as a survey (inwentaryzacja w rozumieniu umowy); every report says it
  is an aid the architect verifies.
