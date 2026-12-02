# Archi

[Polski](README.pl.md)

Archi takes an Archicad or Revit model, or a place in Poland, to a printed architectural scale model on a
Creality printer. One conversation with Claude drives the chain: inspect the export or fetch the site, plan the
print, prepare printable parts, check them, preview them and lay them out on the bed. A person approves every
step that can't be undone. It runs on a Claude Pro plan through local MCP servers, so no API key is needed.

## Status

| Part | State |
|---|---|
| Skill `printing-architectural-models` | Done |
| Skill `preparing-site-models` | Prototype |
| MCP server `archi-print-prep`: 6 building tools, 3 site tools, 4 resources | Building tools tested on generated IFC models; site tools tested on synthetic data, two Warsaw sites and one in Marki |
| MCP server `archi-slicer` | Not built. Until then, slice the plate files in Creality Print |
| MCP server `archi-printer` (Moonraker) | Not built. Printer settings in the plugin are unused until then |
| Post-print feedback loop | Not built |

Not verified yet: real Archicad 30 and Revit 2027 exports (the tests use generated IFC4 models), a real print
(the minimum wall and gap values are uncalibrated defaults), and a `.mcpb` build for Claude chat.

## Site models (prototype)

Ask Claude for a terrain or context model of a parcel, an address or an area in Poland. Two tools do the work:

- `fetch_site_data` downloads into the job's `00-gis/` folder:
  - terrain heights from GUGiK's 1 m elevation model;
  - buildings with laser-scanned heights (GUGiK LoD1, BDOT10k footprints);
  - carriageways with measured widths (BDOT10k);
  - the parcel outline (ULDK).

  It's the only Archi tool that goes online, and it sends only the area being modelled. County packages are
  cached in `<jobs folder>/_cache/`.
- `build_site` turns that into a printable model at any scale from 1:100 to 1:5000, in up to 36 tiles
  (`fetch_site_data` reports the largest scale that fits one tile), with `flat`, `minimal`, `contour` (default)
  or `exact` terrain:
  - roads are engraved 0.6 mm (or raised);
  - the plot boundary is a 1 mm groove;
  - the model sits on a base;
  - it's split into tiles when bigger than the bed.

  It writes normal part files, so `render_preview`, `check_printability` and `export_job` work on it unchanged.

- `export_site_model` writes the site at real size in metres, for design software, into the job's `cad/`
  folder. The local origin is at the area centre, and the EPSG:2180 offset is stored in the IFC and in
  `README.txt`. Terrain is smoothed by 0.7 m to remove the height service's 0.1 m rounding. It writes:

  | File | Contents | Opens in |
  |---|---|---|
  | `site.ifc` | Georeferenced terrain, road surfaces, context buildings and plot outline | Revit, Archicad, FreeCAD, Bonsai |
  | `site.dxf` | 3D faces by layer, with the plot as a 3D polyline | Revit, Archicad, AutoCAD |
  | `site.obj` | Grouped meshes | Blender, Rhino, SketchUp |
  | `terrain-points.csv` | Terrain points | Revit Toposolid from points |

How it's built:

- **Terrain, grooves and the plot line:** a fine height raster, filtered with grey-level morphology so nothing is
  thinner than the minimum wall and no groove is narrower than the minimum gap. It's then meshed as a closed
  heightfield, so it's watertight and one piece by construction.
- **Buildings:** vertical prisms, unioned on top. Buildings that touch or nearly touch merge into blocks, with one
  nested prism per roof height inside each block. Free-standing buildings are one prism each, so a dense area of
  1,300 buildings builds in seconds. Roofs are rounded to whole 0.2 mm layers.
- **Tile seams:** placed before anything is built. A building that crosses a seam by less than a wall is
  trimmed back from it. Where a wall crosses a seam at an angle, the building ends square to the seam instead
  of in a thin wedge. The terrain gets the same rule along each tile's edges, after the other filters so none
  can undo it. A cut doesn't leave a strip too thin to print.

Known limits:

- LoD1 has one flat roof per building.
- Tiles have no alignment pins.
- In dense areas a few tiles can keep 2–4 mm² of surface just under the minimum wall near a seam, enough
  for `check_printability` to mark them red. The other tiles stay under its 2 mm² limit.
- Poland only, 20–1500 m per side.

Details are in [site-data.md](skills/preparing-site-models/references/site-data.md).

To run the whole flow without Claude (fetch, build, check, preview, export), use
`scripts/site_test.py` with the dev venv. With no options it repeats the Marki test: parcel 143402_1.0056.6
in a 250 m square, 1:1000, exact terrain, relief ×2. `--help` lists the options (`--parcel`, `--address`,
`--scale`, `--terrain`, `--cad-only`, …).

## Install in Claude Code

### Setup prompt

Paste this into Claude Code (terminal, VS Code or the desktop app's Code tab) and Claude does the install. It
works in any language: write the first line in yours and Claude talks to you in it. A Polish copy is in
[README.pl.md](README.pl.md).

```text
Install the Archi plugin for me from https://github.com/NutToCrack/ArchiAgent. Talk to me in the language I
write in.

1. Check that uv is installed (`uvx --version`). If it isn't, install it: `winget install astral-sh.uv`
   on Windows, `brew install uv` on macOS, `curl -LsSf https://astral.sh/uv/install.sh | sh` on Linux.
2. Find the Claude Code command: `claude` on the PATH, or else the newest
   `anthropic.claude-code-*/resources/native-binary/claude` (`claude.exe` on Windows) under
   `~/.vscode/extensions/`. If there is none, stop and tell me to type
   `/plugin marketplace add NutToCrack/ArchiAgent` and then `/plugin install archi@archi-tools` myself.
3. Ask me where Archi should keep its files, suggesting `~/Archi/jobs`, and create that folder.
4. Ask me directly: "Which 3D printer do you have, and what nozzle size?" Archi has profiles for the
   Creality K2 (`creality-k2-0.4`) and K2 Pro (`creality-k2-pro-0.4`), both with a 0.4 mm nozzle. For any
   other printer or nozzle, also ask me for its build volume (X × Y × Z in mm), then add it to
   `printers.json` in the jobs folder, keeping any profiles already there, as
   {"<short-id>": {"name": "<make, model, nozzle>", "bed_mm": [X, Y, Z], "nozzle_mm": <nozzle>}}
5. Ask me which language Archi should write its reports and previews in, suggesting the one I'm writing
   in. English (en) and Polish (pl) have checked translations; for another language, files are in English
   and you translate them for me. Use the two-letter code.
6. Install Archi with the answers:
   claude plugin install archi --marketplace NutToCrack/ArchiAgent --config jobs_dir=<full path of the folder> --config printer=<profile id> --config language=<code>
   If Archi is already installed, run `claude plugin update archi@archi-tools` instead and save the three
   settings with `claude plugin configure archi@archi-tools --values-stdin`. Leave the printer address and
   API key unset; nothing uses them yet.
7. Run `claude mcp list` and check that `plugin:archi:archi-print-prep` shows Connected. The first start
   downloads Python packages and can take a minute or two. If uvx isn't found because uv was just
   installed, say so; the restart in step 8 fixes it.
8. Tell me to restart Claude Code so the plugin loads, and give me one example request to try.
```

Tested on Windows with Claude Code 2.1.332: the install from GitHub, the jobs folder setting and the server
check all pass.

Printers with no built-in profile go in `printers.json` in the jobs folder. The format and how the wall and gap
limits follow from the nozzle are in
[print-rules.md](skills/printing-architectural-models/references/print-rules.md).

### By hand

1. Install [uv](https://docs.astral.sh/uv/), which runs the Python server: `winget install astral-sh.uv` on
   Windows, `brew install uv` on macOS. Open a new terminal afterwards so `uvx` is on the PATH. uv fetches
   Python 3.12 itself if it isn't installed.
2. In a Claude Code session, add the marketplace and install the plugin:
   ```
   /plugin marketplace add NutToCrack/ArchiAgent
   /plugin install archi@archi-tools
   ```
3. Set the jobs folder, your printer's profile id (for example `creality-k2-0.4`) and the language of reports
   (`en`, `pl`, …) when asked, or later with `/plugin configure archi@archi-tools`.
4. Run `/mcp` and check that `plugin:archi:archi-print-prep` shows as connected. The first start downloads the
   Python packages, about a minute.

To try the plugin without installing it, start Claude Code with it loaded from this folder for one session:
`claude --plugin-dir <path to this repo>`. It runs the current code: uv rebuilds the server whenever a source
file changes.

## Use in the Claude desktop app (chat)

Chat doesn't take plugins: it needs the MCP server in the app's config and the skills uploaded separately.

1. Run `servers/print_prep/.venv/Scripts/python scripts/build_claude_app.py`, adding `--language pl` and
   `--printer <profile id>` if you want them. It writes `dist/claude_desktop_config.json` and one zip per skill
   in `dist/skills/`. The server entry runs this repo's dev venv, so it always uses the current code and needs
   no uv. Jobs go to `jobs/` in the repo.
2. In the app, open Settings > Developer > Edit Config, paste the `mcpServers` entry, save, then quit the app
   completely (from the tray icon too) and start it again.
3. In Settings > Capabilities, turn on code execution (skills need it), then upload both zips under Skills.
   Rerun step 1 and upload again after changing a skill.

The server start from that config is tested; the app's own screens aren't, so menu names may differ.

## Use

1. Export IFC from Archicad or Revit into `<jobs folder>/inbox/`. The skill has export steps for both.
2. Ask Claude, for example: "Prepare my house for printing at 1:200 on the K2, with removable floors." The scale
   can be any from 1:20 to 1:5000, or left to Archi: "as big as fits on my printer" picks the largest scale at
   which every part fits the bed, and "about 30 cm long" picks the scale for that size. Each plan also offers
   the nearest standard scale.
3. Claude stops three times: after the plan (scale and fixes), after the previews (the prepared parts), and,
   once the slicer and printer servers exist, before the print starts.

## Languages

- **Conversation:** any language. Claude answers in the language you write in, and the skills recognise
  requests in any language.
- **Files Archi writes** (`report.md`, preview titles, the site `README.txt`, and the summaries and issues Claude
  reads to you): in the language of the `language` setting. English (`en`) and Polish (`pl`) have checked
  translations, with Polish plurals and decimal commas. For any other language the files are in English, and
  Claude translates what it shows you and can write a translated copy of the report.
- **Stays as it is in every language:** tool and option names, IFC class names, file names, error messages
  (Claude explains them in your language).
- **Previews** use the bundled DejaVu Sans font, which covers Latin, Polish, German, Cyrillic and Greek letters.
- **Adding a checked translation:** copy `servers/print_prep/src/archi_print_prep/data/i18n/en.json` to
  `<code>.json`, translate the values, and add the language's plural rule to `plural_form` in `i18n.py`.
  `tests/test_i18n.py` checks that every message and placeholder is there.

## The job folder

```text
<jobs folder>/
├── inbox/                  fresh exports
├── log.jsonl               calls not tied to a job
└── <job_id>/               e.g. house-2eaebbcc: the export's name and the start of its SHA-256
    ├── 01-export/          a read-only copy of the export, never changed
    ├── 02-prep/
    │   ├── part-01-ground-floor.stl, part-02-roof.stl, …   millimetres, standing on z = 0
    │   ├── plate-1.3mf, …  parts laid out on the bed, one file per plate
    │   ├── manifest.json   parameters, cut heights, part offsets, what was thickened or dropped
    │   ├── printability.json
    │   ├── report.md       the job report (also resource archi://jobs/<job_id>/report)
    │   └── previews/       axo.png, top.png, section.png, thickness-map.png, …
    └── log.jsonl           one line per tool call
```

## Tools in archi-print-prep

| Tool | What it does | Hints |
|---|---|---|
| `inspect_model` | Finds the newest export; lists storeys, element counts by IFC class, size in metres | read-only |
| `plan_print` | Scales the model (a given scale, the scale for `target_mm`, or with neither the largest that fits the bed), lists elements under the minimum wall and openings under the minimum gap, checks bed fit, counts plates, compares scales | read-only |
| `prepare_model` | Drops classes, thickens thin elements, merges everything into one solid, cuts storeys and the roof into removable parts, adds a base | new files only, idempotent |
| `check_printability` | Closed solid, through-thickness, gaps that will fuse, downward faces, pieces off the bed; pass, warn or fail per part with a thickness map | read-only |
| `render_preview` | Axonometric, top, front, vertical section, exploded storeys, plan cuts | read-only |
| `export_job` | Packs parts onto the bed, one 3MF per plate | new files only |

Resources: `archi://printers` (built-in profiles plus the user's own from `printers.json` in the jobs folder;
the user's printer is marked `"default": true`), `archi://scales` (defaults per scale), `archi://settings`
(language of the files, printer, jobs folder), `archi://jobs/{job_id}/report`.

Limits, set in the server's environment: `ARCHI_MAX_IFC_MB` (300), `ARCHI_MAX_TRIANGLES` (3,000,000, also the
most building triangles `build_site` joins onto the terrain), `ARCHI_MAX_SECONDS` (900). Paths outside
`ARCHI_JOBS_DIR` are refused. A call that runs long sends a progress update every 15 s, so Claude keeps
waiting. A call Claude cancels stops at its next check instead of running on.

## Decisions that differ from the spec

- `export_job` writes one 3MF per plate instead of a single `parts.3mf`. A plain 3MF has no plates, and
  OrcaSlicer's multi-plate project format can't be checked until `archi-slicer` exists.
- An `inbox/` folder takes fresh exports; `prepare_model` copies the export into `<job_id>/01-export/`.
- `drop_classes` defaults per scale (resource `archi://scales`). Windows and doors are dropped at every scale,
  so openings print open.
- Any scale from 1:20 to 1:5000 works, not only 1:100, 1:200 and 1:500 (sites: 1:100 to 1:5000). Options left
  out take the defaults of the nearest preset on a log scale, so 1:150 behaves like 1:200 and 1:1000 like
  1:500. `plan_print` can choose the scale itself, from the bed or from a target size, and names the nearest
  standard scale next to it.
- With `split_by_storey`, a roof in the top storey becomes its own part and prints as a lid.
- `plan_print` takes the same options as `prepare_model`, so gate 1 shows exactly what will be built.
- Thin elements grow to the target wall (1.2 mm), not the minimum (0.8 mm).
- Preparing the same export again replaces that job's parts; the result says so when the options changed.
- The MCP server is declared in `plugin.json`, not in a root `.mcp.json`. Claude Code would also read a root
  `.mcp.json` as this repo's own project config, where `${CLAUDE_PLUGIN_ROOT}` isn't set and the server fails
  to start. It lists only `archi-print-prep` until the other two servers exist.

## Development

```bash
python -m venv servers/print_prep/.venv
servers/print_prep/.venv/Scripts/python -m pip install -e servers/print_prep pytest   # bin/ on macOS
servers/print_prep/.venv/Scripts/python -m pytest
```

The tests build three IFC4 reference models (a one-storey house, a four-storey building, ten massing blocks),
run every tool on them, check the acceptance criteria that don't need a printer (all parts pass
`check_printability`, the source checksum is unchanged), talk to the server over stdio, and check the plugin
files against the skill rules. To write the reference models to disk:
`python tests/fixtures/make_models.py reference-models`.

`claude plugin validate .` checks the manifests. `tests/evals/trigger-requests.json` holds the 20 trigger
requests for the skill evals.
