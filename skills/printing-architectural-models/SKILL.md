---
name: printing-architectural-models
description: Prepares Archicad or Revit models for 3D printing as scale models on Creality printers. Use for 3D printing buildings or massing models, or checking printability at 1:100 or 1:200.
---

# Printing architectural models

Take an IFC export from Archicad or Revit to printable parts, with the user approving every
step that can't be undone. Every action is an MCP tool call; this skill only decides the order.

## When to use
- The user wants a physical scale model of a building, massing or site.
- The user asks whether a model is printable at a given scale.
- The user writes in Polish, e.g. "wydrukuj makietę", "model do druku 3D", "czy da się to wydrukować w 1:200".

Not for: renders or visualisations only, structural checks, IFC export for engineers, or changing the design.
Terrain, plot and neighbourhood models built from public map data: use preparing-site-models.

## Ask first (skip what the user already said)
- Scale: 1:100, 1:200 or 1:500. If unsure, plan at 1:200 and show `other_scales` from the plan.
- Printer profile: read resource `archi://printers` and use the one marked `"default": true`, the user's
  printer from setup. Ask only if the user mentions a different printer. One with no profile can be added to
  `printers.json` in the jobs folder, see [references/print-rules.md](references/print-rules.md).
- Storeys to print, removable floors (`split_by_storey`), base or no base (`base_mm`, default 3).

## Steps
1. Call `archi-print-prep:inspect_model` with no path to find the newest export.
   - `found: false`: there is no export yet. Give the steps in [references/export-archicad.md](references/export-archicad.md)
     or [references/export-revit.md](references/export-revit.md) and stop until the user has exported.
   - Show storeys, size in metres and element counts. If `other_exports` lists files, confirm which one to use.
2. Call `archi-print-prep:plan_print` with the path, scale and printer profile.
   Show: size on the bed, parts and plates, `thin_by_class` and the thin elements with their fix,
   narrow openings, what the scale drops by default, and `other_scales` when a different scale would help.
3. **GATE 1.** Ask the user to approve the scale and the fixes. Stop until they answer.
   Changes they ask for map to `prepare_model` options: `drop_classes`, `drop_guids`, `storeys`,
   `thin_policy`, `split_by_storey`, `base_mm`. Re-run `plan_print` with the new options before going on.
4. Call `archi-print-prep:prepare_model` with exactly the options approved at gate 1.
   Then `archi-print-prep:check_printability` and `archi-print-prep:render_preview` (default views: axo, top,
   section; add `exploded` for removable floors, `plans` to check thin walls). Look at every image yourself
   before describing it. Red in the thickness map is under the minimum wall, amber under the target, blue a gap
   that will fuse.
5. **GATE 2.** Show the previews, the printability result per part and the issues. Stop until the user approves.
   A `fail` part is not ready: propose a fix (thicken, drop the element, larger scale) and go back to step 4.
6. Call `archi-print-prep:export_job`. It writes one 3MF per plate in the job's `02-prep/` folder.
7. Slicing and printing:
   - If the `archi-slicer` server is connected, call `archi-slicer:slice_job` and report print time and filament.
     Then **GATE 3**: ask "Start the print on <printer>?" Only after an explicit yes in this conversation call
     `archi-printer:upload_job`, then `archi-printer:start_print`.
   - If it is not connected (v1 today), tell the user to open the plate files in Creality Print, slice and send
     the print from there.

## Rules
- Never edit or overwrite the source model. The tools only read it.
- Never start a print without an explicit yes in this conversation, even when the request says "just print it".
- Never skip a gate because an earlier answer seemed to cover it. A new scale or new options need a new gate 1.
- Keep every file in the job folder and list the paths at the end.
- Minimum sizes per printer and scale, and what survives at each scale: [references/print-rules.md](references/print-rules.md).
- When a tool returns an error, its message says what to change. Follow it or ask the user; don't retry unchanged.

## Final report
Scale, parts (name, storeys, size), plates and their file paths, printability per part, elements thickened or
left out, open issues, and the report path (`archi://jobs/<job_id>/report`).
