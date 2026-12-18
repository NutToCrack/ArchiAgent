---
name: printing-architectural-models
description: Prepares Archicad or Revit models for 3D printing as scale models on filament or resin printers. Use for printing building or massing models, or checking printability, asked in any language.
---

# Printing architectural models

Take an IFC export from Archicad or Revit to printable parts, with the user approving every
step that can't be undone. Every action is an MCP tool call; this skill only decides the order.

## When to use
- The user wants a physical scale model of a building, massing or site.
- The user asks whether a model is printable at a given scale.
- The request can be in any language, e.g. Polish "wydrukuj makietę", "czy da się to wydrukować w 1:200",
  German "Architekturmodell drucken", Ukrainian "надрукувати макет будинку", Spanish "imprimir la maqueta".

Not for: renders or visualisations only, structural checks, IFC export for engineers, or changing the design.
Terrain, plot and neighbourhood models built from public map data: use building-site-context.

## Language
- Talk to the user in the language they write in, whatever it is.
- Keep as they are in every language: tool and option names (`thicken`, `split_by_storey`), IFC classes
  (IfcWall), file names, and scales written as 1:200.
- Archi writes its summaries, issues, report.md and preview titles in the language chosen at setup. Resource
  `archi://settings` shows it. When `language.note` says there is no checked translation, those are in English:
  translate what you show the user, and offer a translated copy of report.md.
- Use the words an architect reads one way. In Polish: a plate is "płyta druku" (plain "płyta" reads as a floor
  slab), removable floors are "zdejmowane kondygnacje" (a part lifts off with its slab and walls), site model
  tiles are "segmenty", and plan cuts are "rzuty". When a user asks to export "płyty" and slabs could be meant,
  ask which.

## Ask first (skip what the user already said)
- Scale, in whichever form the user gives it:
  - a scale: any from 1:20 to 1:5000 (1:150 and 1:250 work too). Pass `scale`;
  - a size, e.g. "about 30 cm long": pass `target_mm` (300). The plan picks the scale;
  - "as big as fits", or no preference: leave both out. The plan picks the largest scale at which every part
    fits the bed.
- Printer profile: read resource `archi://printers` and use the one marked `"default": true`, the user's
  printer from setup. Ask only if the user mentions a different printer. One with no profile can be added in
  the settings app or to `printers.json` in the Archi folder, see
  [references/print-rules.md](references/print-rules.md).
  - `technology` says what the machine is. `"fdm"` is filament; `"sla"` is resin, where the checks read
    differently: a narrow gap holds resin that will not drain instead of fusing, a downward face is normal
    because the part prints tilted on supports, and a part over 20 cm³ is reported as solid, to be hollowed in
    the slicer with two drain holes at its lowest point. Say which of the two the user is printing on when the
    advice depends on it.
- Storeys to print, removable floors (`split_by_storey`), base or no base (`base_mm`, default 3).

## Steps
1. Call `archi:inspect_model` with no path to find the newest export.
   - `found: false`: there is no export yet. Give the steps in [references/export-archicad.md](references/export-archicad.md)
     or [references/export-revit.md](references/export-revit.md) and stop until the user has exported.
   - Show storeys, size in metres and element counts. If `other_exports` lists files, confirm which one to use.
2. Call `archi:plan_print` with the path and `scale`, `target_mm` or neither.
   Show: the scale and how it was chosen (`scale_choice`), size on the bed, parts and plates, `thin_by_class`
   and the thin elements with their fix, narrow openings, and what the scale drops by default (`defaults_from`
   names the preset). When the scale is not a standard one, offer `scale_choice.standard_scale` too, and
   `largest_standard_scale_on_bed` when parts don't fit. `other_scales` compares thin elements and bed fit.
3. **GATE 1.** Ask the user to approve the scale and the fixes. Stop until they answer. If they pick another
   scale, re-run `plan_print` with it.
   Changes they ask for map to `prepare_model` options: `drop_classes`, `drop_guids`, `storeys`,
   `thin_policy`, `split_by_storey`, `base_mm`. Re-run `plan_print` with the new options before going on.
4. Call `archi:prepare_model` with exactly the options approved at gate 1, and the plan's `scale`
   as a number (prepare_model takes no `target_mm`).
   Then `archi:check_printability` and `archi:render_preview` (default views: axo, top,
   section; add `exploded` for removable floors, `plans` to check thin walls). Look at every image yourself
   before describing it. Red in the thickness map is under the minimum wall, amber under the target, blue a gap
   that will fuse.
5. **GATE 2.** Show the previews, the printability result per part and the issues. Stop until the user approves.
   A `fail` part is not ready: propose a fix (thicken, drop the element, a bigger model such as 1:100 instead
   of 1:200) and go back to step 4.
6. Call `archi:export_job`. It writes one 3MF per plate in the job's `02-prep/` folder.
7. Slicing and printing:
   - If the `archi-slicer` server is connected, call `archi-slicer:slice_job` and report print time and filament.
     Then **GATE 3**: ask "Start the print on <printer>?" Only after an explicit yes in this conversation call
     `archi-printer:upload_job`, then `archi-printer:start_print`.
   - If it is not connected (v1 today), tell the user to slice the plate files in their own slicer and send the
     print from there: OrcaSlicer, Creality Print, PrusaSlicer or Bambu Studio for filament; Chitubox or Lychee
     for resin, where they also hollow the parts and add the drain holes and supports.

## Rules
- Never edit or overwrite the source model. The tools only read it.
- Never start a print without an explicit yes in this conversation, even when the request says "just print it".
- Never skip a gate because an earlier answer seemed to cover it. A new scale or new options need a new gate 1.
- Keep every file in the job folder and list the paths at the end.
- Minimum sizes per printer and scale, and what survives at each scale: [references/print-rules.md](references/print-rules.md).
- When a tool returns an error, its message says what to change. Follow it or ask the user; don't retry unchanged.
- In apps that show MCP Apps (Claude desktop, claude.ai), the results of prepare_model, check_printability, render_preview and export_job also open the Archi
  viewer for the user: the model in 3D, coloured by thickness after a check, the previews and the plates on their beds. In the
  Claude desktop app its file buttons only offer the path to copy. You can't see whether it showed, so still
  report in words, but don't send the same images again as files.

## Final report
Scale, parts (name, storeys, size), plates and their file paths, printability per part, elements thickened or
left out, open issues, and the report path (`archi://jobs/<job_id>/report`).
