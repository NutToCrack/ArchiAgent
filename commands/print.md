---
description: Prepare a building model from Archicad or Revit for 3D printing as a scale model, on a filament or a resin printer
---

# Print a model

The user wants a building printed as a scale model. Follow the skill at
`${CLAUDE_PLUGIN_ROOT}/skills/printing-architectural-models/SKILL.md`. Talk to the user in their own language.

What they typed after the command, if anything, is the file: an IFC exported from Archicad or Revit, in the
Archi folder.

1. `inspect_model` first — on the file they named, or on the newest export if they named none.
2. `plan_print`, then let them choose the scale and what to leave out. Never prepare before they agree.
3. `prepare_model`, `check_printability`, `render_preview`, and only then `export_job`.
4. Slicing: `archi-slicer:find_slicers`, then `slice_plates` with the user's own print profile (never one you
   invent), or `prepare_resin` on a resin printer. No slicer installed: say which ones open the plate files.
5. Printing, only if they have a printer on the network: `archi-printer:printer_status`, `upload_job`, then ask
   in a question of its own before `start_print`. No printer of their own: `archi:make_print_pack` writes a zip
   for a print bureau.

The printer is whichever profile is set in the settings app (`archi://printers`); say which one you are using
and that its wall and gap limits are uncalibrated defaults until the user checks them against a real print.
A site model is a different route: `/archi:context`.
