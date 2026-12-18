---
description: Build a 3D model of an existing building from its drawings - scanned plans, PDFs or DXF - as IFC, DXF and OBJ
---

# A model from drawings

The user has drawings of a building that exists — archival plans, a permit set, a PDF, a DXF — and wants it in
3D. Follow the skill at `${CLAUDE_PLUGIN_ROOT}/skills/modelling-from-drawings/SKILL.md`. Talk to the user in
their own language.

What they typed after the command, if anything, is the file or the folder, inside the Archi folder.

1. Say once, before the first call, that what comes out is a draft of the existing state and not a survey: a
   plan carries no heights at all, so the heights will be theirs or a marked default.
2. `archi-image:read_drawings` on the files or the folder. Report the scale of each sheet and where it came
   from, which sheet is which kind, and what was found on the plans.
3. Wait for the user to confirm the scale, which plan is which storey, and the storey heights. Then
   `archi-image:build_model`.
4. Report the guesses in full, and offer what the model is for next: Archicad or Revit, a printed scale model
   through the `archi` server's print chain, or its real surroundings with `archi:place_model_on_site`.

A freehand sketch is the other route, and a different promise: `archi-image:read_sketch` with one length the
user gives turns it into massing blocks, which is a concept and nothing more. Say so.

A scan or a photograph has to be traced first, which needs the `scans` extra; the tool says what to install. A
DXF, or a PDF drawn in CAD, needs none of it.
