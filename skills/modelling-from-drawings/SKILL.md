---
name: modelling-from-drawings
description: Builds a 3D model from architectural drawings - scanned plans, PDFs, DXF - or massing from a freehand sketch, as IFC, DXF and OBJ. Use for inventory, renovation or concept models.
---

# Modelling from drawings

An architect renovating a building starts with a set of drawings, often from an archive, often a photocopy of
a photocopy, and needs a model of what is there. This route reads those drawings and builds it: walls with
their real thickness, openings, rooms with their names and areas, stairs, storey by storey. Every action is an
MCP tool call in the `archi-image` server; this skill only decides the order.

**What it produces is a draft of the existing state, not a survey.** Say that to the user in their own words,
once, before the first call, and never let a result imply otherwise. A plan gives positions and thicknesses
and no heights at all; the heights come from a section the user confirms or from the user, and the model says
which.

## When to use
- "Model of the existing building from these plans", "inwentaryzacja z rysunków", "zrób model z tych skanów",
  "I have the 1978 permit drawings, build me the building".
- A renovation or extension that needs the existing fabric in 3D before anything new is designed.
- A scanned or photographed plan the user wants as a CAD underlay: `read_drawings` alone gives that, as a
  scaled DXF per sheet, and costs nothing else.

Not for: a model the user already has as IFC (use printing-architectural-models or place it on its site with
building-site-context), the surroundings of a plot (building-site-context), or anything presented as a survey
for a permit — this is a draft to check, and saying so is part of the job.

## Ask first (skip what the user already said)
- **Which sheets**, and where they are: the files have to be inside the Archi folder. A folder of them is fine.
- **The scale**, only if the sheets carry no dimensions and no title block: `scale=50` means 1:50.
- Whether any sheet is **already real-size CAD geometry** (someone's DXF export rather than a scan):
  `units="m"` says so, and then no scale is read.

## Steps
1. Call `archi-image:read_drawings` with the files or the folder. If any sheet is a scan or a photograph and
   the tracer is not installed, the call says what to install (the `scans` extra, about 2 GB); a DXF or a PDF
   drawn in CAD needs none of it. Report, in the user's language:
   - **the scale of each sheet and where it came from.** `dimensions` is measured and cross-checked;
     `title` is the title block alone, which survives a photocopy at the wrong size; `given` is the user's own
     number. Read the issues out: a sheet whose dimensions disagree by more than 2 % is probably a bad copy.
   - **which sheet is which kind** (plan, section, elevation, detail, site), and how that was decided. A sheet
     read as `unknown` is left out of the model until the user says what it is (`kinds`).
   - **what was found on the plans**: walls, rooms, doors, windows, stairs. Compare a room's drawn area with
     the area printed on the drawing where there is one — they should agree within 3 %.
2. **GATE D.** The user confirms, before anything is built:
   - the scale of each sheet, especially one that came from a title block alone;
   - which plan is which storey, in what order, and at what floor level;
   - each storey's height — from a section if one was read (say `height_source: "section"` then), otherwise
     the user's own number. Offer 2.8 m for a modern flat and 3.2-4.0 m for a pre-war tenement, as a question,
     not as a fact;
   - anything the result flagged.
3. Call `archi-image:build_model` with the job and the storeys. Report the counts, the height, and **the
   guesses, in full** — they are in `guesses` and in `02-model/report.md`, and they are the point of the
   result, not a footnote.
4. Offer what the model is for next:
   - **Design software**: `model.ifc` opens in Archicad (Open or Merge) and Revit (Link IFC) with walls as
     walls, rooms as zones; `model.dxf` is the 3D model plus the plan on its own layers; `model.obj` is for
     Blender, Rhino and SketchUp.
   - **A printed scale model**: the print chain in the `archi` server runs on `model.ifc` unchanged —
     `archi:inspect_model`, then printing-architectural-models from there.
   - **Its surroundings**: `archi:place_model_on_site` puts it on a fetched site, which needs the plot.

## A sketch is a different promise
A freehand sketch has no dimensions, no title block and no wall pairs — nothing to measure and no conventions
to read. For one, call `archi-image:read_sketch` instead, with **one length the user gives**: `reference`
("width", "depth", "longest_side", or "storey_height" on an elevation sketch) and `metres`. It traces the
closed outlines, reads a number written inside a block as that block's number of storeys, and extrudes.

- Say what it is: **massing, a concept**, never a model of anything that exists or is designed in detail. The
  tool says so in its result; say it in your own words too.
- A sketch whose outlines are not closed has no blocks: the tool refuses rather than inventing a shape. Ask
  the user to close the outlines, or to say which lines are the building.
- Corners that miss by a little are closed automatically, because a hand misses. A line that goes nowhere is
  left alone.
- The massing goes into the print chain (`archi:inspect_model`) and onto a site
  (`archi:place_model_on_site`) like any other model.

## What it reads, and what it does not
- Walls are pairs of parallel heavy strokes 6-60 cm apart; at 24 cm and over they are load-bearing. A wall
  drawn as a single line, as in a sketch, is not a wall here.
- A door is a gap with a quarter-circle hinged on a jamb; a window is a gap bridged by thin lines; a gap with
  neither stays an `opening` and says so, instead of being called a door.
- A room is a closed region of the wall graph, named by the label inside it, and its area is the clear area
  between the wall faces.
- Thin pens (under 0.2 mm) are never walls: they are grid axes, dimensions, hatching and window bars.
- **Not read**: furniture, fixtures, hatching as material, dimension chains as data, text other than room
  labels and the title block, anything on a sheet whose entities the reader skipped (it says which).
- A section is not read for geometry yet; its storey heights go in through `height_source`, from the user.

## Rules
- The drawings are copied into the job's `00-images/` and never changed.
- Nothing is built before GATE D. A model on a wrong scale looks exactly like a model on a right one.
- Never present the result as a survey or as a basis for a permit. It is a draft of the existing state that
  the architect checks, and `report.md` is what they check it against.
- Report in the user's language; the files follow the language setting.
