---
description: Put the architect's own model on its real site and export both for Archicad, Revit, Rhino, Blender or Twinmotion
---

# My model on its site

The user has a building of their own and wants it standing on its real surroundings. The route is in
`${CLAUDE_PLUGIN_ROOT}/skills/building-site-context/SKILL.md`; this command is the short way in. Talk to the
user in their own language.

1. The site first: a job from `fetch_site_data` for the plot. If one exists, use it; `archi://projects` says
   which jobs the user's projects already hold.
2. `place_model_on_site` with the job and their IFC. It reads the model's own survey point when there is one;
   otherwise take a point and a rotation from the user, or say plainly that the middle of the plot is a guess.
3. Report where it landed, how it meets the ground, the cut and the fill, how much of the footprint is on the
   plot, and which existing buildings it covers. Wait for the user to confirm the placement.
4. `export_site_model`. Say which file is for which program, and end with what is measured and what is guessed.

The architect's model goes into the CAD and presentation files, not into `site.ifc` — the site is what goes
into their model, not the other way round.
