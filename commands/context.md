---
description: Build the surroundings of a project in Poland - terrain, buildings, streets, parcels and zoning - as CAD files, a map to scale, or a printable model
---

# Surroundings for a project

The user wants the context around a place in Poland: terrain, buildings, streets, greenery, parcels and
zoning, from open data. Follow the skill at `${CLAUDE_PLUGIN_ROOT}/skills/building-site-context/SKILL.md`.
Talk to the user in their own language.

What they typed after the command, if anything, is the place: an address, a parcel number, coordinates, or
nothing at all.

1. If they named a place, start with `fetch_site_data`. If they didn't, ask for one — an address, a parcel
   (commune, precinct, number), or coordinates — and say that the first fetch sends the location to GUGiK's
   public services and to OpenFreeMap.
2. Ask what the result is for before building anything big: files to model in (the usual answer), a map to
   scale, or a printed model. The skill's steps differ from there.
3. If a project is open or the user names one, record the job on it with `update_project` once the fetch
   succeeds, so the next session finds it.

Outside Poland, say so plainly: Archi covers Poland only for now, and would rather refuse than serve bad data.
