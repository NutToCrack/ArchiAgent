---
name: building-site-context
description: Builds a project's surroundings in Poland or Lombardy (terrain, buildings, streets, parcels, zoning) from open data, as CAD, a map to scale or a printable model. Use for plot, site or context models.
---

# Building site context

Turn a place in Poland or Lombardy into the surroundings of a project: terrain, buildings, streets, greenery, parcels and
zoning, from open data. Most of the time the result is **files the architect models and renders in** (IFC, DXF,
OBJ, 3dm, glb), or **a map to scale**; a printed model is one more thing the same data can become, not the
default. Every action is an MCP tool call; this skill only decides the order.

## When to use
- The user wants the surroundings of a project, to model in, to draw on, to render or to print: "model of the
  site", "context model", "terrain around parcel 139/1", "the neighbours for my Archicad model".
- The user has their own building and wants it in its context: "put my model on the plot", "how does it sit in
  the slope", "wstaw mój budynek na działkę".
- Requests in any language: Polish "makieta terenu", "model działki z otoczeniem", "zabudowa wokół działki",
  German "Geländemodell", Ukrainian "макет ділянки". Answer in the user's language; site files follow the
  language setting the same way as in printing-architectural-models (see its Language section).
- Early design: checking a plot's slope and neighbours before massing.
- A map of the site: "site plan", "map of the plot with parcel numbers", "what zoning is there"; Polish "mapa
  działki", "plan sytuacyjny", "co jest w MPZP", "plan ogólny dla działki".

Not for: printing the user's own building from Archicad or Revit (use printing-architectural-models), places
outside Poland and Lombardy (the rest of Italy too), or legal checks of planning rules: zoning here is for orientation,
and the binding text is the plan resolution.

## Lombardy
Same tools and steps, other data. The steps below describe Poland; these are the differences.
- Where: an address with `region="lombardy"` (without it an address is read as Polish), or `point`
  `[latitude, longitude]`, or a `bbox` in EPSG:7791. There is no search by parcel number. An address comes from
  OpenStreetMap, whose house numbers are patchy: if the warning says the point lies on a street, or the label
  is not what was asked for, ask for a point inside the plot.
- Before the first call say that the location goes to Regione Lombardia's services, the Agenzia delle Entrate's
  cadastre, and OpenStreetMap (Nominatim, OpenFreeMap).
- The first fetch in a comune downloads its whole database: seconds for a town, several hundred MB and some
  minutes for Milan. It is kept for later fetches.
- Data: terrain from a 5 m model (say so when the user asks for relief or fine levels); buildings with surveyed
  heights as old as that comune's survey; parcels without land use; single trees with assumed size; the
  municipal plan's (PGT) zones by name, without numeric limits (the plan sheet's link is in `plot_zones`);
  `layers=["orthophoto"]` is AGEA's 20 cm photo of 2021.
- `layers=["lanes"]` gives lane lines calculated from OpenStreetMap, guessed; say so. Add `"orthophoto"` to have
  zebras and stop lines traced on the photo (minutes; what is traced derives from a copyrighted photo).
- Not available: lane lines or arrows read from the photo, roof shapes (`lod2`), the surface model and landmarks, and
  `check_compliance`, whose rules are Polish law.
- Files are in EPSG:7791 (or 32632) with Italian national heights.
- Licences: the region's data and the cadastre are CC BY 4.0 (name the owner, link the licence, say the data was
  reworked). The orthophoto is copyright, not open: say so, and that it is not for publishing without permission.

## Ask first (skip what the user already said)
- Where: a parcel id (e.g. `146510_8.0503.139/1`), an address (`Warszawa, Mokotowska 50`), or a point in EPSG:2180.
  A parcel number alone ("działka 139/1") repeats in other precincts (obręby): ask for the full id, which is on
  the land register extract (wypis) and on Geoportal, or for an address.
- How much around it: the area is a square and `size_m` is its side. Default: a 120 m square around an address
  or point (one 1:500 tile), or the parcel plus 40 m. Read "200 m around" as the side (`size_m` 200) and say
  so in one line ("a 200 × 200 m square"); a radius doubles the side and quadruples the data.
- Scale: any from 1:100 to 1:5000, or a size ("30 cm across"), or "as big as fits on one tile".
  Terrain: `flat` (default, a level plinth). Only when the user asks for the relief: `contour` (layered, one
  step per contour interval: "warstwicowy", "layered", "stepped"), `exact` (the real smooth surface: "real",
  "rzeczywisty", "dokładny") or `minimal` (2-3 broad steps).

## The project, when there is one
If the user names a project of theirs ("the Mokotów house", "wróćmy do Marek") or says "carry on with", call
`archi:open_project` with that name **before anything else**: it finds the site job, the model, the limits and
the notes already recorded, so you don't ask again, and it says what the next step is. It starts one when
there is none. After each milestone — the site fetched, the model placed, the scale agreed, a limit the plan
sets — call `archi:update_project` with one line, so the next session starts where this one stopped. The
project holds no geometry and reads everything from the job folders as it runs; it is a thread, not a copy.
`archi://projects` lists them.

## Steps
1. Call `archi:fetch_site_data`. Before the first call in a conversation, say that it sends the
   location to GUGiK's public services and to OpenFreeMap (OpenStreetMap map tiles). Show: area and parcel,
   terrain range, number of buildings, roads, parcels and trees, warnings, and the `at_scales` table (model size,
   tiles, terrain relief per scale).
   - `buildings.added`: buildings GUGiK's 3D models lack (they lag years behind), added from the land register
     (`from: egib`) or OpenStreetMap (`osm`). Their heights are estimated from the number of floors or the
     buildings around them; say so. For lane markings fetch `layers=["lanes"]`: lines come from OpenStreetMap lane tags, calculated and marked guessed (no edge lines; turn lanes only 30 m before the junction); say they are not surveyed. For landmarks (stadiums, towers, domes) fetch `layers=["surface"]` and export: buildings the surface model shows far taller than LoD1, or from 300 m² with very uneven roofs, are rebuilt automatically unless their LoD2 roof fits (`landmarks` in the result: reason, shape_source, height_check_m, null for a mesh of the surface model itself); a tree over a small house can still pass for a tower: leave it out by id; `landmarks={"add": [ids], "leave_out": [ids], "shell": [ids]}` adjusts. Approximate: the scan sees only the top, so no facade detail or undersides; guessed buildings it does not show were built after it. CAD export only. With `layers=["orthophoto","lanes"]` lines are read from the photo where its pixels are under 10 cm (zebras and stop lines under 25 cm); tell the user the photo's year and which roads fell back to the calculated lines. Those lines are checked against the county's 1:500 base map and, where one looks like the edge of a vehicle, a roof or a kerb or runs over the others like the arm of a signal mast, against the photos of other years; what fails is left out and listed under `orthophoto.checked.left_out` in `lanes.json`: look there when the user misses a line. Zebras, cycle crossings, stop and give-way lines, lane arrows, hatched areas (layer `MARKING_HATCHING`), the words BUS, STOP, TAXI and DOP, painted speed limits (rings on `MARKING_RED`), bicycles and wheelchairs are read by the traffic regulation's drawings; a crossing only OpenStreetMap has is drawn where the photo cannot see, and listed under `orthophoto.no_zebra` where it shows plain ground. Parking bays, reserved bays and the edges of parking strips are read from the photo as well (layer `MARKING_PARKING`); bays only OpenStreetMap has are drawn `guessed`, and a warning says how many: pass it on. Ground painted as a whole lies under the white lines in layers of its own: red on cycle lanes and cycle crossings (`MARKING_CYCLEWAY`), blue on bays for the disabled (`MARKING_DISABLED_PARKING`). `00-gis/lanes.json` can be corrected by hand (`"edited": true` entries are kept). For a photo on the ground in a CAD export, fetch `layers=["orthophoto"]` (GUGiK's, with its year: tell the user how old it is) and export with `texture=true` (OBJ and 3dm). For roof shapes in a CAD export, fetch with `roofs="lod2"` (large first download; flat where GUGiK has no LoD2).
     A job fetched before this needs `layers=["buildings"]` to get them.
   - Zoning, when `zoning` has it: the local plans over the area (name, resolution, date, link to the text) and
     the general plan, adopted or draft. For the plot, give the zone, its basic profile when `plot_zones` has
     one, and its limits: height, above-ground intensity, site coverage share, biologically active share. A
     draft binds no one yet; say so, and say what a missing or draft general plan means for planning decisions
     (WZ) and local plans: see "Reading the general plan" in [references/site-data.md](references/site-data.md).
   - `local_plans_drawn` with no `local_plans`: plans reach the area and show on the map's local plan page, but
     the commune's service gives no names (Warsaw does this). Say so; their names are on the city's own map site.
   - "As big as fits": offer `scale_fit.largest_scale_one_tile` and its standard scale.
   - A size: the scale is the longer side of `size_m` × 1000 / the size in mm, rounded up.
   - `scale_fit.largest_scale_allowed` is the biggest model build_site will make (at most `max_tiles` tiles).
2. **When the user has a model of their own**, call `archi:place_model_on_site` with the job and the IFC. It
   reads the model's own survey point (`IfcMapConversion`) when there is one; otherwise give `at`
   ([easting, northing] in EPSG:2180) and `rotation`, or let it put the model in the middle of the plot, which
   is a guess and is reported as one. Report, in the user's language: where it landed and whether that was read
   or guessed, how far it stands above the ground around it, the cut and the fill its base would need, how much
   of the footprint lies on the plot, and which existing buildings it covers.
   - A building it covers is almost always the one being replaced, and it is still in the site data: offer to
     delete it from `00-gis/buildings.json` before exporting.
   - **GATE P.** The user confirms the placement (point, rotation, height) before any export. Say plainly when
     the point or the height was a guess.
   - The placed model goes into the CAD and presentation files on its own layer, with the ground under it flat
     at the building's base. It is not in the printed site model; to print the building, use
     printing-architectural-models on the building itself.
3. **Entourage, when the user asks for it** (trees of their own, cars, people, benches): `archi:place_assets`
   with the job, the asset id from the `archi://assets` resource and `at` ([[easting, northing], ...] in
   EPSG:2180), `rotation` in degrees anticlockwise. Each copy stands on the ground; copies are lines in
   `00-gis/assets.json`, which you may edit or delete by hand, and the exports instance them on one `ASSETS`
   layer. Not in `site.ifc`. A printed model does include them when the library measured the asset watertight
   and in one piece and it is big enough at that scale; `build_site` reports the ones it left out and why.
   - The library is empty until the user puts something in it: `archi:add_asset` with a mesh file in the Archi
     folder (obj, stl, ply, glb, gltf, off, 3mf), a category and, when the file is not in metres, `units`, and
     `up: "y"` for a glTF or an asset pack. Archi ships no assets. Ask for the licence and record it; say so
     when it is missing, because the architect may publish a render of it.
   - The trees that came with the site data are already there from the fetch. Assets are for what open data
     does not have.


## Site maps
When the user wants a map rather than a model, or both, call `archi:make_site_map` after step 1 (no
build needed). It writes a PDF named after the sheet, such as `site-map-A3-1-2000.pdf` (true to scale when
printed at 100 %), and one PNG preview per page into the job's `map/` folder. Each paper and scale gets its own
files, so earlier sheets stay; no need to copy them aside:
- `plan`: terrain shading and contours, every parcel with its number, carriageways with their kerbs, sidewalks,
  paths and railways, buildings, trees (crowns and trunks), greenery in three levels (woods, shrubs hatched,
  lawns), water, the plot in red; lines in drawing weights (plot 0.50, buildings and railways 0.35, kerbs 0.25,
  sidewalks, trees and index contours 0.18, parcels and contours 0.13 mm);
- `zoning`: one page per plan kind over the area (local plans, general plan or its draft), in the plans' colours.

For a light concept or diagram look for a board or a presentation ("styl schematu", "jak diagram", "koncepcja"),
pass `style: "diagram"`: muted olive greens and greys, solid tree crowns, thin light lines, no shading, contours or
hatch. It writes `site-map-<paper>-1-<scale>-diagram.pdf`, so the plan style drawn before stays.

Look at every preview before describing it. The scale is the largest standard one that fits the sheet (`paper`,
default A3); a scale the user asks for that doesn't fit shows the part around the plot (`cropped`). Say the map is
an overview from open data, not a map for design purposes (mapa do celów projektowych).

## The usual result: files for design software
Call `archi:export_site_model` after step 1 (no build needed) — this is what most requests want.
It writes `site.ifc`, `site.dxf`, `site-plan.dxf`, `site.obj`, `terrain-points.csv` and `site.glb` by default;
`formats=["3dm"]` adds the Rhino file. **`site.glb`** is the one for Blender, Twinmotion, Enscape, Unreal and web
viewers: one object per layer, Y up as those programs expect, and with `texture=true` the orthophoto baked into
the file itself, so nothing has to travel beside it. A model placed in step 2 is on its own layer
(`PROJECT_BUILDING`), with the ground under it flat at its base; it is left out of `site.ifc`, because the
architect already has the building and it is the site that goes into their model. Unlike the print model, nothing is stylised: real heights, no raised green or sunken streets,
trees at their scanned size. It writes the job's `cad/` folder at real size in metres, local origin at the area
centre in EPSG:2180, true heights. Bridges: each comes with parts on layers of their own (deck, sidewalks, railings, piers, abutments, and by type
pylons, cables, arch or truss members). Open data does not give the structure type, so every bridge starts as a
beam, and the result's `bridges_file` (00-gis/bridges.json) lists its parameters with the guessed ones under
`guessed`. When the user names a bridge or says it is cable-stayed, an arch, a truss or suspension, or gives a
pylon's position, edit that bridge's entry (type; `pylons`: `s_m` along the bridge, `height_m` above the deck,
`shape` A, H or I; `rise_m`; `sidewalk_m`; `railing_m`; `name`) and export again; take the values from what the
user tells you or from photos or the orthophoto the user shows you. Never fetch, screenshot or analyse Google
Maps, Street View or Google 3D imagery, for any purpose: its terms forbid it. Remove a name from `guessed` once it
is confirmed. The print model keeps a plain deck and says what it leaves out.
For an area fetched as a grid of jobs, pass every job as `job_ids`: they are joined into a new job (its id re-exports it) with each building, tree and parcel once and bridges across seams as one deck. Check `issues` for resampled or coarser terrain (ARCHI_MAX_TERRAIN_POINTS).
When the user models in their own coordinates, pass them, never guessed:
`crs` (their grid: EPSG:2180, or PUWG 2000 zone 5-8 as EPSG:2176-2179; Warsaw is zone 7, EPSG:2178), `origin`
(their model's 0,0 as [easting, northing] in that grid, e.g. the survey point), `zero_height` (the true height
of their 0.00, PL-KRON86-NH) and `clip` (their frame as [[easting, northing], ...] in that grid; it may be turned
against the area). PUWG 2000 eastings start with the zone number (7 500 000 in zone 7); Polish surveys call the
northing X and the easting Y: pass [Y, X]. Only the part of the frame inside the fetched area is written; the
result's `clip_past_area` says when the frame reaches past it: offer a bigger fetch.
- `site.ifc`: terrain with carriageways, track beds, paved areas (cycleways, car parks, squares, footpaths,
  sidewalks), water, pitches and greenery as separate surfaces, bridge decks, buildings as extrusions (those on
  the plot apart), trees (scanned crown, estimated trunk), plot, parcels, parcel numbers and spot heights;
  georeferenced (in `crs`). Every element is on a layer (Archicad imports them as its layers) and has an
  ObjectType: Revit doesn't read IFC layers, it sorts by IFC class, and ObjectType tells the surfaces apart in
  its filters. Revit: Link IFC. Archicad: Open or Merge.
- `site.dxf`: the same in 3D on the same layers (polyface meshes, folds of the terrain shown, the triangles'
  diagonals hidden), with the plot, parcels and study area as 3D polylines.
- `site-plan.dxf`: a 2D site plan for drawing on: plot, buildings (on the plot apart), railways, kerbs, sidewalk
  edges, squares, footpaths, cycleways, car parks, water and waterways, trees (crown and trunk circles), greenery
  outlines with shrubs hatched, contours, slopes, spot heights, parcels and their numbers, the study area, each on
  its own layer with its line weight. Areas are closed outlines. Straight edges stay single straight lines. Use
  it for setbacks: some programs skip IFC annotations.
- `site.obj`: Blender, Rhino, SketchUp, FreeCAD (z up).
- Assets placed in step 3 are on the `ASSETS` layer of the OBJ, the glb, the 3dm and site.dxf, each copy a
  group named `<category>-<asset>-<n>`, so the architect can switch the lot off or swap them in their own
  program.
- `site.3dm` (only when asked for in `formats`): Rhino 8, a parent layer named after the job with the same layer names as the DXF, buildings as closed extrusions (a few as closed meshes: `rhino_mesh_buildings`), user strings with id, source and height. Needs the rhino3dm package; where it is missing the call says so and the other formats still work. Buildings with a guessed height are on their own layer (`BUILDINGS_ESTIMATED_HEIGHT` / `BUDYNKI_WYSOKOSC_SZACOWANA`) in every 3D file.
- `terrain-points.csv`: x, y, z points for terrain tools that build from survey points (Revit Toposolid).
Tell the user the grid, origin and zero height from the result (`crs`, `origin`, `zero_height`), and that
`README.txt` in the folder repeats them. The result's
`layers` lists the layers that have something on them (`model` for the IFC, site.dxf and OBJ; `plan` for
site-plan.dxf, with weights in mm); only those are written. Layer names follow the language setting (Polish:
TEREN, JEZDNIE, CHODNIKI, PLACE, DROGI_ROWEROWE, PARKINGI, BUDYNKI_NA_DZIALCE, RZEDNE, ZIELEN_WYSOKA, ...).
Car parks are only those BDOT10k draws (the bigger ones). Slopes come with the terrain and car parks with the
roads: for a job fetched before they existed, refetch `layers=["terrain", "roads"]` if the user wants them.

### A printed model of the site

Only when the user wants a physical model. Otherwise stop after the export or the map above.

1. **GATE 1.** The user picks the scale. The terrain stays `flat` unless they ask for a relief; mention once
   that it can be layered (`contour`) or real (`exact`), with the relief at that scale from `at_scales`. Point out:
   - more than one tile means gluing tiles together (no alignment pins yet);
   - with a relief asked for, under 2 mm reads as flat: suggest `vertical_exaggeration` 1.5-2;
   - buildings taller than the bed (`bed_mm` of the printer profile) cannot print at that scale.
2. Call `archi:build_site` with the chosen options and the printer profile marked `"default": true`
   in resource `archi://printers` (the user's printer), unless the user names another.
3. Call `archi:render_preview` with views `["axo", "top"]` (add `"section"` for steep terrain), and
   `archi:check_printability`. Look at every image before describing it.
   - Thin spots of a few mm² at sharp building corners or along tile seams are typical for site models; say where
     they are and let the user decide.
   - Gaps narrower than the printer can print are filled automatically; the build reports how much.
   - Bridges and viaducts: the build reports the decks and the piers it placed. Say the piers are Archi's, for
     printing, not the real supports. If it reports placeholders (bridges with both ends outside the area), say
     their height is estimated; a bigger area gives them their real ends. A user who wants the bare ground (a
     terrain study) gets it with `bridges=false`.
   - The print model is stylised to read well, like a model maker's city model: green areas 0.4 mm up,
     sidewalks 0.2 mm and carriageways 0.6 mm down, trees as clusters of balls on a trunk at least the target
     wall thick (so the slicer never drops it). Say so when the user compares it with their design model; the
     real dimensions are in export_site_model. Trees left out (no room for a crown wider than the trunk, or in a
     carriageway) are reported. `trees=false` or `greenery=false` turn them off.
4. **GATE 2.** If the user only wanted to look, stop here: the previews are the result. To print, ask for approval.
5. Call `archi:export_job`. It writes one 3MF per plate in the job's `02-prep/` folder. Slicing and
   printing follow printing-architectural-models (Creality Print by hand until the slicer server exists).

## Areas bigger than one fetch
One fetch covers at most 1500 m a side, and one build at most `scale_fit.max_tiles` tiles (the user can raise
`ARCHI_MAX_SIDE_M` and `ARCHI_MAX_TILES`). For more, fetch a grid of jobs whose `bbox` edges meet, then build every
job with the same scale, printer, terrain, `contour_interval_m` and `base_mm`, and `datum_h` set to the lowest
`terrain.min_h` of all the jobs. Then the base, the ground and the contour steps meet flush from job to job.
Without `datum_h` each job counts heights from its own lowest point, and neighbours don't line up.

## Rules
- Never fetch without a location the user gave or confirmed.
- This skill can be newer than the running tools: the app loads a plugin update into its tool server only on
  restart. If `make_site_map` is missing, or `fetch_site_data` returns no `parcels` and no `zoning` keys, say the
  app still runs the previous Archi and offer a restart (the `/archi:update` command does it) before promising
  maps, parcels or zoning.
- Reuse the job: `build_site` and `make_site_map` run offline from `00-gis/` and are cheap to repeat with other
  options. To refresh one layer, call `fetch_site_data` again with the same location and `layers=["roads"]` (for
  example). Jobs fetched before parcels and zoning existed need `layers=["roads", "parcels", "landcover",
  "zoning"]` for streets and maps; jobs fetched before trees and greenery need `layers=["roads", "greenery",
  "trees"]` (the build says so). If build_site, make_site_map or export_site_model warns that the terrain came
  from an older Archi (blocky steps), refetch it with `layers=["terrain"]` before building again.
- Never start a print without an explicit yes in this conversation.
- Data, accuracy and limits: [references/site-data.md](references/site-data.md).
- In apps that show MCP Apps (Claude desktop, claude.ai), the results of build_site, check_printability,
  render_preview, make_site_map and export_job also open the Archi viewer for the user: the model in 3D, coloured
  by thickness after a check, the previews, the map pages and the plates on their beds. In the Claude desktop app
  its file buttons only offer the path to copy. You can't see whether it showed, so still report in words, but
  don't send the same images again as files.

## Final report
Area and parcel, scale and terrain preset, parts and plates with paths, printability per part, what was trimmed or
filled, data sources (`archi://jobs/<job_id>/report` lists them with dates and licences).
