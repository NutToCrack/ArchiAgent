# Archi

[Polski](README.pl.md)

Archi is an architect's helper inside Claude. Its main job is **the surroundings of a project**: it builds the
terrain, buildings, streets, greenery, parcels and zoning of a place in Poland from open data, as CAD for the
architect's own software, as a map to scale, or as a printable model. It also takes an Archicad or Revit export
to printable parts. One conversation drives each chain, and a person approves every step that can't be undone.
It runs on a Claude Pro plan through local MCP servers, so no API key is needed.

Where it is going, and in what order, is in [the remodel plan](docs/remodel-plan.md): context first, then
geometry from drawings, sketches and photos, then printing on any printer rather than only Creality.

## Status

| Part | State |
|---|---|
| Skill `building-site-context` | Prototype |
| Skill `printing-architectural-models` | Done |
| Command `/archi:update` | Windows: updates, says what is new and restarts the desktop app. macOS and Linux: updates, and you restart Claude yourself |
| MCP server `archi`: 7 site tools, 6 building tools, 2 project tools, 6 resources | Building tools tested on generated IFC models; site tools tested on synthetic data, two Warsaw sites and one in Marki |
| MCP server `archi-image`: drawings to a building model | Works on vector drawings (DXF, CAD PDF) and tested on generated plans; the raster route needs the `scans` extra and is unverified on real scans |
| Skill `modelling-from-drawings` | Prototype |
| Archi viewer (results in the chat) | Shows in the Claude desktop app; since 0.5.1 it needs no calls back to the server, tested against a mock host that refuses them as the app does |
| Projects (`/archi:project`) | Works: a project ties a site, a model and a print together, with a glance page the settings app opens |
| Asset library | Works: your own meshes at real size, instanced on a site. Archi ships no assets |
| Printer profiles | 12 built in: 9 filament, 3 resin. Bed sizes from the makers' figures, none calibrated; add your own in the settings app |
| MCP server `archi-slicer`: slices in your slicer, prepares resin parts | Five slicers driven headless; verified here with the Cura engine (Creality Slicer 4.8.2). Archi writes no print profile: PrusaSlicer and Cura need yours |
| MCP server `archi-printer`: sends the job to your machine | Drives Moonraker, PrusaLink and OctoPrint. Tested against a stand-in that answers each documented API, never against a real printer; Bambu over LAN is not supported |
| Print pack for a bureau (`make_print_pack`) | Works: parts, plates, previews and an order sheet in one zip |
| MCP server `archi-compliance`: the building against the regulations | Site and plan-limit rules for WT 2026 and WT 2002, every rule shipped unverified and so only able to warn; tested on generated models and a synthetic site, not on a real permit project |
| Post-print feedback loop | Not built |

Not verified yet: the site data against Geoportal for a real parcel, real Archicad 30 and Revit 2027 exports
(the tests use generated IFC4 models), a real print (the minimum wall and gap values are uncalibrated
defaults), and a `.mcpb` build for Claude chat.

Poland, and Lombardy in Italy ([what differs there](#lombardy)). Other places are
[deferred, not refused](docs/remodel-plan.md#r2-beyond-poland): a site there is turned down with a reason rather
than served badly.

## Lombardy

The same four tools work for a place anywhere in Lombardy. Give an address with `region: "lombardy"`, a point as
latitude and longitude, or a box in EPSG:7791.

| Layer | Source |
|---|---|
| Buildings, with surveyed heights | Regione Lombardia's topographic database (DBGT); OpenStreetMap for newer ones, heights estimated |
| Carriageways, pavements, green areas, woods, single trees, slopes | DBGT; tree size is assumed |
| Road centre lines, water, land cover | OpenStreetMap |
| Terrain | the region's 5 m elevation model |
| Parcels | Agenzia delle Entrate cadastre (no search by parcel number, no land use) |
| Zoning | the region's table of municipal plan (PGT) zones; zone names, no numeric limits |
| Orthophoto | AGEA 2021, 20 cm |

Files come out in EPSG:7791 with Italian national heights. The database is downloaded once per comune: a town in
seconds, Milan as 600 MB (1.4 GB unpacked) in a few minutes. Lane lines and zebra crossings (`layers: ["lanes"]`) are calculated from OpenStreetMap; with
the orthophoto as well, zebras and stop lines are traced on the photo. Not available there: roof shapes,
landmarks, and the building-regulation checks, which are Polish law.

**Licences** (checked 29 Dec 2026). The region's terrain, database and zoning are
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), as is the cadastre: you may use them commercially if you
name Regione Lombardia or the Agenzia delle Entrate, link the licence and say the data was reworked. Roads and water
are © OpenStreetMap contributors (ODbL). **The orthophoto is not open data:** the region lists it as copyright, so do
not publish it, or a model textured with it, without permission.

## Site context (prototype)

Ask Claude for the surroundings of a plot, an address or an area in Poland — to model on, to draw on, or to
print. Four tools do the work:

- `fetch_site_data` downloads into the job's `00-gis/` folder:
  - terrain heights from GUGiK's 1 m elevation model;
  - buildings with laser-scanned heights (GUGiK LoD1, BDOT10k footprints), and the newer buildings LoD1 lacks
    from the land register (EGiB) or OpenStreetMap, with heights taken from OpenStreetMap's `render_height` where it covers the building, else estimated from their floors (guessed heights over 5000 m² are flagged);
  - with `roofs: "lod2"`, GUGiK's LoD2 roof shapes for the buildings that have them (about 63% of Poland; a county package can be over 100 MB, cached): the CAD export builds them as closed solids with the gables, the print model keeps flat roofs;
  - with `layers: ["orthophoto"]` (off by default), GUGiK's orthophoto of the area: the newest photo of 10 cm or finer (5 cm in most towns), or the newest of any pixel size where there is none that fine from the last years, with the year it was taken; `export_site_model` with `texture: true` lays it on the terrain and the road surfaces in the OBJ and the 3dm (`orthophoto.jpg` beside them, never Google imagery);
  - with `layers: ["lanes"]` (off by default), lane lines and zebra crossings from OpenStreetMap's lane tags (Overpass API) into `00-gis/lanes.json`: each carriageway split evenly by its lane count, dashed between lanes of one direction, continuous between directions, turn lanes only before the junction, every line marked `guessed`. They go to the CAD files as painted surfaces 2 cm above the road, a layer for each kind (`MARKING_LINE_CONTINUOUS`, `MARKING_LINE_BROKEN`, `MARKING_STOP_LINE`, `MARKING_CROSSING`, `MARKING_SYMBOL`, `MARKING_HATCHING`, `MARKING_PARKING`, `MARKING_RED`, `MARKING_CYCLEWAY`, `MARKING_DISABLED_PARKING`) and, at 1:500 and larger, to the site map as thin white lines; the print model leaves them out. Fetched together with the orthophoto (`layers: ["orthophoto", "lanes"]`), the photo corrects them: with pixels under 10 cm the paint is detected along each carriageway (dashed or continuous, within about 0.1 m), at 10-25 cm only zebra crossings and stop lines; a line seen takes the photo's position and type (`source: orthophoto`), a double line is drawn as its two lines, what trees, shadows or tall facades hide stays the calculated line (`guessed`), and a road less than 60% visible keeps the calculated lines. The lines read from the photo are then checked: what lies on a kerb or off the carriageway of the county's 1:500 base map (BDOT500, where the county has one) is left out, and so is what looks like the edge of something (a tram, a car, a roof, a kerb: the ground differs from one side to the other) both on this photo and on those of up to three other years. What is left out is listed in `lanes.json` with the reason. Zebras, cycle crossings, stop and give-way lines, lane arrows, hatched areas, the words BUS, STOP, TAXI and DOP, speed limits painted on the road, and the bicycle and wheelchair symbols are read by the traffic regulation's own drawings and drawn as they are painted, stripe by stripe and block by block; a crossing OpenStreetMap has where the photo shows plain ground is left out. Without an answer from Overpass the lines are the painted ones alone. Parking is read from the photo too: rows of bays, reserved bays and the dashed edges of parking strips, with OpenStreetMap's car parks as a guide; the bays it maps one by one are drawn as `guessed` where the photo shows no paint. So is ground painted as a whole: red on cycle lanes and on the crossings of cycle ways, blue on the bays for the disabled, with their wheelchairs; it lies under the white paint, in layers of its own, and is filled on the site map at 1:500 and larger. The photo's year is reported. Edit `lanes.json` freely: entries with `"edited": true` survive a new fetch;
  - with `layers: ["surface"]` (off by default), GUGiK's surface model (NMPT, 0.5 m cells in cities, 1 m elsewhere, the same PL-KRON86-NH heights as the terrain) for landmarks: `export_site_model` then rebuilds buildings whose surface-model top stands 10 m over their LoD1 top (or, from 300 m², whose roof heights spread 8 m, unless their LoD2 roof fits the scan; or that you name in `landmarks.add`) as stepped blocks or a meshed height surface, with spires and masts as cones and open space (a stadium's pitch) left void, on their own layer `LANDMARKS` / `OBIEKTY_CHARAKTERYSTYCZNE`; it reports how far stepped blocks and LoD2 roofs lie from the scan, and lists guessed buildings the scan does not show (built after it). CAD export only; the print model keeps flat roofs, and no point cloud is used yet;
  - roads and paths from OpenStreetMap, with widths measured in BDOT10k where a carriageway matches;
  - the plot outline (ULDK), and every parcel around it with its number and land use (GUGiK land register);
  - greenery in three levels: woods, shrubs and lawns (BDOT10k and OpenStreetMap), and water (OpenStreetMap);
  - trees from GUGiK's 3D tree models: position, height and laser-scanned crown of every tree;
  - the street from facade to facade and squares (BDOT10k), for sidewalks where the land register gives no land
    use;
  - zoning: local plans (MPZP) and the general plan, adopted or in preparation (GUGiK services), with the
    plot's zone and limits (height, above-ground intensity, site coverage, biologically active share) where the
    general plan gives them.

  It's the only Archi tool that goes online, and it sends only the area being modelled. County packages and
  map tiles are cached in `<jobs folder>/_cache/`.
- `build_site` turns that into a printable model at any scale from 1:100 to 1:5000, in up to 36 tiles by default
  (`fetch_site_data` reports the largest scale that fits one tile), on a flat plinth by default, or with the
  relief when asked: `contour` (layered), `minimal` or `exact` (the real surface):
  - stylised like a model maker's city model, so it reads: green areas 0.4 mm up, plots at 0, sidewalks 0.2 mm
    and carriageways 0.6 mm down, with rounded kerb corners; unpaved paths 0.2 mm at 1:1000 and larger
    (`roads`: `streets`, `engraved`, `raised` or `none`; `greenery`);
  - trees as clusters of balls on a trunk at least the target wall thick (1.2 mm), at their scanned height,
    printable without supports (`trees`, on by default);
  - the plot boundary is a 1 mm groove;
  - bridges and viaducts stand over the roads and railways they cross (`bridges`, on by default);
  - the model sits on a base;
  - it's split into tiles when bigger than the bed.

  It writes normal part files, so `render_preview`, `check_printability` and `export_job` work on it unchanged.

- `export_site_model` writes the site at real size in metres, for design software, into the job's `cad/`
  folder. Unlike the print model nothing is stylised: real heights, no raised green or sunken streets, trees at
  their scanned size. The local origin is at the area centre, in EPSG:2180 with true heights. To fit your own
  model, give its grid (EPSG:2180, or PUWG 2000 zones 5-8 as EPSG:2176-2179), its origin, the true height of its
  zero and its frame as a clip outline, which may be turned against the area: every vertex is converted into that
  grid, and everything is cut along the frame. The grid, the origin and the zero height are stored in the IFC and
  in `README.txt`. Terrain is smoothed by 0.7 m to remove the height service's 0.1 m rounding. Carriageways,
  sidewalks and greenery are cut out of it along their outlines as surfaces of their own, so their edges are
  smooth lines, not steps of the 1 m grid, and a straight kerb is one straight edge. Each cell of the terrain is split
  along the diagonal whose corners are closer in height, so a bank at an angle to the grid has no sawtooth. Each
  body of water is flat, at the 10th percentile of the ground inside its outline, and its outline is a hard edge
  with the bank's real height just outside (a stream falling more than 5 m inside one outline is left as the
  model has it). Buildings are extrusions;
  trees have their scanned crown on an estimated trunk. Bridges come with their parts as solids on layers of
  their own: deck, sidewalks, railings, piers, abutments and, by type, pylons, cables, arch ribs or truss members
  (beam, arch, truss, cable-stayed, suspension). Open data does not give a bridge's structure, so each starts as a
  beam with the usual sidewalks and railings, every guess marked, and `00-gis/bridges.json` holds its parameters:
  correct them there (the type, the pylons' positions and heights) after looking at the orthophoto or photos, and
  the next export uses them; a new fetch keeps the file. The print model keeps the plain deck and says which
  bridges' pylons and cables it leaves out. Archi does not use Google imagery, and Claude does not fetch or analyse
  it for Archi. It writes:

  | File | Contents | Opens in |
  |---|---|---|
  | `site.ifc` | Georeferenced terrain, carriageways, track beds, paved areas, water, greenery, bridge decks, buildings, trees, plot, parcels and spot heights, each on its layer | Revit, Archicad, FreeCAD, Bonsai |
  | `site.dxf` | The same in 3D on the same layers, with the plot, parcels and study area as 3D polylines | Revit, Archicad, AutoCAD |
  | `site-plan.dxf` | 2D site plan with drawing line weights (below) | Archicad, Revit, AutoCAD |
  | `site.obj` | Grouped meshes | Blender, Rhino, SketchUp |
  | `terrain-points.csv` | Terrain points | Revit Toposolid from points |
  | `site.3dm` | Only when asked for (`formats`): Rhino layers with the colours of the map, buildings as closed extrusions (courtyards as inner profiles), meshes for the ground, decks and trees, polylines for parcels and the crop frame, user strings with id, source and height (and whether it is guessed) | Rhino 8 |

  Every kind of element is on its own layer, with the same name in every file: presentation layers in the IFC
  (Archicad imports them as its layers), DXF layers, OBJ groups. Revit doesn't read IFC layers; it sorts by IFC
  class, and each element's ObjectType (`Carriageway`, `Sidewalk`, `Lawns`, `Tree`, `ExistingOnPlot`, …) tells
  them apart. Only layers with something on them are written. The layers, with their weights on the site plan
  (the map uses the same weights for what it draws):

  | Group | Layers (English / Polish) | Weight |
  |---|---|---|
  | Terrain | `TERRAIN` / `TEREN`; contours `CONTOURS_INDEX` / `WARSTWICE_GLOWNE` (0.18), `CONTOURS` / `WARSTWICE`; spot heights at the plot's corners and on a grid over it `SPOT_HEIGHTS` / `RZEDNE`; slopes and earthworks from BDOT10k `SLOPES` / `SKARPY` | 0.13 mm |
  | Traffic | carriageways `ROADS` / `JEZDNIE` (edges on `KERBS` / `KRAWEZNIKI`, 0.25); railways `RAILWAYS` / `TORY` (0.35); bridges `BRIDGES` / `MOSTY` (0.25); unpaved paths `PATHS` / `SCIEZKI` (dashed, 0.13) | |
  | Paved areas | `SIDEWALKS` / `CHODNIKI` (edges on `SIDEWALK_EDGES` / `KRAWEDZIE_CHODNIKOW`, 0.18); squares and pedestrian areas `SQUARES` / `PLACE` (0.18); footpaths away from the street `FOOTPATHS` / `CIAGI_PIESZE`; cycleways `CYCLEWAYS` / `DROGI_ROWEROWE`; car parks `PARKING` / `PARKINGI` | 0.13 mm |
  | Greenery | trees `TREES` / `ZIELEN_WYSOKA` (0.18); woods `WOODS` / `LASY` (0.18); shrubs, hatched, `GREEN_MEDIUM` / `ZIELEN_SREDNIA`; lawns `GREEN_LOW` / `ZIELEN_NISKA`; pitches and playgrounds `RECREATION` / `TERENY_REKREACYJNE` | 0.13 mm |
  | Water | `WATER` / `WODY` (0.18); streams and ditches `WATERWAYS` / `CIEKI` | 0.13 mm |
  | Buildings | `BUILDINGS` / `BUDYNKI`; with a guessed height `BUILDINGS_ESTIMATED_HEIGHT` / `BUDYNKI_WYSOKOSC_SZACOWANA` (in the 3D files); on the plot `PLOT_BUILDINGS` / `BUDYNKI_NA_DZIALCE` | 0.35 mm |
  | Boundaries | plot `PLOT` / `DZIALKA_PROJEKTOWANA` (0.50); parcels `PARCELS` / `DZIALKI`; numbers `PARCEL_NUMBERS` / `NUMERY_DZIALEK`; the fetched area `STUDY_AREA` / `OBSZAR_OPRACOWANIA` (dashed) | 0.13 mm |

  Car parks are only those BDOT10k draws (the bigger ones); slopes come from BDOT10k at 1:10 000. Footpaths,
  cycleways and squares come from OpenStreetMap's path classes, and only the paved ones are areas.

- `make_site_map` draws the site as a map to scale, offline, into the job's `map/` folder: one PDF per sheet,
  named after its paper and scale (`site-map-A3-1-1000.pdf`; A4 to A0; printed at 100 % it is true to scale),
  and a PNG preview per page. Drawing another sheet keeps the ones before. The scale is the largest standard
  one at which the area fits the sheet, or the one you ask for.
  - **Site plan:** terrain shading and contours, every parcel with its number, carriageways with kerbs,
    sidewalks, paths and railways, bridges and viaducts, buildings, trees (crowns and trunks), greenery in three
    levels (shrubs hatched) and water, the plot in red, grid crosses in PL-1992, in the line weights above.
  - **Zoning:** one page per plan kind found over the area (local plans, general plan or its draft), in the
    plans' own colours, with parcels and buildings on top. The legend lists the plans with their resolutions,
    the zones present, and the plot's limits.
  - **Diagram style:** `style="diagram"` draws the site plan as a light olive concept map for boards and
    presentations: muted greens and greys, solid tree crowns, buildings outlined 0.25 mm in dark grey, every other
    line 0.13 mm in light grey, and no hill shading, contours or hatch. It goes to its own file
    (`site-map-A3-1-1000-diagram.pdf`), beside the plan.

  It's an overview from open data, not a map for design purposes (mapa do celów projektowych).

How it's built:

- **Terrain, grooves and the plot line:** a fine height raster, filtered with grey-level morphology so nothing is
  thinner than the minimum wall and no groove is narrower than the minimum gap. It's then meshed as a closed
  heightfield, so it's watertight and one piece by construction.
- **Buildings:** vertical prisms, unioned on top. Buildings that touch or nearly touch merge into blocks, with one
  nested prism per roof height inside each block. Free-standing buildings are one prism each, so a dense area of
  1,300 buildings builds in seconds. Roofs are rounded to whole 0.2 mm layers.
- **Roads:** OpenStreetMap lines (read from OpenFreeMap's vector tiles) give carriageways per direction,
  junctions and roundabouts as drawn over aerial photos, and paths, bridges and tunnels. Each carriageway takes
  its measured width from a BDOT10k carriageway running along it within 8 m, or a width for its road class.
  Junction corners get a 4 m kerb radius, and only junctions do, so a dual carriageway keeps its median and a
  slip road the strip beside its road. Road parcels from the land register give the street between plots,
  with its real corner splays. Tunnels, driveways and parking aisles aren't engraved.
- **Sidewalks:** the street within 12 m of a carriageway (road parcels, or BDOT10k's land under roads where the
  register gives no land use, as in Warsaw), less carriageways, railways and green; plus squares and paved
  footpaths. Motorways and expressways get verges, not sidewalks.
- **Greenery and trees:** three levels, each kept out of the ones above: high (woods), medium (shrubs and
  hedges), low (lawns, parks). Trees come from GUGiK's 3D tree models, scanned in 2023. In the print each is a
  cluster of balls (a big one on top, two rings around it) on a cone no steeper than 45°, on a trunk the target
  wall thick, so a slicer can't drop it. A slicer drops a trunk exported from a design model at true scale,
  0.2 mm at 1:1000. A crown shrinks to keep the minimum gap from buildings, seams and neighbours, and a tree with
  no room for one, or in a carriageway, is left out and counted.
- **Bridges and viaducts:** the elevation model is bare ground, so a bridge leaves a gap where its deck was.
  OpenStreetMap's bridges become decks bent between the road heights at their two ends (the abutments). Where a
  road, railway or path passes beneath, the deck rises to clear it by the usual headroom (4.7 m over a road, 6 m
  over a railway, 2.5 m over a path, worked out on the real ground, not the contour steps) and falls from there
  at 5 %. It never climbs from an abutment more steeply than a 10 % ramp (45° on steps), and a footway mapped
  beside the road on the same bridge stays level with it. Over a river, lake or canal it also rises to a crest:
  the water's level (the ground at its edge) plus 2.5 m and 4 cm for each metre of water crossed, at most 12 m over
  a river, 5 m over a canal or lake and 3 m over other water; a stream or ditch drawn as a line gets 2.5 or 1 m.
  A railway deck is level within 2 % instead of following the ground at its ends. In the CAD export a deck takes
  its top from GUGiK's surface model (NMPT), sampled along the bridge at fetch time, where that covers the deck and
  is plausible; the rules above are the fallback. A bridge whose ends both lie outside the area is a
  flat placeholder as high as the ways beneath it need, and the build says so. A deck is about 1.5 m deep at
  real size, and never thinner than 1 mm or the minimum wall. Under each end that meets the ground stands an
  abutment: a solid from the ground up to the deck's underside, its sides under the deck's own edges (in the CAD
  export on a layer of its own, `ABUTMENTS`). Where the opening under a deck gets too low to
  print, near an abutment, a solid fills it. A deck that lies on the ground, such as an embankment the
  elevation model keeps, stays an ordinary road. Piers stand where a span
  would be longer than 40 mm, moved off the roads and railways beneath, and wherever a tile seam or the model's
  edge cuts a deck in the air, so every tile prints as one piece. The piers are Archi's, not the real
  supports.
- **Tile seams:** placed before anything is built. A building that crosses a seam by less than a wall is
  trimmed back from it. Where a wall crosses a seam at an angle, the building ends square to the seam instead
  of in a thin wedge. The terrain gets the same rule along each tile's edges, after the other filters so none
  can undo it. A cut doesn't leave a strip too thin to print.

Known limits:

- LoD1 has one flat roof per building.
- Buildings LoD1 lacks get estimated heights: 3 m a floor plus 1.5 m for the roof, or the buildings around them
  where the register withholds the floors (Kraków does).
- Tiles have no alignment pins.
- A tile seam across a bridge over a road puts the piers that hold the cut ends on that road.
- Bridge heights are measured only in the CAD export, from the surface model, and only for jobs fetched with
  this version (`deck_heights.json`); elsewhere a deck rises to the standard headroom over what it crosses, so a
  bridge with less headroom in reality comes out higher, and a placeholder is flat.
- Lanes aren't marked: OpenFreeMap's tiles carry no lane counts, so a carriageway is one surface of its width.
- In dense areas a few tiles can keep 2–4 mm² of surface just under the minimum wall near a seam, enough
  for `check_printability` to mark them red. The other tiles stay under its 2 mm² limit.
- Poland and Lombardy only, 20–1500 m per side by default. A bigger area goes in a grid of jobs, each built with the same
  `datum_h`, scale, terrain, `contour_interval_m` and base, so the ground and the contour steps meet flush.
  Each job is downloaded and smoothed on its own, though, so the ground along a job's edge can differ from its
  neighbour's by a fraction of a millimetre.
- Some counties, Warsaw among them, publish no land use, so the street there comes from BDOT10k's land under
  roads, which is less exact than parcels, and the fetch says so.
- Tree trunks are estimated from the height (the scan gives crowns). Trees planted after the 2023 scan are
  missing.
- The DXF files are written by Archi (AutoCAD 2000 format) and checked in LibreOffice and Blender, not yet in
  Archicad, Revit or AutoCAD.
- Zoning comes as images: neither service offers the zones as vectors. Zone names and limits come from the
  general plan service; for local plans, Archi gives each plan's name, resolution and links, and the zone symbols
  are the ones printed on the plan drawing.
- Road data © OpenStreetMap contributors (ODbL); map tiles by OpenFreeMap, © OpenMapTiles. Tree models ©
  GUGiK (CC BY 4.0). The site plan credits them.

Details are in [site-data.md](skills/building-site-context/references/site-data.md).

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
7. Run `claude mcp list` and check that `plugin:archi:archi` shows Connected. The first start
   downloads Python packages and can take a minute or two. If uvx isn't found because uv was just
   installed, say so; the restart in step 8 fixes it.
8. Tell me to restart Claude Code so the plugin loads, and to start Archi work after the restart: until then
   this chat runs the previous version. Give me one example request to try.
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
4. Run `/mcp` and check that `plugin:archi:archi` shows as connected. The first start downloads the
   Python packages, about a minute.

To try the plugin without installing it, start Claude Code with it loaded from this folder for one session:
`claude --plugin-dir <path to this repo>`. It runs the current code: uv rebuilds the server whenever a source
file changes.

### Update

Type `/archi:update` in Claude Code, or ask Claude to update Archi. Claude updates the plugin from GitHub and
tells you what the new version brings. A session keeps the version it started with, so Claude then restarts:
- in the desktop app on Windows, Claude closes the app and opens it again; send a message afterwards to carry on;
- in VS Code or the terminal, Claude asks you to start a new conversation or restart Claude Code.

**Automatic.** At the start of a session Archi checks for a newer version, at most once a day, and installs it in
the background; the next session tells you once that it is ready and loads it when Claude starts again. It never
restarts Claude by itself. To switch it off, set `ARCHI_AUTO_UPDATE=0`, or create an empty file
`auto-update.off` in `~/.claude/plugins/data/archi-archi-tools/`.

Installs older than 0.8.1 don't have the command yet. Update them once by hand:
`claude plugin marketplace update archi-tools`, then `claude plugin update archi@archi-tools`, then restart
Claude.

[Changelog](CHANGELOG.md) lists what each version adds or changes.

## Settings app (no tokens)

Jobs folder, printer, language and printer address can be set without asking Claude, so changing them costs
no tokens. Run `Archi-settings.cmd` in this folder (needs uv), or `archi-settings` from the server's
environment. It opens a page in your browser, served from your own computer only (127.0.0.1, a one-time
token in the address). You can pick a printer, add your own (name, bed size, nozzle) and change the language.
Choices go to `~/Archi/settings.json`, win over the plugin settings (which stay as the fallback) and apply
from the next tool call, with no restart. Printers you add go to `printers.json` in the jobs folder.

## Use in the Claude desktop app (chat)

Chat doesn't take plugins: it needs the MCP server in the app's config and the skills uploaded separately.

1. Run `servers/archi/.venv/Scripts/python scripts/build_claude_app.py`, adding `--language pl` and
   `--printer <profile id>` if you want them. It writes `dist/claude_desktop_config.json` and one zip per skill
   in `dist/skills/`. The server entry runs this repo's dev venv, so it always uses the current code and needs
   no uv. Jobs go to `jobs/` in the repo.
2. In the app, open Settings > Developer > Edit Config, paste the `mcpServers` entry, save, then quit the app
   completely (from the tray icon too) and start it again.
3. In Settings > Capabilities, turn on code execution (skills need it), then upload both zips under Skills.
   Rerun step 1 and upload again after changing a skill.

The server start from that config is tested; the app's own screens aren't, so menu names may differ.

## Results in the chat

In apps that show MCP Apps (the Claude desktop app, claude.ai), the results of `build_site`, `prepare_model`,
`check_printability`, `render_preview`, `make_site_map` and `export_job` also open the Archi viewer under the
tool call, so you don't need to open the job folder to see them:

- the model in 3D: drag to turn, wheel to zoom, Axo/Top/Front views, spread a building's storeys apart;
- after a check, the same model coloured by thickness (red under the minimum wall, blue for gaps that fuse);
- the preview images, and each map page;
- the plates: each bed with the parts as exported.

What the viewer shows comes with the tool result, in a part Claude never reads (`_meta`), and only for apps
that show MCP Apps, so it uses no tokens and a terminal gets nothing extra. Big models come with fewer triangles
(at most 80,000, under 1 MB); the files keep every one. The Claude desktop app doesn't let the viewer call
Archi back, so its file buttons (Open PDF, Open in slicer, Show in folder) turn into the file's full path with a
copy button; in apps that route those calls they open the file or its folder. The app may ask once before it
shows the viewer.

## Use

1. Export IFC from Archicad or Revit into `<jobs folder>/inbox/`. The skill has export steps for both.
2. Ask Claude, for example: "Prepare my house for printing at 1:200 on the K2, with removable floors." The scale
   can be any from 1:20 to 1:5000, or left to Archi: "as big as fits on my printer" picks the largest scale at
   which every part fits the bed, and "about 30 cm long" picks the scale for that size. Each plan also offers
   the nearest standard scale.
3. Claude stops twice: after the plan (scale and fixes) and after the previews (the prepared parts). Then it
   slices the plates in a slicer you have installed, with your own print profile, and gives you the G-code and
   the slicer's own time and filament estimate. Starting the print on the machine comes with the printer
   server, which doesn't exist yet.

## Tutorial

Paste these prompts into Claude one at a time, in one conversation, to see each part of Archi at work. Part 1
needs only an internet connection; part 2 needs an IFC export of your own. Claude answers in the language you
write in, and [README.pl.md](README.pl.md) has the same prompts in Polish. The results below are what the open
data gave in December 2026; it changes as GUGiK and OpenStreetMap update.

### Part 1: a site in Poland

**1. Fetch a site.**

```text
Fetch site data for Warszawa, Mokotowska 50, a 200 × 200 m area around it.
```

Claude says the location goes to GUGiK and OpenFreeMap, then reports, after about 40 s: plot 173, terrain
108–115 m, 49 buildings, 68 parcels, 62 trees, a table of model sizes per scale, and the zoning. The draft general
plan puts the plot in zone 3959SW. A warning says Warsaw publishes no land use, so its street comes from BDOT10k's
land under roads.

**2. Ask what the plans allow.**

```text
What do the plans allow on this plot? Give the zone, its limits, and whether it binds yet.
```

The answer comes from the fetched data: a mixed-use zone with multi-family housing, height up to 25 m,
above-ground intensity up to 5, site coverage up to 100 %, at least 30 % biologically active. It's a draft, so
it binds no one until the city adopts it.

Claude also says what that means in practice. Until the commune has a general plan in force, a planning decision
(decyzja o warunkach zabudowy) can as a rule be issued only on an application filed before 1 September 2026, and
no new local plan can be adopted. At 100 % coverage, the 30 % biologically active area has to be on green roofs
and terraces, which count at half their area, so they have to cover at least 60 % of the plot.

**3. Draw the site map.**

```text
Draw a site map on A3 with parcel numbers and zoning, and show me the pages.
```

In about 2 s, `make_site_map` writes `map/site-map-A3-1-1000.pdf` in the job folder: a site plan and a page
for the draft general plan. Printed at 100 %, it's true to scale.

**4. Change the sheet.**

```text
Redraw only the site plan at 1:500 on A2.
```

It goes to `site-map-A2-1-500.pdf`, next to the A3 sheet.

**5. Build a model.**

```text
Build a printable site model at 1:1000 with contour terrain, show me the axonometric and top previews, and check printability.
```

One tile, built in a few seconds. Claude looks at the previews and reports the check per part.

**6. See the levels of a model maker's model.** Marki publishes land use, so its road parcels show:

```text
Now fetch parcel 143402_1.0056.6 in Marki, build it at 1:1000 with contour terrain and show me the top preview.
```

`143402_1.0056.6` is the parcel's id in the land register, as on the register extract (wypis) and on Geoportal:
registration unit 143402_1 (Marki), precinct (obręb) 0056, parcel 6. The number alone isn't enough, since many
precincts have a parcel 6; an address works instead of the id.

Green areas stand 0.4 mm up, sidewalks are 0.2 mm down and carriageways 0.6 mm, and the trees stand as clusters
of balls. The model is two tiles. The fetch also finds a local plan from 1997 and draft general plan zone 41SJ. To
compare with carriageways only:

```text
Rebuild it with roads engraved only and show the top preview again.
```

**7. Take the site into Archicad or Revit.**

```text
Export this site for Archicad.
```

`export_site_model` writes `cad/site.ifc`, `site.dxf`, `site-plan.dxf`, `site.obj` and `terrain-points.csv` at
real size in metres, without the print model's cheated levels, every kind of element on its own layer (the
same names in every file). `site-plan.dxf` is the 2D plan in the line weights above. `README.txt` next to them gives the origin offset.
For an area fetched as a grid of jobs, name them all and `export_site_model` joins them into one model in a new job (`job_ids`): each building, tree and parcel once, roads and land cover dissolved, a bridge across a seam as one deck.
If your model has its own coordinates, say so, and the files fit it:

```text
Export it in PUWG 2000 zone 7 with our origin at 7500450, 5788700, zero at 79.33 m, cut to this frame: ...
```

**8. Lay it out for printing.**

```text
Lay the model out on the bed for printing.
```

Claude asks you to approve first. Then `export_job` writes one 3MF per plate in `02-prep/`; open them in
Creality Print to slice and print.

### Part 2: your own building

Export an IFC from Archicad or Revit into `<jobs folder>/inbox/`. If you're not sure how:

```text
How do I export my Archicad model to IFC for Archi?
```

**1. Inspect it.**

```text
Inspect the newest model in my inbox.
```

Claude lists the storeys, the size in metres and the element counts by IFC class.

**2. Plan the print.**

```text
Plan a print as big as fits on my printer, with removable floors.
```

`plan_print` picks the largest scale at which every part fits the bed, and lists the elements too thin to print
with their fix, openings too narrow, and the plates. Claude stops here for your approval.

**3. Approve and prepare.**

```text
Use the nearest standard scale and go ahead.
```

`prepare_model` builds the parts; Claude checks them and shows the axonometric, top, section and exploded
views, then stops again.

**4. Look closer.**

```text
Show me the plan cuts and where the walls are too thin.
```

Each plan cut is a horizontal section at the middle of a part's height, titled with its level in metres, in the
same height system as the model's storey elevations.

**5. Export the plates.**

```text
Approved. Export the plates.
```

`export_job` writes the plate files into `02-prep/`.

**6. Slice them.**

```text
Slice them in my slicer.
```

`find_slicers` says what is installed, `slice_plates` runs it and writes the G-code into `03-slice/` with the
slicer's own print time. PrusaSlicer and the Cura engine need your exported profile, so give its path; Archi
writes none. On a resin printer `prepare_resin` tilts, hollows and drains the parts into `03-resin/` instead,
and lists what to set in Chitubox or Lychee.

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
- **Adding a checked translation:** copy `servers/archi/src/archi/data/i18n/en.json` to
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
    ├── 03-slice/           G-code per plate from your own slicer, and slice.json with its estimates
    ├── 03-resin/           resin printers instead: tilted, hollowed, drained parts and resin.md
    ├── 04-pack/            the pack for a print bureau, zipped beside the job folder
    └── log.jsonl           one line per tool call
```

## Tools in archi

| Tool | What it does | Hints |
|---|---|---|
| `inspect_model` | Finds the newest export; lists storeys, element counts by IFC class, size in metres | read-only |
| `plan_print` | Scales the model (a given scale, the scale for `target_mm`, or with neither the largest that fits the bed), lists elements under the minimum wall and openings under the minimum gap, checks bed fit, counts plates, compares scales | read-only |
| `prepare_model` | Drops classes, thickens thin elements, merges everything into one solid, cuts storeys and the roof into removable parts, adds a base | new files only, idempotent |
| `check_printability` | Closed solid, through-thickness, gaps that will fuse, downward faces, pieces off the bed; pass, warn or fail per part with a thickness map | read-only |
| `render_preview` | Axonometric, top, front, vertical section, exploded storeys, plan cuts | read-only |
| `export_job` | Packs parts onto the bed, one 3MF per plate | new files only |
| `fetch_site_data` | Downloads a site in Poland: terrain, buildings, roads, the plot and every parcel around it, green areas and water, zoning | online, new files only |
| `place_model_on_site` | Puts the architect's own IFC on a fetched site, from the model's survey point, a given point or the middle of the plot; reports the cut, the fill, the share on the plot and the buildings it covers | new files only, the export is never changed |
| `build_site` | Builds a printable site model at 1:100 to 1:5000, in tiles when it's bigger than the bed | new files only |
| `export_site_model` | Writes the site at real size for design software: IFC, DXF, OBJ, terrain points, and `site.glb` for Blender, Twinmotion and Enscape; `3dm` on request | new files only |
| `make_site_map` | Draws the site plan and zoning pages to scale, as a PDF and PNG previews | new files only |
| `open_project` | Opens the project the architect names, or starts one; says where the work stands and the next step | new files only |
| `update_project` | Records the site job, the model, the limits or a note on a project | new files only |
| `add_asset` | Puts a mesh of your own into the asset library at its real size, with where it came from and whether it could be printed | copies the file, never changes it |
| `place_assets` | Puts copies of a library asset on a site, standing on the ground; one line each, instanced by the exports | new files only |
| `make_print_pack` | Packs a prepared job for a print bureau: parts, plates, previews and an order sheet, as a folder and a zip | new files only |

In the `archi-image` server:

| Tool | What it does | Hints |
|---|---|---|
| `read_drawings` | Reads a set of drawings: vectors per sheet, the scale and the evidence for it, which sheet is which kind, and the walls, openings, rooms, stairs and axes on the plans | new files only, the drawings are never changed |
| `build_model` | Builds the building the sheets describe, with the storeys and heights the architect confirmed: IFC with walls as walls, DXF, OBJ, and a report of every guess | new files only |
| `read_sketch` | Turns a freehand sketch into massing blocks, scaled by one length you give; a number written in a block is its storeys | new files only |

In the `archi-slicer` server:

| Tool | What it does | Hints |
|---|---|---|
| `find_slicers` | Finds the slicers installed here that Archi can drive, and says what configuration each one needs | reads only |
| `slice_plates` | Slices a job's plates in your slicer with your profile; reports the slicer's own print time and filament | new files only |
| `prepare_resin` | Tilts, hollows and drains the parts for a resin printer, and lists what to set in Chitubox or Lychee | new files only |

In the `archi-printer` server:

| Tool | What it does | Hints |
|---|---|---|
| `printer_status` | Asks the printer what it is doing and reports its own answer: state, temperatures, progress, the running file | reads only, over the network |
| `upload_job` | Puts the job's G-code on the printer. Starts nothing | sends to your printer |
| `start_print` | Starts an uploaded file. Only after you say yes in the conversation | moves the machine |
| `cancel_print` | Stops the running print; needs `confirm`, because the part is lost | moves the machine |

In the `archi-compliance` server:

| Tool | What it does | Hints |
|---|---|---|
| `check_compliance` | Measures a model, on its site when it is placed, against one edition of the regulations and the plan's limits; each rule is pass, fail or unchecked with the missing fact named, and an unverified rule only warns | new files only, under `05-checks/` |
| `describe_rules` | Lists an edition's rules, by family or one rule in detail, with the paragraph each cites and whether an architect has verified it | reads only |

Resources: `archi://printers` (built-in profiles plus the user's own from `printers.json` in the jobs folder;
the user's printer is marked `"default": true`), `archi://scales` (defaults per scale), `archi://settings`
(language of the files, printer, jobs folder), `archi://jobs/{job_id}/report`, `archi://assets`
(the asset library: id, category, real size in metres, triangles, whether it is printable, where it came
from), `archi://projects` (the architect's projects: name, the site job and model recorded on each, limits,
notes, when it last changed), `archi://slicers` (every slicer Archi knows how to drive and what each family
needs), `archi://printer` (the printer address Archi will talk to, whether a key is set, and which interfaces
it can drive; it touches no network), `archi://rules` (the rule editions the compliance server knows, with how
many rules each has and how many an architect has verified).

Limits, set in the server's environment: `ARCHI_MAX_IFC_MB` (300), `ARCHI_MAX_TRIANGLES` (3,000,000, also the
most building triangles `build_site` joins onto the terrain), `ARCHI_MAX_SECONDS` (900), `ARCHI_MAX_TILES` (36
tiles per site model), `ARCHI_MAX_SIDE_M` (1500 m per side of a fetched area; a bigger one gets a coarser
terrain raster in the model), `ARCHI_MAX_TERRAIN_POINTS` (250,000 terrain points in a CAD export; a bigger grid is written coarser and the result says so), `ARCHI_MAX_PARALLEL` (2 calls at work at once; more wait their turn). Paths outside
`ARCHI_HOME` are refused. Each call runs in its own process, so a long build doesn't hold up the server or
other calls, and a call stops for good: one Claude cancels stops at its next check, and one still busy 10 s past
`ARCHI_MAX_SECONDS` inside a step that can't check (a large 3D union) is ended. A call that runs long sends a
progress update every 15 s, so Claude keeps waiting. `ARCHI_WORKER=thread` runs calls in the server's own process
instead, as before 0.5.2.

## Decisions that differ from the spec

- `export_job` writes one 3MF per plate instead of a single `parts.3mf`. A plain 3MF has no plates, and
  OrcaSlicer's multi-plate project format is undocumented; one file per plate slices in every slicer, which is
  what `archi-slicer` then does.
- `archi-slicer` ships no print profile and writes none. The plan called for pinned per-slicer settings; a
  profile belongs to a machine, a filament and a room, so PrusaSlicer and the Cura engine take the user's own
  and refuse without it.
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
- Roads come from OpenStreetMap (through OpenFreeMap's vector tiles), not BDOT10k alone. The public Overpass
  servers were at capacity on several days and ask automated tools to use something else; the ohsome API now
  needs a key per user. BDOT10k still gives measured widths and street names, and stands in when the tiles
  can't be read.
- Beyond the spec: every parcel around the plot (EGiB), zoning (local and general plans) and `make_site_map`,
  which draws the site plan and zoning maps the plan's glance page (C1) asked for.
- Bridges and viaducts come from OpenStreetMap, over terrain from the elevation model, which is bare ground. The
  spec names only the elevation model for terrain, and without the bridges a road over a motorway ended at a
  gap.
- Settings live in a local app (`archi-settings`), not in chat: it needs no model, so no tokens. It writes
  `~/Archi/settings.json`, which wins over the plugin settings.
- Results show in the chat through an MCP App (the `io.modelcontextprotocol/ui` extension), not A2UI. A2UI
  reaches Claude only through MCP Apps anyway, and there it would need a renderer bundle and the model to write
  the interface as JSON (more output tokens); the viewer is a fixed page the server ships.
- The MCP server is declared in `plugin.json`, not in a root `.mcp.json`. Claude Code would also read a root
  `.mcp.json` as this repo's own project config, where `${CLAUDE_PLUGIN_ROOT}` isn't set and the server fails
  to start. It lists all five servers: `archi`, `archi-image`, `archi-slicer`, `archi-printer` and
  `archi-compliance`.

## Development

```bash
python -m venv servers/archi/.venv
servers/archi/.venv/Scripts/python -m pip install -e servers/archi pytest   # bin/ on macOS
servers/archi/.venv/Scripts/python -m pytest
```

`archi-image` and `archi-slicer` need no venv of their own for the tests: `pytest.ini` puts their source
folders on the path and they use the same libraries as `archi`. The slicing tests drive a stand-in slicer
script, not a real one, so they pass on a machine with no slicer installed. The raster route (ArchiVectorizer and torch) is not installed, so the tests
cover everything but the tracing itself — `pip install -e "servers/archi-image[scans]"` adds it, about 2 GB.

The tests build three IFC4 reference models (a one-storey house, a four-storey building, ten massing blocks)
and a synthetic floor plan drawn to the conventions a plan is drawn to,
run every tool on them, check the acceptance criteria that don't need a printer (all parts pass
`check_printability`, the source checksum is unchanged), talk to the server over stdio, and check the plugin
files against the skill rules. To write the reference models to disk:
`python tests/fixtures/make_models.py reference-models`.

Archi runs on manifold3d 3.5 and 4.x. The calls that differ between them (even-odd cross sections, offsets with
a segment count, compose, simplify, and decompose with voids) go through `archi/mfx.py`, and
`tests/test_manifold_api.py` checks every manifold3d name the code uses against the installed version. Run the
tests on both after changing geometry code, e.g. with `pip install manifold3d==3.5.5` and `==4.0.0`.

`claude plugin validate .` checks the manifests. `tests/evals/trigger-requests.json` holds the 20 trigger
requests for the skill evals.
