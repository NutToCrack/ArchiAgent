# Site data: sources, accuracy, limits

All data is free for any use (Polish open geodata). Sources, fetch dates and licences are saved in the job's
`00-gis/sources.json` and printed in the job report.

| Layer | Source | What it is | Accuracy on the model |
|---|---|---|---|
| Terrain | GUGiK elevation model (NMT), sampled through the point height service, 1000 points per request (it answers no more) | 1 m grid from laser scanning, PL-KRON86-NH heights; bare ground, so bridges and viaducts are missing from it | Decimetres: under 1 mm at 1:500 |
| Buildings | GUGiK 3D buildings, LoD1, per county | BDOT10k footprints with courtyards; one height per building from laser scanning | Footprints good; complex buildings get one flat roof at their highest point. With `roofs="lod2"` on `fetch_site_data`, GUGiK's LoD2 models (same ids, about 63% of Poland, generated automatically from laser scanning, so simplified) give the CAD export real roof shapes; buildings LoD2 lacks, and the print model, keep flat roofs |
| Surface model (optional layer `surface`) | GUGiK NMPT, WCS coverage `DSM_PL-KRON86-NH` (PL-KRON86-NH heights: no conversion from PL-EVRF2007-NH needed; the point-list service does not exist), windows of 250 m, about a minute each | 0.5 m cells in cities, 1 m elsewhere; `00-gis/surface.npz` | The top of everything, trees included. Landmarks: a 5 x 5 grey opening takes out what is thinner than 2.5 m; spires, masts and chimneys (clusters under 40 m² standing 3 m over the roof) become cones, the 24 most prominent; cells within 2.5 m of the ground inside a high building are open; stepped roofs (up to 6 flat levels) become stepped blocks, curved roofs a meshed surface cut to the outline; a LoD2 roof within 1.5 m (95th percentile) of the scan is kept |
| Lane markings (optional layer `lanes`) | OpenStreetMap Overpass API (`overpass-api.de`, then a mirror), only the area's bbox is sent; `lanes`, `lanes:forward/backward`, `turn:lanes*`, `oneway`, `width`, crossings | Each road of `roads.json` matched to the way beside it (6 m); lane lines evenly across the carriageway width; zebra crossings 4 m long | Calculated, all `guessed`; with the orthophoto (10 cm or finer), the paint found on it replaces the calculated lines where it is seen (`source: orthophoto`, not guessed): each lane line is traced as one smooth curve and cut where it turns from broken to continuous, with its sign (P-1a to P-7d) read from its own dashes and gaps, a double line (P-3 to P-5) as two lines; trees, deep shadow and the lean of tall facades (0.3 x height, at most 15 m) count as unseen, not as bare road; under 60% seen a road keeps the calculated lines; a line found alone is kept from 20 m. Overpass is often at capacity: the fetch retries, then takes the lane tags of the last fetch, or the painted lines alone, and warns |
| Crossings, stop lines, arrows, words and hatched areas (part of `lanes`, with the orthophoto) | The orthophoto, 10 cm or finer; OpenStreetMap's crossings, in the same request | The drawings of the traffic regulation (Dz.U. 2019 poz. 2311, annex 2) laid on the photo: zebras (`P-10`), cycle crossings (`P-11`, squares), stop lines (`P-12` solid, `P-14` rectangles), give-way lines (`P-13`, triangles), the arrows and triangles in a lane (`P-8`, `P-9`, `P-15`), hatched areas (`P-21`), the words BUS (`P-22`), STOP (`P-16`), TAXI and DOP, painted speed limits (`B-33`), bicycles (`P-23`) and wheelchairs (`P-24`) | In `lanes.json` under `crossings` (`kind` `zebra` or `cycle`; `filled` lists the stripes drawn where the photo shows no paint), under `lines` (`kind` `stop_line`, with its `sign` and, when it is made of blocks, their `shape`), under `orthophoto.symbols` (words and speed limits with their `text`, empty where a limit's number cannot be read) and, the hatched areas, under `hatching` (`outline` and `shape`). A crossing only OpenStreetMap has is `guessed`; where the photo shows plain ground it is left out and listed under `orthophoto.no_zebra`. Missed: paint worn away or under a car, some narrow hatched strips along a kerb, the small arrows and bicycles of cycle paths |
| Parking (part of `lanes`) | OpenStreetMap, in the same request: car parks (`amenity=parking`) and single bays (`amenity=parking_space`); BDOT10k's car parks; the orthophoto, 10 cm or finer | Rows of evenly spaced lines 2.2 to 3.8 m apart in the mapped car parks and beside the streets (`P-18`, with the back line, ticks and crosses), and lines of one 0.5 m dash a metre along the streets (`P-19`); lane lines that lie on them, or inside an OpenStreetMap car park away from its streets, are dropped. A bay only OpenStreetMap has is drawn by the sides it shares with its neighbours | In `lanes.json` under `parking`: `source` `orthophoto` or `osm`, each line `guessed` where a car or a tree hides it, or where only the map has it. Closed car parks (underground, multi-storey) and unpaved ones are not read; bays marked by darker pavers are missed; cars close together on bare ground can look like a row |
| Painted ground (part of `lanes`, with the orthophoto) | The orthophoto, 10 cm or finer | Ground redder than the carriageway, on cycle lanes, on the crossings of cycle ways and between the stripes of some zebras; and ground bluer than what lies beside it, on parking bays for the disabled. A red piece counts with the squares of a crossing on it, with a zebra beside it, or by its own shape and even tone; a blue one with a wheelchair (`P-24`) or a cross (`P-20`) painted on it, or beside a bay that has one | In `lanes.json` under `coloured`: `colour` `red` or `blue`, `of` `cycle_lane`, `cycle_crossing`, `crossing` or `bays`, and the `outline`. The blue bays are under `parking` as well, with `"for": ["disabled"]` and in `reserved` how many of them have the cross; what a car hides of a row is `guessed`. Missed: small faded pieces, bays with a car or a tree over the wheelchair and none like them beside it. Blue bays kept for families or an ambulance count as ones for the disabled when they stand in the same row |
| Check of the painted lines (part of `lanes`, with the orthophoto) | The county's 1:500 base map (BDOT500) through GUGiK's national view service: only drawn and asked what lies at a point, nothing of it is kept; GUGiK's orthophotos of up to three other years, 10 cm or finer, at most 8 years older | Two things are left out. `survey`: a line on a kerb or off the carriageway of the base map. `edge`: a line whose ground differs from one side to the other, as it does along a tram, a car, a roof, a barrier or a kerb and does not along paint, both on this photo and on those of two or more other years (one with the brightness, the colour and the width of the photo's paint stays on doubtful ground: pale concrete, or the seam between two worn tracks); or a line that runs steeply over the lane lines, as the arm of a signal mast or a tram rail does, and is not painted there on two of those photos | What is left out stays in `lanes.json` under `orthophoto.checked.left_out` with its reason; look there when a line is missing, and to put it back move its entry to `lines` with `"edited": true` added. Of 40 towns checked in December 2026 the base map names its surfaces in 22, is only drawn in 15 (there a line along a drawn outline counts as a kerb, unless it is as bright as the paint on the rest of the photo, of its colour and no broader than a line) and is missing in 3 (Poznań, Białystok, Koszalin), where only the photos are left to judge by |
| Orthophoto (optional layer `orthophoto`) | GUGiK ORTO WMS, `HighResolutionTime` (10 cm or finer) and `StandardResolutionTime` (any pixel); sheet index (WFS `Skorowidze`, one layer per year) for pixel size and year | North-up JPEG in the area's bbox at the photo's own pixel size (5 cm in most towns), at most 64 megapixels; `00-gis/orthophoto.jpg` and `orthophoto.json` (bbox, pixel size, year) | The newest photo of 10 cm or finer over the centre of the area, unless it is over 5 years older than the newest one of any pixel size. The index can list a sheet before the service shows it, so the year is checked against the picture. Where the fine photo ends inside the area a coarser one fills the rest (`coarse` boxes), and no markings are read there |
| Buildings the 3D models lack | GUGiK land register (EGiB) buildings, national WFS; OpenStreetMap buildings where the register gives none | LoD1 lags years behind, so new houses are missing from it. A register building LoD1 doesn't cover half of is added; of one it partly covers, only the rest. Height: the `render_height` of the OpenStreetMap building covering most of it (≥30 %), else floors × 3 m + 1.5 m; without floors (some counties withhold them), the median of the LoD1 buildings within 100 m, else 2 floors | Footprints cadastral; heights estimated, marked in `source` and `estimated`; a warning lists guessed heights on footprints over 5000 m² |
| Roads | OpenStreetMap through OpenFreeMap vector tiles (zoom 14); BDOT10k carriageways (`OT_SKJZ_L`) for widths | Carriageways per direction, junctions, paths, bridges and tunnels; measured surface width where a BDOT10k carriageway runs along the same line | Positions to about 0.4 m; widths without a measurement use a default per road class |
| Plot | ULDK parcel register | Parcel outline | Cadastral |
| Parcels | GUGiK land register (EGiB), national WFS built from the county services | Every parcel touching the area: number, precinct, land use classes | Cadastral; a few counties publish no land use |
| Street land | BDOT10k land under roads (`OT_PTKM_A`) and squares (`OT_PTPL_A`), per county | The street from facade to facade, where the land register gives no land use (Warsaw); squares everywhere | About 1 m; less exact than parcels |
| Greenery | BDOT10k woods (`OT_PTLZ_A`), shrubs (`OT_PTRK_A`, hedges `OT_OIPR_L/P`), grass (`OT_PTTR_A`); OpenStreetMap woods, scrub, grass and parks | Three levels: high (woods), medium (shrubs, hedges), low (lawns, parks) | BDOT10k about 1 m; OpenStreetMap as mapped |
| Trees | GUGiK 3D tree models (Drzewa 3D, LoD1, 2023), per county, CC BY 4.0 | Trees from laser scanning: trunk position, height, crown as a hull of triangles; trunk width estimated (2.5 % of the height, 0.15-1 m) | Crowns to about 0.5 m; a few counties have no models yet (the fetch says which) |
| Green and water | OpenStreetMap (OpenFreeMap tiles) | Woods, grass, parks, water, streams | As mapped by volunteers |
| Zoning | GUGiK WMS: local plans (KIMPZP), general plans adopted and in preparation (POG) | Plan images, plan names and resolutions, the plot's general plan zone and limits | The services' drawing at 0.25-0.5 m per pixel; the binding text is the resolution |
| Address | GUGiK geocoder (UUG) | Address to EPSG:2180 point | Address point, usually at the entrance |

The first fetch in a county downloads its buildings (5-50 MB) and its carriageway layer (only that layer, a few MB)
into `<jobs folder>/_cache/`, and the greenery and street land layers (a few MB). Trees are read from the
county's package a map sheet at a time (about 1 km², a few MB each) and cached per sheet. Later fetches in the
same county are fast. Cached files are reused for 180 days, map
tiles for 30. A fetch with every layer takes 20-70 s, most of it on the zoning services.

OpenStreetMap comes from OpenFreeMap, not Overpass: the public Overpass servers are often at capacity and ask
automated tools to use something else. Zoning comes as images because neither plan service offers vectors; the
general plan zones use one national colour key, so Archi reads each zone and its share of the plot from the image
and asks the service for the zone's limits.

## How the model is made

- Terrain, grooves and the plot boundary are drawn as a fine height raster (0.1-0.2 mm per pixel on the model),
  then filtered so nothing is thinner than the minimum wall and no groove is narrower than the minimum gap.
- Buildings are vertical prisms on the lowest ground under them, with roofs rounded to whole 0.2 mm layers.
  Neighbours that share a party wall merge into one block; gaps between buildings narrower than the minimum gap
  are filled up to the lower roof. Dense areas build in seconds: a 1,300-building area at 1:2000 takes under 10 s.
- Tiles are cut so no strip thinner than a wall is left along a seam: buildings that barely cross a seam are
  trimmed back from it, and walls crossing a seam at an angle end square to it. In dense areas a few tiles can
  still keep 2-4 mm² just under the minimum wall near a seam, and check_printability marks them red. Tell the
  user these are small spots at the cut, not broken geometry.
- The print model is stylised, like a model maker's city model: levels are cheated so they read, not true to
  scale. With `roads="streets"` (the default): green areas +0.4 mm (two layers), plots 0, sidewalks -0.2 mm,
  carriageways -0.6 mm (three layers). Sidewalks are the street (road parcels of the land register, whose only
  land use is road, "dr"; BDOT10k's land under roads where the register gives no land use) within 12 m of a
  carriageway, less the carriageways, railways and green, plus squares and paved footpaths (footways, cycleways,
  steps; at 1:1000 and larger). Motorways and expressways have verges, not sidewalks. Junction corners get a 4 m
  kerb radius; elsewhere a dual carriageway keeps its median. Lanes are not marked (the road data has no lane
  counts). Unpaved paths and tracks are 0.2 mm grooves at 1:1000 and larger. Tunnels, driveways and parking
  aisles are not engraved. Everything is kept at least one minimum gap away from buildings. `roads="engraved"`
  gives carriageways only, with green raised; `greenery=false` keeps green at the plot level.
- Trees (`trees=true`, the default) are clusters of balls on a trunk, as model makers make them: a big ball on
  top and two rings of smaller ones, each held up by a cone no steeper than 45°, so they print without supports.
  The cluster keeps the tree's scanned height and crown width; its trunk is never thinner than the printer's
  target wall (1.2 mm for a 0.4 mm nozzle), so a slicer never drops it, as it drops the 0.2 mm trunk of a tree
  exported at true scale. A crown shrinks to keep the minimum gap from buildings, from the tile seams and the
  model's edge, and from a neighbour it would nearly touch (one it overlaps well fuses with it, as in a grove).
  A tree with no room for a crown wider than its trunk, or standing in a carriageway, is left out and counted.
  At 1:1000 small crowns are single balls; at 1:2000 and smaller most trees are too small to print.
- Contour steps are whole 0.2 mm layers. At 1:500 a 0.5 m contour is a 1 mm step.
- Bridges and viaducts (`bridges=true`, the default): OpenStreetMap bridges for roads and railways, and for
  footbridges at 1:1000 and larger, become decks over the gap the bare-ground terrain leaves. Each deck runs
  between the road heights at its abutments, 1.5 m deep at real size (at least 1 mm and the minimum wall), and
  rises over the ways beneath to the usual headroom (4.7 m over roads, 6 m over railways, 2.5 m over paths),
  falling from there at 5 % and climbing from an abutment at most 10 % (steps 45°). Over water the crest is the
  water's level (the ground at its edge) plus WATER_BASE_M 2.5 m and 4 cm per metre crossed, limited to 12 m over
  rivers, 5 m over canals and lakes, 3 m over other water; a waterway drawn as a line gives 6 (river), 4 (canal), 2.5
  (stream) or 1 m (drain, ditch). A railway deck is one grade of at most 2 %. The CAD export measures decks: GUGiK's
  NMPT (WCS `DSM_PL-KRON86-NH`, 0.5 m, the point-list service has no NMPT) is sampled along bridge lines at fetch time
  into `deck_heights.json` (median over a disc, so vehicles and trees don't count) and a deck that those samples
  cover and that are not below its abutments takes them. A bridge with both ends
  outside the area is a flat placeholder, reported as such. An abutment stands under each end that meets the ground. Where the opening under a deck is too low to print,
  a solid fills it. Piers
  split spans longer than 40 mm, standing off the roads and railways beneath where there is room, and hold each
  end a tile seam or the model's edge cuts in the air. A deck lying on the ground (an embankment the elevation
  model keeps) stays an ordinary road. The CAD export has the decks at real size, without piers, and cuts road
  surfaces out of the terrain exactly along the carriageway outlines; the map draws
  them with dark edges over what they cross.

## The CAD export: real size, not stylised

export_site_model is the model to design on, so nothing in it is cheated: real heights, no raised green or
sunken streets, no piers, no minimum walls.

- `job_ids` joins jobs of a grid (site/join.py): terrain on one grid (resampled where grids don't line up), 3D-model buildings by id, guessed ones by footprint overlap, trees and parcels by id, roads by geometry, land cover dissolved; bridges are worked out after joining. The new job's parts.json lists them.
- Bridges (site/bridge_parts.py): one template per type (beam, arch, truss, cable-stayed, suspension), parts as
  separate kinds: deck BRIDGES / MOSTY, BRIDGE_SIDEWALKS / CHODNIKI_NA_MOSTACH, BRIDGE_RAILINGS / BALUSTRADY, PIERS /
  FILARY, ABUTMENTS / PRZYCZOLKI, PYLONS / PYLONY, CABLES / WANTY, BRIDGE_STRUCTURE / KONSTRUKCJA_MOSTU (arch ribs,
  truss members, suspension main cables). Open data: width and use from OpenStreetMap, deck top from NMPT.
  Not available: `bridge:structure` (OpenFreeMap's tiles carry no such tag; the public Overpass servers refuse
  automated clients) and the LiDAR point cloud (not used yet), so the type, pylons and towers come from
  bridges.json, which an export creates with defaults and marks `guessed`. Never overwritten; a joined job keeps its
  own beside parts.json. Google's Photorealistic 3D Tiles, Street View and Maps imagery are not used: their terms
  forbid deriving 3D objects or analysing the imagery. Mapillary photos (CC BY-SA 4.0) and the GUGiK orthophoto
  may be read by a person to set parameters, with attribution; they are not copied into the model.
- Coordinates are local metres from an origin: by default the area centre in EPSG:2180, rounded to whole
  metres, with true heights. `crs` picks PUWG 2000 (EPSG:2176-2179) instead, `origin` the point that becomes
  0,0 in that grid, `zero_height` the true height that becomes z = 0, and `clip` an outline in that grid that
  everything is cut to (the terrain along it as a clean edge, buildings and trees cut through, plan lines
  ended on it). The grids are turned and scaled against each other (in Warsaw by about 1.6 degrees and 0.4 mm
  per metre), so every vertex is converted, not offset; the conversion agrees with PROJ to a millimetre. The IFC
  stores the grid, origin and zero height in IfcMapConversion and IfcProjectedCRS; the OBJ header and
  README.txt repeat them; spot heights keep their true height as the label.
- Terrain is smoothed by 0.7 m (the height service rounds to 0.1 m), then cut exactly along the outlines of
  carriageways, sidewalks and greenery (woods, shrubs, lawns), each a surface of its own: in IFC an element per
  kind, in DXF a layer per kind. Outlines that are straight in reality are single straight edges. Each grid cell is split
  along the diagonal whose two corners are closer in height (no sawtooth on slopes at an angle to the grid). Each body
  of water is one level, the 10th percentile of the ground inside its outline (WATER_PERCENTILE), and its outline is a
  hard edge: water level inside, the elevation model's bank height just outside. Ground spreading more than 5 m inside
  one outline (a stream down a valley) is left as it is. Abutments, a solid from the ground to the deck's underside
  under each deck end, are their own kind: layer ABUTMENTS / PRZYCZOLKI, ObjectType `Abutment`.
- Buildings are extrusions of their footprints from the ground to the scanned height (IfcExtrudedAreaSolid).
  Those added from the land register or OpenStreetMap have `HeightEstimated` true in their `Archi_ContextBuilding`
  property set, and their `Source` says how the height was estimated.
- Trees: the crown as GUGiK scanned it (the hull of its points), on a trunk of the estimated width reaching into
  the crown; in IFC an IfcGeographicElement "Tree" with its height, crown and trunk widths. Every scanned tree is
  there, also those a print leaves out.
- `site-plan.dxf` is a 2D site plan for drawing on, with a layer per element and drawing line weights:

  | Layer (English / Polish) | Weight |
  |---|---|
  | PLOT / DZIALKA_PROJEKTOWANA | 0.50 mm |
  | BUILDINGS / BUDYNKI, RAILWAYS / TORY | 0.35 mm |
  | KERBS / KRAWEZNIKI, BRIDGES / MOSTY | 0.25 mm |
  | SIDEWALK_EDGES / KRAWEDZIE_CHODNIKOW, TREES / ZIELEN_WYSOKA, WOODS / LASY, CONTOURS_INDEX / WARSTWICE_GLOWNE | 0.18 mm |
  | PARCELS / DZIALKI, GREEN_MEDIUM / ZIELEN_SREDNIA (hatched), GREEN_LOW / ZIELEN_NISKA, CONTOURS / WARSTWICE, PATHS / SCIEZKI, PARCEL_NUMBERS / NUMERY_DZIALEK | 0.13 mm |

  The map uses the same weights. Layer names follow the language setting.

## Presets

| Terrain | Looks like | Use for |
|---|---|---|
| `contour` | Stepped layers, like a cork or card model | Most site models (default) |
| `minimal` | Two or three broad steps | Concept models, small scales |
| `exact` | Smooth surface | Sloped sites; slice with variable layer height |
| `flat` | Level plinth | Massing studies, flat towns |

## Limits

- Poland only. Each side of the area must be 20-1500 m (`ARCHI_MAX_SIDE_M`); see "Areas bigger than one fetch"
  in the skill for a grid of jobs.
- Jobs of a grid are downloaded and smoothed one by one, so the ground along a job's edge can differ from its
  neighbour's by a fraction of a millimetre. Sand or fill it when gluing.
- LoD1 has no roof shapes. A tower on a podium comes out as one block at the tower's height.
- Tiles have no alignment pins yet.
- Tunnels are left out of the road grooves.
- Trunks are estimated from the height (GUGiK scans crowns, not trunks). Trees planted after the 2023 scan are
  missing, and felled ones still there.
- Shrubs and lawns are only as complete as BDOT10k and OpenStreetMap map them; small lawns in courtyards are
  often missing.
- The DXF files are written by Archi (AutoCAD 2000 format) and checked in LibreOffice and Blender, not yet in
  Archicad, Revit or AutoCAD.
- Bridge piers are placed by Archi, not surveyed. A tile seam across a bridge over a road puts the piers holding
  the cut ends on that road. Deck heights are measured only in the CAD export (jobs fetched since NMPT sampling
  was added); otherwise a deck rises to the standard headroom over what it crosses, and a placeholder is flat.
- Terrain fetched by an older Archi got a height for only the first 1000 points of each request; the rest were
  copied from neighbours, so the ground came out in blocky steps. The tools warn about such a job; refetch with
  `layers=["terrain"]`.
- Where the land register has no road parcel (a road inside a larger plot), the model shows the carriageway only.
  Some counties, Warsaw among them, publish no land use at all; there the street comes from BDOT10k's land under
  roads, which is less exact than parcels, and fetch_site_data warns.
- Local plans: zone symbols are the ones printed on the plan drawing; the services give plan names, resolutions
  and links, but zone details only where the commune's own service answers.

## Reading the general plan

What `plot_zones` gives, and what to add when you report it. The binding text is the commune's resolution; this
is orientation, not a legal opinion.

- Zone: symbol with number (e.g. 3959SW) and name. `basic_profile` and `additional_profile`, when present, list
  the uses the zone allows.
- Limits as the general plan names them: maximum height, maximum above-ground intensity (above-ground floor area
  over the plot area; storeys below ground don't count), maximum share of built-up area, minimum share of
  biologically active area. A local plan applies them per building plot, a planning decision (WZ) to its area.
- Biologically active area counts green roofs, terraces and other planted surfaces of at least 10 m² at half their
  area (art. 2 pkt 28 of the planning act). If the plot is built up to the coverage limit and the ground left is
  under the biologically active minimum, the shortfall needs green roofs or terraces of twice its area: 100 %
  coverage with 30 % biologically active means green roofs or terraces over at least 60 % of the plot.
- `status` and `valid_from`: a draft (projekt, w opracowaniu) binds no one; an adopted plan binds from the day it
  comes into force.
- Since 1 September 2026, in a commune with no general plan in force, a planning decision (decyzja o warunkach
  zabudowy) can as a rule be issued only on an application filed before that date, and no new local plan can be
  adopted or changed. Closed areas and public-purpose location decisions are exempt. Where a general plan is in
  force, new planning decisions are possible only inside its infill area (obszar uzupełnienia zabudowy, OUZ).
- Archi doesn't fetch the infill area (OUZ) or the inner-city area (obszar zabudowy śródmiejskiej, OZS) yet: say
  so, and point to the plan's drawing or the Rejestr Urbanistyczny.

## Site maps

`make_site_map` draws A4 to A0 sheets at the largest standard scale that fits (1:100 to 1:10000), at 300 dpi up to
A3, 200 dpi on A2 and 120-150 dpi on A1 and A0. Contours are smoothed by about 1 mm on paper, so ditches and kerbs
don't break them into loops; every fifth is thicker. Grid crosses are labelled X (north) and Y (east) in Polish,
N and E in English. The map is an overview from open data, not a map for design purposes.

`style: "diagram"` draws the site plan as a light olive concept map (colours taken from a reference an architect
matched by hand in Archicad): ground 252,252,250, buildings 243,243,237 outlined 0.25 mm in 72,72,72, lawns
201,207,171, shrubs 195,201,165 as a plain fill, woods 177,183,153, solid tree crowns 153,159,117, water
189,195,207, and kerbs, sidewalk and bridge edges, parcels, shrub outlines and paths 0.13 mm in 190,190,185. No hill
shading, contours or hatch; `contour_interval_m` is still reported. The plot (red, 0.50 mm), the grid and the
zoning pages are the same in both styles.
- Contour and exact terrain in dense blocks can keep a few mm² of thin area at sharp building corners and along tile
  seams; `check_printability` marks them red.

## Size per scale (260 mm bed, 5 mm margins, so 250 mm per tile)

| Scale | Ground covered by one tile | 1 m on the model |
|---|---|---|
| 1:200 | 50 m | 5 mm |
| 1:500 | 125 m | 2 mm |
| 1:1000 | 250 m | 1 mm |
