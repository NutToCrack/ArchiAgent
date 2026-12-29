# Changelog

What each Archi version adds or changes. Newest first. The version is in `.claude-plugin/plugin.json` and
`servers/archi/pyproject.toml`; to get a new one, run `/archi:update`.

## 0.10.0 (2026-12-29)

Adds Lombardy, in Italy: the surroundings of a place there, as CAD, a map to scale or a printable model.

- **Data.** Buildings with surveyed heights, streets' widths and pavements, green areas, trees and slopes from
  Regione Lombardia's topographic database; terrain from its 5 m model; parcels from the Agenzia delle Entrate's
  cadastre; zones of the municipal plans (PGT); the AGEA orthophoto; roads and water from OpenStreetMap.
- **Carriageways** are drawn as surveyed, with parking areas apart; OpenStreetMap's lines are widened only for
  roads built since the survey, and for bridge decks.
- **Asking.** `fetch_site_data` with `region="lombardy"` and an address, or with `point` as latitude and
  longitude. Files are in EPSG:7791 (or 32632) with Italian national heights.
- **Lane lines and zebra crossings** are calculated from OpenStreetMap and cut to the surveyed carriageways
  (`layers: ["lanes"]`). With the orthophoto as well, zebras, cycle crossings and stop lines are traced on it.
- **Not there.** Lane lines and arrows read from the photo, roof shapes, landmarks, search by parcel number, and `check_compliance`, whose
  rules are Polish law and which now refuses a site outside Poland.
- **Licences.** The region's data and the cadastre are CC BY 4.0. The orthophoto is copyright, not open data, and a
  fetch that takes it says so.
- **New dependency:** `certifi`, for the certificate of the region's map server.

## 0.9.15 (2026-12-29)

Fixes CAD exports of large joined sites running out of time, and exports failing on a source without a name.

- **Large joined exports finish.** A 3 x 3 grid (3,047 buildings, 44,037 trees) ran past the 900 s limit: the IFC's
  list of elements was rewritten once for every element. It is now written once, and tree crowns, IFC meshes and DXF
  files are built faster. The same export takes about 290 s of CPU time.
- **A source without a name no longer stops the export or the print report:** it is listed under its key.

## 0.9.14 (2026-12-24)

Fixes houses taken for landmarks and exported as ragged meshes of the surface model.

- **An outline that does not lie exactly on the scan no longer counts the ground as roof.** Within 1 m of the outline,
  a cell more than 2 m under the roof further in takes that roof's height, so walls no longer run down to the ground
  and roof edges are no longer taken for spires.
- **The spread of roof heights now counts only from 300 m².** A tower on a smaller building is still found by its
  height over the LoD1 top. A tree over a small house can still pass for one: leave it out with
  `landmarks={"leave_out": [ids]}`.
- **A building whose LoD2 roof fits the surface model keeps it** and is not a landmark, unless asked for by id.
- **`height_check_m` is null for a mesh or a shell of the surface model,** which it used to compare with itself (0).

In Wąchock this takes the landmarks from 37 to 5.

## 0.9.13 (2026-12-24)

Painted ground: the red of cycle lanes and the blue of parking bays for the disabled.

- **Red ground for bicycles** (`site/red_ground.py`) is read from the orthophoto: crossings of cycle ways, cycle
  lanes, the boxes before a stop line and the red between the stripes of some zebras, on a layer of its own,
  `MARKING_CYCLEWAY`. Red is measured against the road of the same photo at the same brightness (`site/coloured.py`),
  so a lane stays red where the shadow of a house falls on it. Cars, roofs, brick paving and hedges are red as well,
  so a piece counts only with the squares of a crossing (P-11) on it or a zebra beside it, with the shape and the
  even tone of paint, or near a piece that has them. What a car hides of a band is filled in; bare road between two
  bands is not. On 36 photos, each of another Polish town, this reads 112 pieces, 2,540 m²; looked at one by one,
  all of them are paint. Of 110 marked by hand before, it misses two small ones.
- **Blue bays for the disabled** (`site/blue_bays.py`) are read with their lines, their cross (P-20) and their
  wheelchairs (P-24), the ground on a layer of its own, `MARKING_DISABLED_PARKING`. A bay has to have a wheelchair or
  a cross on it, or to stand beside one that has, on the same paint, with a car on it or not. What a car hides (a
  line, the cross, the wheelchair) is drawn as the bays beside it have it and marked `guessed`. Wheelchairs that
  hardly stand out from a light blue are found in the photo's red channel. Where a row of bays read by its lines
  takes in blue ones, it leaves their ground to them. On the same photos this reads 88 bays in 52 rows. Two of them
  are kept for others, an ambulance and a family; 12 more that can be made out are not read.
- **Both follow the terrain**, or the deck of a bridge, and the white paint on them is cut out of them, so that
  nothing flickers: in IFC, DXF, OBJ, glTF and 3dm. The site map fills them at 1:500 and larger scales and names
  them in its legend.
- **`lanes.json` has them under `coloured`**, each with its outline and what it is the ground of. As everywhere in
  that file, a new fetch keeps an entry with `"edited": true`.

## 0.9.12 (2026-12-23)

Road markings as painted surfaces, and lane lines that stop where the paint stops.

- **Markings are surfaces now, split by kind.** Every lane line, stop line and zebra stripe is built as a ribbon
  of the width the Polish standard gives it (0.12 m, 0.24 m on fast roads, 0.50 m for stop lines and zebra
  stripes), laid on the road's own camber, in four layers: `MARKING_LINE_CONTINUOUS`, `MARKING_LINE_BROKEN`,
  `MARKING_STOP_LINE`, `MARKING_CROSSING`, in DXF, glTF and 3dm. Broken lines keep their dash rhythm across the
  pieces a line is cut into.
- **Paint on a bridge lies on its deck.** Every marking was laid on the ground, so the lanes of a viaduct ended up
  beneath it, out of sight. The photo looks from above: paint it shows within a deck's outline is now on the deck,
  and a line it shows only on both sides of a bridge passes under it.
- **Parking bays are a layer of their own**, `MARKING_PARKING` (`site/parking.py`, `bays.py`, `strips.py`). The
  sides of bays used to come out as lane lines, some chained right across the aisles of a car park. Now a row of
  bays (P-18) is read as a row, evenly spaced parallel lines a bay's width apart, with the line along its back, the
  ticks at its open end and the crosses of reserved bays (P-20). The edge of a parking strip (P-19) is found by its
  rhythm of one dash a metre, under a parked van too. Both end where a hatched area begins, though its stripes can
  stand as evenly. A line a car hides is drawn and marked `guessed`. The map helps: OpenStreetMap's car parks say
  where to look, and the bays it has one by one are drawn, `guessed`, where the photo shows no paint; no Polish city
  was found that publishes its bays. Whatever else was traced inside one of its car parks, away from the streets, is
  no lane line either: hatching, solar panels on a roof over the cars, the cars themselves (79 lines, 511 m, in the
  36 towns looked at). Of 30 rows drawn at random from 35 of the towns, 29 are bays; 41 of 44 strip edges are found,
  and none of 120 lines that only look like one. Still wrong now and then: cars parked close together on bare ground,
  where the daylight between them looks like lines. Not read: bays marked by darker pavers, and a single bay the map
  does not have.
- **A zebra is stripes along the road, not rungs across it.** Both the crossing drawn from OpenStreetMap and the
  one read from the orthophoto had the stripes turned through 90°. The photo reader now looks for a stretch of
  paint across the road, 3 m or longer, striped at about 0.5 m, and gives the stripes the widths and the length
  it measured; OpenStreetMap's crossing is a band of 0.5 m stripes from kerb to kerb, 4 m long.
- **Lane lines stop at the junction box**, before the crossing carriageway, and break for a zebra; where a stop
  line or a zebra lies within 12 m of a junction nothing is drawn between it and the box.
- **A street is read along its whole length**, through the nodes OpenStreetMap splits it at, so a zebra half on
  each piece is one zebra, and a line matched on the photo keeps the photo's offset where a tree hides it
  instead of jogging to the calculated one.
- **Fewer phantom lines.** Vector tiles repeat a way near their edges; the repeats are now cut away, so no street
  carries its paint twice. Paint is what stands out against the road surface around it, measured per 10 m,
  which keeps pale concrete and sun-bleached asphalt out of the lines; the paint of one offset is a line only
  when it is regular (a broken line's rhythm) or nearly whole; on a photo too coarse for lane lines a crossing on a
  `service` road counts only where OpenStreetMap has one too, since parking bays look the same from above.
- Fixes every stop line and crossing the photo found being dropped on roads whose length was not a whole
  number of sampling steps.
- **Lane lines are traced from the paint itself** (`site/lane_trace.py`). The road frame read a street as offsets
  from one OpenStreetMap way, which held on a straight street and failed wherever lanes fan out, bend or run on
  through a junction: measured line by line, 42 to 73 % of the broken-line metres on the three test sites lay
  on bare asphalt. Now the paint on the carriageways is thinned to ridges, the ridges walked into strokes and
  the strokes chained across the gaps of a broken line into one curve each, in the paint's own course; on
  Wrocław that leaves 8 %. On a road the photo shows, the traced lines are the lines and the calculated ones
  are dropped; a road the photo cannot see keeps them. A traced line is not cut at a junction box, since the
  big junctions have guide lines through them.
- **The tracer looks at the whole carriageway, in sun and in shadow.** It read a strip as wide as OpenStreetMap
  said, so a lane the way's width missed and the box of a junction between the ways went unread; and in the
  shadow of a tower it took every pixel for unseen. Now the strip is a seed, grown cell by cell into the
  contiguous asphalt around it (up to 12 m), and paint is what stands out against the surface right beside it,
  with a floor that sinks with that surface, so dashes in shadow read as well as in sun. Building footprints
  are never asphalt, a line must have asphalt on both sides over its whole length (an edge line beside the kerb
  passes by the strip of asphalt between them; a kerb, a platform edge or a roof edge does not), and the
  stripes of a hatched area are not lines. Measured line by line on the three test sites, the metres on bare
  asphalt fell from 41, 56 and 59 % to 14, 15 and 4 %, and the paint the lines explain rose from 39, 22 and 26 %
  to 47, 38 and 33 %.
- **The photo is the newest one that can show markings.** The sheet index was asked for the newest sheet of any
  pixel size, and in a town flown at 5 cm one year and at 25 cm the next it named the coarse one: the fine photo
  was fetched blurred to 25 cm, too coarse for lines, and with the wrong year (17 of 40 towns checked, Poznań and
  Łódź among them). Now the newest photo of 10 cm or finer is taken, unless it is over 5 years older than the
  newest of any size. The index can also list a sheet the service does not show yet (4 of the 40 towns), so
  the picture itself is compared with the year before's, and the year reported is the year of the picture. Where
  there is no fine photo the site got a blank white one; it now gets the 25 cm photo, and where a fine photo ends
  inside the area the rest is filled from the coarse one and left out of the reading of markings.
- **The road surface is read from the photo** (`site/road_surface.py`). The strips grown by a brightness rule
  stopped at the paving slabs of a tram crossing inside a junction and ran into a car park behind the houses.
  Now the photo is read in 0.2 m cells, each described by its brightness without the paint, colour, fine and
  coarse texture, edges and paint share, and a nearest-neighbour vote against this photo's own labels says
  which cells are asphalt: the OpenStreetMap carriageway strips are the positives, buildings, greenery, the
  BDOT10k squares and the strips of the footways OpenStreetMap maps in cities are the negatives. The
  carriageway is the strips grown through the asphalt cells, never across a building, greenery, a footway, a
  square, a tram reservation or the edge of the BDOT10k street land, with the paving inside it filled as a
  hole. Where the photo cannot teach (too little of either class) the brightness rule still grows the strips.
  On the three test sites the metres of lane line on bare asphalt fell further, to 8, 7 and 1 %, with the
  well-painted metres kept.
- **Arrows are read by laying the standard's drawings on the photo** (`site/arrows.py`). Every lane arrow of the
  regulation (P-8, U-turns and combinations among them), the lane-end arrows (P-9) and the give-way triangle (P-15) is
  compared with how far the photo stands out of the asphalt beside it, so paint worn to a third still reads. The first
  reader took an arrow apart into a shaft and heads and could turn it round: a straight-and-right arrow came out as a
  straight one pointing back at the traffic. The lane-end arrows are broader than the strip of road each pixel was held
  against, which left a hole in them, so they are read a second time against a broader one. An arrow on a zebra is
  none: a stripe half in the shade or worn at one end looks like it. In 36 towns 1,046 arrows are read, for 609 before;
  where the traffic's direction is known 9 of 948 point against it, for 7.2 % before, and those nine are painted that
  way; where OpenStreetMap has the turn lanes 94.5 % agree with them, for 86.4 %. `lanes.json` has them under
  `orthophoto.symbols`, each with its type (`straight`, `left`, `right`, `straight_left`, `straight_right`,
  `left_right`, `all`, `u_turn`, `straight_u_turn`, `left_u_turn`, `keep_left`, `keep_right`, `give_way`), its sign,
  centre, direction of travel and bearing, the road it lies on, whether it runs with that road's own direction, and its
  outline. Not read: the small arrows of cycle paths, and an arrow that is mostly under a car.
- **A direction field over the carriageway** (`site/flow.py`): which way the lanes run at every point of the
  road, and which way the traffic goes where anything says so. The field blends the traced lines, the arrows and
  the OpenStreetMap ways over a 1 m grid: the lines and arrows give the lanes' course where they are painted,
  the way gives it coarsely everywhere and, weakly, the direction of travel by the right-hand rule (its own
  direction on a one-way street, forward on the right of its line on a two-way one); an arrow carries its
  direction along the field for 40 m both ways, a lane wide, and overrules the way wherever it reaches.
  Between the two sides of a two-way street the signs cancel and the travel is unknown, which is what a centre
  line looks like from the field. Each traced line in `lanes.json` now carries `flow`: what travels on its
  `left` and `right` (`with` or `against` its own course) and its `role`, `lane` between lanes going the same
  way, `centre` between opposite ways, `edge` with the pavement on one side; `orthophoto.flow` says how much of
  the carriageway the field knows. On the three test sites the travel is known on 84 to 92 % of the carriageway
  and 79 to 93 % of the traced lines get a role; the lines left without one lie in the junction boxes, where
  the field has nothing yet but the crossing ways, which cancel there. Lane counts and turn restrictions stay
  with the tags.
- **The chaining of strokes follows the field.** Between two strokes of a broken line the course is now
  followed through the direction field from the first stroke's end, and the next stroke must lie beside that
  course, not beside a straight chord; the bridge between them is the course followed, so a broken line on a
  bend is drawn on the bend (a 3 m dash every 15 m on a 40 m radius strayed 0.45 m inside it before). Where the
  field has no course, in a junction box, or where the strokes leave it (a turning lane's guide line through
  the box runs 25 to 30 degrees off the straight lanes' course), the chord decides as before. A stroke that
  runs more than 40 degrees across a course every source agrees on (a hatching bar, a stop line's piece)
  links to nothing.
- **A traced line is one smooth curve through its dashes.** It followed the thinned paint from pixel to pixel and
  turned by over 15 degrees 25 to 34 times in 100 m; now a smoothing curve is laid through the middles of the
  dashes, which leaves under one such corner in 100 m and lies within 14 cm of the thinned paint along 99 %
  of its length.
- **Every traced line gets its type and its sign from its own paint.** The paint under a line is read every 5 cm,
  and the line is cut into the continuous and broken stretches that fit it best. In Warszawa and Kraków over half
  the length lies in lines that turn continuous 15 to 35 m before a junction, and each had one type from end to
  end, so most of the continuous paint was drawn broken. A worn patch, or what a car or a tree hides, is no
  gap; no lane line is drawn on a zebra or a stop line; and the guide lines of 1 m dashes 1 m apart, whose gaps
  close up in the photo, are known by their beat. On four test sites the continuous metres rose from 976 to
  4,366, and at 39 random places checked by eye without knowing the answer the type was right at all 39,
  against 26 before.
  The sign is the one whose pattern lies nearest the median dash and gap: P-1a (4 m of paint, 8 m bare), P-1b
  (2 and 4), P-1c (2 and 2, 0.24 m wide), the guide lines P-1d and P-1e (1 and 1), the warning line P-6 (4 and
  2); P-2a and P-2b continuous; P-7a to P-7d where the direction field found the pavement on one side; the
  double lines P-3 to P-5 as told below. The dimensions are those of Załącznik 2 to the regulation
  on the technical conditions for road signs and signals (Dz.U. 2019 poz. 2311), now in `markings.SIGNS`. Each
  traced line in `lanes.json` carries `type`, `sign`, `dash_m`, `gap_m` and `dashes`, the extent of every
  dash along the line, and the exported surfaces are cut at those dashes, so the model shows the dashes the
  photo saw rather than a regular pattern; a calculated line is cut to its sign's pattern. The width only tells
  apart signs that have one pattern or none: a wide line is one 1.3 times wider than the site's own 0.12 m lines,
  which their pattern gives away, since a 0.12 m line reads 0.15 to 0.25 m at 5 cm pixels.
- **A zebra is read by its beat** (`site/zebras.py`): stripes half a metre wide, one every metre, all ending on the
  same two lines. The beat is found first and every stripe is then asked for where it must be, so one that is worn,
  half in the shade, cut by a tram rail or under a car leaves no hole and does not end the crossing, and crossings over
  tram tracks, on paving and on red surfacing read as well, and those of cycle paths where OpenStreetMap has them. The
  last stripes, which a kerb that runs askew cuts short, are drawn as long as they are; a kerb, a rail or a strip of
  tactile paving past them is no stripe, lane lines with an arrow between each two are no stripes either, and a stripe
  goes on under a car. In 36 towns 332 crossings are read, for 199 before, and all 73 that OpenStreetMap does not have
  are real. About a dozen on carriageways are missed, in deep shade, nearly worn away or with a lane line run into
  them, and some short ones on cycle paths. A stripe drawn where the photo shows no paint is listed in the crossing's
  `filled` and counted in `added`. A crossing only OpenStreetMap has is drawn where the photo cannot see; where it
  shows plain ground it is left out, and listed under `orthophoto.no_zebra`.
- **Cycle crossings, stop lines and give-way lines are drawn block by block** (`site/rows.py`). The squares of a
  cycle crossing (P-11), the rectangles of the stop line at signals (P-14) and the triangles of a give-way line
  (P-13) ran together into one thick bar and were drawn as a solid stop line. Now each row is read by the
  regulation's drawing of it and drawn as it is painted, the triangles pointing at those who give way. Squares along a
  strip of red surfacing are a cycle crossing even where they are few or stand unevenly. A cycle crossing is an entry of
  `crossings` with the kind `cycle`; the lines have their `sign`, and their blocks in `shape`. In 36 towns that is 130
  cycle crossings, 239 stop lines and 113 give-way lines.
- **A solid stop line is a line, and nothing else** (`site/bars.py`). P-12 goes with a STOP sign and is rare, but any
  thick bar across the lanes passed for one: of 130 that would have been drawn in 36 towns 38 were rows of blocks and
  the rest the gap between two parked cars, a kerb, the parapet of a bridge or a van's front. Now the band is laid on
  the photo as the regulation draws it and followed to where its paint ends. It has to be white, and what is white in
  open shade, lit by the sky alone, is blue: there it may be bluer than its ground, while a strip of sun between two
  shadows, which is warmer, is none. Three are read in those towns, all real; at 72 STOP signs in 12 cities 30 of the
  38 that can be seen, and 3 bands that may be something else.
- **A classifier keeps the strokes that are no lane line out of the lines** (`site/lane_class.py`). No site
  has been labelled, so it learns from the pipeline's own confident reads: a stroke in a chain of three or of
  15 m along a course the field is sure of is a lane example; a stroke inside an arrow or a zebra stripe, a
  stripe of a hatched area across the field, or a stroke 45 degrees or more off a course every source agrees
  on is a symbol example, and is dropped. Every other stroke is read by its 15 nearest examples in feature
  space (length, width, straightness, angle to the field, coherence, brightness against its sides, asphalt
  beside it, how many strokes crowd it and how many of those cross it), with the vote balanced between the
  classes, and dropped where nine in ten say symbol and the field is sure of its course; in a junction box
  nothing is voted out, since a guide line's short dashes there look like nothing the examples hold. On the
  three development sites the rules drop 92 to 155 strokes each and the vote 4 to 16. How often the vote is
  right is unmeasured until a labelling kit is corrected (lane_eval score); `lanes.json` counts what it did
  under `orthophoto.classifier`. The hatching rule, which took three lane lines close together (about a tram
  track, a bus lane) for stripes, now gives back a stroke that runs within 15 degrees of a course the field is
  sure of: 86 to 147 strokes a site, and the lane lines along the tram tracks of plac Grunwaldzki with them.
- **The markings can be measured** (`scripts/lane_eval.py`, module `archi.site.lane_eval`, for development).
  `check` needs no labels: for every drawn marking, whether paint lies under it and how far off the nearest paint
  is, and a list of paint on the carriageway that no marking explains. `kit` writes a labelling kit for a
  window of a job (the crop, the markings drawn on it, a `truth.json` to correct); `score` measures the job
  against the corrected truth with the measures the literature uses: Wiedemann's completeness, correctness and
  quality at a 0.3 m buffer, lateral RMS and p95, GEO F1 at 25 cm, type accuracy, endpoint error, metres of line
  in no-paint areas, and zebras and stop lines by count.
- **Arrows and symbols are drawn as the standard draws them** (`site/symbols.py`, `data/road_symbols.json`, a fifth
  marking layer `MARKING_SYMBOL` in DXF, glTF, 3dm and OBJ, surfaces with their holes). The arrows P-8a to P-8h come
  from the dimensioned figures of Załącznik 2 (rys. 3.2.1.2 to 3.2.1.9: a 0.15 m shaft, a 0.75 m straight head, a 1.05
  m chevron) in the 5.0 m and the 7.5 m size, and reproduce the areas the figures print (1.21 m² for the short straight
  arrow); each arrow read is drawn as it was laid on its paint, under `shape` in `orthophoto.symbols`. The bicycle
  (P-23, with its mini size) and the wheelchair (P-24) have no dimensioned figure, so they are traced once from the
  regulation's 0.10 m-grid figures and kept as polygons.
- **Words painted in a lane are read** (`site/words.py`): BUS (P-22), STOP (P-16), TAXI, and the DOP Warsaw paints
  beyond BUS. The letters of the regulation's chapter 9 (`data/road_letters.json`) are laid on the photo one by one,
  since that is how they are painted, and over a tram track they stand apart. On 41 photos of 36 towns 128 of the 136
  words are read, the others being worn through, and nothing else is taken for one; none of those towns has a STOP on
  the road. They are in `MARKING_SYMBOL`, and under `orthophoto.symbols` with the type `word` and their `text`.
- **Speed limits painted on the road are read** (`site/limits.py`): the sign B-33 drawn out into an ellipse, found by
  its white field and its number and believed for its red ring, which is a layer of its own, `MARKING_RED`. The signs of
  one street are read together, as one worn 30 looks like a 50; where no number is clear the sign is drawn without, and
  its `text` is empty. Only one street in the 36 towns has any, three signs in Olsztyn, all read as 30, so how it does
  on others is known from drawn signs alone.
- **Hatched areas are drawn** (P-21, `site/hatched.py`), in the layer `MARKING_HATCHING`: before an island, where two
  lanes part, in the corners of a car park. The rows of stripes are found first, one way or as chevrons, then the
  outline that explains the paint best, and a stripe goes on under a car. `lanes.json` has them under `hatching`, the
  `outline` and what is painted (`shape`); an entry with `"edited": true` is kept. On the 41 photos 200 are read and 196
  of them are hatched areas (the others: a railing's shadow, a railway, a crane, and one that cannot be told). Some 18
  are missed: worn, in deep shade, or a narrow strip of short stripes along a kerb. The site map shows them from
  1:500, as it does the lane lines.
- **Bicycles and wheelchairs are looked for everywhere on the ground** (`site/pictograms.py`), on the cycle paths and
  in the car parks beside the road too, by sliding their drawings over it in every direction: a wheelchair stands
  across its bay and a bicycle along its own path, so the course of the road says nothing about them. What a plain disc
  fits as well (the roof of a car, a lid) is neither, and a wheelchair on the blue ground of its bay is believed
  sooner. On the 41 photos 276 are read and 273 of them are what they are taken for. Not looked for: the small bicycle
  of a cycle path, whose strokes are about one pixel wide.
- **Lane lines run on through the junctions.** The lines of a turning lane cross the lanes that go straight on, along
  no road, and a stroke along no road was dropped before the strokes were chained, as was one in the midst of parallel
  ones: many a line ended where the junction began. Now such a stroke stays where it carries on a line that is beyond
  doubt, or is one of a regular row of dashes with some that are. A dash that runs into the side of a car, and two
  lines that meet at their ends, were one crooked stroke, and are cut apart at the corner. The thinning wiped out lines
  two pixels wide that ran at 45 degrees, as every turning lane does somewhere, and is replaced by one that does not.
  In the even shade of a building paint counts from 1.4 times the brightness of its ground, for twice in the sun, and
  what only the blue sky lights is no coloured ground. A solid line that was left in two where another one crosses it
  is drawn in one again: across up to 4 m, where the photo shows the paint between the halves and both have passed the
  check. A turning line can still end where it crosses another one right on a dash.
- **A broken edge line beside a bay or an entrance paved otherwise is known by its beat** of one metre of paint and one
  of road (P-7a, P-7c): it has asphalt on one side only, as a kerb has, and went with the kerbs. That gives back 271 m
  in 8 of the 36 towns, all of it looked at and real.
- **A short line unlike the photo's paint has to be in another year's photo too.** With less than 15 m of paint, and
  duller, broader or of another colour than the paint around, it is mostly the side of a car or a tram, a branch, or a
  strip of sun: 1.9 km fewer in the 36 towns, where of 48 judged that go 41 are no lane line, 4 are other paint and 3
  are real.
- **A line ends where it leaves its course.** Past its last gap lay the roof of a car, a mast, a kerb, a railway
  sleeper or the end of another line, and the line was drawn on to it. Now it is parted at a gap over which it turns
  by 12 degrees or more in a bend tighter than 22 m, as only a row of three dashes or more may, and where a row with a
  steady beat ends in a dash that is off the beat and turns away. Paint under 3 m long that stands by itself is no line
  either. On the 41 photos this takes out 151 pieces, 416 m, and all were looked at: some 15 of them, 24 m, were lane
  line, and 8 cannot be told.
- **With these four there are 50.4 km of lane lines in the 36 towns, for 49.0 km without.** Of 90 places drawn at
  random on the lines of all 41 photos before the last of the four, and judged without knowing which reading they came
  from, 82 lie on a lane line, 2 on other paint, 4 on no paint and 2 cannot be told; of 90 on the lines before any of
  them it was 78, 5, 6 and 1.
- **A double line is drawn as the two lines it is** (`site/doubles.py`): P-4, two continuous ones, and P-3a, P-3b and
  P-5, where one or both are broken. They lie 0.12 m apart, two pixels of the photo, and were traced as one wide line,
  in which the dashes of the broken one were lost. Now the brightness across every traced line is compared with that of
  one line of any width and of two side by side, both as blurred as this photo is. Where the two explain it better,
  each is read and drawn by itself with its own dashes, also where a car or worn paint hides them for a few metres, and
  what is left of the line before and after them stays single. In `lanes.json` a double line is two entries, both with
  its sign. Of the 50.4 km in the 36 towns 5.5 km are double. Of 90 places drawn at random on such lines of all 41
  photos, and judged without knowing the answer, all are double lines; of 120 on the other lines none is one that was
  missed. Looked at one by one, 435 of the 447 stretches have every dash and gap where the photo has it; in the other
  12 one or two dashes are wrong, most of them at tram tracks and beside cars. In a photo of 10 cm pixels about 4 % of
  the double lines stay one.
- **What looks like a lane line is checked before it is drawn** (`site/lane_check.py`). From above, the side of
  a tram, a parked car, a roof, a barrier and a kerb can all pass for paint, and two witnesses now have their
  say about every traced line. The county's 1:500 base map (BDOT500, through GUGiK's public view service, which
  is only asked: nothing of it is kept) knows where the carriageway ends, and a line on a kerb or off the
  carriageway goes. Paint has the same ground on both sides, and an edge has not: a stroke whose sides differ
  goes when at least two photos of other years show the place and none of them shows it as paint. A regular row
  of dashes stays, and a line is cut where its paint ends. What was left out is listed in `lanes.json` under
  `orthophoto.checked.left_out` with the reason (`survey` or `edge`), and the user is told how much it is. On
  the three labelled sites the check takes out 430 of the 511 m that are no lane line and none of the 111 m
  labelled real. Some 9 % of the kept strokes are still no paint, for about a quarter before: of 139 drawn at
  random in 16 towns that neither the tracer nor the check was made on, 110 are lane lines, 17 other paint
  (parking bays, zebra stripes, the stem of an arrow) and 12 none (edges of roofs, kerbs, branches and their
  shadows, a car, a mast). Of 44 strokes it leaves out in eight of those towns, two are lane lines. Of 40 towns
  looked at the base map names its surfaces in 22, is only drawn in 15 and is missing in 3 (Poznań, Białystok and
  Koszalin), where only the photos are left to judge by; since a busy county server can send an empty drawing, an
  empty one is asked for twice.
- **The arm of a signal mast is no lane line.** It is as bright as paint, has the same asphalt on both sides and
  lies on the carriageway of the base map, so the check let it pass. Now a stroke that runs steeply over another
  line, while the paint around and the nearest street run the other line's way, must be paint in two other years
  as well: a mast hangs above the road, so a photo taken from elsewhere shows its arm elsewhere. In 36 towns this
  takes out 41 strokes, 267 m: 25 mast arms, the frames of solar roofs, two tram rails, a branch and three lines
  of car parks, and no lane line. Two photos can be taken from the same place, so an unbroken line across the lane
  lines of a street is not believed whatever they show: 26 more, 179 m, none of them paint.
- **Paint on pale concrete and between worn tracks is no edge.** It is hardly brighter than its ground, or darker
  ground lies on one side of it, and the border of a hatched area has paint on one side in every year; the check
  took all of these for the edge of something. Now such a line stays when it has 6 m of paint or more and the
  brightness, the colour and the width of the paint on the rest of the photo. In 36 towns that gives back 328 m:
  253 m of lane lines and borders of hatched areas, 24 m of other paint, 21 m unclear and 30 m of no paint.
- **Asphalt is known by the colour the road has in the photo, not by being grey.** A lane line has asphalt on
  both sides, and only colourless ground passed for asphalt; but many a photo has a cast, and over 20 towns the
  tracer knew 22 to 72 % of the carriageway for asphalt and dropped the lines on the rest. Now a pixel is held
  against the road's own colour in that photo at the same brightness, since the shade is bluer than the sun;
  ground the photo's vote is sure of counts whatever its brightness, such as a patch or a paler lane; and paint
  counts as ground only on the carriageway. It knows 75 to 88 % now, and the painted metres left after the check
  rose from 18,704 to 22,305 in those towns (Radom 235 to 750, Rzeszów 1,103 to 1,623, Częstochowa 852 to
  1,448), hardly at all in the cities the old rule was made on (Kraków 1,345 to 1,362, Warszawa 1,380 to 1,383).
  Of 88 added strokes drawn at random 61 are lane lines, 3 are borders of cycle paths, 22 are no line and 2 are
  unclear; some 40 m of real line went.
- **An edge line beside a kerb stays where the base map is only drawn.** With nothing to say which side of an
  outline is road, every line along one went as a kerb, and the painted edge lines and the short dashes beside
  parked cars went with them: 77 m of 487 m left out, drawn at random in 16 towns and judged by eye, were real,
  all of them in such towns. Now such a line stays when it looks like the paint of its own photo, and a kerb,
  which is duller, broader or of another colour or has different ground on its two sides, still goes. Over the 20
  towns it was made on that gives back 304 m, nearly all in three (Toruń 1,125 to 1,259, Rzeszów 1,616 to 1,706,
  Gdańsk 1,984 to 2,055), and 29 of the 38 strokes that came back are real. It does less well elsewhere: 76 m in
  five of 16 more towns, 15 of them real, 3 of a reserved bay, 24 of pale kerb and 34 that cannot be told from
  above.
- **The street reader takes 6 to 16 s a site, for 15 to 213 s before.** It placed every pixel of the box around
  a street along the street's line, and the box around a long street that runs aslant is mostly houses; now
  only the pixels of the strip it reads are placed. The numbers it gives are the same on 1,011 streets of 21
  sites.
- **Lane lines no longer depend on Overpass.** When OpenStreetMap's Overpass service refused, the site got no
  lane lines at all, painted or not. Now the lane tags of the last fetch are used, or, where there are none, the
  lines painted on the photo alone, and the user is told which.

## 0.9.11 (2026-12-22)

Fixes sites with a bridge that could not be exported.

- Where GUGiK's surface model gave the heights of a bridge's deck, the CAD export and the report of a print
  failed with `KeyError: 'layer.deck_heights'`: the source had no name to be listed under. A site already fetched
  exports as it is, without a new fetch.

## 0.9.10 (2026-12-19)

A first compliance check: the building against the Warunki Techniczne and the plan's limits, as an aid, never a
verdict.

- Adds the fifth server, **`archi-compliance`**, with `check_compliance` (a model, its site job and its project)
  and `describe_rules`, plus the resource `archi://rules`. The design is in `docs/compliance-checks-design.md`;
  this release builds its items K0 and K1.
- **Rules are data, per edition of the regulation**: `pl-wt-2026` (Dz.U. 2026 poz. 1579, in force since
  1 December 2026, the default) and `pl-wt-2002` (for applications filed before that, or where the investor
  elects the old rules until 20 March 2028), plus the shared `pl-other` family for the road act and the plan's
  limits. Which edition applies is the first thing the result asks the user to confirm.
- **Three outcomes, and every rule ships `unverified`.** A rule is pass, fail or unchecked, and an unchecked
  rule names the fact or data it lacks. Until an architect has verified a rule against the consolidated text,
  a failing measure is reported as a **warning**, never a failure; the result says so and repeats that the
  statement under art. 34 ust. 3d stays the designer's.
- The site family: distance from a wall with openings (measured from the opening's edge in 2026, from the wall
  face in 2002) and from a blind wall to the neighbour's boundary, **per wall and only against the boundary the
  wall is turned towards** — a wall running square to the boundary does not face it, and the plot's frontage is
  left to the road setback; the narrow-plot test (whether a 16 m square fits, by exact polygon erosion over a
  rotation sweep, cross-checked against a MILP in the tests); distance to forest; setback from a public road by
  category; rainwater kept on the plot.
- The limits family: site coverage, above-ground intensity, height after WT § 6 (from the ground at the entrance
  door to the highest roof element, railings and chimneys left out) and the biologically active share, against
  the limits confirmed in the project or, failing that, read from the general plan at the plot with its zone
  symbol and whether the plan is adopted or a draft.
- Gate K: the edition, the building kind, the height group (N, SW, W, WW), the fire category and the room
  functions are derived where the model allows and listed under **to confirm**; facts the user gives are kept
  in `05-checks/facts.json` and a later check with changed facts supersedes the earlier one.
- Each check writes `05-checks/<timestamp>/issues.json`, `report.md` in the language setting, and a site plan
  with the walls coloured by result. The result stays under 600 tokens; `tests/test_token_budget.py`, promised
  by the plan since A1, now exists and measures it.
- Fixes `open_project` crashing on a project whose site holds a placed model (it read the placement's source
  from the wrong level of `project.json`).

## 0.9.9 (2026-12-18)

Archi keeps itself up to date.

- At the start of a Claude session, Archi checks for a newer version, **at most once a day**, and installs it in
  the background. Starting Claude never waits for it. A session keeps the version it started with, so the next
  session says once that the newer version is installed and loads when Claude starts again.
- **It never restarts Claude**: that would close every running session. `/archi:update` still does the restart.
- Resuming, clearing or compacting a conversation does not check again.
- Off: set `ARCHI_AUTO_UPDATE=0`, or create an empty file `auto-update.off` in
  `~/.claude/plugins/data/archi-archi-tools/`. A session loaded with `--plugin-dir` is left alone.

## 0.9.8 (2026-12-18)

The print leaves the computer: to your own machine, or to a bureau.

- Adds the fourth server, **`archi-printer`**, which drives the interface a printer already runs: **Moonraker**
  (Klipper, so most Creality and Voron machines), **PrusaLink** (MK4S, XL, Core One) and **OctoPrint** (anything
  with a USB port behind it). It works out for itself which of the three answered at the address.
- **Upload and start are two calls, and stay two.** `upload_job` puts the G-code on the printer and starts
  nothing; `start_print` starts it, and the skill requires an explicit yes in the conversation first — a yes to
  the scale is not a yes to this, and neither is "just print it" in the first message. A machine that is
  already printing, in error or offline is refused with its own state rather than interrupted.
- `printer_status` reports the machine's own words — state, temperatures, progress, the running file — with a
  figure the printer did not state left out instead of shown as a zero. `cancel_print` needs `confirm`, because
  stopping throws the part away.
- Files go over with the job id in front of their name, so a plate found on the printer's screen three days
  later still traces back to a model.
- Bambu over LAN is **not** supported: its protocol is undocumented and could not be tested here, so the server
  says so and points at Bambu Studio instead of guessing.
- Adds **`make_print_pack`** for the architect who owns no printer: `04-pack/` and one zip holding the part
  files, the plate layout, the previews and an order sheet — the scale, the quantity, the thinnest wall and
  narrowest gap the print must hold, and how the parts stack. It states no price, no print time and no machine:
  a bureau quotes its own, and a guess here would only mislead. The sheet is written in the language setting,
  with Polish decimal commas.
- Tested against a stand-in printer that answers each of the three documented APIs. No real machine was driven
  from a test, and none should be.

## 0.9.7 (2026-12-18)

Slicing in the slicer you already have, and resin parts prepared for the one that cannot be driven.

- Adds the third server, **`archi-slicer`**. `find_slicers` looks where each program actually installs and asks
  it for its version, so a slicer that will not answer its own command line is reported as undrivable rather
  than tried and failed later. Five are known, in three command-line families: OrcaSlicer, Creality Print and
  Bambu Studio (Orca), PrusaSlicer, and the Cura engine.
- Adds **`slice_plates`**: runs your slicer on the job's plates and writes one G-code per plate into
  `03-slice/`, with the print time and filament as **the slicer's own estimate**, read back out of the file it
  wrote. The slicer knows your machine's acceleration; Archi does not, and does not pretend to.
- **Archi writes no print profile.** Yours is tuned to your machine, your filament and your room, so
  PrusaSlicer and the Cura engine are given your own exported profile and refuse without one instead of
  guessing. The Orca family can slice a 3MF that already carries its settings.
- Adds **`prepare_resin`** for resin printers, whose slicers have no command line at all: it tilts the parts
  off the plate, hollows them to a wall you state, and cuts the drain holes at the low points *after* the tilt,
  where the resin actually collects. It reports the resin saved and lists what to set in Chitubox or Lychee —
  with their hollowing switched off, because the part already is hollow. Exposure and lift speed depend on the
  resin and the room, so they are listed as settings to enter, not guessed.
- The two routes point at each other: a resin profile is turned away from `slice_plates`, and a filament one
  from `prepare_resin`, each with the reason and the other tool's name.
- Nothing here talks to a printer. The files are the result.

## 0.9.6 (2026-12-18)

Massing from a freehand sketch.

- Adds **`read_sketch`**: a sketch has no dimensions, no title block and no wall pairs, so this route promises
  much less than `read_drawings` and says so. You give one length — the width, the depth, the longest side, or
  one storey's height on an elevation sketch — and everything follows from it. Closed outlines become blocks, a
  number written inside a block is that block's number of storeys, and corners that miss by a little are
  closed, because a hand misses. Out as `massing.ifc` (blocks as `IfcBuildingElementProxy`, marked massing),
  `massing.dxf` and `massing.obj`, with a report that opens by calling it a concept and not a building.
- A sketch whose outlines are not closed gets a refusal with the reason, not an invented shape.
- The massing goes into the print chain and onto a site like any other model.

## 0.9.5 (2026-12-18)

Drawings to a building model: the second server, `archi-image`.

- Adds **`read_drawings`** and **`build_model`**, with one gate between them. A set of drawings — a DXF, a PDF
  drawn in CAD, or a scan — becomes a scaled DXF per sheet and then a building: walls with their real
  thickness, doors told from windows told from plain openings, rooms with the name written inside them and the
  clear area between the wall faces, stairs, grid axes. Out as `model.ifc` with walls as walls
  (`IfcWallStandardCase` with an axis and a body, so Archicad and Revit edit them), `model.dxf` and
  `model.obj`, and the print chain runs on the IFC unchanged.
- **The scale is measured, not taken on trust.** A dimension string is the architect's own statement of a real
  length, so Archi measures the line it belongs to and divides, over every dimension on the sheet, and reports
  the spread; a sheet whose dimensions disagree by more than 2 % is flagged as a bad copy. A title block is
  used only when nothing can be measured, and the result says so — a photocopy at 94 % keeps its title block
  and loses its scale.
- **What a drawing does not say is never invented.** A plan carries no heights at all, so every storey height
  is the architect's or a marked default; each element carries where it came from and what about it was
  guessed, and `02-model/report.md` lists the lot. The tools call the result a draft of the existing state,
  not a survey, in those words.
- Adds the **`modelling-from-drawings`** skill and the **`/archi:drawings`** command.
- Tracing a scan needs a neural network and torch — gigabytes — so it is the **`scans` extra**, not a
  dependency: an architect who only prints models never downloads it, and without it the tool says what to
  install instead of failing. `archi://drawings/tracer` reports whether it is there.

## 0.9.4 (2026-12-18)

The helper layer: Archi remembers which work belongs to which building.

- Adds **projects**. A job is one piece of work on one thing, and nothing joined the site, the model and the
  print of the same building, so every new session had to be told all of it again. `open_project` opens the
  project an architect names — by its name or a word of it — or starts one; `update_project` records what it
  now has: the site job, the model, what the plan allows, a line worth keeping. A project holds no geometry
  and copies nothing: everything it reports is read from the job folders as the call runs, so a job you
  deleted is reported gone rather than remembered. The list is the `archi://projects` resource.
- Each project gets a **glance page** in its folder: where the work stands and the one thing to do next, on a
  page Archi writes itself, so looking at a project costs no tokens. The settings app lists the projects and
  opens them, and now shows the asset library too.
- Adds the commands **`/archi:context`** (surroundings for a place), **`/archi:print`** (a building as a scale
  model), **`/archi:model`** (your model on its real site) and **`/archi:project`** (open or continue one),
  beside `/archi:update`.
- Names with Polish letters now become sensible ids: a project called *Mokotów house* is `mokotow-house`, not
  `mokot-w-house`. Assets too.

## 0.9.3 (2026-12-18)

An asset library: the things that make a site read as a place.

- Adds **`add_asset`**: a mesh file of your own — a tree, a car, a person, a bench, a piece of furniture —
  goes into `~/Archi/assets/` at its real size. Archi ships none: licences differ and this is not a model
  shop. What the library promises is that the size is real (the file's units and up axis are converted on the
  way in and the conversion is recorded), that where it came from and under what licence is written down, and
  that whether it could be printed has been measured rather than assumed. The source file is copied, never
  moved or changed, and an asset whose size is not a plausible real size is turned down with the units to pass.
- Adds **`place_assets`**: copies on a fetched site, standing on the ground, turned as you ask. Each copy is
  a line in the job's `00-gis/assets.json`, which you can edit or delete by hand; the geometry stays in the
  library and the exports instance it when they write, so forty cars cost forty lines rather than forty copies
  of a car. They go into the OBJ, the glb, the 3dm and the DXF on one `ASSETS` layer, which is what an
  architect switches off. Not in `site.ifc`, which is the surroundings as they are measured. A printed site
  model does include them, but only an asset the library measured watertight and in one piece, and only when it
  is big enough at that scale to come out as the thing it is: half a car on a tile seam is worse than no car,
  and `build_site` says which it left out and why.
- The library is a resource, `archi://assets`.

## 0.9.2 (2026-12-18)

Printing on any printer, not only Creality.

- Printer profiles now say which **`technology`** they are: `fdm` (filament) or `sla` (resin). The catalogue
  grows from 2 profiles to 12 — Creality K2, K2 Pro and Ender-3 V3, Bambu Lab A1, P1S and X1 Carbon, Prusa
  MK4S, Core One and XL, and the resin machines architects actually buy: Elegoo Saturn 4 Ultra and Mars 5
  Ultra, Anycubic Photon Mono M5s. Bed sizes come from the makers' own figures and none of them is calibrated;
  check one against your machine before trusting a plan that says a part just fits.
- **The checks read resin the way resin fails.** A narrow gap holds resin that will not drain and webs as it
  cures, rather than fusing. A downward face is the normal case, because the part prints tilted on supports, so
  it is measured but no longer warned about. A part over 20 cm³ is reported as solid, with the shell thickness
  and the drain holes to give it in the slicer.
- A resin printer of your own needs `technology: "sla"`, `bed_mm` and `pixel_mm` (the screen's pixel) instead
  of a nozzle; its wall and gap limits are the resin defaults, which the pixel does not set — the pixel is the
  finest detail the machine draws, while the thinnest wall that survives washing and handling is a property of
  the resin. The settings app can add one.

## 0.9.1 (2026-12-18)

Context first: the surroundings of a particular project, not a patch of city.

- Adds **`place_model_on_site`**: the architect's own IFC on a fetched site. It reads the model's own survey
  point (`IfcMapConversion`) when there is one, or takes a point and a rotation, or puts the model in the
  middle of the plot and says that this is a guess. It reports how far the building stands above the ground
  around it, the cut and the fill its base would need, how much of the footprint lies on the plot, and which
  existing buildings it covers — usually the one being replaced, which stays in the site data until you delete
  it from `00-gis/buildings.json`. The source export is never changed, and deleting `00-gis/project.json`
  takes the model out again.
- The placed model goes into the OBJ, the glb, the 3dm and the DXF on its own layer (`PROJECT_BUILDING`), with
  **the ground under it flat at the building's base** — the floor of the cut, with the terrain around it
  keeping its relief. It is left out of `site.ifc`: the architect already has the building, and it is the site
  that goes into their model. A printed site model does not include it either, and now says so.
- Adds a **glTF export** (`site.glb`), written by default: one object per layer, Y up as Blender, Twinmotion,
  Enscape, Unreal and web viewers expect, and with `texture=true` the orthophoto baked into the file, so
  nothing has to travel beside it.
- Every site export now ends with **one line on what is measured and what is guessed**: where the ground came
  from, and how many building heights are estimates.
- The `building-site-context` skill leads with the design-software route and the map, with the print as one
  more thing the same data can become.

## 0.9.0 (2026-12-18)

Archi is reframed as an architect's helper: the surroundings of a project first, printing as one of three
outputs. See [the remodel plan](docs/remodel-plan.md). Nothing a tool does has changed in this version; what
changed is what things are called.

**Changes you will notice when you update:**

- The **MCP server is now `archi`**, not `archi-print-prep`. Tool ids change with it, so a saved permission
  allowlist that names `archi-print-prep` has to be written again (for example
  `mcp__plugin_archi_archi-print-prep__build_site` becomes `mcp__plugin_archi_archi__build_site`). The tools
  themselves keep their names.
- The skill **`preparing-site-models` is now `building-site-context`**. If you uploaded it to the desktop app,
  upload the new zip and remove the old skill.
- The folder setting's variable is **`ARCHI_HOME`**. `ARCHI_JOBS_DIR` is still read, so an install that hasn't
  been updated keeps working.

Under the hood the Python package is `archi`, with `model/`, `printing/`, `ui/` and `site/` inside it, and the
server folder is `servers/archi/`. Poland stays the only coverage; other countries are deferred, and a site
outside Poland is still turned down with a reason.

## 0.8.1 (2026-12-16)

- Adds the **settings app**: `Archi-settings.cmd` (or `archi-settings`) opens a local page for the jobs folder,
  printer, language and printer address. It needs no model, so it costs no tokens. Choices go to
  `~/Archi/settings.json`, which the server reads on every call, so a change applies at once.
- Adds the `/archi:update` command and `scripts/update-archi.ps1`: pull the newest Archi and restart the Claude
  desktop app so the new server loads.

## 0.8.0 (2026-12-16)

Site models and CAD exports.

- Adds a **diagram** map style: a light olive concept map for boards and presentations.
- Adds a **CAD frame** to the export: your own grid (`crs`, such as PUWG 2000), `origin`, `zero_height` and a
  `clip` outline, so the files fit a model with its own survey point.
- Adds **joining of jobs from a grid** into one CAD export, with each building, tree and parcel once.
- Adds **bridge heights**: crests over water and level railway decks, with deck heights measured from GUGiK's
  surface model.
- Adds **terrain at bridge ends and banks**: flat water with a clean bank edge, terrain diagonals that follow
  slopes, and abutments under the ends of decks.
- Adds **parametric bridges** (sidewalks, railings, piers, pylons, cables, arches) from an editable
  `bridges.json` that marks every guessed parameter.
- Adds a **Rhino 3dm export** with layers, closed building extrusions and user strings, and a separate layer for
  buildings with a guessed height in every 3D format.
- Adds **better guessed heights**: OpenStreetMap `render_height` for register buildings without one, and a
  warning for guessed heights on footprints over 5000 m².
- Adds optional **LoD2 roofs** (`roofs=lod2`) for the CAD export. Buildings GUGiK has no LoD2 model for keep flat
  roofs.
- Adds the GUGiK **orthophoto** as an optional layer and as a texture (`texture=true`) on the terrain and road
  surfaces of the OBJ and 3dm exports.
- Adds **lane markings** as an optional layer: lane lines and zebra crossings from OpenStreetMap lane tags,
  corrected by what the orthophoto shows where it is sharp enough. Stretches the photo hides are kept from
  OpenStreetMap and marked guessed. Edited entries survive a refetch.
- Adds **landmarks** rebuilt from GUGiK's surface model (optional `surface` layer): stepped or meshed roofs,
  spires and open space, in the CAD export.
- Not in 0.8.0: the print model keeps flat roofs, and there is no LiDAR point-cloud input.

## 0.7.2 (2026-12-15)

- Fixes site builds and the CAD export failing on manifold3d 4.0 by keeping it below 4, with a test that every
  manifold3d name Archi uses exists.
- Changes the geometry code to run on manifold3d 4 as well as 3.5.

## 0.7.1 (2026-12-12)

- Fixes buildings missing from site models where GUGiK's 3D models lag behind: they are added from the land
  register, or from OpenStreetMap where it has none, with estimated heights marked as such.

## 0.7.0 (2026-12-12)

- Adds a layer per kind of element to the CAD export: sidewalks split into squares, footpaths and cycleways, and
  car parks, water, slopes, spot heights and buildings on the plot on layers of their own.
- Changes site models to build on flat terrain unless a relief is asked for.

## 0.6.0 (2026-12-12)

- Adds sidewalks, greenery in three levels and scanned trees to site models, maps and CAD exports, with a 2D
  site plan DXF in drawing line weights.
- Fixes print tiles left with open edges or tiny closed pockets where solids touch.

## 0.5.2 (2026-12-09)

- Adds bridges and viaducts to site models, maps and CAD exports; crests over the ways beneath bridge decks,
  placeholder decks for bridges with both ends outside the area, and fills under low decks.
- Adds `datum_h` so jobs of a grid meet flush, and settings for the tile and area limits.
- Fixes slow and runaway site builds by running each tool call in its own process, with a hard stop and a limit
  on parallel calls, and removes empty bodies from site tiles.
- Fixes terrain heights the elevation service skipped past 1000 points per request, dual carriageways merging
  into one, and road edges stepping along the terrain grid in the CAD export.
- Fixes the printability check of site tiles failing on walls near a cut side.

## 0.5.1 (2026-12-03)

- Fixes the viewer in the Claude desktop app by sending its models and map pages with the tool result, and
  offering file paths to copy where it can't open files.
- Adds plates shown on their beds.
- Changes Polish output to architects' vocabulary and names the precinct in parcel labels.

## 0.5.0 (2026-12-03)

- Adds the **Archi viewer**, an MCP App that shows models in 3D, thickness checks, previews, map pages and plates
  in the chat, with buttons that open the files.

## 0.4.1 (2026-12-03)

- Fixes thin building slivers at the site model's edge, site check advice, the plot missing after partial
  refetches, and map sheets overwriting each other.

## 0.4.0 (2026-12-03)

- Adds **site maps** with parcels and zoning, streets from OpenStreetMap and road parcels in site models, and a
  README tutorial.
- Fixes site tiles that broke apart after saving where a groove crossed a seam.

## 0.3.3 (2026-12-02)

- Fixes thin wedges and edges at tile seams by squaring off walls that cross a seam at an angle.

## 0.3.2 (2026-12-02)

- Fixes thin strips along tile seams by trimming buildings and terrain that a cut would leave narrower than a
  wall.

## 0.3.1 (2026-12-02)

- Fixes site builds stalling on dense areas by nesting building prisms only within groups of touching buildings.
- Adds progress updates and cancellation, so long tool calls keep Claude waiting and stop when cancelled.

## 0.3.0 (2026-12-02)

- Adds **language support**: checked Polish translations of reports, previews and messages, and answers in any
  language.

## 0.2.0 (2026-12-01)

- Adds a printer question to the setup prompt and saves the answer as the default printer.
- Adds **dynamic scaling**: prints take any scale from 1:20 to 1:5000, or one picked to fit the bed or a target
  size.

## 0.1.0 (2026-12-01)

- First version: the print-prep MCP server and printing skill that turn Archicad and Revit IFC exports into
  printable parts, site models of places in Poland from GUGiK open data, and the Claude Code plugin packaging.
