# Site data: sources, accuracy, limits

All data is free for any use (Polish open geodata). Sources, fetch dates and licences are saved in the job's
`00-gis/sources.json` and printed in the job report.

| Layer | Source | What it is | Accuracy on the model |
|---|---|---|---|
| Terrain | GUGiK elevation model (NMT), sampled through the point height service | 1 m grid from laser scanning, PL-KRON86-NH heights | Decimetres: under 1 mm at 1:500 |
| Buildings | GUGiK 3D buildings, LoD1, per county | BDOT10k footprints with courtyards; one height per building from laser scanning | Footprints good; complex buildings get one flat roof at their highest point |
| Roads | BDOT10k carriageways (`OT_SKJZ_L`), per county | Centrelines with measured surface width where recorded | Widths without a measurement use a default per road class |
| Plot | ULDK parcel register | Parcel outline | Cadastral |
| Address | GUGiK geocoder (UUG) | Address to EPSG:2180 point | Address point, usually at the entrance |

The first fetch in a county downloads its buildings (5-50 MB) and its carriageway layer (only that layer, a few MB)
into `<jobs folder>/_cache/`; later fetches in the same county are fast. Cached files are reused for 180 days.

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
- Roads are 0.6 mm grooves (three 0.2 mm layers), kept at least one minimum gap away from buildings.
- Contour steps are whole 0.2 mm layers. At 1:500 a 0.5 m contour is a 1 mm step.

## Presets

| Terrain | Looks like | Use for |
|---|---|---|
| `contour` | Stepped layers, like a cork or card model | Most site models (default) |
| `minimal` | Two or three broad steps | Concept models, small scales |
| `exact` | Smooth surface | Sloped sites; slice with variable layer height |
| `flat` | Level plinth | Massing studies, flat towns |

## Limits

- Poland only. Each side of the area must be 20-1500 m.
- LoD1 has no roof shapes. A tower on a podium comes out as one block at the tower's height.
- Tiles have no alignment pins yet.
- Bridges and tunnels are left out of the road grooves.
- Contour and exact terrain in dense blocks can keep a few mm² of thin area at sharp building corners and along tile
  seams; `check_printability` marks them red.

## Size per scale (260 mm bed, 5 mm margins, so 250 mm per tile)

| Scale | Ground covered by one tile | 1 m on the model |
|---|---|---|
| 1:200 | 50 m | 5 mm |
| 1:500 | 125 m | 2 mm |
| 1:1000 | 250 m | 1 mm |
