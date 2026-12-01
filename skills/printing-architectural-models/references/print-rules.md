# Print rules

Starting defaults for a 0.4 mm FDM nozzle. They are not calibrated yet; a test print sets the real values.
Read the current values from resource `archi://printers`.

| Profile | Bed (mm) | Min wall | Target wall | Min gap |
|---|---|---|---|---|
| creality-k2-0.4 | 260 x 260 x 260 | 0.8 mm | 1.2 mm | 0.5 mm |
| creality-k2-pro-0.4 | 300 x 300 x 300 | 0.8 mm | 1.2 mm | 0.5 mm |

The user's printer, chosen at setup (plugin setting `printer`), is marked `"default": true` in the resource.

### A printer with no profile

Add it to `printers.json` in the jobs folder, next to any profiles already there, then set it as the user's
printer with `/plugin configure archi@archi-tools`:

```json
{
  "creality-ender-3-v3-0.4": { "name": "Creality Ender 3 V3, 0.4 mm nozzle", "bed_mm": [220, 220, 250], "nozzle_mm": 0.4 }
}
```

Only `name`, `bed_mm` (X, Y, Z build volume) and `nozzle_mm` are needed. Values left out follow the defaults
above, scaled to the nozzle: minimum wall 2 × nozzle, target wall 3 × nozzle, minimum gap 1.25 × nozzle. Give
`min_wall_mm`, `target_wall_mm` or `min_gap_mm` only after a test print. Ask the user for the build volume
rather than guessing it from the model name.

## What the minimums mean in the building

The tables show the presets; any scale works the same way. At 1:N, 1 m is 1000 / N mm on the model, and the
thinnest wall that prints is the minimum wall × N / 1000 in the building (at 1:150 that's 12 cm).

| Scale | 1 m on the model | Thinnest wall that prints (0.8 mm) | Narrowest gap that stays open (0.5 mm) |
|---|---|---|---|
| 1:100 | 10 mm | 8 cm | 5 cm |
| 1:200 | 5 mm | 16 cm | 10 cm |
| 1:500 | 2 mm | 40 cm | 25 cm |

Typical elements:

| Element | Real size | 1:100 | 1:200 | 1:500 |
|---|---|---|---|---|
| Exterior wall | 30 cm | 3.0 mm | 1.5 mm | 0.6 mm, thickened |
| Partition | 10 cm | 1.0 mm | 0.5 mm, thickened | 0.2 mm, thickened |
| Floor slab | 25 cm | 2.5 mm | 1.25 mm | 0.5 mm, thickened |
| Column | 30 x 30 cm | 3.0 mm | 1.5 mm | 0.6 mm, thickened |
| Railing | 5 cm | 0.5 mm, thickened | left out by default | left out by default |
| Mullion (IfcMember) | 5 cm | 0.5 mm, thickened | 0.25 mm, thickened | left out by default |

## What prepare_model does with thin elements

`thin_policy`:
- `thicken` (default): grows the element to the target wall (1.2 mm). Straight walls, slabs and columns grow
  across their thickness only, so their length, height and openings stay put. Curved or L-shaped elements get a
  uniform offset.
- `drop`: leaves thin elements out.
- `keep`: leaves them as they are. They will likely break or not print; check_printability marks them red.

Elements whose largest dimension is under twice the minimum wall are too small to print and are left out,
unless the policy is `keep`.

Thickening a whole class changes how the model reads: at 1:500 every partition becomes a 60 cm wall. When most
thin elements are partitions, suggest dropping them (`drop_classes`) or printing at a larger scale instead.

## Defaults per scale (resource `archi://scales`)

| Scale | Left out by default | Storeys |
|---|---|---|
| 1:100 | furniture, MEP (IfcDistributionElement), transport, coverings, site, windows, doors | one part per storey, roof as a lid |
| 1:200 | the same, plus railings | one part per storey, roof as a lid |
| 1:500 | the same, plus stairs, ramps and members | one piece |

Windows and doors are left out at every scale, so openings print open.
Passing `drop_classes` replaces the default list; include the defaults you still want.

## Parts and floors

- Each storey part starts at the underside of its floor slab, so it stands on its own slab and the storey
  below is open at the top. Floors lift off to show the plan.
- A roof in the top storey is cut off as its own part, printed flat as a lid.
- The base (default 3 mm) goes under the bottom part, with a 3 mm margin around the footprint.

## Printability check

| Result | Meaning |
|---|---|
| pass | Closed solid, fits the bed, no surface under the minimum wall, no gaps under the minimum gap |
| warn | Small thin spots (under 2 mm² in total), gaps that will fuse, pieces not touching the bed, or more than 50 mm² facing down (cantilevers need supports; short window heads bridge) |
| fail | Not a closed solid, does not fit the bed, or more than 2 mm² under the minimum wall |
