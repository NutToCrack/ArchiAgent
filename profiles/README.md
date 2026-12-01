# Slicer presets

`archi-slicer` (not built yet) will load its presets from this folder:

- `machine.json`: the printer, e.g. Creality K2 with a 0.4 mm nozzle
- `process.json`: layer height, walls, infill, supports
- `filament.json`: the filament you calibrated

Export them once from Creality Print (5.0 or later; an OrcaSlicer fork) after calibrating, and commit them here.
`printer_model` in the presets must match the printer, or slicing can fail. Pin the Creality Print / OrcaSlicer
version you exported from, and re-check the command-line flags after every update.
