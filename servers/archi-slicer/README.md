# archi-slicer

Slices Archi's plate files in the slicer the architect already has, and prepares resin parts for the slicers
that have no command line.

It brings no slicer with it and invents no print profile. A print profile is the one thing an architect has
already tuned for their machine and their filament, and a model that silently reslices it with Archi's idea of
a profile is worse than one that asks. So this server finds the slicers that are installed, runs the one the
user picks with the user's own configuration, and reports what the slicer said: time, filament, layers.

Resin is different and says so: Chitubox and Lychee have no usable command line, so for an SLA profile the
server prepares the parts instead — tilted, hollowed to a wall thickness, with drain holes at the low points —
and writes the settings to use, which the architect enters once.
