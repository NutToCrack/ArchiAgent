"""Resin parts prepared for a slicer that cannot be driven: tilted, hollowed, drained.

Chitubox and Lychee have no usable command line, so for a resin printer Archi does the part of the work that is
geometry and hands over the rest as settings to enter. That split is honest in both directions: the geometry is
done properly and verifiably here, and the exposure times, which depend on the resin, the machine and the room's
temperature, are left to the person who owns all three.

What is done here:

- **Tilt.** A part lying flat on the plate peels across its whole area at once, which is how a plate comes
  loose. Tilted, the peel is a line that moves, and the suction never builds.
- **Hollow.** A solid architectural model is a brick of resin: it costs a fortune, cures unevenly and warps as
  it shrinks. A shell of a known thickness costs a tenth of that.
- **Drain holes.** A hollow part with no hole is a sealed bag of liquid resin that bursts in the wash or cures
  into a rattle. The holes go at the low points, which is why they are cut after the tilt and not before.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from archi.config import ArchiError

TILT_DEG = 20.0
WALL_MM = (1.0, 4.0)
HOLE_MM = (2.0, 6.0)
SPHERE_SEGMENTS = 32


@dataclass
class Prepared:
    """One part, ready for the resin slicer."""

    name: str
    tilt_deg: float
    wall_mm: float
    holes: int
    hole_mm: float
    volume_before_cm3: float
    volume_after_cm3: float

    @property
    def saved_share(self) -> float:
        return 0.0 if not self.volume_before_cm3 else 1.0 - self.volume_after_cm3 / self.volume_before_cm3

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "tilt_deg": round(self.tilt_deg, 1), "wall_mm": round(self.wall_mm, 2),
                "holes": self.holes, "hole_mm": round(self.hole_mm, 1),
                "resin_cm3_before": round(self.volume_before_cm3, 1),
                "resin_cm3": round(self.volume_after_cm3, 1),
                "saved_share": round(self.saved_share, 3)}


def can_hollow() -> bool:
    """Hollowing needs manifold3d 4's Minkowski difference, which is an erosion done exactly."""
    import manifold3d as mf

    return hasattr(mf.Manifold, "minkowski_difference")


def tilt(solid: Any, degrees: float = TILT_DEG) -> Any:
    """The part turned off the plate, about its shorter horizontal axis, and set back down on z = 0."""
    if not 0.0 <= degrees <= 45.0:
        raise ArchiError("tilt_deg must be between 0 and 45; past that the supports carry more than the part.")
    if degrees == 0.0:
        return solid
    lo = np.array(solid.bounding_box()[:3])
    hi = np.array(solid.bounding_box()[3:])
    size = hi - lo
    axis = [1.0, 0.0, 0.0] if size[0] <= size[1] else [0.0, 1.0, 0.0]
    turned = solid.rotate([degrees * axis[0], degrees * axis[1], 0.0])
    return turned.translate([0.0, 0.0, -float(turned.bounding_box()[2])])


def hollow(solid: Any, wall_mm: float) -> tuple[Any, Any]:
    """(shell, cavity): the part with a wall of its own thickness, and the void inside it."""
    import manifold3d as mf

    if not WALL_MM[0] <= wall_mm <= WALL_MM[1]:
        raise ArchiError(f"wall_mm must be between {WALL_MM[0]} and {WALL_MM[1]} mm: thinner tears in the wash, "
                         f"thicker is a brick with a hole in it.")
    if not can_hollow():
        raise ArchiError("Hollowing needs manifold3d 4 or newer (this environment has 3.x). Update it, or "
                         "hollow in the resin slicer itself, which does it too.")
    tool = mf.Manifold.sphere(wall_mm, SPHERE_SEGMENTS)
    cavity = solid.minkowski_difference(tool)
    if cavity.is_empty() or cavity.volume() <= 0:
        raise ArchiError(f"A {wall_mm:.1f} mm wall leaves nothing hollow in this part: it is thinner than two "
                         f"walls everywhere. Print it solid, or thin the wall.")
    return solid - cavity, cavity


def drain_holes(shell: Any, cavity: Any, hole_mm: float = 3.0, count: int = 2) -> tuple[Any, int]:
    """Holes from the cavity to the outside, at the part's low points after the tilt.

    Two by default, because one hole drains as slowly as a bottle: the second lets air in.
    """
    import manifold3d as mf

    if not HOLE_MM[0] <= hole_mm <= HOLE_MM[1]:
        raise ArchiError(f"hole_mm must be between {HOLE_MM[0]} and {HOLE_MM[1]} mm: smaller holds resin by "
                         f"capillarity, larger shows on the model.")
    if count < 1:
        return shell, 0
    box = cavity.bounding_box()
    lo, hi = np.array(box[:3]), np.array(box[3:])
    z = float(lo[2])
    spots: list[tuple[float, float]] = []
    middle = (lo[:2] + hi[:2]) / 2
    span = (hi[:2] - lo[:2]) / 4
    offsets = [(-1, -1), (1, 1), (-1, 1), (1, -1)]
    for i in range(min(count, 4)):
        dx, dy = offsets[i]
        spots.append((float(middle[0] + dx * span[0]), float(middle[1] + dy * span[1])))
    tall = float(hi[2] - lo[2]) + 4.0
    cut = []
    for x, y in spots:
        cylinder = mf.Manifold.cylinder(tall, hole_mm / 2, hole_mm / 2, 24, True)
        cut.append(cylinder.translate([x, y, z + tall / 2 - 2.0]))
    holed = shell - mf.Manifold.batch_boolean(cut, mf.OpType.Add)
    return holed, len(spots)


def settings(profile: dict[str, Any], prepared: Sequence[Prepared]) -> list[str]:
    """What the architect still has to set in Chitubox or Lychee, and why Archi does not set it.

    Exposure is a property of the resin, the machine and the room, measured with a test print; nothing in a
    model file can know it, so this says what to look up rather than inventing a number.
    """
    pixel = profile.get("pixel_mm")
    out = [
        "Slicing happens in Chitubox or Lychee: neither has a command line Archi can drive. Everything below "
        "is set once in the slicer; the geometry is already done.",
        "Supports: on, light to medium, touching the tilted underside — the parts arrive tilted, so the "
        "supports have somewhere to stand.",
        "Hollowing and drain holes: already done. Switch the slicer's own hollowing OFF, or it will hollow the "
        "shell again and leave a wall a fraction of a millimetre thick.",
        "Layer height: 0.05 mm is the usual choice for an architectural model; 0.03 mm for a facade with "
        "mullions, which doubles the print time.",
        "Exposure, lift speed and bottom layers: from the resin maker's own figures for this machine, checked "
        "with an exposure test. They depend on the resin and the temperature of the room, so Archi does not "
        "guess them.",
    ]
    if pixel:
        out.append(f"Anti-aliasing: on. This machine's pixel is {pixel} mm, so a wall under about "
                   f"{float(pixel) * 3:.2f} mm is drawn by fewer than three pixels and comes out ragged "
                   f"whatever the exposure.")
    if prepared:
        saved = sum(p.volume_before_cm3 - p.volume_after_cm3 for p in prepared)
        out.append(f"Hollowing saved {saved:.0f} cm³ of resin across {len(prepared)} "
                   f"part{'s' if len(prepared) != 1 else ''}.")
    out.append("Wash and cure: the holes are at the low points as the part sits tilted, so it drains in that "
               "position. Shake it in the wash with the holes down.")
    return out
