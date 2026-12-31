"""make_site_map: the site as a map to scale, a PDF to print and PNG previews, from the job's 00-gis data. Offline.

Pages:
- plan: terrain shading and contours, green areas (woods and lawns, hatched shrubs and hedges) and water,
  sidewalks, carriageways with their kerbs, paths and railways, trees with their crowns as scanned, every parcel
  with its number (land register), buildings, the plot; lines in the weights of a site plan (LINE_MM);
- zoning: one page per kind of plan found over the area: local plans (MPZP), the general plan (adopted, or the
  draft in preparation), drawn in the plans' colours with parcels, buildings and the plot on top, and a legend
  with the plans, the zones and the plot's limits.

The site plan comes in two styles (STYLES): plan, the drawing above, and diagram, a light olive concept map for
boards and presentations: muted greens and greys, solid tree crowns, thin light lines, no shading, no contours and
no hatch. Zoning pages look the same in both.

Pages are drawn at print resolution and written to a lossless PDF whose page size is the paper size, so a print
at 100 % is true to scale.
"""

from __future__ import annotations

import json
import math
import zlib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import shapely
from PIL import Image, ImageChops, ImageDraw
from scipy import ndimage
from shapely.geometry import Polygon
from shapely.ops import polylabel

from ..config import ArchiError
from ..core import ToolOutput, _rel
from ..i18n import current, precinct, tr
from ..jobs import job_dir
from ..render import _font
from . import bridges as bridge_shapes
from . import greenery as green_shapes
from . import roads as road_shapes
from . import geo, kerb_fit, zoning

PAPERS = {"A4": (210.0, 297.0), "A3": (297.0, 420.0), "A2": (420.0, 594.0), "A1": (594.0, 841.0),
          "A0": (841.0, 1189.0)}
MAP_SCALES = (100, 200, 250, 500, 1000, 2000, 2500, 5000, 10000)
DPI = {"A4": 300, "A3": 300, "A2": 200, "A1": 150, "A0": 120}
MARGIN_MM = 10.0
BAND_MM = {"A4": 42.0, "A3": 46.0, "A2": 52.0, "A1": 58.0, "A0": 66.0}
TEXT_MM = {"A4": 2.1, "A3": 2.3, "A2": 2.7, "A1": 3.1, "A0": 3.6}
PREVIEW_PX = 2000
MAP_DIR = "map"
PAGES = ("plan", "zoning")
ZONING_KINDS = ("mpzp", "pog", "pog_draft", "pgt")
GRID_M = {100: 10, 200: 20, 250: 25, 500: 50, 1000: 100, 2000: 200, 2500: 250, 5000: 500, 10000: 1000}
CONTOUR_STEPS = (0.25, 0.5, 1.0, 2.0, 2.5, 5.0, 10.0, 20.0, 50.0)
CONTOUR_BASE = {100: 0.25, 200: 0.25, 250: 0.25, 500: 0.5, 1000: 1.0, 2000: 2.0, 2500: 2.0, 5000: 5.0, 10000: 10.0}

GROUND = (251, 250, 246)
WOOD = (204, 224, 189)
GRASS = (225, 238, 209)
WETLAND = (214, 231, 222)
SAND = (243, 234, 205)
WATER = (183, 213, 239)
WATER_LINE = (104, 157, 212)
CEMETERY = (219, 229, 213)
CARRIAGEWAY = (255, 255, 255)
BRIDGE = (238, 236, 232)  # a deck's edges, beside the way it carries
BRIDGE_LINE = (45, 45, 45)
PATH = (168, 118, 80)
RAIL = (70, 70, 70)
CONTOUR = (205, 165, 125)
CONTOUR_INDEX = (170, 120, 80)
PARCEL = (95, 95, 95)
PARCEL_TEXT = (70, 70, 70)
BUILDING = (158, 158, 158)
BUILDING_LINE = (72, 72, 72)
PLOT = (214, 39, 40)
SIDEWALK = (236, 233, 227)
SIDEWALK_LINE = (110, 110, 110)
KERB = (60, 60, 60)
MEDIUM = (205, 226, 184)
MEDIUM_LINE = (86, 132, 66)
TREE_LINE = (58, 104, 48)
TREE_FILL = (120, 170, 100)
TREE_FILL_ALPHA = 0.22
# line weights on paper, mm, as on an architect's site plan (plan sytuacyjny)
LANE_SCALE = 500  # lane lines and zebra crossings are drawn at this scale denominator and below
LANE_WHITE = (250, 250, 250)
PAINTED = {"red": (222, 148, 134), "blue": (128, 170, 222)}  # ground painted as a whole, by its colour in lanes.json
LINE_MM = {"plot": 0.50, "buildings": 0.35, "tracks": 0.35, "kerbs": 0.25, "bridges": 0.25, "sidewalks": 0.18,
           "trees": 0.18, "contours_index": 0.18, "parcels": 0.13, "green_medium": 0.13, "contours": 0.13,
           "trails": 0.13, "lanes": 0.13}
HATCH_MM = 1.2  # spacing of the hatch over medium greenery
GRID = (110, 110, 110)
INK = (30, 30, 30)
SOFT = (110, 110, 110)

AREA_COLOURS = {("water", ""): WATER, ("landcover", "wood"): WOOD, ("landcover", "grass"): GRASS,
                ("landcover", "wetland"): WETLAND, ("landcover", "sand"): SAND, ("park", ""): GRASS,
                ("landuse", "cemetery"): CEMETERY, ("landuse", "pitch"): GRASS, ("landuse", "playground"): GRASS}
WATERWAY_M = {"river": 8.0, "canal": 6.0, "stream": 2.0, "ditch": 1.0, "drain": 1.0}

RGB = tuple[int, int, int]


@dataclass(frozen=True)
class Style:
    """How the site plan looks: its colours (RGB), line weights on paper (mm) and what it draws."""

    name: str
    ground: RGB
    carriageway: RGB
    kerb: RGB
    sidewalk: RGB
    sidewalk_line: RGB
    building: RGB
    building_line: RGB
    bridge: RGB
    bridge_line: RGB
    grass: RGB
    medium: RGB
    medium_line: RGB
    wood: RGB
    wetland: RGB
    sand: RGB
    cemetery: RGB
    water: RGB
    water_line: RGB
    parcel: RGB
    path: RGB
    rail: RGB
    tree_line: RGB
    tree_fill: RGB
    tree_alpha: float  # how much a crown covers what is under it: 1 hides it
    tree_swatch: RGB  # the crown in the legend
    line_mm: dict[str, float]
    shading: bool = True  # hill shading
    contours: bool = True
    hatch: bool = True  # lines over shrubs; without them shrubs are a plain fill
    tree_outlines: bool = True  # crown outlines and trunk dots; without them crowns are plain fills

    @property
    def area_colours(self) -> dict[tuple[str, str], RGB]:
        return {("water", ""): self.water, ("landcover", "wood"): self.wood, ("landcover", "grass"): self.grass,
                ("landcover", "wetland"): self.wetland, ("landcover", "sand"): self.sand, ("park", ""): self.grass,
                ("landuse", "cemetery"): self.cemetery, ("landuse", "pitch"): self.grass,
                ("landuse", "playground"): self.grass}


PLAN = Style("plan", ground=GROUND, carriageway=CARRIAGEWAY, kerb=KERB, sidewalk=SIDEWALK,
             sidewalk_line=SIDEWALK_LINE, building=BUILDING, building_line=BUILDING_LINE, bridge=BRIDGE,
             bridge_line=BRIDGE_LINE, grass=GRASS, medium=MEDIUM, medium_line=MEDIUM_LINE, wood=WOOD,
             wetland=WETLAND, sand=SAND, cemetery=CEMETERY, water=WATER, water_line=WATER_LINE, parcel=PARCEL,
             path=PATH, rail=RAIL, tree_line=TREE_LINE, tree_fill=TREE_FILL, tree_alpha=TREE_FILL_ALPHA,
             tree_swatch=(205, 225, 195), line_mm=LINE_MM)
# A light olive concept map, after a reference an architect matched by hand in Archicad: colours taken from its
# pixels, buildings outlined 0.25 mm in dark grey, every other line thin and light grey.
DIAGRAM_LINE = (190, 190, 185)
DIAGRAM = replace(
    PLAN, name="diagram", ground=(252, 252, 250), sidewalk=(247, 247, 243), building=(243, 243, 237),
    bridge=(237, 237, 231), grass=(201, 207, 171), medium=(195, 201, 165), wood=(177, 183, 153),
    wetland=(205, 210, 190), sand=(236, 234, 221), cemetery=(212, 216, 196), water=(189, 195, 207),
    water_line=(163, 171, 187), kerb=DIAGRAM_LINE, sidewalk_line=DIAGRAM_LINE, bridge_line=DIAGRAM_LINE,
    parcel=DIAGRAM_LINE, medium_line=DIAGRAM_LINE, path=DIAGRAM_LINE, tree_fill=(153, 159, 117), tree_alpha=1.0,
    tree_swatch=(153, 159, 117),
    line_mm={**LINE_MM, "buildings": 0.25, "kerbs": 0.13, "bridges": 0.13, "sidewalks": 0.13, "parcels": 0.13,
             "green_medium": 0.13, "trails": 0.13},
    shading=False, contours=False, hatch=False, tree_outlines=False)
STYLES = {"plan": PLAN, "diagram": DIAGRAM}


# ----------------------------------------------------------------------------- sheet


@dataclass
class Sheet:
    paper: str
    orientation: str
    scale: int
    w_mm: float
    h_mm: float
    frame: tuple[float, float, float, float]  # x, y, width, height on the paper, mm from the top left
    world: tuple[float, float, float, float]  # E left, N bottom, E right, N top shown in the frame
    dpi: int
    cropped: bool

    @property
    def px_mm(self) -> float:
        return self.dpi / 25.4


def _paper(paper: str, orientation: str) -> tuple[float, float, float, float]:
    w, h = PAPERS[paper]
    if orientation == "landscape":
        w, h = h, w
    return w, h, w - 2 * MARGIN_MM, h - 2 * MARGIN_MM - BAND_MM[paper]


def choose_sheet(bbox: tuple[float, float, float, float], paper: str, scale: int | None,
                 focus: tuple[float, float]) -> Sheet:
    """The largest standard scale at which the area fits the paper (or the given scale), and the part shown."""
    if paper not in PAPERS:
        raise ArchiError(f"paper must be one of {', '.join(PAPERS)}, not '{paper}'.")
    e0, n0, e1, n1 = bbox
    w_m, h_m = e1 - e0, n1 - n0
    preferred = "landscape" if w_m >= h_m else "portrait"
    order = [preferred, "portrait" if preferred == "landscape" else "landscape"]

    def fits(o: str, s: int) -> bool:
        _, _, fw, fh = _paper(paper, o)
        return w_m * 1000 / s <= fw + 1e-6 and h_m * 1000 / s <= fh + 1e-6

    if scale is None:
        found = [(s, i, o) for i, o in enumerate(order) for s in MAP_SCALES if fits(o, s)]
        s, _, orientation = min(found) if found else (MAP_SCALES[-1], 0, preferred)
        scale = s
    else:
        if not 50 <= scale <= 20000:
            raise ArchiError("scale must be between 50 and 20000 (1:50 to 1:20000).")
        orientation = next((o for o in order if fits(o, scale)), preferred)
    pw, ph, fw, fh = _paper(paper, orientation)
    mw, mh = min(fw, w_m * 1000 / scale), min(fh, h_m * 1000 / scale)
    half_w, half_h = mw * scale / 2000, mh * scale / 2000
    ce = min(max(focus[0], e0 + half_w), e1 - half_w)
    cn = min(max(focus[1], n0 + half_h), n1 - half_h)
    cropped = mw < w_m * 1000 / scale - 1e-6 or mh < h_m * 1000 / scale - 1e-6
    frame = (MARGIN_MM + (fw - mw) / 2, MARGIN_MM + (fh - mh) / 2, mw, mh)
    return Sheet(paper, orientation, scale, pw, ph, frame, (ce - half_w, cn - half_h, ce + half_w, cn + half_h),
                 DPI[paper], cropped)


def contour_interval(scale: int, relief_m: float) -> float:
    i = CONTOUR_STEPS.index(CONTOUR_BASE.get(min(CONTOUR_BASE, key=lambda s: abs(s - scale)), 1.0))
    while i < len(CONTOUR_STEPS) - 1 and relief_m / CONTOUR_STEPS[i] > 60:
        i += 1
    while i > 0 and relief_m / CONTOUR_STEPS[i] < 3:
        i -= 1
    return CONTOUR_STEPS[i]


# ----------------------------------------------------------------------------- drawing


class Canvas:
    """The map frame at print resolution, with drawing in EPSG:2180 metres."""

    def __init__(self, sheet: Sheet, background: tuple[int, int, int]):
        self.sheet = sheet
        self.mm = sheet.px_mm
        self.ppm = self.mm * 1000.0 / sheet.scale  # pixels per metre on the ground
        self.e0, _, _, self.n1 = sheet.world
        w = max(1, int(round(sheet.frame[2] * self.mm)))
        h = max(1, int(round(sheet.frame[3] * self.mm)))
        self.img = Image.new("RGB", (w, h), background)
        self.draw = ImageDraw.Draw(self.img)

    def px(self, pts: Any) -> list[tuple[float, float]]:
        a = np.asarray(pts, dtype=np.float64)
        return list(zip(((a[:, 0] - self.e0) * self.ppm).tolist(), ((self.n1 - a[:, 1]) * self.ppm).tolist()))

    def width(self, mm: float) -> int:
        return max(1, int(round(mm * self.mm)))

    def _visible(self, p: list[tuple[float, float]]) -> bool:
        xs, ys = [q[0] for q in p], [q[1] for q in p]
        return max(xs) >= 0 and min(xs) <= self.img.width and max(ys) >= 0 and min(ys) <= self.img.height

    def fill(self, polygon: list[Any], colour: tuple[int, int, int]) -> None:
        """One polygon given as [outer, hole, ...] rings in metres."""
        rings = [self.px(r) for r in polygon if len(r) >= 3]
        if not rings or not self._visible(rings[0]):
            return
        if len(rings) == 1:
            self.draw.polygon(rings[0], fill=colour)
            return
        xs, ys = [q[0] for q in rings[0]], [q[1] for q in rings[0]]
        x0, y0 = max(int(min(xs)) - 1, 0), max(int(min(ys)) - 1, 0)
        x1, y1 = min(int(max(xs)) + 2, self.img.width), min(int(max(ys)) + 2, self.img.height)
        if x1 <= x0 or y1 <= y0:
            return
        mask = Image.new("L", (x1 - x0, y1 - y0), 0)
        md = ImageDraw.Draw(mask)
        for k, ring in enumerate(rings):
            md.polygon([(x - x0, y - y0) for x, y in ring], fill=255 if k == 0 else 0)
        self.img.paste(colour, (x0, y0), mask)

    def fill_shape(self, shape: Any, colour: tuple[int, int, int]) -> None:
        outer, holes = road_shapes.rings(shape)
        if not outer:
            return
        if not holes:
            for ring in outer:
                self.fill([ring], colour)
            return
        mask = Image.new("L", self.img.size, 0)
        md = ImageDraw.Draw(mask)
        for fill, group in ((255, outer), (0, holes)):
            for ring in group:
                md.polygon(self.px(ring), fill=fill)
        self.img.paste(colour, (0, 0), mask)

    def outline(self, ring: Any, colour: tuple[int, int, int], width_mm: float) -> None:
        p = self.px(ring)
        if len(p) >= 2 and self._visible(p):
            if p[0] != p[-1]:
                p = p + [p[0]]
            self.draw.line(p, fill=colour, width=self.width(width_mm), joint="curve")

    def stroke(self, lines: list[Any], colour: tuple[int, int, int], width_mm: float,
               dash_mm: tuple[float, float] | None = None, closed: bool = False) -> None:
        """Lines of one weight, true to it although pixels are whole: a line 1.5 pixels wide is drawn 2 pixels
        wide at three quarters of its colour, so 0.13 and 0.18 mm differ on paper."""
        if not lines:
            return
        w = width_mm * self.mm
        wpx = max(1, math.ceil(w - 0.15))
        mask = Image.new("L", self.img.size, 0)
        md = ImageDraw.Draw(mask)
        for pts in lines:
            p = self.px(pts)
            if len(p) < 2 or not self._visible(p):
                continue
            if closed and p[0] != p[-1]:
                p = p + [p[0]]
            for seg in (_dashes(p, dash_mm[0] * self.mm, dash_mm[1] * self.mm) if dash_mm else [p]):
                md.line(seg, fill=255, width=wpx, joint="curve")
        if w < wpx:
            mask = mask.point(lambda v, a=w / wpx: int(v * a))
        self.img.paste(colour, (0, 0), mask)

    def tint(self, shape: Any, colour: tuple[int, int, int], alpha: float) -> None:
        """A shape filled with a colour seen through: alpha 0 leaves the map, 1 covers it."""
        outer, holes = road_shapes.rings(shape)
        if not outer:
            return
        mask = Image.new("L", self.img.size, 0)
        md = ImageDraw.Draw(mask)
        for fill, group in ((int(255 * alpha), outer), (0, holes)):
            for ring in group:
                md.polygon(self.px(ring), fill=fill)
        self.img.paste(colour, (0, 0), mask)

    def hatch(self, shape: Any, colour: tuple[int, int, int], spacing_mm: float, width_mm: float) -> None:
        """Lines at 45 degrees across a shape."""
        outer, holes = road_shapes.rings(shape)
        if not outer:
            return
        mask = Image.new("L", self.img.size, 0)
        md = ImageDraw.Draw(mask)
        for fill, group in ((255, outer), (0, holes)):
            for ring in group:
                md.polygon(self.px(ring), fill=fill)
        h, w = mask.size[1], mask.size[0]
        yy, xx = np.ogrid[:h, :w]
        period = spacing_mm * self.mm * math.sqrt(2.0)
        line = width_mm * self.mm * math.sqrt(2.0)
        stripes = np.clip(line - np.mod(xx + yy, period), 0.0, 1.0)
        a = (np.asarray(mask, dtype=np.float32) / 255.0) * stripes
        self.img.paste(colour, (0, 0), Image.fromarray((a * 255).astype(np.uint8), "L"))

    def line(self, pts: Any, colour: tuple[int, int, int], width_mm: float, dash_mm: tuple[float, float] | None = None
             ) -> None:
        p = self.px(pts)
        if len(p) < 2 or not self._visible(p):
            return
        w = self.width(width_mm)
        if not dash_mm:
            self.draw.line(p, fill=colour, width=w, joint="curve")
            return
        on, off = dash_mm[0] * self.mm, dash_mm[1] * self.mm
        pos, drawing, left = 0.0, True, on
        for (x0, y0), (x1, y1) in zip(p[:-1], p[1:]):
            seg = math.hypot(x1 - x0, y1 - y0)
            t = 0.0
            while seg > 1e-9 and t < seg:
                step = min(left, seg - t)
                if drawing:
                    a, b = t / seg, (t + step) / seg
                    self.draw.line([(x0 + (x1 - x0) * a, y0 + (y1 - y0) * a),
                                    (x0 + (x1 - x0) * b, y0 + (y1 - y0) * b)], fill=colour, width=w)
                t += step
                left -= step
                if left <= 1e-9:
                    drawing = not drawing
                    left = on if drawing else off
            pos += seg

    def image(self, img: Image.Image, bbox: tuple[float, float, float, float], res: float,
              resample: int = Image.BILINEAR) -> Image.Image:
        """A north-up raster covering bbox at res metres per pixel, resampled onto the frame."""
        e0, _, _, n1 = bbox
        k = 1.0 / (self.ppm * res)
        data = (k, 0.0, (self.e0 - e0) / res, 0.0, k, (n1 - self.n1) / res)
        return img.transform(self.img.size, Image.AFFINE, data, resample=resample)


def _dashes(p: list[tuple[float, float]], on: float, off: float) -> list[list[tuple[float, float]]]:
    """A polyline in pixels cut into dashes on pixels long with gaps off between them."""
    out, cur, drawing, left = [], [p[0]], True, on
    for (x0, y0), (x1, y1) in zip(p[:-1], p[1:]):
        seg = math.hypot(x1 - x0, y1 - y0)
        t = 0.0
        while seg > 1e-9 and seg - t > 1e-9:
            step = min(left, seg - t)
            t += step
            left -= step
            q = (x0 + (x1 - x0) * t / seg, y0 + (y1 - y0) * t / seg)
            if drawing:
                cur.append(q)
            if left <= 1e-9:
                if drawing and len(cur) >= 2:
                    out.append(cur)
                drawing = not drawing
                left = on if drawing else off
                cur = [q]
    if drawing and len(cur) >= 2:
        out.append(cur)
    return out


def _hillshade(es: np.ndarray, ns: np.ndarray, heights: np.ndarray) -> np.ndarray:
    de = float(es[1] - es[0]) if len(es) > 1 else 1.0
    dn = float(ns[1] - ns[0]) if len(ns) > 1 else 1.0
    h = ndimage.gaussian_filter(heights.astype(np.float64), 1.0)
    gn, ge = np.gradient(h, dn, de)
    light = np.array([-1.0, 1.0, 1.4]) / np.linalg.norm([-1.0, 1.0, 1.4])  # from the north-west
    nrm = np.dstack([-ge, -gn, np.ones_like(h)])
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    return np.clip(nrm @ light, 0.0, 1.0) / light[2]  # 1.0 on flat ground


def _terrain(c: Canvas, t: dict[str, np.ndarray], interval: float, shade: bool, contours: bool = True) -> None:
    es, ns, heights = t["es"], t["ns"], t["heights"].astype(np.float64)
    res_e = float(es[1] - es[0]) if len(es) > 1 else 1.0
    bbox = (float(es[0]) - res_e / 2, float(ns[0]) - res_e / 2, float(es[-1]) + res_e / 2, float(ns[-1]) + res_e / 2)
    if shade:
        s = _hillshade(es, ns, heights)
        v = np.clip(255 - 70 * (1.0 - s), 150, 255).astype(np.uint8)[::-1]
        layer = c.image(Image.fromarray(v, "L"), bbox, res_e).convert("RGB")
        c.img = ImageChops.multiply(c.img, layer)
        c.draw = ImageDraw.Draw(c.img)
    if not contours:
        return
    # generalise like a cartographer: about 1 mm on paper, so ditches and kerbs don't break contours into loops
    sigma_m = max(1.5, 1.0 * c.sheet.scale / 1000)
    smooth = ndimage.gaussian_filter(heights, sigma_m / res_e)[::-1].astype(np.float32)
    hmap = np.asarray(c.image(Image.fromarray(smooth, "F"), bbox, res_e)).astype(np.float64)
    # each pixel's distance to the nearest contour, in pixels: the height off the level over the slope; a line
    # covers the pixels nearer than half its width, its edge pixels in part, so lines keep their true weight
    gy, gx = np.gradient(hmap)
    slope = np.hypot(gx, gy)
    flat = slope < 1e-5
    slope[flat] = 1.0
    for colour, step, width_mm in ((CONTOUR, interval, LINE_MM["contours"]),
                                   (CONTOUR_INDEX, 5 * interval, LINE_MM["contours_index"])):
        off = np.abs(hmap - np.round(hmap / step) * step) / slope
        cover = np.clip(width_mm * c.mm / 2 + 0.5 - off, 0.0, 1.0)
        cover[flat] = 0.0
        c.img.paste(colour, (0, 0), Image.fromarray((cover * 255).astype(np.uint8), "L"))


def _parcel_labels(c: Canvas, land: list[dict[str, Any]], highlight: str | None, label_mm: float) -> None:
    font_full, font_small = _font(c.width(label_mm)), _font(c.width(label_mm * 0.78))
    for p in land:
        if not p.get("number") or not p["polygons"]:
            continue
        rings = max(p["polygons"], key=lambda poly: len(poly[0]))
        try:
            poly = Polygon(rings[0], [r for r in rings[1:] if len(r) >= 4]).buffer(0)
            if poly.geom_type != "Polygon" or poly.area < 1.0:
                continue
            pt = polylabel(poly, tolerance=0.2)
        except (ValueError, TypeError):
            continue
        r = poly.boundary.distance(pt)
        u, v = c.px([[pt.x, pt.y]])[0]
        if not (0 <= u <= c.img.width and 0 <= v <= c.img.height):
            continue
        colour = PLOT if highlight and p.get("id") == highlight else PARCEL_TEXT
        for font in (font_full, font_small):
            x0, y0, x1, y1 = c.draw.textbbox((0, 0), p["number"], font=font)
            if (x1 - x0) / 2 <= r * c.ppm * 1.05 and (y1 - y0) / 2 <= r * c.ppm * 1.05:
                c.draw.text((u, v), p["number"], fill=colour, font=font, anchor="mm")
                break


def _grid(c: Canvas) -> None:
    """Grid crosses at round coordinates, labelled along the top and left edges (Polish maps: X north, Y east)."""
    step = GRID_M.get(c.sheet.scale) or GRID_M[min(GRID_M, key=lambda s: abs(s - c.sheet.scale))]
    e0, n0, e1, n1 = c.sheet.world
    font = _font(c.width(TEXT_MM[c.sheet.paper] * 0.8))
    arm = c.width(1.6)
    w = c.width(0.18)
    es = np.arange(math.ceil(e0 / step) * step, e1, step)
    ns = np.arange(math.ceil(n0 / step) * step, n1, step)
    for e in es:
        for n in ns:
            u, v = c.px([[e, n]])[0]
            c.draw.line([(u - arm, v), (u + arm, v)], fill=GRID, width=w)
            c.draw.line([(u, v - arm), (u, v + arm)], fill=GRID, width=w)
    pad = c.width(0.6)
    for e in es:
        u, _ = c.px([[e, n1]])[0]
        text = tr("map.grid_e", v=f"{e:,.0f}".replace(",", " "))
        box = c.draw.textbbox((u, pad), text, font=font, anchor="mt")
        c.draw.rectangle((box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad), fill=(255, 255, 255))
        c.draw.text((u, pad), text, fill=SOFT, font=font, anchor="mt")
    for n in ns:
        _, v = c.px([[e0, n]])[0]
        text = tr("map.grid_n", v=f"{n:,.0f}".replace(",", " "))
        box = c.draw.textbbox((pad, v), text, font=font, anchor="lm")
        c.draw.rectangle((box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad), fill=(255, 255, 255))
        c.draw.text((pad, v), text, fill=SOFT, font=font, anchor="lm")


# ----------------------------------------------------------------------------- data


@dataclass
class SiteData:
    meta: dict[str, Any]
    terrain: dict[str, np.ndarray]
    buildings: list[dict[str, Any]]
    roads: list[dict[str, Any]]
    plot: dict[str, Any] | None
    land: list[dict[str, Any]]
    cover: dict[str, Any]
    zoning: dict[str, Any] | None
    zoning_dir: Path
    sources: dict[str, Any]
    greenery: dict[str, Any] | None = None
    street_land: dict[str, Any] | None = None
    trees: list[dict[str, Any]] | None = None
    lanes: dict[str, Any] | None = None  # lane lines and zebra crossings (lanes.json)
    off_road: list[dict[str, Any]] = field(default_factory=list)  # paint past the kerbs (kerb_fit.py)


def load(gis: Path) -> SiteData:
    def read(name: str, default: Any) -> Any:
        path = gis / name
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default

    if not (gis / "site.json").is_file():
        raise ArchiError("This job has no site data. Call fetch_site_data first.")
    t = np.load(gis / "terrain.npz")
    geo.use_site(read("site.json", {}).get("crs", "EPSG:2180"))
    lanes, land = read("lanes.json", None), read("street_land.json", None)
    roads, off_road = kerb_fit.fitted(read("roads.json", []), lanes, land)
    return SiteData(read("site.json", {}), {k: t[k] for k in ("es", "ns", "heights")}, read("buildings.json", []),
                    roads, read("parcel.json", None), read("parcels.json", []),
                    read("osm.json", {"areas": [], "waterways": []}), read("zoning/zoning.json", None),
                    gis / "zoning", read("sources.json", {}), read("greenery.json", None),
                    land, read("trees.json", []), lanes, off_road)


def _focus(d: SiteData) -> tuple[float, float]:
    if d.plot and d.plot.get("polygons"):
        pts = np.vstack([np.asarray(poly[0]) for poly in d.plot["polygons"]])
        return tuple((pts.min(axis=0) + pts.max(axis=0)) / 2)
    e0, n0, e1, n1 = d.meta["bbox"]
    return (e0 + e1) / 2, (n0 + n1) / 2


# ----------------------------------------------------------------------------- pages


def _draw_parcels(c: Canvas, d: SiteData, colour: tuple[int, int, int], width_mm: float) -> None:
    for p in d.land:
        for poly in p["polygons"]:
            for ring in poly:
                c.outline(ring, colour, width_mm)


def _draw_buildings(c: Canvas, d: SiteData, fill: tuple[int, int, int] | None, line_mm: float) -> None:
    for b in d.buildings:
        rings = [b["footprint"]] + b.get("holes", [])
        if fill:
            c.fill(rings, fill)
        for ring in rings:
            c.outline(ring, BUILDING_LINE, line_mm)


def _draw_plot(c: Canvas, d: SiteData) -> None:
    """The plot in red over a white halo, so it reads on any zoning colour."""
    if d.plot:
        for colour, width in (((255, 255, 255), 0.9), (PLOT, 0.5)):
            for poly in d.plot["polygons"]:
                for ring in poly:
                    c.outline(ring, colour, width)


def _label_mm(scale: int) -> float:
    return 1.8 if scale <= 1000 else 1.5 if scale <= 2500 else 1.3


def plan_page(d: SiteData, sheet: Sheet, style: Style = PLAN
              ) -> tuple[Image.Image, list[tuple[str, Any, str]], dict[str, Any]]:
    st, lw = style, style.line_mm
    painted = {g["colour"]: PAINTED[g["colour"]] for g in (d.lanes or {}).get("coloured", [])
               if g.get("colour") in PAINTED and sheet.scale <= LANE_SCALE}
    c = Canvas(sheet, st.ground)
    # land cover that is no greenery (water, sand, cemeteries, pitches) from OpenStreetMap; greenery from both
    # OpenStreetMap and BDOT10k, by level
    green_layers = set(green_shapes.OSM_GREEN)
    for a in sorted(d.cover.get("areas", []), key=lambda a: a["layer"] == "water"):
        key = (a["layer"], a["class"])
        colour = st.area_colours.get(key) or st.area_colours.get((a["layer"], ""))
        if colour and a.get("brunnel") != "tunnel" and (key not in green_layers or a["layer"] == "park"):
            c.fill(a["rings"], colour)
    levels = green_shapes.green_areas(d.greenery, d.cover)
    c.fill_shape(levels["low"], st.grass)
    c.fill_shape(levels["high"], st.wood)
    c.fill_shape(levels["medium"], st.medium)
    for a in d.cover.get("areas", []):  # water over everything
        if a["layer"] == "water" and a.get("brunnel") != "tunnel":
            c.fill(a["rings"], st.water)
    for w in d.cover.get("waterways", []):
        if w.get("brunnel") != "tunnel":
            c.line(w["line"], st.water_line, max(0.2, WATERWAY_M.get(w["class"], 1.0) * 1000 / sheet.scale))
    heights = d.terrain["heights"]
    relief = float(heights.max() - heights.min())
    interval = contour_interval(sheet.scale, relief)
    if st.shading or st.contours:
        _terrain(c, d.terrain, interval, shade=st.shading, contours=st.contours)
    if st.hatch:
        c.hatch(levels["medium"], st.medium_line, HATCH_MM, lw["green_medium"])
    c.stroke(_outlines(levels["medium"]), st.medium_line, lw["green_medium"])
    footprints = shapely.union_all([Polygon(b["footprint"], [h for h in b.get("holes", []) if len(h) >= 4])
                                    .buffer(0) for b in d.buildings if len(b["footprint"]) >= 4]) \
        if d.buildings else Polygon()
    green = shapely.union_all([g for g in levels.values() if not g.is_empty]) \
        if any(not g.is_empty for g in levels.values()) else Polygon()
    walks = road_shapes.sidewalks(d.roads, d.land, d.street_land, green, footprints)
    c.fill_shape(walks, st.sidewalk)

    def ways_paths_rails(roads: list[dict[str, Any]], within: Any = None) -> tuple[Any, list, list]:
        if within is None:
            ways = road_shapes.ground_carriageways(roads, d.street_land, private=True)
        else:  # a deck's ways end square with it
            ways = road_shapes.carriageways(roads, private=True).intersection(within)
        c.fill_shape(ways, st.carriageway)
        c.stroke(_outlines(ways), st.kerb, lw["kerbs"])
        if within is None and d.lanes and sheet.scale <= LANE_SCALE:  # thin white lines, where they can be seen
            for ground in d.lanes.get("coloured", []):
                for rings in ground["outline"] if ground.get("colour") in painted else []:
                    c.fill(rings, painted[ground["colour"]])
            lines = [x for x in d.lanes.get("lines", []) if not x.get("shape")]
            c.stroke([x["line"] for x in lines if x.get("type") == "continuous"], LANE_WHITE, lw["lanes"])
            c.stroke([x["line"] for x in lines if x.get("type") != "continuous"], LANE_WHITE, lw["lanes"],
                     dash_mm=(1.2, 2.4))
            bays = [x for p in d.lanes.get("parking", []) for x in p.get("lines", [])]
            c.stroke([x["line"] for x in bays if "dashes" not in x], LANE_WHITE, lw["lanes"])
            c.stroke([x["line"] for x in bays if "dashes" in x and not x["guessed"]], LANE_WHITE, lw["lanes"],
                     dash_mm=(500 / sheet.scale, 500 / sheet.scale))
            for cr in d.lanes.get("crossings", []):
                for stripe in cr.get("stripes", []):
                    c.fill([stripe], LANE_WHITE)
            for area in d.lanes.get("hatching", []):
                for rings in area.get("shape", []):
                    c.fill(rings, LANE_WHITE)
            for x in d.lanes.get("lines", []):  # stop and give-way lines made of blocks
                for block in x.get("shape", []):
                    c.fill(block, LANE_WHITE)
        paths = road_shapes.trails(roads, bridges=False)
        c.stroke(paths, st.path, lw["trails"], dash_mm=(1.1, 0.7))
        rails = road_shapes.path_lines(roads, "rail", bridges=False)
        c.stroke(rails, st.rail, lw["tracks"])
        return ways, paths, rails

    # what runs on the ground first, then each level of bridges over it: a deck with dark edges, square at the
    # abutments, and the ways it carries on top
    ways, paths, rails = ways_paths_rails(d.roads)
    if not walks.is_empty:  # a sidewalk's edges, where it meets no kerb and no wall
        keep_off = ways.union(footprints).buffer(0.1 * sheet.scale / 1000)
        c.stroke(_outlines(walks, keep_off), st.sidewalk_line, lw["sidewalks"])
    decks = bridge_shapes.outlines(d.roads)
    for layer, deck in decks:
        on = [r for r in d.roads if bridge_shapes.is_bridge(r) and bridge_shapes.layer_of(r) == layer]
        c.fill_shape(deck, st.bridge)
        c.stroke(_outlines(deck), st.bridge_line, lw["bridges"])
        w, p, rl = ways_paths_rails([dict(r, brunnel="") for r in on], within=deck)
        ways, paths, rails = ways.union(w), paths + p, rails + rl
    c.stroke([r for p in d.land for poly in p["polygons"] for r in poly], st.parcel, lw["parcels"], closed=True)
    for b in d.buildings:
        c.fill([b["footprint"]] + b.get("holes", []), st.building)
    c.stroke([r for b in d.buildings for r in [b["footprint"]] + b.get("holes", [])], st.building_line,
             lw["buildings"], closed=True)
    trees = d.trees or []
    if trees:
        crowns = shapely.union_all([shapely.Point(t["crown_e"], t["crown_n"]).buffer(t["crown_r"], quad_segs=8)
                                    for t in trees if t.get("crown_r", 0) > 0])
        if st.tree_outlines:
            c.tint(crowns, st.tree_fill, st.tree_alpha)
            c.stroke([np.asarray(shapely.Point(t["crown_e"], t["crown_n"]).buffer(t["crown_r"], quad_segs=8)
                                 .exterior.coords) for t in trees if t.get("crown_r", 0) > 0], st.tree_line,
                     lw["trees"])
            trunk = max(0.4 * sheet.scale / 1000, 0.25)  # a dot about 0.8 mm across on paper
            c.fill_shape(shapely.union_all([shapely.Point(t["e"], t["n"]).buffer(trunk, quad_segs=4)
                                            for t in trees]), st.tree_line)
        else:
            c.fill_shape(crowns, st.tree_fill)
    _draw_plot(c, d)
    _parcel_labels(c, d.land, d.plot.get("id") if d.plot else None, _label_mm(sheet.scale))
    _grid(c)

    legend: list[tuple[str, Any, str]] = []
    if d.plot:
        legend.append(("outline", PLOT, tr("map.plot", number=d.plot.get("number", ""),
                                           precinct=precinct(d.plot.get("region")))))
    if d.land:
        legend.append(("outline", st.parcel, tr("map.parcels")))
    if d.buildings:
        legend.append(("building", st.building, tr("map.buildings")))
    if not ways.is_empty:
        legend.append(("road", None, tr("map.carriageways")))
    legend.extend(("fill", fill, tr(f"map.painted_{colour}")) for colour, fill in PAINTED.items() if colour in painted)
    if not walks.is_empty:
        legend.append(("sidewalk", st.sidewalk, tr("map.sidewalks")))
    if decks:
        legend.append(("bridge", None, tr("map.bridges")))
    if paths:
        legend.append(("dash", st.path, tr("map.trails")))
    if rails:
        legend.append(("rail", st.rail, tr("map.rails")))
    if trees:
        legend.append(("tree", st.tree_line, tr("map.trees")))
    if not levels["high"].is_empty:
        legend.append(("fill", st.wood, tr("map.green_high")))
    if not levels["medium"].is_empty:
        legend.append(("hatch", st.medium_line, tr("map.green_medium")) if st.hatch
                      else ("fill", st.medium, tr("map.green_medium")))
    if not levels["low"].is_empty:
        legend.append(("fill", st.grass, tr("map.green")))
    classes = {(a["layer"], a["class"]) for a in d.cover.get("areas", [])}
    if any(k[0] == "water" for k in classes) or d.cover.get("waterways"):
        legend.append(("fill", st.water, tr("map.water")))
    if st.contours:
        legend.append(("line", CONTOUR_INDEX, tr("map.contours", step=float(interval), index=float(interval * 5))))
    info = {"contour_interval_m": interval}
    return c.img, legend, info


def _outlines(shape: Any, keep_off: Any = None) -> list[np.ndarray]:
    """A shape's outlines as lines, less the parts within keep_off."""
    if shape is None or shape.is_empty:
        return []
    edge = shape.boundary
    if keep_off is not None and not keep_off.is_empty:
        edge = edge.difference(keep_off)
    out = []
    for g in getattr(edge, "geoms", [edge]):
        if g.geom_type in ("LineString", "LinearRing") and len(g.coords) >= 2:
            out.append(np.asarray(g.coords))
        elif hasattr(g, "geoms"):
            out += [np.asarray(q.coords) for q in g.geoms if len(q.coords) >= 2]
    return out


def zoning_page(d: SiteData, sheet: Sheet, kind: str) -> tuple[Image.Image, list[tuple[str, Any, str]], list[str]]:
    c = Canvas(sheet, (255, 255, 255))
    meta = d.zoning or {}
    layer = meta.get("layers", {}).get(kind)
    if layer:
        img = Image.open(d.zoning_dir / layer["file"]).convert("RGBA")
        over = c.image(img, tuple(meta["bbox"]), float(meta["resolution_m"]),
                       resample=Image.NEAREST if kind != "mpzp" else Image.BILINEAR)
        base = c.img.convert("RGBA")
        base.alpha_composite(over)
        c.img = base.convert("RGB")
        c.draw = ImageDraw.Draw(c.img)
    _draw_parcels(c, d, (80, 80, 80), 0.13)
    _draw_buildings(c, d, None, 0.2)
    _draw_plot(c, d)
    _parcel_labels(c, d.land, d.plot.get("id") if d.plot else None, _label_mm(sheet.scale))
    _grid(c)

    legend: list[tuple[str, Any, str]] = []
    notes: list[str] = []
    lang = current()
    if kind == "pgt":  # Lombardy: the zones carry their own names and colours
        colours = (layer or {}).get("colours", {})
        for name, share in (layer or {}).get("zones", {}).items():
            if share >= 0.002 and name in colours:
                kind_of = "zone_hatch" if name in (layer or {}).get("hatched", []) else "fill"
                legend.append((kind_of, tuple(colours[name]), name))
        for z in meta.get("plot", {}).get("pgt", []):
            notes.append(tr("map.zone_name_line", zone=z["designation"], share=float(z["share_of_plot"]) * 100))
        notes += meta.get("plot", {}).get("limits", [])
        notes.append(tr("map.pgt_note"))
    elif kind in ("pog", "pog_draft"):
        for sym, share in (layer or {}).get("zones", {}).items():
            if share >= 0.002 and sym in zoning.POG_ZONES:
                colour, name_pl, name_en = zoning.POG_ZONES[sym]
                legend.append(("fill", colour, f"{sym} – {name_pl if lang == 'pl' else name_en}"))
        for z in meta.get("plot", {}).get(kind, []):
            notes.append(_zone_line(z))
        notes.append(tr("map.pog_note"))
    else:
        if (layer or {}).get("coverage", 0.0) < 0.99:
            legend.append(("fill", (255, 255, 255), tr("map.no_local_plan")))
        for p in meta.get("plans", [])[:8]:
            bits = [p.get("number", ""), p.get("name", "")]
            ref = ", ".join(x for x in (p.get("resolution"), p.get("adopted")) if x)
            notes.append(" ".join(b for b in bits if b) + (f" ({ref})" if ref else ""))
        zone = meta.get("plot", {}).get("local_plan_zone")
        if zone:
            notes.append(tr("map.plot_zone", text="; ".join(f"{k}: {v}" for k, v in list(zone.items())[:4])))
        notes.append(tr("map.mpzp_note"))
    if d.plot:
        legend.insert(0, ("outline", PLOT, tr("map.plot", number=d.plot.get("number", ""),
                                              precinct=precinct(d.plot.get("region")))))
    return c.img, legend, notes


def _zone_line(z: dict[str, Any]) -> str:
    parts = []
    if "max_height_m" in z:
        parts.append(tr("map.limit_height", v=float(z["max_height_m"])))
    if "max_intensity" in z:
        parts.append(tr("map.limit_intensity", v=float(z["max_intensity"])))
    if "max_site_coverage_pct" in z:
        parts.append(tr("map.limit_coverage", v=float(z["max_site_coverage_pct"])))
    if "min_biologically_active_pct" in z:
        parts.append(tr("map.limit_bio", v=float(z["min_biologically_active_pct"])))
    name = z.get("designation") or z.get("symbol", "")
    share = float(z.get("share_of_plot", 0.0)) * 100
    return tr("map.zone_line", zone=name, share=share, limits=", ".join(parts) or "–")


# ----------------------------------------------------------------------------- the sheet around the map


def _wrap(draw: ImageDraw.ImageDraw, text: str, font: Any, width: float) -> list[str]:
    lines: list[str] = []
    for para in text.split("\n"):
        cur = ""
        for word in para.split(" "):
            trial = f"{cur} {word}".strip()
            if cur and draw.textlength(trial, font=font) > width:
                lines.append(cur)
                cur = word
            else:
                cur = trial
        lines.append(cur)
    return lines


def _swatch(draw: ImageDraw.ImageDraw, kind: str, colour: Any, box: tuple[float, float, float, float], mm: float,
            style: Style = PLAN) -> None:
    st, lw = style, style.line_mm
    x0, y0, x1, y1 = box
    ym = (y0 + y1) / 2
    w = max(1, int(round(0.3 * mm)))
    if kind == "fill":
        draw.rectangle(box, fill=colour, outline=(120, 120, 120), width=max(1, int(0.1 * mm)))
    elif kind == "building":
        draw.rectangle(box, fill=colour, outline=st.building_line, width=max(1, int(round(lw["buildings"] * mm))))
    elif kind == "sidewalk":
        draw.rectangle(box, fill=colour, outline=st.sidewalk_line, width=max(1, int(round(lw["sidewalks"] * mm))))
    elif kind in ("hatch", "zone_hatch"):
        draw.rectangle(box, fill=st.medium if kind == "hatch" else (255, 255, 255), outline=colour,
                       width=max(1, int(round(lw["green_medium"] * mm))))
        h, k = y1 - y0, -(y1 - y0)
        while k < x1 - x0:  # lines at 45 degrees, x = x0 + k + t * h, y = y1 - t * h, kept inside the box
            t0, t1 = max(0.0, -k / h), min(1.0, (x1 - x0 - k) / h)
            if t1 > t0:
                draw.line([(x0 + k + t0 * h, y1 - t0 * h), (x0 + k + t1 * h, y1 - t1 * h)], fill=colour,
                          width=max(1, int(round(lw["green_medium"] * mm))))
            k += HATCH_MM * mm
    elif kind == "tree":
        r = (y1 - y0) / 2
        cx = x0 + r + 0.5 * mm
        if st.tree_outlines:
            draw.ellipse((cx - r, ym - r, cx + r, ym + r), fill=st.tree_swatch, outline=colour,
                         width=max(1, int(round(lw["trees"] * mm))))
            draw.ellipse((cx - 0.4 * mm, ym - 0.4 * mm, cx + 0.4 * mm, ym + 0.4 * mm), fill=colour)
        else:
            draw.ellipse((cx - r, ym - r, cx + r, ym + r), fill=st.tree_swatch)
    elif kind == "outline":
        draw.rectangle(box, outline=colour, width=max(1, int(0.45 * mm)))
    elif kind == "road":
        draw.rectangle(box, fill=st.carriageway, outline=st.kerb, width=max(1, int(round(lw["kerbs"] * mm))))
    elif kind == "bridge":
        h = (y1 - y0) * 0.3
        draw.rectangle(box, fill=st.bridge)
        draw.rectangle((x0, ym - h, x1, ym + h), fill=st.carriageway)
        for y in (y0, y1):
            draw.line([(x0, y), (x1, y)], fill=st.bridge_line,
                      width=max(1, int(0.3 * mm * lw["bridges"] / LINE_MM["bridges"])))
    elif kind == "dash":
        x = x0
        while x < x1:
            draw.line([(x, ym), (min(x + 1.1 * mm, x1), ym)], fill=colour, width=w)
            x += 1.8 * mm
    elif kind == "rail":
        draw.line([(x0, ym), (x1, ym)], fill=colour, width=max(1, int(round(lw["tracks"] * mm))))
    else:
        draw.line([(x0, ym), (x1, ym)], fill=colour, width=w)


def _scale_bar(draw: ImageDraw.ImageDraw, x: float, y: float, sheet: Sheet, font: Any) -> float:
    mm = sheet.px_mm
    target_mm = 50.0
    nice = [v for v in (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 5000)
            if v * 1000 / sheet.scale <= target_mm]
    length_m = nice[-1] if nice else 1
    length = length_m * 1000 / sheet.scale * mm
    h = 1.4 * mm
    for i in range(4):
        x0 = x + i * length / 4
        draw.rectangle((x0, y, x0 + length / 4, y + h), fill=INK if i % 2 == 0 else (255, 255, 255), outline=INK,
                       width=max(1, int(0.15 * mm)))
    draw.text((x, y + h + 0.6 * mm), "0", fill=INK, font=font, anchor="mt")
    draw.text((x + length, y + h + 0.6 * mm), f"{length_m:g} m", fill=INK, font=font, anchor="mt")
    return length


def _north(draw: ImageDraw.ImageDraw, x: float, y: float, size: float, font: Any) -> None:
    draw.polygon([(x, y), (x - size * 0.32, y + size), (x, y + size * 0.72)], fill=INK)
    draw.polygon([(x, y), (x + size * 0.32, y + size), (x, y + size * 0.72)], outline=INK, fill=(255, 255, 255))
    draw.text((x, y - 0.3 * size), "N", fill=INK, font=font, anchor="mb")


def compose(sheet: Sheet, map_img: Image.Image, title: str, d: SiteData, legend: list[tuple[str, Any, str]],
            notes: list[str], style: Style = PLAN) -> Image.Image:
    mm = sheet.px_mm
    W, H = int(round(sheet.w_mm * mm)), int(round(sheet.h_mm * mm))
    page = Image.new("RGB", (W, H), (255, 255, 255))
    fx, fy = int(round(sheet.frame[0] * mm)), int(round(sheet.frame[1] * mm))
    page.paste(map_img, (fx, fy))
    draw = ImageDraw.Draw(page)
    draw.rectangle((fx, fy, fx + map_img.width - 1, fy + map_img.height - 1), outline=INK,
                   width=max(1, int(0.3 * mm)))
    text_mm = TEXT_MM[sheet.paper]
    f_title, f_text, f_small = _font(int(text_mm * 1.9 * mm)), _font(int(text_mm * mm)), _font(int(text_mm * 0.8 * mm))
    band_top = (sheet.h_mm - MARGIN_MM - BAND_MM[sheet.paper]) * mm
    x0, x1 = MARGIN_MM * mm, (sheet.w_mm - MARGIN_MM) * mm
    draw.line([(x0, band_top + 2 * mm), (x1, band_top + 2 * mm)], fill=INK, width=max(1, int(0.3 * mm)))
    top = band_top + 4.5 * mm
    width = x1 - x0
    col_a, col_b, col_c = x0, x0 + width * 0.34, x0 + width * 0.74
    line_h = text_mm * 1.45 * mm

    # left: title and sheet facts
    y = top
    for ln in _wrap(draw, title, f_title, col_b - col_a - 3 * mm):
        draw.text((col_a, y), ln, fill=INK, font=f_title)
        y += text_mm * 2.4 * mm
    y += text_mm * 0.2 * mm
    fetched = (d.meta.get("fetched") or "")[:10]
    facts = [d.meta.get("label", ""), tr("map.scale_line", scale=sheet.scale, paper=sheet.paper),
             tr("map.crs_line", date=fetched)]
    for text in facts:
        for ln in _wrap(draw, text, f_text, col_b - col_a - 3 * mm):
            draw.text((col_a, y), ln, fill=INK, font=f_text)
            y += line_h
    y += 0.5 * mm
    for ln in _wrap(draw, tr("map.disclaimer"), f_small, col_b - col_a - 3 * mm):
        draw.text((col_a, y), ln, fill=SOFT, font=f_small)
        y += line_h * 0.82

    # middle: legend, then notes
    y = top
    sw, sh = 6.0 * mm, 3.2 * mm
    cols = 2 if len(legend) > 6 else 1
    col_w = (col_c - col_b - 3 * mm) / cols
    per_col = math.ceil(len(legend) / cols) if legend else 0
    for i, (kind, colour, text) in enumerate(legend):
        cx = col_b + (i // per_col) * col_w if per_col else col_b
        cy = y + (i % per_col) * (sh + 1.3 * mm) if per_col else y
        _swatch(draw, kind, colour, (cx, cy, cx + sw, cy + sh), mm, style)
        label = text
        while draw.textlength(label, font=f_text) > col_w - sw - 3 * mm and len(label) > 4:
            label = label[:-2].rstrip() + "…"
        draw.text((cx + sw + 1.5 * mm, cy + sh / 2), label, fill=INK, font=f_text, anchor="lm")
    y += per_col * (sh + 1.3 * mm) + 1.0 * mm
    bottom = (sheet.h_mm - MARGIN_MM) * mm
    for note in notes:
        for ln in _wrap(draw, note, f_small, col_c - col_b - 3 * mm):
            if y + line_h * 0.8 > bottom:
                break
            draw.text((col_b, y), ln, fill=INK, font=f_small)
            y += line_h * 0.82

    # right: north arrow, scale bar, sources
    y = top
    _north(draw, col_c + 3 * mm, y + 2.2 * mm, 7 * mm, f_text)
    _scale_bar(draw, col_c + 10 * mm, y + 3 * mm, sheet, f_small)
    y += 12 * mm
    for ln in _wrap(draw, _sources_text(d), f_small, x1 - col_c):
        if y + line_h * 0.8 > bottom:
            break
        draw.text((col_c, y), ln, fill=SOFT, font=f_small)
        y += line_h * 0.82
    return page


def _sources_text(d: SiteData) -> str:
    names = [tr(f"map.src_{k}") for k in ("terrain", "parcels", "buildings", "roads", "street_land", "landcover",
                                          "greenery", "trees", "zoning") if k in d.sources]
    if "parcel" in d.sources and "parcels" not in d.sources:
        names.insert(1, tr("map.src_parcels"))
    osm = "roads" in d.sources and "OpenStreetMap" in d.sources["roads"].get("source", "") or "landcover" in d.sources
    return tr("map.sources", list=", ".join(names)) + (" " + tr("map.osm_credit") if osm else "")


# ----------------------------------------------------------------------------- output


def write_pdf(pages: list[Image.Image], path: Path, dpi: float) -> None:
    """A PDF with one lossless image per page (Flate, PNG predictor), each page the size of the paper."""
    objs: list[bytes] = [b"", b""]  # 1 catalog, 2 page tree
    kids = []
    for im in pages:
        im = im.convert("RGB")
        w, h = im.size
        a = np.asarray(im, dtype=np.uint8).reshape(h, w * 3)
        up = a.copy()
        up[1:] = a[1:] - a[:-1]  # PNG "Up" filter, modulo 256
        data = zlib.compress(np.hstack([np.full((h, 1), 2, np.uint8), up]).tobytes(), 6)
        objs.append(b"<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceRGB "
                    b"/BitsPerComponent 8 /Filter /FlateDecode /DecodeParms << /Predictor 12 /Colors 3 "
                    b"/BitsPerComponent 8 /Columns %d >> /Length %d >>\nstream\n" % (w, h, w, len(data))
                    + data + b"\nendstream")
        img_id = len(objs)
        pw, ph = w * 72.0 / dpi, h * 72.0 / dpi
        content = b"q %.3f 0 0 %.3f 0 0 cm /Im0 Do Q" % (pw, ph)
        objs.append(b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream")
        objs.append(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %.3f %.3f] /Resources << /XObject << /Im0 %d 0 R "
                    b">> >> /Contents %d 0 R >>" % (pw, ph, img_id, img_id + 1))
        kids.append(len(objs))
    objs[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objs[1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (b" ".join(b"%d 0 R" % k for k in kids), len(kids))
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for o in offsets:
        out += b"%010d 00000 n \n" % o
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(bytes(out))
    tmp.replace(path)


def sheet_stem(paper: str, scale: int, style: str = "plan") -> str:
    """File name of a sheet without extension, e.g. site-map-A3-1-2000, or site-map-A3-1-2000-diagram."""
    return f"site-map-{paper}-1-{scale}" + ("" if style == "plan" else f"-{style}")


def make_site_map(job_id: str, scale: int | None = None, paper: str = "A3", pages: list[str] | None = None,
                  style: str = "plan") -> ToolOutput:
    from .tools import GIS_DIR, terrain_stale, zoning_summary

    pages = list(pages or PAGES)
    bad = [p for p in pages if p not in PAGES]
    if bad:
        raise ArchiError(f"Unknown page(s) {', '.join(bad)}. Use any of: {', '.join(PAGES)}.")
    if style not in STYLES:
        raise ArchiError(f"Unknown style '{style}'. Use one of: {', '.join(STYLES)}.")
    d = load(job_dir(job_id) / GIS_DIR)
    sheet = choose_sheet(tuple(d.meta["bbox"]), paper, scale, _focus(d))
    stale = terrain_stale(job_dir(job_id) / GIS_DIR)
    issues: list[str] = ([stale] if stale else []) + kerb_fit.notes(d.off_road)
    if sheet.cropped:
        issues.append(tr("map.cropped", scale=sheet.scale, paper=paper))
    if not d.land:
        issues.append(tr("map.no_parcels"))
    rendered: list[tuple[str, str, Image.Image]] = []
    info: dict[str, Any] = {}
    if "plan" in pages:
        img, legend, info = plan_page(d, sheet, STYLES[style])
        title = tr("map.title_plan")
        rendered.append(("plan", title, compose(sheet, img, title, d, legend, [], STYLES[style])))
    if "zoning" in pages:
        kinds = [k for k in ZONING_KINDS if d.zoning and k in d.zoning.get("layers", {})]
        if d.zoning is None:
            issues.append(tr("map.zoning_not_fetched"))
        elif not kinds:
            issues.append(tr("map.no_zoning"))
        for kind in kinds:
            img, legend, notes = zoning_page(d, sheet, kind)
            title = tr(f"map.title_{kind}")
            rendered.append((kind, title, compose(sheet, img, title, d, legend, notes)))
    if not rendered:
        raise ArchiError("Nothing to draw: ask for pages ['plan'], or fetch zoning first.")

    out = job_dir(job_id) / MAP_DIR
    out.mkdir(parents=True, exist_ok=True)
    # each sheet keeps its own files, so drawing another paper, scale or style never overwrites the last one;
    # drawing the same sheet again replaces it, pages and all (its previews are <stem>-<page number>-<name>.png)
    stem = sheet_stem(paper, sheet.scale, style)
    for old in [*out.glob(f"{stem}.pdf"), *out.glob(f"{stem}-[0-9]*.png")]:
        old.unlink()
    pdf = out / f"{stem}.pdf"
    write_pdf([r[2] for r in rendered], pdf, sheet.dpi)
    previews = []
    for i, (name, title, img) in enumerate(rendered, 1):
        k = PREVIEW_PX / max(img.size)
        small = img.resize((max(1, int(img.width * k)), max(1, int(img.height * k))), Image.LANCZOS)
        path = out / f"{stem}-{i}-{name.replace('_', '-')}.png"
        small.save(path, optimize=True)
        previews.append({"name": name, "title": title, "preview": _rel(path)})
    data = {
        "job_id": job_id,
        "pdf": _rel(pdf),
        "pages": previews,
        "scale": sheet.scale,
        "paper": paper,
        "style": style,
        "orientation": sheet.orientation,
        "dpi": sheet.dpi,
        "cropped": sheet.cropped,
        "shown_bbox": [round(v, 2) for v in sheet.world],
        "contour_interval_m": info.get("contour_interval_m"),
        "parcels": len(d.land),
        "zoning": zoning_summary(d.zoning),
        "issues": issues,
    }
    summary = tr("map.summary", job=job_id, pages=tr("n.pages", n=len(previews)), n_pages=len(previews),
                 scale=sheet.scale, paper=paper)
    return ToolOutput(data, summary, job_id=job_id)
