"""Zoning for a site: local plans (MPZP) and general plans (POG), from GUGiK's national WMS services.

Neither service offers the zones as vectors (no WFS), so zoning is kept the way the services draw it: an image of
the area at a fixed resolution, in the colours of the plans. Text comes from GetFeatureInfo at chosen points:
- local plans: the plan's name, resolution, date and links to its text and drawing (layer plany_granice);
  zone symbols only where the commune's own service answers;
- general plans, adopted or in preparation: the zone symbol and its limits (height, intensity, site coverage,
  biologically active area).

General plan zones use one national colour key, so each pixel of their image tells its zone. Local plans use the
colours of each commune's drawing; their key is the plan drawing itself.
"""

from __future__ import annotations

import html
import io
import re
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from ..config import ArchiError, Deadline

WSS = "https://mapy.geoportal.gov.pl/wss/ext/"
MPZP = WSS + "KrajowaIntegracjaMiejscowychPlanowZagospodarowaniaPrzestrzennego"
POG = WSS + "PlanyOgolneGmin"
POG_DRAFT = WSS + "ProjektowanePlanyOgolneGmin"
MAX_PX = 4000  # the services refuse images over 4096 pixels a side
FINEST_M = 0.25
MAX_SIDE_PX = 3000
MIN_COVER = 0.01  # a plan reaching less of the area than this gets no page: a sliver at the edge says nothing

# what is drawn for each kind of plan; scanned drawings go under the vector zones
LAYERS = {
    "mpzp": (MPZP, "raster,wektor-str"),
    "pog": (POG, "strefaPlanistyczna"),
    "pog_draft": (POG_DRAFT, "strefaPlanistyczna"),
}

# General plan zones: the national colour key as the services draw it, and the zone names
POG_ZONES: dict[str, tuple[tuple[int, int, int], str, str]] = {
    "SW": ((154, 124, 100), "strefa wielofunkcyjna z zabudową mieszkaniową wielorodzinną",
           "mixed-use zone with multi-family housing"),
    "SJ": ((217, 180, 115), "strefa wielofunkcyjna z zabudową mieszkaniową jednorodzinną",
           "mixed-use zone with single-family housing"),
    "SZ": ((255, 230, 171), "strefa wielofunkcyjna z zabudową zagrodową", "mixed-use zone with farmsteads"),
    "SU": ((255, 108, 105), "strefa usługowa", "services zone"),
    "SH": ((255, 132, 183), "strefa handlu wielkopowierzchniowego", "large-format retail zone"),
    "SP": ((175, 136, 222), "strefa gospodarcza", "business and industry zone"),
    "SI": ((204, 204, 204), "strefa infrastrukturalna", "infrastructure zone"),
    "SN": ((187, 245, 139), "strefa zieleni i rekreacji", "green and recreation zone"),
    "SC": ((176, 211, 203), "strefa cmentarzy", "cemetery zone"),
    "SG": ((252, 212, 255), "strefa górnictwa", "mining zone"),
    "SO": ((227, 255, 199), "strefa otwarta", "open zone"),
    "SR": ((254, 245, 162), "strefa produkcji rolniczej", "agricultural production zone"),
    "SK": ((242, 242, 242), "strefa komunikacyjna", "transport zone"),
}
_SYMBOLS = list(POG_ZONES)
_COLOURS = np.array([POG_ZONES[s][0] for s in _SYMBOLS], dtype=np.int16)

# general plan attributes, as the GML names them -> keys Archi reports
POG_FIELDS = {
    "symbol": "symbol", "oznaczenie": "designation", "nazwa": "name",
    "maksWysokoscZabudowy": "max_height_m", "maksNadziemnaIntensywnoscZabudowy": "max_intensity",
    "maksUdzialPowierzchniZabudowy": "max_site_coverage_pct",
    "minUdzialPowierzchniBiologicznieCzynnej": "min_biologically_active_pct",
    "profilPodstawowy": "basic_profile", "profilDodatkowy": "additional_profile", "status": "status",
    "obowiazujeOd": "valid_from", "charakterUstalenia": "binding",
}
PLAN_FIELDS = {
    "Nazwa planu": "name", "Uchwała": "resolution", "Data uchwały": "adopted", "Numer planu": "number",
    "Zmiana": "change", "Poziom informatyzacji": "data_level", "Treść uchwały": "text_url",
    "Rysunek planu": "drawing_url", "Dziennik": "journal", "Identyfikator": "id",
}


def _request(url: str, timeout: float = 120) -> bytes:
    from .services import _request as get

    return get(url, timeout=timeout)


def _bbox_param(e0: float, n0: float, e1: float, n1: float) -> str:
    return f"{n0},{e0},{n1},{e1}"  # WMS 1.3.0 in EPSG:2180: northing first


def _service_error(data: bytes) -> str:
    text = re.sub(r"<[^>]+>", " ", data.decode("utf-8", "replace"))
    return re.sub(r"\s+", " ", html.unescape(text)).strip()[:300]


def resolution_for(bbox: tuple[float, float, float, float]) -> float:
    side = max(bbox[2] - bbox[0], bbox[3] - bbox[1])
    return max(FINEST_M, side / MAX_SIDE_PX)


def wms_image(url: str, layers: str, bbox: tuple[float, float, float, float], res: float,
              deadline: Deadline | None = None) -> np.ndarray:
    """The area drawn by a WMS layer, north up, as an RGBA array; fetched in pieces under the size limit."""
    e0, n0, e1, n1 = bbox
    w, h = max(1, int(round((e1 - e0) / res))), max(1, int(round((n1 - n0) / res)))
    out = np.zeros((h, w, 4), dtype=np.uint8)
    for r0 in range(0, h, MAX_PX):
        for c0 in range(0, w, MAX_PX):
            if deadline:
                deadline.check()
            r1, c1 = min(r0 + MAX_PX, h), min(c0 + MAX_PX, w)
            box = (e0 + c0 * res, n1 - r1 * res, e0 + c1 * res, n1 - r0 * res)
            q = {"SERVICE": "WMS", "VERSION": "1.3.0", "REQUEST": "GetMap", "LAYERS": layers,
                 "STYLES": ",".join("" for _ in layers.split(",")), "CRS": "EPSG:2180", "BBOX": _bbox_param(*box),
                 "WIDTH": str(c1 - c0), "HEIGHT": str(r1 - r0), "FORMAT": "image/png", "TRANSPARENT": "TRUE"}
            data = _request(url + "?" + urllib.parse.urlencode(q))
            if not data.startswith(b"\x89PNG"):
                raise ArchiError(f"The zoning service sent no image ({_service_error(data)}).")
            out[r0:r1, c0:c1] = np.asarray(Image.open(io.BytesIO(data)).convert("RGBA"))
    return out


def parse_feature_info(data: bytes) -> list[dict[str, str]]:
    """Attributes of the features at a point. The services answer in GML (general plans) or as HTML tables or
    lists (local plans, passed through from each commune), so all three are read."""
    text = data.decode("utf-8", "replace")
    if "msGMLOutput" in text[:500]:
        try:
            root = ET.fromstring(data)
        except ET.ParseError:
            return []
        feats = []
        for el in root.iter():
            if el.tag.endswith("_feature"):
                feats.append({c.tag.rsplit("}", 1)[-1]: (c.text or "").strip() for c in el
                              if not c.tag.endswith("boundedBy")})
        return feats
    text = re.sub(r"<script.*?</script>|<style.*?</style>", "", text, flags=re.S | re.I)

    def clean(s: str) -> str:
        return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s))).strip()

    feats = []
    for table in re.findall(r"<table.*?</table>", text, re.S | re.I):
        row = {}
        for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", table, re.S | re.I):
            cells = [clean(c) for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", tr, re.S | re.I)]
            if len(cells) >= 2 and cells[0]:
                row[cells[0]] = cells[1]
        if row:
            feats.append(row)
    if not feats:
        row = {}
        for li in re.findall(r"<li[^>]*>(.*?)</li>", text, re.S | re.I):
            m = re.match(r'\s*<span[^>]*class="list-item-value"[^>]*>(.*?)</span>(.*)', li, re.S | re.I)
            if m:
                row[clean(m.group(1))] = clean(m.group(2))
        if row:
            feats.append(row)
    return feats


def feature_info(url: str, layer: str, e: float, n: float) -> list[dict[str, str]]:
    """GetFeatureInfo at a point, asked through a small 1 m/pixel window around it."""
    half = 50
    q = {"SERVICE": "WMS", "VERSION": "1.3.0", "REQUEST": "GetFeatureInfo", "LAYERS": layer, "QUERY_LAYERS": layer,
         "STYLES": "", "CRS": "EPSG:2180", "BBOX": _bbox_param(e - half, n - half, e + half, n + half),
         "WIDTH": str(2 * half), "HEIGHT": str(2 * half), "I": str(half), "J": str(half),
         "INFO_FORMAT": "application/vnd.ogc.gml", "FEATURE_COUNT": "10"}
    try:
        return parse_feature_info(_request(url + "?" + urllib.parse.urlencode(q), timeout=60))
    except ArchiError:
        return []


def classify_pog(img: np.ndarray, tolerance: int = 8) -> np.ndarray:
    """General plan zone per pixel: index into POG_ZONES, or -1 (no plan, outlines, labels)."""
    rgb = img[..., :3].astype(np.int16)
    out = np.full(img.shape[:2], -1, dtype=np.int8)
    best = np.full(img.shape[:2], 1 << 14, dtype=np.int16)
    for i, colour in enumerate(_COLOURS):
        d = np.abs(rgb - colour).sum(axis=2)
        hit = (d < best) & (d <= tolerance) & (img[..., 3] > 200)
        out[hit], best[hit] = i, d[hit]
    return out


def symbol(index: int) -> str:
    return _SYMBOLS[index]


def _mask(polygons: list[list[list[list[float]]]], bbox: tuple[float, float, float, float], res: float,
          shape: tuple[int, int]) -> np.ndarray:
    e0, _, _, n1 = bbox
    img = Image.new("L", (shape[1], shape[0]), 0)
    draw = ImageDraw.Draw(img)
    for poly in polygons:
        for k, ring in enumerate(poly):
            pts = [((x - e0) / res, (n1 - y) / res) for x, y in ring]
            if len(pts) >= 3:
                draw.polygon(pts, fill=255 if k == 0 else 0)
    return np.asarray(img) > 127


def _pog_record(feat: dict[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for src, key in POG_FIELDS.items():
        value = feat.get(src, "").strip()
        if not value or value == "-":
            continue
        if key.startswith(("max_", "min_")):
            try:
                out[key] = float(value.replace(",", "."))
                continue
            except ValueError:
                pass
        out[key] = value
    return out


def _plan_record(feat: dict[str, str]) -> dict[str, str]:
    return {key: feat[src] for src, key in PLAN_FIELDS.items() if feat.get(src)}


def zoning_in(bbox: tuple[float, float, float, float], plot: list[list[list[list[float]]]] | None, out_dir: Path,
              deadline: Deadline) -> dict[str, Any]:
    """Fetches the zoning images into out_dir and returns what zoning.json records."""
    e0, n0, e1, n1 = bbox
    res = resolution_for(bbox)
    out_dir.mkdir(parents=True, exist_ok=True)
    at = "plot" if plot else "centre"  # where the zones are read: the plot, or the middle of the area
    meta: dict[str, Any] = {"bbox": list(bbox), "resolution_m": res, "layers": {}, "plans": [], at: {}}
    if plot:
        pts = np.vstack([np.asarray(ring) for poly in plot for ring in poly[:1]])
        pe, pn = (pts.min(axis=0) + pts.max(axis=0)) / 2
    else:
        pe, pn = (e0 + e1) / 2, (n0 + n1) / 2
    images = {}
    for name, (url, layers) in LAYERS.items():
        img = wms_image(url, layers, bbox, res, deadline)
        cover = float((img[..., 3] > 0).mean())
        if cover < MIN_COVER:
            continue
        images[name] = img
        file = f"{name}.png"
        Image.fromarray(img).save(out_dir / file, optimize=True)
        meta["layers"][name] = {"file": file, "coverage": round(cover, 3)}

    # local plans: names, resolutions and links, sampled over the area
    if "mpzp" in images:
        seen = set()
        samples = [(pe, pn)] + [(e0 + (e1 - e0) * fx, n0 + (n1 - n0) * fy)
                                for fy in (0.17, 0.5, 0.83) for fx in (0.17, 0.5, 0.83)]
        for i, (e, n) in enumerate(samples):
            deadline.check()
            for feat in feature_info(MPZP, "plany_granice", e, n):
                rec = _plan_record(feat)
                key = rec.get("id") or rec.get("name")
                if key and key not in seen:
                    seen.add(key)
                    meta["plans"].append(rec)
                    if i == 0:
                        meta[at].setdefault("local_plans", []).append(rec.get("name", ""))
        zone = [f for f in feature_info(MPZP, "wektor-str", pe, pn) if f]
        if zone:
            meta[at]["local_plan_zone"] = zone[0]

    # general plans: zones over the plot (or the area centre), with their limits
    for name in ("pog", "pog_draft"):
        img = images.get(name)
        if img is None:
            continue
        cls = classify_pog(img)
        found = cls[cls >= 0]
        shares = {symbol(int(i)): round(float((found == i).mean()), 3) for i in np.unique(found)} if found.size else {}
        meta["layers"][name]["zones"] = dict(sorted(shares.items(), key=lambda kv: -kv[1]))
        where = _mask(plot, bbox, res, cls.shape) if plot else None
        if where is None or not where.any():
            where = np.zeros(cls.shape, dtype=bool)
            r, c = int((n1 - pn) / res), int((pe - e0) / res)
            where[max(r - 2, 0):r + 3, max(c - 2, 0):c + 3] = True
        inside = cls[where]
        inside = inside[inside >= 0]
        zones = []
        url = LAYERS[name][0]
        for i in np.unique(inside)[:6]:
            share = float((inside == i).mean())
            if share < 0.03:
                continue
            rows, cols = np.nonzero(where & (cls == i))
            k = len(rows) // 2
            e, n = e0 + (cols[k] + 0.5) * res, n1 - (rows[k] + 0.5) * res
            deadline.check()
            feats = feature_info(url, "strefaPlanistyczna", e, n)
            rec = _pog_record(feats[0]) if feats else {"symbol": symbol(int(i))}
            rec["share_of_plot"] = round(share, 3)
            zones.append(rec)
        if zones:
            meta[at][name] = sorted(zones, key=lambda z: -z["share_of_plot"])
    return meta
