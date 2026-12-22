"""Measure the lane markings of a site job: against its orthophoto alone, or against a labelled window.

    servers/archi/.venv/Scripts/python scripts/lane_eval.py check <job dir> [--json out.json]
        No labels. For every drawn marking, is there paint under it and how far off is the nearest paint; and
        a list of paint on the carriageway that no marking explains (the missed-lane list), longest first.
    servers/archi/.venv/Scripts/python scripts/lane_eval.py kit <job dir> <out dir> --window E N HALF
        A labelling kit for a square window (centre and half side in EPSG:2180): the orthophoto crop with the
        drawn markings and their ids on it, the markings inside the window as truth.json to correct, and a
        README saying how.
    servers/archi/.venv/Scripts/python scripts/lane_eval.py score <job dir> <truth.json> [--json out.json]
        The job's lanes.json against the corrected truth.json: completeness, correctness, quality, lateral
        error, GEO F1, type accuracy, endpoint error, paint in no-paint areas, zebras and stop lines by count.

Runs from the repo's source, not the installed plugin, so a change to the reader shows here at once.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "servers" / "archi" / "src"))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from archi.site import lane_detect, lane_eval  # noqa: E402


def _read(gis: Path, name: str):
    return json.loads((gis / name).read_text(encoding="utf-8"))


def _roads(gis: Path) -> list[dict]:
    roads = _read(gis, "roads.json")
    return roads["roads"] if isinstance(roads, dict) else roads


def _buildings(gis: Path) -> list[dict]:
    b = _read(gis, "buildings.json")
    return b["buildings"] if isinstance(b, dict) else b


def _pct(v) -> str:
    return "   -  " if v is None else f"{100 * v:5.1f}%"


def _m(v, digits=2) -> str:
    return "  -  " if v is None else f"{v:.{digits}f}"


def check(args) -> int:
    job = Path(args.job)
    gis = job / "00-gis"
    lanes = _read(gis, "lanes.json")
    info = _read(gis, "orthophoto.json")
    photo = lane_detect.Photo(gis / "orthophoto.jpg", info)
    land: dict = {}
    for name in ("street_land.json", "greenery.json"):
        if (gis / name).is_file():
            land.update(_read(gis, name))
    out = lane_eval.paint_check(photo, _roads(gis), _buildings(gis), lanes.get("lines", []),
                                lanes.get("crossings", []), land, lanes.get("parking", []))
    print(f"{job.name}: {out['streets_read']} streets read, pixel {info.get('pixel_m')} m, photo {info.get('year')}")
    print(f"{'marking':12s} {'lines':>5s} {'samples':>7s} {'under paint':>11s} {'paint near':>10s} "
          f"{'off median':>10s} {'off p95':>8s}")
    for kind, s in sorted(out["markings"].items()):
        print(f"{kind:12s} {s['lines']:5d} {s['samples']:7d} {_pct(s['under_paint_share']):>11s} "
              f"{_pct(s['paint_near_share']):>10s} {_m(s['offset_median_m'], 3):>10s} {_m(s['offset_p95_m'], 3):>8s}")
    print(f"paint on carriageways {out['paint_on_carriageway_m2']} m2, explained by a drawn marking "
          f"{_pct(out['paint_explained_share'])}; unexplained patches {len(out['unexplained_patches'])}, "
          f"{out['unexplained_m']} m in all")
    for p in out["unexplained_patches"][: args.top]:
        print(f"  {p['length_m']:5.1f} m {p['shape']:6s} on {p['street']:20s} at {p['centre'][0]:.1f} {p['centre'][1]:.1f}"
              f"  {p['across_m']:.1f} m across, {p['offset_m']:+.1f} m from the centre line, {p['area_m2']:.1f} m2")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1), encoding="utf-8")
        print("written", args.json)
    return 0


def kit(args) -> int:
    job = Path(args.job)
    gis = job / "00-gis"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ce, cn, half = args.window
    window = (ce - half, cn - half, ce + half, cn + half)
    lanes = _read(gis, "lanes.json")
    info = _read(gis, "orthophoto.json")
    e0, n0, e1, n1 = info["bbox"]
    img = Image.open(gis / "orthophoto.jpg").convert("RGB")
    W, H = img.size
    pe, pn = (e1 - e0) / W, (n1 - n0) / H

    def px(e, n):
        return ((e - e0) / pe, (n1 - n) / pn)

    lines = lane_eval.clip(lanes.get("lines", []), window)
    crossings = lane_eval.clip_crossings(lanes.get("crossings", []), window)
    # the crop, twice: bare, and with the drawn markings and their ids on it
    x0, y0 = px(window[0], window[3])
    x1, y1 = px(window[2], window[1])
    crop_box = (int(max(0, x0)), int(max(0, y0)), int(min(W, x1)), int(min(H, y1)))
    img.crop(crop_box).save(out / "window.png")
    draw = ImageDraw.Draw(img, "RGBA")
    try:
        font = ImageFont.truetype("arial.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    colours = {"dashed": (80, 200, 255, 255), "continuous": (255, 120, 255, 255), "stop_line": (255, 60, 60, 255)}
    for c in crossings:
        for ring in c.get("stripes", []):
            draw.polygon([px(*p[:2]) for p in ring], outline=(255, 255, 0, 255), width=2)
        draw.text(px(*c["centre"]), c["id"], fill=(255, 255, 0, 255), font=font)
    for x in lines:
        pts = [px(*p[:2]) for p in x["line"]]
        kind = "stop_line" if x.get("kind") == "stop_line" else x.get("type", "dashed")
        draw.line(pts, fill=colours.get(kind, (255, 255, 255, 255)), width=3)
        mid = pts[len(pts) // 2]
        draw.text(mid, x["id"], fill=colours.get(kind, (255, 255, 255, 255)), font=font)
    img.crop(crop_box).save(out / "window-drawn.png")
    truth = {
        "note": "Ground truth for the window below: correct these entries until they match the paint on "
                "window.png. Delete a line that is not there, move its points, change its type (dashed, "
                "continuous), shorten it to where the paint stops; add lines the photo shows and the job missed "
                "(any id, kind stop_line for a stop line); add zebras as crossings with stripes; draw no_paint "
                "rings round bare carriageway, junction boxes first. Coordinates are EPSG:2180 metres, as in "
                "lanes.json. Everything here is scored, so leave only what is really painted.",
        "job": job.name, "window": list(window), "pixel_m": info.get("pixel_m"), "year": info.get("year"),
        "lines": [{k: v for k, v in x.items() if k in ("id", "road", "type", "kind", "line")} for x in lines],
        "crossings": [{k: v for k, v in c.items() if k in ("id", "road", "centre", "kind", "stripes")}
                      for c in crossings],
        "no_paint": [],
    }
    (out / "truth.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
    (out / "README.txt").write_text(
        f"Labelling kit for {job.name}, window {window[0]:.0f} {window[1]:.0f} to {window[2]:.0f} {window[3]:.0f} "
        f"(EPSG:2180), {2 * half:.0f} m square at {info.get('pixel_m')} m per pixel.\n\n"
        "window.png        the orthophoto crop, nothing drawn on it\n"
        "window-drawn.png  the same with the job's markings and their ids: cyan dashed, magenta continuous, "
        "red stop lines, yellow zebras\n"
        "truth.json        the job's markings inside the window, to correct into the ground truth\n\n"
        "Pixel (x, y) of window.png is at E = {:.2f} + x * {:.3f}, N = {:.2f} - y * {:.3f}.\n\n"
        "When done:\n"
        "  servers/archi/.venv/Scripts/python scripts/lane_eval.py score <job dir> <this folder>/truth.json\n"
        .format(window[0], pe, window[3], pn), encoding="utf-8")
    print(f"kit in {out}: {len(lines)} lines, {len(crossings)} crossings in the window; "
          f"crop {crop_box[2] - crop_box[0]} x {crop_box[3] - crop_box[1]} px")
    return 0


def score(args) -> int:
    job = Path(args.job)
    gis = job / "00-gis"
    lanes = _read(gis, "lanes.json")
    truth = json.loads(Path(args.truth).read_text(encoding="utf-8"))
    out = lane_eval.score(lanes, truth, _roads(gis))
    L = out["lines"]
    cov, lat, g, ty, ends = L["coverage"], L["lateral"], L["geo"], L["types"], L["endpoints"]
    print(f"{job.name} against {Path(args.truth).name}, window {out['window']}, buffer {out['buffer_m']} m")
    print(f"lane lines   drawn {cov['drawn_m']:7.1f} m  reference {cov['reference_m']:7.1f} m")
    print(f"  completeness {_pct(cov['completeness'])}  correctness {_pct(cov['correctness'])}  "
          f"quality {_pct(cov['quality'])}")
    print(f"  lateral      rms {_m(lat['rms_m'], 3)} m  median {_m(lat['median_m'], 3)} m  p95 {_m(lat['p95_m'], 3)} m"
          f"  ({lat['samples']} samples)")
    print(f"  GEO          precision {_pct(g['precision'])}  recall {_pct(g['recall'])}  F1 {_pct(g['f1'])}")
    print(f"  type         accuracy {_pct(ty['accuracy'])}  {ty['confusion']}")
    print(f"  endpoints    median {_m(ends['median_m'])} m  p95 {_m(ends['p95_m'])} m  within 1 m "
          f"{_pct(ends['within_1m'])}  no drawn end within {lane_eval.ENDPOINT_FAR_M:.0f} m: {ends['missing']} "
          f"of {ends['reference_ends']}")
    for kind, c in L["by_road_kind"].items():
        print(f"    {kind:12s} drawn {c['drawn_m']:6.1f} m ref {c['reference_m']:6.1f} m  completeness "
              f"{_pct(c['completeness'])}  correctness {_pct(c['correctness'])}")
    S = out["stop_lines"]
    print(f"stop lines   drawn {S['count']['drawn']} reference {S['count']['reference']} matched "
          f"{S['count']['matched']}  precision {_pct(S['count']['precision'])} recall {_pct(S['count']['recall'])}"
          f"  lateral median {_m(S['lateral']['median_m'], 3)} m")
    Z = out["zebras"]
    print(f"zebras       drawn {Z['drawn']} reference {Z['reference']} matched {Z['matched']}  precision "
          f"{_pct(Z['precision'])} recall {_pct(Z['recall'])}  stripe IoU {_pct(Z['stripe_iou'])}")
    N = out["no_paint"]
    print(f"no-paint areas {N['area_m2']} m2: {N['inside_m']} m of drawn line inside them")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1), encoding="utf-8")
        print("written", args.json)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="the markings against the photo alone")
    c.add_argument("job")
    c.add_argument("--json")
    c.add_argument("--top", type=int, default=25, help="how many unexplained patches to list")
    c.set_defaults(fn=check)
    k = sub.add_parser("kit", help="a labelling kit for a window")
    k.add_argument("job")
    k.add_argument("out")
    k.add_argument("--window", nargs=3, type=float, required=True, metavar=("E", "N", "HALF"))
    k.set_defaults(fn=kit)
    s = sub.add_parser("score", help="the markings against a corrected truth.json")
    s.add_argument("job")
    s.add_argument("truth")
    s.add_argument("--json")
    s.set_defaults(fn=score)
    args = p.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
