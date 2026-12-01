"""Run the site-model flow without Claude: fetch, build, check, preview, export for design software.

The same calls the skill makes, with the gates answered by the options below. Needs the internet for the fetch
(GUGiK public services) and the dev venv:

    servers/print_prep/.venv/Scripts/python scripts/site_test.py                         # the Marki test
    servers/print_prep/.venv/Scripts/python scripts/site_test.py --address "Marki, Okólna 2"
    servers/print_prep/.venv/Scripts/python scripts/site_test.py --parcel 146510_8.0503.139/1 --scale 500 --terrain contour

Files go to <jobs>/<job_id>/: 00-gis (data), 02-prep (print parts and previews), cad (IFC, DXF, OBJ, CSV).
"""

import argparse
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    where = p.add_mutually_exclusive_group()
    where.add_argument("--parcel", help="parcel id, e.g. 143402_1.0056.6 (the default: a lot in Marki)")
    where.add_argument("--address", help='e.g. "Warszawa, Mokotowska 50"')
    where.add_argument("--point", nargs=2, type=float, metavar=("E", "N"), help="EPSG:2180 easting and northing")
    p.add_argument("--size", type=float, help="side of a square area in metres, centred on the place "
                                              "(default 120 around an address or point; a parcel gets --margin)")
    p.add_argument("--margin", type=float, default=40.0, help="metres around a parcel when --size is not given")
    p.add_argument("--scale", type=int, default=1000, help="any denominator from 100 to 5000")
    p.add_argument("--terrain", default="exact", choices=["exact", "contour", "minimal", "flat"])
    p.add_argument("--exaggeration", type=float, default=2.0, help="vertical exaggeration, 1-3 (default 2)")
    p.add_argument("--cad-only", action="store_true", help="skip the print model, export for design software only")
    p.add_argument("--jobs", default=str(REPO / "jobs"), help="jobs folder (default: jobs/ in this repo)")
    a = p.parse_args()
    if not (a.parcel or a.address or a.point):
        # the Marki test: a lot east of Decathlon Targówek, 250 m square around it, one 250 mm tile at 1:1000
        a.parcel, a.size = "143402_1.0056.6", a.size or 250.0

    os.environ["ARCHI_JOBS_DIR"] = a.jobs
    from archi_print_prep import core
    from archi_print_prep.config import ArchiError
    from archi_print_prep.site.tools import build_site, export_site_model, fetch_site_data

    def step(name, fn, *args, **kw):
        t = time.time()
        try:
            out = fn(*args, **kw)
        except ArchiError as e:
            print(f"\n{name} stopped: {e}")
            sys.exit(1)
        print(f"\n[{name}, {time.time() - t:.0f} s] {out.summary}")
        return out

    where = ({"parcel_id": a.parcel} if a.parcel else {"address": a.address} if a.address else {"point": a.point})
    fetched = step("fetch", fetch_site_data, **where, size_m=a.size, margin_m=a.margin)
    job = fetched.job_id
    for w in fetched.data.get("warnings", []):
        print("  warning:", w)

    if not a.cad_only:
        built = step("build", build_site, job, a.scale, "creality-k2-0.4", terrain=a.terrain,
                     vertical_exaggeration=a.exaggeration)
        for issue in built.data.get("issues", []):
            print("  note:", issue)
        checked = step("check", core.check_printability, job)
        for part in checked.data["parts"]:
            print(f"  {part['name']}: {part['status']}, thin area {part['thin_area_mm2']:.2f} mm²")
        previews = step("preview", core.render_preview, job, ["axo", "top"])
        for img in previews.images:
            print("  ", img)

    exported = step("export", export_site_model, job)
    print(f"\nDone. Job {job}:")
    print("  design software:", Path(a.jobs) / exported.data["folder"])
    if not a.cad_only:
        print("  print parts and previews:", Path(a.jobs) / job / "02-prep")
    return 0


if __name__ == "__main__":
    sys.exit(main())
