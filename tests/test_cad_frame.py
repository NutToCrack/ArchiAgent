"""The CAD export fitted to the user's model: PUWG 2000 against pyproj, an origin of their choice, the true height
that becomes z = 0, and an outline everything is cut to."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from shapely.affinity import rotate, translate
from shapely.geometry import Point, Polygon, box

from archi.config import ArchiError
from archi.site import geo
from archi.site.cad import OutputFrame
from archi.site.tools import export_site_model
from fixtures.make_site import E0, N0, write_green_site

# EPSG:2180 -> PUWG 2000 by pyproj 3.8.0 (PROJ 9.7), stored so that pyproj is no dependency
PYPROJ = [
    ("EPSG:2178", (637000.0, 487000.0), (7500458.0059, 5788709.8304)),
    ("EPSG:2178", (640500.0, 488900.0), (7504010.4818, 5790513.2128)),
    ("EPSG:2178", (690000.0, 420000.0), (7551612.2007, 5720257.8706)),
    ("EPSG:2176", (240000.0, 480000.0), (5513717.1321, 5776808.5743)),
    ("EPSG:2177", (450000.0, 600000.0), (6516692.0810, 5903445.1133)),
    ("EPSG:2179", (800000.0, 380000.0), (8450856.0020, 5674995.8132)),
]

CRS = "EPSG:2178"
ORIGIN = [7500450.0, 5788700.0]  # whole metres near the site, as a user's model would have it
ZERO = 79.33
CENTRE_2180 = (E0 - 5, N0 + 10)  # the tower stands inside the clip whole


def _clip() -> list[list[float]]:
    """A 70 x 50 m frame in EPSG:2178, turned 30 degrees, around the tower."""
    cx, cy = geo.from_2180_to(CRS, *CENTRE_2180)
    frame = rotate(box(cx - 35, cy - 25, cx + 35, cy + 25), 30, origin=(cx, cy))
    return [list(p) for p in frame.exterior.coords[:-1]]


def _obj(path) -> tuple[str, dict[str, np.ndarray]]:
    """The OBJ header line and the vertices of each group."""
    lines = path.read_text(encoding="ascii").splitlines()
    groups: dict[str, list[list[float]]] = {}
    name = ""
    for line in lines:
        if line.startswith("g "):
            name = line[2:]
        elif line.startswith("v "):
            groups.setdefault(name, []).append([float(v) for v in line.split()[1:]])
    return lines[0], {k: np.asarray(v) for k, v in groups.items()}


def _csv(path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", skiprows=1)


def test_puwg_2000_matches_pyproj():
    for crs, (e, n), (x, y) in PYPROJ:
        assert math.dist(geo.from_2180_to(crs, e, n), (x, y)) < 0.01  # within a centimetre
        assert math.dist(geo.to_2180_from(crs, x, y), (e, n)) < 0.01
        lat, lon = geo.from_2180(e, n)
        assert math.dist(geo.to_2000(lat, lon, geo.CRS_2000[crs]), (x, y)) < 0.01


@pytest.fixture(scope="module")
def exports(jobs):
    """The green site exported twice: as always, and into EPSG:2178 with an origin, a zero height and a clip."""
    out = {}
    for job, kw in (("site-synthetic-frame-plain", {}),
                    ("site-synthetic-frame-2178", {"crs": CRS, "origin": ORIGIN, "zero_height": ZERO,
                                                   "clip": _clip()})):
        write_green_site(jobs / job)
        data = export_site_model(job, **kw).data
        out[job.rsplit("-", 1)[1]] = (data, jobs / job / "cad")
    return out


def test_the_default_export_is_unchanged(exports):
    data, cad = exports["plain"]
    assert data["crs"] == "EPSG:2180" and data["origin"] == data["origin_2180"] == [E0, N0]
    assert data["zero_height"] == 0.0 and not data["clipped"]
    header, _ = _obj(cad / "site.obj")
    assert header == "# Archi site export, metres, z up; local origin E 637000 N 487000 (EPSG:2180)"
    meta = json.loads((cad / "export.json").read_text(encoding="utf-8"))
    assert meta["origin_2180"] == [E0, N0] and meta["height_datum"] == "PL-KRON86-NH"
    assert ("Units: metres. Up axis: z. Heights: true heights above sea level (PL-KRON86-NH).\n"
            "Local origin: easting 637000, northing 487000 in EPSG:2180 (Poland CS92).\n"
            "To get real coordinates: E = x + 637000, N = y + 487000.\n"
            "The IFC file stores this offset as an IfcMapConversion.\n") in (cad / "README.txt").read_text("utf-8")


def test_an_export_fitted_to_a_model_in_puwg_2000(exports):
    import ifcopenshell

    data, cad = exports["2178"]
    assert data["crs"] == CRS and data["origin"] == ORIGIN and data["zero_height"] == ZERO and data["clipped"]
    assert not data["clip_past_area"] and not data["issues"]
    assert math.dist(data["origin_2180"], geo.to_2180_from(CRS, *ORIGIN)) < 0.001
    clip_local = translate(Polygon(_clip()), -ORIGIN[0], -ORIGIN[1]).buffer(0.002)  # the files are to the mm

    # every vertex of the OBJ and every terrain point lies inside the clip
    header, groups = _obj(cad / "site.obj")
    assert header.endswith(f"E 7500450 N 5788700 ({CRS}); z = 0 at 79.33 m (PL-KRON86-NH)")
    every = np.vstack(list(groups.values()))
    assert all(clip_local.covers(Point(x, y)) for x, y, _ in every)
    points = _csv(cad / "terrain-points.csv")
    assert len(points) and all(clip_local.covers(Point(x, y)) for x, y, _ in points)

    # heights are the true ones less 79.33 m: the terrain points match those of the plain export, moved
    plain_data, plain_cad = exports["plain"]
    plain = _csv(plain_cad / "terrain-points.csv")
    e, n = geo.to_2180_from(CRS, points[:, 0] + ORIGIN[0], points[:, 1] + ORIGIN[1])
    local = np.c_[np.asarray(e) - E0, np.asarray(n) - N0]
    nearest = np.argmin(((plain[None, :, :2] - local[:, None, :]) ** 2).sum(-1), axis=1)
    assert np.abs(plain[nearest, :2] - local).max() < 0.01  # the same grid nodes, within a centimetre
    assert np.abs(points[:, 2] - (plain[nearest, 2] - ZERO)).max() < 0.002
    # the tower, inside the clip whole, keeps its height above the new zero
    _, plain_groups = _obj(plain_cad / "site.obj")
    top = max(v[:, 2].max() for k, v in plain_groups.items() if k.startswith("building_"))
    assert max(v[:, 2].max() for k, v in groups.items() if k.startswith("building_")) == pytest.approx(top - ZERO,
                                                                                                         abs=0.002)
    # and the clip cut things away: fewer buildings than the whole area has
    assert sum(k.startswith("building_") for k in groups) < sum(k.startswith("building_") for k in plain_groups)

    # the site plan stays inside the clip too
    lines = (cad / "site-plan.dxf").read_text(encoding="ascii").splitlines()
    pairs = list(zip(lines[0::2], lines[1::2]))
    start = pairs.index(("2", "ENTITIES"))
    xy = [(float(a[1]), float(b[1])) for a, b in zip(pairs[start:], pairs[start + 1:]) if a[0] == "10" and b[0] == "20"]
    assert xy and all(clip_local.buffer(0.05).covers(Point(p)) for p in xy)

    # the IFC and the README say where the files are
    f = ifcopenshell.open(str(cad / "site.ifc"))
    conv = f.by_type("IfcMapConversion")[0]
    assert (conv.Eastings, conv.Northings, conv.OrthogonalHeight) == (ORIGIN[0], ORIGIN[1], ZERO)
    assert conv.TargetCRS.Name == CRS
    readme = (cad / "README.txt").read_text(encoding="utf-8")
    assert "easting 7500450, northing 5788700 in EPSG:2178 (Poland CS2000 zone 7" in readme
    assert "height = z + 79.33" in readme and "cut to the outline" in readme


def test_frames_that_do_not_fit_are_refused(jobs):
    with pytest.raises(ArchiError, match="crs"):
        OutputFrame("EPSG:4326")
    with pytest.raises(ArchiError, match="origin"):
        OutputFrame(CRS, origin=[5788700.0, 7500450.0])  # northing first
    with pytest.raises(ArchiError, match="origin"):
        OutputFrame("EPSG:2177", origin=ORIGIN)  # zone 7 coordinates in zone 6
    with pytest.raises(ArchiError, match="clip"):
        OutputFrame(CRS, clip=[[7500450.0, 5788700.0], [7500451.0, 5788700.0]])
    job = "site-synthetic-frame-2178"
    far = [[x + 5000, y] for x, y in _clip()]
    with pytest.raises(ArchiError, match="overlap"):
        export_site_model(job, ["csv"], crs=CRS, clip=far)


def test_a_clip_past_the_area_is_reported(exports):
    job = "site-synthetic-frame-2178"
    wide = [[x + 60, y] for x, y in _clip()]  # the green site is 120 m across: this reaches past its east edge
    out = export_site_model(job, ["csv"], crs=CRS, clip=wide)
    assert out.data["clip_past_area"] and "reaches past the fetched area" in out.data["issues"][0]
    assert "reaches past" in out.summary


def test_every_export_says_what_is_measured_and_what_is_guessed(jobs):
    """One line, not a table: where the ground came from, and how many building heights are guesses."""
    from fixtures.make_site import write_site

    job = "site-synthetic-honest-0000"
    write_site(jobs / job)
    out = export_site_model(job, formats=["csv"])
    sources = json.loads((jobs / job / "00-gis" / "sources.json").read_text(encoding="utf-8"))
    assert f"Ground: {sources['terrain']['source']}" in out.summary
    assert "building heights guessed" in out.summary
    assert out.data["buildings_guessed_height"] <= out.data["buildings"]
