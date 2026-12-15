"""LoD2 roofs: the roof surfaces read from a CityGML file, built into a closed solid with the gable in the CAD
export, and flat roofs exactly as before when roofs are not asked for."""

from __future__ import annotations

import io
import json

import numpy as np
import pytest
import trimesh

from archi_print_prep.site import services
from archi_print_prep.site.cad import SiteGeometry
from archi_print_prep.site.tools import _gis, _load
from fixtures.make_site import E0, N0, write_site

BID = "ID-1465-AAAAAAAA-0000-0000-0000-000000000001"
X0, Y0 = E0 - 30.0, N0 + 40.0  # a 10 x 6 m house, ridge along x
BASE, EAVES, RIDGE = 100.0, 103.0, 105.0


def _pos(pts):
    return "".join(f'<gml:pos srsDimension="3">{x} {y} {z}</gml:pos>' for x, y, z in pts)


def _gml(extra_ground: bool = True) -> bytes:
    south = [(X0, Y0, EAVES), (X0 + 10, Y0, EAVES), (X0 + 10, Y0 + 3, RIDGE), (X0, Y0 + 3, RIDGE), (X0, Y0, EAVES)]
    north = [(X0, Y0 + 3, RIDGE), (X0 + 10, Y0 + 3, RIDGE), (X0 + 10, Y0 + 6, EAVES), (X0, Y0 + 6, EAVES),
             (X0, Y0 + 3, RIDGE)]
    roofs = "".join(
        f'<bldg:boundedBy><bldg:RoofSurface><bldg:lod2MultiSurface><gml:MultiSurface><gml:surfaceMember>'
        f'<gml:Polygon><gml:exterior><gml:LinearRing>{_pos(p)}</gml:LinearRing></gml:exterior></gml:Polygon>'
        f'</gml:surfaceMember></gml:MultiSurface></bldg:lod2MultiSurface></bldg:RoofSurface></bldg:boundedBy>'
        for p in (south, north))
    return (
        '<?xml version="1.0" encoding="UTF-8"?><core:CityModel xmlns:core="http://www.opengis.net/citygml/2.0" '
        'xmlns:bldg="http://www.opengis.net/citygml/building/2.0" xmlns:gml="http://www.opengis.net/gml">'
        f'<core:cityObjectMember><bldg:Building gml:id="{BID}">{roofs}</bldg:Building></core:cityObjectMember>'
        '<core:cityObjectMember><bldg:Building gml:id="ID-other"><bldg:boundedBy/></bldg:Building>'
        '</core:cityObjectMember></core:CityModel>').encode()


def test_roofs_are_read_for_the_wanted_buildings():
    found = services._parse_roofs(io.BytesIO(_gml()), {BID})
    assert list(found) == [BID] and len(found[BID]) == 2
    zs = {p[2] for r in found[BID] for p in r["ring"]}
    assert zs == {EAVES, RIDGE}
    assert services._parse_roofs(io.BytesIO(_gml()), {"ID-unknown"}) == {}


def _geo(jobs, name, roofs):
    gis = write_site(jobs / name)
    ring = [[X0, Y0], [X0 + 10, Y0], [X0 + 10, Y0 + 6], [X0, Y0 + 6]]
    b = {"id": BID, "footprint": ring, "holes": [], "base_h": BASE, "top_h": RIDGE, "source": "GUGiK LoD1 test"}
    if roofs:
        b["roofs"] = services._parse_roofs(io.BytesIO(_gml()), {BID})[BID]
    (gis / "buildings.json").write_text(json.dumps([b]), encoding="utf-8")
    t = np.load(gis / "terrain.npz")
    np.savez_compressed(gis / "terrain.npz", es=t["es"], ns=t["ns"], heights=np.full_like(t["heights"], BASE))
    return SiteGeometry(_load(gis)[1])


def test_gabled_roof_is_a_closed_solid_with_the_gable(jobs):
    geo = _geo(jobs, "site-synthetic-lod2-0000", True)
    b = geo.buildings[0]
    assert b["roof"] == "lod2"
    mesh = trimesh.Trimesh(b["vertices"], b["faces"], process=False)
    assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0
    assert mesh.bounds[1][2] == pytest.approx(RIDGE, abs=0.01)
    # the walls stand to the eaves at the long sides and to the ridge at the gables
    ridge_line = mesh.vertices[np.isclose(mesh.vertices[:, 2], RIDGE, atol=0.01)]
    assert len(ridge_line) >= 2 and np.allclose(ridge_line[:, 1], Y0 + 3 - N0, atol=0.01)
    # volume: a 10 x 6 prism to the eaves, a gable of 6 x 2 / 2 over 10 m, from 0.3 m below the base
    sink = 0.3
    assert mesh.volume == pytest.approx(10 * 6 * (EAVES - BASE + sink) + 10 * 6 * 2 / 2, rel=0.01)


def test_flat_roofs_are_unchanged(jobs):
    b = _geo(jobs, "site-synthetic-lod2-flat-0000", False).buildings[0]
    assert b["roof"] == "flat"
    mesh = trimesh.Trimesh(b["vertices"], b["faces"], process=False)
    assert mesh.volume == pytest.approx(10 * 6 * (RIDGE - BASE + 0.3), rel=0.001)
