"""Which traced lane lines are believed: a drawn photo of a street, a stand-in for the county's base map and one for
the photos of other years. Nothing here goes online."""

from __future__ import annotations

import io
import urllib.parse

import numpy as np
import pytest
from PIL import Image, ImageDraw
from shapely.geometry import LineString

from archi.config import ArchiError, Deadline
from archi.site import lane_check, services

E0, N0 = 360050.0, 500050.0
NOW = 2025  # the year of the photo the lines were traced on
INFO = {"bbox": [E0 - 50.0, N0 - 50.0, E0 + 50.0, N0 + 50.0], "year": NOW, "pixel_m": 0.05}
ROAD = {"id": "osm-1", "level": "road", "kind": "secondary", "width_m": 10.0,
        "line": [[E0 - 50.0, N0], [E0 + 50.0, N0]]}
KERB = 5.0  # the carriageway reaches this far to each side of ROAD, a pavement 3 m beyond it
PAINT, ROOF, SEAM, SHADE, NOTHING = 235, 150, 78, 10, 255  # how bright things are on a photo; the road is about 70


def _line(north, a=-30.0, b=30.0, dashes=None, **more):
    """A traced line along the street: `dashes` along it, or one stroke from end to end."""
    dashes = [[float(p), float(q)] for p, q in dashes or [[0.0, b - a]]]
    pts = [[float(e), N0 + north] for e in np.linspace(E0 + a, E0 + b, 13)]
    return {"line": pts, "type": "continuous" if len(dashes) == 1 else "dashed", "length_m": b - a, "width_m": 0.12,
            "dashes": dashes, "strokes": len(dashes), "painted_m": sum(q - p for p, q in dashes),
            "gaps_m": [q[0] - p[1] for p, q in zip(dashes, dashes[1:])], "sign": "P-2a", "road": "osm-1", **more}


def _row(step=6.0, size=2.0, n=10):
    return [[k * step, k * step + size] for k in range(n)]


def _box(a, b, south, north, grey=ROOF):
    """Something that stands or lies on the ground, as a photo shows it."""
    return {"box": (a, south, b, north), "grey": grey}


def _edge(north, a=-30.0, b=30.0, **more):
    """What the tracer takes for a line at the edge of something: (the line, what the photo shows there, a vehicle, a
    roof or a pavement 2.5 m wide with a bright rim)."""
    x = _line(north, a, b, **more)
    return x, [_box(a, b, north, north + 2.5), x]


LANE = _line(0.0, dashes=_row())  # a lane line with a regular row of dashes
UNEVEN = [[0.0, 3.0], [4.0, 5.0], [9.0, 14.0], [15.5, 17.0]]


class World:
    """Answers services._request: the base map with its outlines (`outlines`, polylines) and what it calls a point
    (`names`), and the photos of other years (`photos`, year -> the lines and boxes on it)."""

    def __init__(self, folder=None, photos=None, outlines=None, names=None, survey_down=False):
        self.folder = folder
        self.photos = photos or {}
        self.outlines = outlines if outlines is not None else [
            [[E0 - 80, N0 + d], [E0 + 80, N0 + d]] for d in (-KERB - 3, -KERB, KERB, KERB + 3)]
        self.names = names or (lambda e, n: "OTKJ01" if abs(n - N0) < KERB else "OTKC01" if abs(n - N0) < KERB + 3 else "")
        self.survey_down = survey_down
        self.asked = []  # what the base map was asked, and the years photos were asked for

    def check(self, lines, shows=None, roads=(ROAD,), info=None, seconds=600):
        """The check of lines traced on a photo that `shows` these lines and boxes: those very lines, all of them
        painted, when not given."""
        path = self.folder / "orthophoto.jpg"
        size = round((INFO["bbox"][2] - INFO["bbox"][0]) / INFO["pixel_m"])
        path.write_bytes(self._picture(INFO["bbox"], size, size, NOW, lines if shows is None else shows))
        return lane_check.check(path, info or INFO, lines, list(roads), Deadline(seconds, "test"))

    def tiles(self, year):
        """How many tiles of that year's photo were read; two smaller pictures tell first whether it has one."""
        return self.asked.count(year) - 1

    def __call__(self, url, data=None, timeout=60, retries=2):
        q = {k.upper(): v[0] for k, v in urllib.parse.parse_qs(url.partition("?")[2]).items()}
        if url.startswith(services.BDOT500_WMS):
            self.asked.append(q["REQUEST"])
            if self.survey_down:
                raise ArchiError("no answer")
            return self._survey(q)
        if q["SERVICE"] == "WFS":
            year = int(q["TYPENAMES"][-4:])
            sheet = "<wfs:member><gugik:godlo>S</gugik:godlo><gugik:piksel>0.05</gugik:piksel></wfs:member>"
            return (sheet if year in self.photos else "").encode()
        self.asked.append(int(q["TIME"][:4]))
        n0, e0, n1, e1 = map(float, q["BBOX"].split(","))
        year = max((y for y in self.photos if y <= int(q["TIME"][:4])), default=None)
        return self._picture((e0, n0, e1, n1), int(q["WIDTH"]), int(q["HEIGHT"]), year, self.photos.get(year, ()),
                             "PNG" if q["FORMAT"] == "image/png" else "JPEG")

    @staticmethod
    def _picture(bbox, w, h, year, things, form="JPEG"):
        """What a photo of that year shows: each year's road is a little lighter than the next one's."""
        ground = 70 + 3 * (NOW - year) if year else NOTHING
        img = Image.new("RGB", (w, h), (ground,) * 3)
        d = ImageDraw.Draw(img)

        def px(e, n):
            return (e - bbox[0]) / (bbox[2] - bbox[0]) * w, (bbox[3] - n) / (bbox[3] - bbox[1]) * h

        for x in things:
            if "box" in x:
                a, south, b, north = x["box"]
                d.rectangle([*px(E0 + a, N0 + north), *px(E0 + b, N0 + south)], fill=(x["grey"],) * 3)
                continue
            g = LineString(x["line"])
            for a, b in x["dashes"]:
                d.line([px(*g.interpolate(a).coords[0]), px(*g.interpolate(b).coords[0])], fill=(x.get("grey", PAINT),) * 3,
                       width=max(1, round(x["width_m"] * w / (bbox[2] - bbox[0]))))
        return World._bytes(img, form)

    def _survey(self, q):
        assert q["SRS"] == "EPSG:2180" and q["LAYERS"] == "bdot"
        e0, n0, e1, n1 = map(float, q["BBOX"].split(","))
        w, h = int(q["WIDTH"]), int(q["HEIGHT"])
        if q["REQUEST"] == "GetFeatureInfo":
            assert (int(q["X"]), int(q["Y"])) == (w // 2, h // 2)
            code = self.names((e0 + e1) / 2, (n0 + n1) / 2)
            return f"<r><Attribute name='KOD'>{code}</Attribute><Attribute name='x'>NOTKJ</Attribute></r>".encode()
        img = Image.new("RGBA", (w, h), (255, 255, 255, 0))
        for pts in self.outlines:
            ImageDraw.Draw(img).line([((e - e0) / (e1 - e0) * w, (n1 - n) / (n1 - n0) * h) for e, n in pts],
                                     fill=(0, 0, 0, 255), width=max(1, round(0.1 * w / (e1 - e0))))
        return self._bytes(img, "PNG")

    @staticmethod
    def _bytes(img, form):
        out = io.BytesIO()
        img.save(out, form, **({"quality": 95} if form == "JPEG" else {}))
        return out.getvalue()


@pytest.fixture
def world(monkeypatch, tmp_path):
    def make(**kw):
        w = World(tmp_path, **kw)
        monkeypatch.setattr(services, "_request", w)
        return w
    return make


def _ids(found):
    return [x["id"] for x in found["lines"]]


def test_a_line_on_the_kerb_or_the_pavement_is_left_out(world):
    (kerb, paved), gutter = _edge(KERB, -45.0, -20.0), _line(KERB - 0.15, -15.0, 10.0)
    pavement, edge = _line(KERB + 1.0, 15.0, 45.0), _line(KERB - 0.6, -45.0, -20.0)
    found = world().check([LANE, kerb, gutter, pavement, edge], [*paved, LANE, gutter, pavement, edge])
    assert found["survey"] == "areas" and found["years"] is None and _ids(found) == ["0", "4"]
    assert [x["why"] for x in found["left_out"]] == ["survey"] * 3
    assert found["lines"][0] == {**LANE, "id": "0"}  # a line both witnesses let pass is not touched
    whole = found["left_out"][0]  # and one left out can be put back as it was
    assert whole["line"][0] == kerb["line"][0] and whole["line"][-1] == kerb["line"][-1]
    assert {k: whole[k] for k in kerb if k != "line"} == {k: kerb[k] for k in kerb if k != "line"} and whole["id"] == "1"


def test_the_strip_of_a_kerb_drawn_with_both_edges_is_not_the_carriageway(world):
    """The base map draws the kerb as two lines 0.4 m apart, too close for an area of its own: the carriageway still
    ends at the first of them, and a line 0.15 m inside it lies on the kerb."""
    both = [[[E0 - 80, N0 + d], [E0 + 80, N0 + d]] for d in (-KERB, KERB, KERB + 0.4, KERB + 3)]
    lines = [LANE, _line(KERB - 0.15, -45.0, -5.0), _line(KERB - 0.5, 5.0, 45.0)]
    assert _ids(world(outlines=both).check(lines)) == ["0", "2"]


@pytest.mark.parametrize("county", [{"outlines": []}, {"survey_down": True}])
def test_a_county_without_the_map_rejects_nothing(world, county):
    w = world(**county)
    found = w.check([LANE, _line(KERB)])
    assert found["survey"] is None and _ids(found) == ["0", "1"] and not found["left_out"]
    assert "GetFeatureInfo" not in w.asked


def test_a_county_that_only_draws_its_map_rejects_what_runs_along_an_outline(world):
    """No question is answered: the kerb goes by its outline alone, a broken line along the edge of a paved bay stays
    for its rhythm, and what lies clear of every outline stays, on the pavement too. Outlines that cross a line and one
    that runs along 4 m of it do not touch it."""
    bay = [[E0 - 80, N0 - 3.0], [E0 + 80, N0 - 3.0]]
    drain = [[E0 + 2.0, N0 + 2.0], [E0 + 6.0, N0 + 2.0]]
    across = [[[E0 + d, N0 - KERB], [E0 + d, N0 + KERB]] for d in range(-48, 49, 3)]
    w = world(names=lambda e, n: "", outlines=[*World().outlines, bay, drain, *across])
    found = w.check([LANE, _line(KERB), _line(-3.1, dashes=_row()), _line(KERB + 1.5), _line(2.0)])
    assert found["survey"] == "outlines" and "GetFeatureInfo" in w.asked
    assert _ids(found) == ["0", "2", "3", "4"] and [x["why"] for x in found["left_out"]] == ["survey"]


def test_a_surface_the_map_has_no_name_for_rejects_only_along_its_border(world):
    """A dual carriageway whose northern half is missing from the county's data (Opole has such), like the pavement
    beside it: its lane line stays, the one on its kerb does not. Where two surfaces of the southern half meet, both
    of them carriageway, the outline between them is no kerb."""
    north = {**ROAD, "id": "osm-2", "line": [[E0 - 50.0, N0 + 12.0], [E0 + 50.0, N0 + 12.0]]}
    w = world(outlines=[[[E0 - 80, N0 + d], [E0 + 80, N0 + d]] for d in (-KERB, 2, KERB, KERB + 2, KERB + 12, KERB + 15)],
              names=lambda e, n: "OTKJ01" if abs(n - N0) < KERB else "" if n - N0 > KERB + 2 else "OTKC01")
    lanes = [_line(d) for d in (-4.0, -3.0, -2.0, 0.0, 2.0, 3.0, 4.0)]
    found = w.check([*lanes, _line(12.0), _line(KERB + 12.0)], roads=[ROAD, north])
    assert found["survey"] == "areas" and _ids(found) == [str(k) for k in range(8)]


def test_a_county_that_names_only_some_of_its_map_is_judged_by_the_names(world, monkeypatch):
    """The eastern half is only drawn. In the western one the pavement has a name, and a line on it goes."""
    monkeypatch.setattr(lane_check, "SURVEY_BLOCK_M", 50.0)
    whole = World()
    w = world(names=lambda e, n: whole.names(e, n) if e < E0 - 25.0 else "")
    found = w.check([_line(d, -48.0, -8.0) for d in (0.0, 2.0, 3.0, KERB + 1.5)] + [_line(0.0, 8.0, 48.0)])
    assert found["survey"] == "areas" and _ids(found) == ["0", "1", "2", "4"] and w.asked.count("GetMap") == 2


def test_what_a_yard_is_paved_with_is_no_carriageway(world):
    """The bays of a car park, on a surface the base map has another name for: the service road through it shows that
    the survey knows the place. On any other street the same name means that the survey is out of date."""
    w = world(names=lambda e, n: "OTKC01" if abs(n - N0) < KERB else "")
    bays = [_line(d, dashes=UNEVEN) for d in (0.0, 3.0, -3.0)]
    assert not w.check(bays, roads=[{**ROAD, "kind": "service"}])["lines"]
    assert _ids(w.check(bays)) == ["0", "1", "2"]


def test_a_server_that_is_down_is_soon_left_alone(world, monkeypatch):
    monkeypatch.setattr(lane_check, "SURVEY_BLOCK_M", 5.0)  # many blocks to read
    w = world(survey_down=True)
    w.check([_line(0.0, -45.0, 45.0)])
    assert lane_check.GIVE_UP <= len(w.asked) < lane_check.GIVE_UP + lane_check.SURVEY_BLOCKS


def test_the_survey_is_not_believed_on_a_road_it_does_not_have(world):
    """A second street 45 m north, built since where the base map has a pavement: its lines stay, and so does a row of
    dashes beside the surveyed carriageway, where the street was widened since."""
    new = {**ROAD, "id": "osm-2", "line": [[E0 - 50.0, N0 + 45.0], [E0 + 50.0, N0 + 45.0]]}
    old = World()
    w = world(outlines=[*old.outlines, [[E0 - 80, N0 + 30], [E0 + 80, N0 + 30]]],
              names=lambda e, n: "OTKC01" if n - N0 > 30 else old.names(e, n))
    found = w.check([LANE, _line(KERB), _line(44.0), _line(KERB + 1.0, dashes=_row())], roads=[ROAD, new])
    assert found["survey"] == "areas" and _ids(found) == ["0", "2", "3"]


def test_a_tram_is_left_out_and_the_paint_beside_it_stays(world):
    paint = [LANE, _line(4.4, -30.0, 10.0), _line(-3.0, -10.0, 30.0)]
    tram, roof = _edge(1.0, -20.0, 2.0)
    w = world(photos={2023: paint, 2021: paint})
    found = w.check([*paint, tram], [*paint, *roof])
    assert found["years"] == [2023, 2021] and _ids(found) == ["0", "1", "2"]
    assert [(x["why"], x["length_m"]) for x in found["left_out"]] == [("edge", 22.0)]
    assert w.tiles(2023) == w.tiles(2021) == 1  # nothing is asked about the paint, which reaches into a second tile


def test_paint_is_not_asked_about(world):
    """A street painted anew: none of its lines is on the older photos, and none has to be."""
    w = world(photos={2023: [], 2021: []})
    found = w.check([_line(d, dashes=UNEVEN) for d in (0.0, 3.0, -3.0)])
    assert found["years"] is None and _ids(found) == ["0", "1", "2"] and not {2023, 2021} & set(w.asked)


def test_a_line_a_car_stands_beside_is_known_from_another_year(world):
    """The same line looks like the car's edge now and like paint in 2023: it stays, and the older photo is not read."""
    x, car = _edge(0.0, -20.0, 2.0)
    w = world(photos={2023: [x], 2021: []})
    found = w.check([x], car)
    assert _ids(found) == ["0"] and found["years"] == [2023, 2021]
    assert w.tiles(2023) == 1 and w.tiles(2021) == 0


def test_a_kerb_is_an_edge_in_every_year(world):
    """It is in all of the photos, at the same place, and as an edge in each; the county has no base map here."""
    kerb, pavement = _edge(KERB)
    w = world(outlines=[], photos={2023: pavement, 2021: pavement})
    found = w.check([LANE, kerb], [*pavement, LANE])
    assert _ids(found) == ["0"] and [x["why"] for x in found["left_out"]] == ["edge"]


def test_paint_is_brighter_than_the_ground(world):
    """A joint in the asphalt has the same ground on both sides, and is hardly brighter than it."""
    joint = _line(2.0, grey=SEAM)
    found = world(photos={2023: [joint], 2021: [joint]}).check([LANE, joint])
    assert _ids(found) == ["0"] and [x["why"] for x in found["left_out"]] == ["edge"]


def test_the_border_of_a_hatched_area_is_paint(world):
    """Worn stripes cover six tenths of the ground on one side of it: the road shows between them."""
    border = _line(0.0, dashes=UNEVEN)
    stripes = [_box(a, a + 0.66, 0.0, 2.0) for a in np.arange(-30.0, 30.0, 1.1)]
    found = world(photos={2023: [], 2021: []}).check([border], [*stripes, border])
    assert _ids(found) == ["0"] and not found["left_out"]


def test_an_edge_along_a_short_piece_does_not_cut_the_line(world):
    """A continuous line of 40 m with a car beside 4 m of it, on this photo and on the others: the paint around
    speaks."""
    x, car = _line(0.0, -20.0, 20.0), _box(-12.0, -8.0, 0.0, 2.0)
    w = world(photos={2023: [car, x], 2021: [car, x]})
    found = w.check([x], [car, x])
    assert _ids(found) == ["0"] and not found["left_out"] and found["years"] == [2023, 2021]


@pytest.mark.parametrize("photos, year, stays, read", [
    ({2023: [], 2021: []}, NOW, False, [2023, 2021]),
    ({2023: []}, NOW, True, []),  # one other year is not enough, and is not read
    ({2016: [], 2015: []}, NOW, True, []),  # too long ago
    ({2023: [], 2021: []}, None, True, []),  # nobody knows which years are the others
    ({2023: [_box(-50, 50, -9, 9, SHADE)], 2021: []}, NOW, True, [2023, 2021]),  # one of the two shows nothing there
    ({2023: [_box(-50, 50, -9, 9, NOTHING)], 2021: []}, NOW, True, [2023, 2021]),
    ({2023: [_box(-50, 50, -9, 9, SHADE)], 2021: [], 2020: []}, NOW, False, [2023, 2021, 2020])])
def test_an_edge_goes_where_two_other_years_show_the_place(world, photos, year, stays, read):
    tram, roof = _edge(1.0, -10.0, 12.0)
    found = world(photos=photos).check([LANE, tram], [LANE, *roof], info={**INFO, "year": year})
    assert _ids(found) == (["0", "1"] if stays else ["0"]) and found["years"] == read


def test_a_regular_row_of_dashes_stays_whatever_is_beside_it(world):
    """Two broken lines along a strip of another asphalt, their dashes worn away on the older photos: nothing but
    paint has the rhythm of the first."""
    even, uneven = _line(3.0, dashes=_row()), _line(-3.0, dashes=UNEVEN)
    strips = [_box(-50, 50, 3.0, 4.0), _box(-50, 50, -4.0, -3.0)]
    found = world(photos={2023: [], 2021: []}).check([even, uneven], [*strips, even, uneven])
    assert _ids(found) == ["0"] and [x["id"] for x in found["left_out"]] == ["1"]


def test_a_line_is_cut_where_its_paint_ends(world):
    """A continuous line of 40 m: the first 24 m are paint, the rest is the side of a bus behind it."""
    x, bus = _line(0.0, -20.0, 20.0), _box(4.0, 20.0, 0.0, 2.5)
    sides = [_line(3.5), _line(-3.0)]
    w = world(photos={2023: sides, 2021: sides})
    found = w.check([sides[0], x, sides[1]], [bus, x, *sides])
    assert _ids(found) == ["0", "1-0", "2"]  # the third line's id is not moved by what became of the second
    piece, gone = found["lines"][1], found["left_out"][0]
    assert piece["dashes"] == [[0.0, 24.0]] and piece["painted_m"] == piece["length_m"] == 24.0 and piece["sign"] == "P-2a"
    assert gone["why"] == "edge" and gone["length_m"] == 16.0 and gone["id"] == "1-1" and gone["dashes"] == [[0.0, 16.0]]
    assert LineString(piece["line"]).length + LineString(gone["line"]).length == pytest.approx(40.0, abs=0.01)
    assert piece["line"][-1] == gone["line"][0] == pytest.approx([E0 + 4.0, N0])


def test_the_dashes_of_a_piece_are_measured_along_it(world):
    """A broken line whose middle is off the carriageway falls into two, each with its own dashes and gaps."""
    x = _line(0.0, -45.0, 45.0, dashes=[[0, 5], [8, 10], [15, 21], [24, 26], [40, 46], [48, 51], [53, 59], [70, 75],
                                       [77, 80], [84, 90]])
    x["line"] = [[E0 - 45, N0], [E0 - 12, N0], [E0 - 8, N0 + 7], [E0 + 15, N0 + 7], [E0 + 19, N0], [E0 + 45, N0]]
    found = world().check([x])
    assert _ids(found) == ["0-0", "0-2"] and [(y["id"], y["why"]) for y in found["left_out"]] == [("0-1", "survey")]
    for piece in found["lines"]:
        d = piece["dashes"]
        assert piece["strokes"] == len(d) and piece["gaps_m"] == [round(q[0] - p[1], 2) for p, q in zip(d, d[1:])]
        assert piece["painted_m"] == pytest.approx(sum(q - p for p, q in d), abs=0.02)
        assert 0.0 <= d[0][0] and d[-1][1] <= LineString(piece["line"]).length + 0.02
    total = sum(LineString(y["line"]).length for y in found["lines"] + found["left_out"])
    assert total == pytest.approx(LineString(x["line"]).length, abs=0.02)


def test_near_the_end_of_the_fetch_nothing_is_asked(world):
    tram, roof = _edge(1.0)
    w = world(photos={2023: [], 2021: []})
    found = w.check([LANE, _line(KERB), tram], [LANE, _line(KERB), *roof], seconds=lane_check.SPARE_S - 1)
    assert _ids(found) == ["0", "1", "2"] and not w.asked and not found["survey"] and found["years"] == []


def test_no_lines_and_no_roads(world):
    w = world()
    assert w.check([]) == {"lines": [], "left_out": [], "survey": None, "years": None}
    found = w.check([_line(KERB)], roads=[])  # no street to tell whether the survey knows the place
    assert _ids(found) == ["0"] and not found["survey"]
