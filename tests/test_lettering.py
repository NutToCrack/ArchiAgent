"""Words (BUS, TAXI) and speed limits painted on the road, read by laying the regulation's letters, digits and signs on
the photo. On a drawn street."""

from __future__ import annotations

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon

from archi.site import arrows, flow, lane_trace, limits, stencils, words
from fixtures import paint
from fixtures.paint import E0, N0, box, lay, zebra

ASPHALT = (122, 122, 126)  # in the sun, where a letter's strokes, two pixels wide, are bright enough to be paint
RED = (176, 62, 56)
TOWN = (1.4, 2.5)


class Street(paint.Street):
    def __init__(self, **how):
        super().__init__(asphalt=ASPHALT, **how)


def _seen(street, travel=0.0):
    """What the readers are given: (contrast, raw, looked, photo, roads, field), with everything on the street heading
    east (`travel` 1), west (-1) or nobody knows where."""
    photo, roads = street.look()["photo"], street.roads()
    paint, looked, ground, raw, _, contrast, *_ = lane_trace.paint_mask(photo, roads, [], None, with_raw=True)
    strokes = lane_trace._apart(lane_trace._strokes_of(paint, ground, photo, roads))[0]
    field = flow.build(photo, looked, strokes, [], roads)
    c, s = np.cos(street.turned), np.sin(street.turned)
    field.travel[:] = travel * np.array([c, s])[:, None, None]
    return contrast, raw, looked, photo, roads, field


def _local(street, xy):
    c, s = np.cos(street.turned), np.sin(street.turned)
    return (np.asarray(xy) - (E0, N0)) @ np.array([[c, -s], [s, c]])


def _shape(street, rings):
    return shapely.union_all([Polygon(_local(street, r[0]), [_local(street, h) for h in r[1:]]) for r in rings])


def _alike(a, b):
    return a.intersection(b).area / a.union(b).area


# ------------------------------------------------------------------------------------------------------- the drawings


def test_the_letters_are_the_regulations():
    table = words.letters()
    assert set("".join(words.WORDS)) <= set(table)
    for geom, field in table.values():
        assert geom.is_valid and 0.09 < geom.bounds[2] - geom.bounds[0] < field + 0.02
    assert all(table[ch][0].bounds[3] - table[ch][0].bounds[1] == pytest.approx(1.6, abs=0.09) for ch in "BUSTAXIDOP")
    assert [len(table[ch][0].interiors) for ch in "BOAUS"] == [2, 1, 1, 0, 0]
    bus = words.drawing("BUS")
    assert np.mean(bus.bounds[::2]) == pytest.approx(0.0, abs=1e-6) and bus.bounds[2] - bus.bounds[0] < 1.8


@pytest.mark.parametrize("size", limits.SIZES_M)
def test_a_painted_limit_has_the_measures_of_table_5_4(size):
    for text in limits.SIZES_M[size]:
        white, red = limits.drawing(size, text)
        digits = limits.number(text, 1.0, 1.0)
        assert np.allclose(digits.bounds, (-0.5, -0.5, 0.5, 0.5), atol=0.05)  # a round digit reaches a little over
        assert red.bounds == pytest.approx((-size[0] / 2, -size[1] / 2, size[0] / 2, size[1] / 2), abs=0.01)
        assert white.intersection(red).area < 1e-6
        whole = np.pi / 4 * size[0] * size[1]
        assert white.area + red.area + digits.area * size[0] * size[1] * 0.633 * 0.457 == pytest.approx(whole, rel=0.01)


def test_the_digits_are_whole_and_stand_on_one_line():
    digits = limits.digits()
    assert sorted(digits) == list("0123456789")
    assert all(g.is_valid and g.geom_type == "Polygon" for g in digits.values())
    assert {ch: len(g.interiors) for ch, g in digits.items() if g.interiors} == {"0": 1, "4": 1, "6": 1, "8": 2, "9": 1}
    assert all(g.bounds[3] - g.bounds[1] == pytest.approx(6.0, abs=0.3) for g in digits.values())


# ---------------------------------------------------------------------------------------------------- the correlation


def test_a_bank_gives_the_correlation_of_every_drawing_at_every_place():
    rng = np.random.default_rng(3)
    ground = np.abs(rng.normal(20, 12, (2, 31, 31))).astype(np.float32)
    drawings = {"a": Polygon([(0, 0), (0.5, 0), (0.5, 0.9), (0, 0.9)]), "b": [box(0, 0, 0.4, 1.0), box(0, 0, 0.4, 0.4)]}
    bank = stencils.Bank(drawings, 0.1, 31, 0.1, 0.05)
    fits = bank.over(ground, 1e-6)
    for name, look in bank.looks.items():
        ny, nx = look.shape
        for k, i, j in ((0, 15, 15), (1, 9, 20), (0, 20, 8)):
            under = ground[k, i - ny // 2:i + ny // 2 + 1, j - nx // 2:j + nx // 2 + 1]
            r, level = fits[name]
            assert r[k, i, j] == pytest.approx(np.corrcoef(look.ravel(), under.ravel())[0, 1], abs=1e-4)
            assert level[k, i, j] == pytest.approx(np.polyfit(look.ravel(), under.ravel(), 1)[0], rel=1e-3)
    both = [stencils.raster(g, (0.2, 0.5), 7, 13, 0.1, 0.05) for g in drawings["b"]]
    assert np.allclose(bank.looks["b"], np.mean(both, axis=0))  # a list is what its drawings look like on the average


def test_a_patch_lies_along_the_course():
    street = Street(turned=30.0).paint(box(1.0, -0.2, 2.0, 0.0))
    contrast, _, _, photo, *_ = _seen(street)
    at = street.at([[0.0, 0.0]])
    ground = arrows.Ground(contrast, photo, 0.0)
    (seen, back) = stencils.patches(ground, np.repeat(at, 2, axis=0), np.array([30.0, 210.0]),
                                    61, 0.1)
    y, x = (np.average(np.arange(61) - 30, weights=seen.clip(20).sum(axis=k) - 20 * 61) * 0.1 for k in (1, 0))
    assert (x, y) == (pytest.approx(0.1, abs=0.06), pytest.approx(1.5, abs=0.06))  # to the right of it, and ahead
    assert np.corrcoef(back.ravel(), seen[::-1, ::-1].ravel())[0, 1] > 0.9


# -------------------------------------------------------------------------------------------------------------- words


@pytest.mark.parametrize("word", words.WORDS)
@pytest.mark.parametrize("turned, deg", [(0.0, 0.0), (0.0, 180.0), (37.0, 10.0)])
def test_a_word_is_read_where_it_stands_and_the_way_it_faces(word, turned, deg):
    drawn = lay(words.drawing(word), -3.0, 2.5, deg)
    street = Street(turned=turned, height=30.0 if turned else 20.0).paint(*drawn)
    (w,) = words.find(*_seen(street), [])
    assert (w["id"], w["type"], w["text"], w["sign"]) == ("word-0", "word", word, words.WORDS[word])
    assert (w["source"], w["guessed"], w["traced"], w["size"]) == ("orthophoto", False, True, "short")
    assert np.hypot(*(_local(street, w["centre"]) - (-3.0, 2.5))) < 0.08 and w["score"] > 0.8
    assert abs((w["bearing_deg"] - (90.0 - turned - deg) + 180) % 360 - 180) <= 4.0
    assert np.degrees(np.arctan2(*w["direction"])) % 360 == pytest.approx(w["bearing_deg"], abs=0.1)
    assert _alike(_shape(street, w["shape"]), shapely.union_all(drawn)) > 0.6
    assert w["area_m2"] == pytest.approx(words.drawing(word).area, abs=0.02)
    assert len(w["shape"]) == len(word) and len(w["shape"][0]) == 1 + len(words.letters()[word[0]][0].interiors)


def test_a_word_worn_pale_beside_a_line_and_under_a_wire_is_read():
    street = Street().paint(*lay(words.drawing("BUS")), left=0.3)
    street.paint(box(-14, 1.6, 14, 1.72), box(-14, -1.8, 14, -1.68))
    street.paint(box(-0.3, -8, -0.22, 8), colour=(40, 42, 46))
    (w,) = words.find(*_seen(street), [])
    assert w["text"] == "BUS" and 0.6 <= w["score"] < 0.95


def test_two_words_about_one_spot_are_both_looked_at():
    """Those of two narrow lanes lie within reach of one patch of paint between them."""
    street = Street().paint(*lay(words.drawing("BUS"), 0.0, 1.6)).paint(*lay(words.drawing("BUS"), 0.0, -1.6))
    photo, roads = street.look()["photo"], street.roads()
    contrast = lane_trace.paint_mask(photo, roads, [], None, with_raw=True)[5]
    found = words._search(arrows.Ground(contrast, photo, 0.0), np.array([[E0, N0]]), np.array([0.0]), ("BUS",))
    assert sorted(round(float(a["at"][1] - N0), 1) for a in found) == pytest.approx([-1.6, 1.6], abs=0.35)


def test_letters_a_little_out_of_line_are_drawn_where_they_are():
    drawn = lay(words.drawing("BUS", [(-0.1, 0.0), (0.0, 0.1), (0.1, 0.0)]))
    (w,) = words.find(*_seen(Street().paint(*drawn)), [])
    assert _alike(_shape(Street(), w["shape"]), shapely.union_all(drawn)) > 0.6


@pytest.mark.parametrize("what", ["zebra", "hatching", "other letters", "hardly there", "a car's roof"])
def test_what_is_no_word(what):
    street = Street()
    if what == "zebra":
        street.paint(*zebra())
    elif what == "hatching":
        street.paint(*(Polygon([(x, -1.5), (x + 0.24, -1.5), (x + 2.24, 1.5), (x + 2, 1.5)])
                       for x in np.arange(-8, 6, 0.63)))
    elif what == "other letters":
        street.paint(*(p for k, ch in enumerate("CENTRUM") for p in lay(words.letters()[ch][0], -6 + 2.4 * k, 0.6)))
    elif what == "hardly there":
        street.paint(*lay(words.drawing("BUS")), left=0.05)
    else:
        street.car(0, 0).car(6, 2)
    assert words.find(*_seen(street), []) == []


def test_a_word_is_not_read_on_the_ground_of_another_sign():
    street = Street().paint(*lay(words.drawing("BUS")))
    seen = _seen(street)
    assert len(words.find(*seen, [])) == 1
    e, n = street.at([[0.0, 0.0]])[0]
    assert words.find(*seen, [Polygon([(e - 2, n - 2), (e + 2, n - 2), (e + 2, n + 2), (e - 2, n + 2)])]) == []


def test_half_a_word_beyond_a_whole_one_is_read_and_by_itself_is_not():
    """TAXI stands 2 m beyond BUS; a repair has taken the lower half of its letters."""
    alone = Street().paint(*lay(words.drawing("TAXI"), 3.6)).paint(box(2.7, -1.4, 3.6, 1.4), colour=ASPHALT)
    assert words.find(*_seen(alone), []) == []
    found = words.find(*_seen(alone.paint(*lay(words.drawing("BUS")))), [])
    assert [w["text"] for w in found] == ["BUS", "TAXI"] and found[1]["score"] < words.FIT_OTHER


def _word(word="BUS", fit=0.9, at=0.0, level=50.0, lead=0.2):
    return {"word": word, "fit": fit, "level": level, "lead": lead, "ground": box(at - 1.0, -0.8, at + 1.0, 0.8)}


def test_how_well_a_word_must_fit():
    sure = words.certain
    assert sure(_word(fit=0.61)) and not sure(_word(fit=0.56))
    assert not sure(_word("TAXI", 0.61)) and sure(_word("TAXI", 0.66))
    assert sure(_word("TAXI", 0.55), beside=True) and not sure(_word("TAXI", 0.44), beside=True)
    assert not sure(_word(fit=0.95, level=6.0)) and not sure(_word(fit=0.7, lead=-0.05))
    assert not sure(_word(fit=0.7, lead=-0.05), beside=True)
    # an I is a bar like any other: it cannot carry a word
    assert words._fit("TAXI", [0.6, 0.6, 0.6, 1.0]) == pytest.approx(0.6)
    assert words._fit("TAXI", [0.8, 0.8, 0.8, 0.4]) == pytest.approx(0.7)


def test_of_words_on_one_ground_the_better_is_kept():
    better, worse, apart = _word(fit=0.9), _word("DOP", 0.75, at=0.5), _word(fit=0.7, at=3.0)
    assert words._keep([worse, apart, better], [], None) == [better, apart]
    assert words._keep([worse, apart], [better], None) == [apart]


# ------------------------------------------------------------------------------------------------------ speed limits


def _limit(street, text, size=TOWN, e=0.0, n=0.0, deg=0.0, ring=RED):
    white, red = limits.drawing(size, text)
    return street.paint(*lay(red, e, n, deg), colour=ring).paint(*lay(white, e, n, deg))


@pytest.mark.parametrize("size, text", [(TOWN, "20"), (TOWN, "30"), (TOWN, "40"), (TOWN, "50"), (TOWN, "60"),
                                        ((1.6, 3.2), "70"), ((1.7, 5.1), "90")])
def test_a_painted_limit_is_read_with_its_number(size, text):
    street = _limit(Street(), text, size, 2.0, -3.0)
    (s,) = limits.find(*_seen(street, travel=1), [])
    assert (s["id"], s["type"], s["sign"], s["text"], s["size"]) == ("limit-0", "speed_limit", "B-33", text, list(size))
    assert np.hypot(*(_local(street, s["centre"]) - (2.0, -3.0))) < 0.12 and s["direction"][0] > 0.99
    white, red = (shapely.union_all(lay(g, 2.0, -3.0)) for g in limits.drawing(size, text))
    assert _alike(_shape(street, s["shape"]), white) > 0.75 and _alike(_shape(street, s["red"]), red) > 0.6
    assert s["area_m2"] == pytest.approx(white.area + red.area, abs=0.02)


@pytest.mark.parametrize("deg, travel", [(180.0, -1), (180.0, 0), (0.0, 0), (0.0, -1), (180.0, 1)])
def test_it_faces_the_way_its_number_reads_whatever_the_traffic(deg, travel):
    (s,) = limits.find(*_seen(_limit(Street(), "50", deg=deg), travel), [])
    assert s["text"] == "50" and s["direction"][0] == pytest.approx(np.cos(np.radians(deg)), abs=0.01)


@pytest.mark.parametrize("travel", [1, -1])
def test_a_sign_whose_number_is_a_smudge_faces_who_drives_there(travel):
    street = _limit(Street(), "").paint(box(-0.5, -0.4, 0.5, 0.4), colour=(165, 165, 165))
    (s,) = limits.find(*_seen(street, travel), [])
    assert s["text"] == "" and s["direction"][0] == pytest.approx(travel, abs=0.01)
    assert all(len(rings) == 1 for rings in s["shape"])  # drawn as a white field


@pytest.mark.parametrize("ring", [ASPHALT, (212, 212, 208)])
def test_a_white_patch_without_a_red_ring_is_no_sign(ring):
    seen = _seen(_limit(Street(), "30", ring=ring), 1)
    assert limits.find(*seen, []) == []
    if ring == ASPHALT:
        assert max(a["fit"] for a in limits.fits(*seen, [])) > limits.FIT  # as white and as round as a sign's field


@pytest.mark.parametrize("half", [(0.7, 0.4), (0.5, 0.25)])
def test_white_on_red_that_is_no_ellipse_is_no_limit(half):
    street = Street().paint(box(-1.5, -1.0, 1.5, 1.0), colour=RED).paint(box(-half[0], -half[1], *half))
    assert limits.find(*_seen(street, 1), []) == []


def test_a_number_is_read_the_same_wherever_the_pixels_fall():
    leads = []
    for shift in ((0.0, 0.0), (0.013, 0.02), (0.025, 0.0), (0.03, 0.037), (0.04, 0.012), (0.0, 0.03)):
        contrast, raw, looked, photo, roads, field = _seen(_limit(Street(), "30", TOWN, *shift), 1)
        (a,) = limits.fits(contrast, raw, looked, photo, roads, field, [])
        text, _, lead = limits._read([limits._looks(photo, a, 0.0)], TOWN)
        leads.append(lead)
        assert text == "30"
    assert max(leads) - min(leads) < 0.01


def test_signs_too_worn_to_read_alone_are_read_together():
    """One 30 has lost the upper half of its 3, where it differs from a 5, the other the lower half."""

    def read(*worn):
        street = Street()
        for e, there in worn:
            _limit(street, "30", TOWN, e, -2.0).paint(box(e + there, -2.0, e + there + 0.58, -1.5), colour=ASPHALT)
        return [s["text"] for s in limits.find(*_seen(street, 1), [])]

    upper, lower = (-9.0, 0.0), (9.0, -0.58)
    assert read(upper) == [""] and read(lower) == [""] and read(upper, lower) == ["30", "30"]


def test_signs_of_two_streets_are_read_apart():
    street = Street(height=40.0)
    for n, text in ((-8.0, "30"), (8.0, "50")):
        _limit(street, text, TOWN, 0.0, n)
    roads = [{"level": "road", "name": name, "line": street.at([[-20, n], [20, n]]).tolist()}
             for n, name in ((-8.0, "Short Street"), (8.0, "Long Street"))]
    seen = list(_seen(street, 1))
    seen[4] = roads
    assert {s["text"] for s in limits.find(*seen, [])} == {"30", "50"}


# --------------------------------------------------------------------------------------- within the whole reading


def test_letters_are_no_lane_lines():
    street = Street(width=44.0).paint(*lay(words.drawing("BUS"), 0.0, 5.0), *lay(words.drawing("TAXI"), 3.6, 5.0))
    _limit(street, "30", e=-8.0, n=5.0)
    street.paint(*(box(-21, y - 0.06, 21, y + 0.06) for y in (7.0, -7.0)))
    street.paint(*(box(x, y - 0.06, x + 2, y + 0.06) for x in range(-20, 20, 4) for y in (3.0, 0.0, -3.5)))
    read = lane_trace.read_paint(street.look()["photo"], street.roads(), [])
    assert sorted((s["type"], s["text"]) for s in read["symbols"]) \
        == [("speed_limit", "30"), ("word", "BUS"), ("word", "TAXI")]
    ys = [float(np.median(_local(street, x["line"])[:, 1])) for x in read["lines"]]
    assert {round(y, 1) for y in ys} == {7.0, 3.0, 0.0, -3.5, -7.0}
