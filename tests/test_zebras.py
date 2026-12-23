"""Zebra crossings read by laying the regulation's comb on the photo: whole where they are worn, shaded or under a car,
and nothing read as one that is not."""

from __future__ import annotations

import numpy as np
import pytest
import shapely
from shapely import affinity
from shapely.geometry import Polygon

from archi.site import symbols, zebras
from fixtures.paint import ASPHALT, E0, N0, PAINT, Street, box, lay, zebra

PAVEMENT = (150, 142, 128)
BLUE = (0.7, 1.0, 1.45)  # the light in the shade on some photos


def _look(street, known=()):
    seen = street.look()
    return zebras.Look(seen["bright"], seen["road"], seen["unseen"], seen["photo"], seen["roads"], street.at(known)
                       if len(known) else ())


def _read(street, known=()):
    return _look(street, known).find()


def _rings(street, z):
    """The stripes read, back in the street's own frame."""
    c, s = np.cos(street.turned), np.sin(street.turned)
    return [Polygon((np.array(r) - (E0, N0)) @ np.array([[c, -s], [s, c]])) for r in z["stripes"]]


def _overlap(street, z, painted):
    a, b = shapely.union_all(_rings(street, z)), shapely.union_all(painted)
    return a.intersection(b).area / a.union(b).area


@pytest.mark.parametrize("turned", [0.0, 24.0, 90.0])
def test_a_zebra_is_read_stripe_by_stripe_whatever_way_the_street_runs(turned):
    street = Street(turned=turned, height=32.0 if turned else 20.0).paint(*zebra())
    (z,) = _read(street)
    assert len(z["stripes"]) == 16 and z["added"] == 0 and z["filled"] == []
    assert z["road"] == "osm-1" and z["kind"] == "zebra" and z["traced"] and not z["guessed"]
    assert _overlap(street, z, zebra()) > 0.8
    assert z["length_m"] == pytest.approx(4.0, abs=0.25) and z["width_m"] == pytest.approx(15.5, abs=0.2)
    course = np.array([np.cos(np.radians(turned)), np.sin(np.radians(turned))])
    assert abs(float(np.array(z["axis"]) @ course)) > 0.998


def test_stripes_worn_away_between_others_are_drawn_and_marked_as_filled():
    stripes, gone = zebra(), (5, 11)
    street = Street().paint(*[g for k, g in enumerate(stripes[:9]) if k not in gone], left=0.35)
    street.paint(*[g for k, g in enumerate(stripes) if k >= 9 and k not in gone], left=0.6)
    (z,) = _read(street)
    assert len(z["stripes"]) == 16 and _overlap(street, z, stripes) > 0.75
    filled = [_rings(street, z)[k].centroid.y for k in z["filled"]]
    assert sorted(filled) == pytest.approx([-7.25 + k for k in gone], abs=0.15) and z["added"] == 2


def test_two_stripes_missing_side_by_side_are_a_gap_in_the_crossing():
    """No car stands there and the ground shows no trace: nobody painted them."""
    stripes = zebra()
    found = _read(Street().paint(*stripes[:5], *stripes[7:], left=0.6))
    assert sorted(len(z["stripes"]) for z in found) == [5, 9]


@pytest.mark.parametrize("edge, tint", [
    ([(3, -10), (-3, 10), (-16, 10)], (0.9, 1.0, 1.15)), ([(3, -10), (-3, 10), (-16, 10)], (0.8, 1.0, 1.3)),
    ([(16, -10), (16, 5.2), (-16, 5.2)], BLUE)])
def test_a_zebra_goes_on_from_the_sun_into_the_shade(edge, tint):
    """However blue the shade is, and though white paint in the sun is yellow beside what lies in it."""
    street = Street().paint(*zebra(), left=0.7).shade(Polygon([(-16, -10), *edge]), light=0.5, tint=tint)
    (z,) = _read(street)
    assert len(z["stripes"]) == 16 and z["added"] == 0 and _overlap(street, z, zebra()) > 0.75


def test_the_stripes_under_a_car_are_drawn_as_far_as_the_kerb():
    """The car stands on the last stripes before the kerb: there is no paint past it to say that they go on."""
    street = Street().paint(*zebra()).car(0.3, 6.6)
    (z,) = _read(street)
    assert len(z["stripes"]) == 16 and 1 <= z["added"] <= 3 and _overlap(street, z, zebra()) > 0.75


@pytest.mark.parametrize("kerb, stripes, added", [(9.0, 14, 2), (5.2, 13, 1)])
def test_a_car_on_the_last_stripes_hides_as_many_as_the_road_has_room_for(kerb, stripes, added):
    street = Street().paint(*zebra(n=14)).pave(box(-16, kerb, 16, 10)).hide(box(-2.4, 4.3, 2.4, 6.1), (40, 60, 140))
    (z,) = _read(street)
    assert len(z["stripes"]) == stripes and z["added"] == added


def test_a_worn_last_stripe_counts_though_a_car_stands_on_most_of_it():
    street = Street().paint(*zebra(n=11), left=0.35).paint(box(-2, 3.5, 2, 4), left=0.2)
    street.pave(box(-16, 4.2, 16, 10)).hide(box(-1.0, 3.3, 0.8, 7.7), (238, 240, 242))
    (z,) = _read(street)
    assert len(z["stripes"]) == 12


@pytest.mark.parametrize("way", [-1, 1])
def test_the_stripes_a_kerb_cuts_short_are_drawn_as_long_as_they_are(way):
    """The kerb runs askew over the last stripes: they start on the line where the others do and end at the kerb."""
    corner = Polygon([(-9 * way, 9.5), (-9 * way, 2.5), (-2.6 * way, 2.5), (1.67 * way, 8.6), (1.67 * way, 9.5)])
    left = [g.difference(corner) for g in zebra(first=-6.5, n=15)]
    lengths = [g.bounds[2] - g.bounds[0] for g in left]
    assert [round(v, 1) for v in lengths[-4:]] == [3.2, 2.5, 1.8, 1.1]
    street = Street().paint(*zebra(first=-6.5, n=15)).pave(corner)
    (z,) = _read(street)
    rings = sorted(_rings(street, z), key=lambda g: g.centroid.y)
    assert len(rings) == 15 and z["filled"] == [] and _overlap(street, z, left) > 0.8
    for ring, length in zip(rings, lengths):
        assert ring.bounds[2] - ring.bounds[0] == pytest.approx(length, abs=0.45)


@pytest.mark.parametrize("what", ["tactile paving", "a square", "on neither line", "a line", "a patch", "going on",
                                  "faint"])
def test_what_lies_past_the_last_stripe_is_no_stripe_cut_short(what):
    street, stripes = Street().paint(*zebra(n=12)), zebra()
    past = {"tactile paving": box(-2, 4.5, -0.7, 5.0), "a square": box(-2, 4.5, -1.5, 5.0),
            "on neither line": box(-0.65, 4.5, 0.65, 5.0), "a line": box(-2, 4.69, -0.7, 4.81),
            "a patch": box(-2, 4.35, -0.7, 5.15),
            "going on": box(-6, 4.5, -0.7, 5.0), "faint": box(-2, 4.5, -0.7, 5.0)}[what]
    street.paint(past, colour=(212, 190, 120) if what == "tactile paving" else PAINT,
                 left=0.17 if what == "faint" else 1.0)
    (z,) = _read(street)
    assert len(z["stripes"]) == 12 and _overlap(street, z, stripes[:12]) > 0.8


@pytest.mark.parametrize("ground, stripes", [("asphalt", 13), ("pavement", 12)])
def test_another_marking_close_past_a_stripes_end_does_not_hide_the_stripe(ground, stripes):
    """The tip of a hatched area, as in Wrocław: there is a gap between the two. On a pavement it is no stripe."""
    street = Street().paint(*zebra(n=12))
    if ground == "pavement":
        street.pave(box(-9, 4.2, 9, 9.5))
    (z,) = _read(street.paint(box(-2, 4.5, -0.7, 5.0), box(-3.6, 4.4, -2.4, 5.1)))
    assert len(z["stripes"]) == stripes


@pytest.mark.parametrize("last, ground, stripes", [(2.4, "asphalt", 14), (1.5, "asphalt", 12), (2.4, "pavement", 12)])
def test_a_doubtful_stripe_counts_when_the_next_one_out_vouches_for_it(last, ground, stripes):
    """One of the short stripes is worn away where it met the line the others end on. The one past it is as it should
    be, long, and on the crossing's ground."""
    street = Street().paint(*zebra(n=12, e0=-3, e1=3), box(-2.3, 4.5, -0.3, 5.0))
    if ground == "pavement":
        street.pave(box(-9, 5.2, 9, 9.5))
    (z,) = _read(street.paint(box(-3, 5.5, -3 + last, 6.0)))
    assert len(z["stripes"]) == stripes


@pytest.mark.parametrize("over, colour, road, length", [
    ("a white car", (238, 240, 242), True, 4.0), ("a black car", (34, 35, 40), True, 4.0),
    ("a light pavement", (238, 240, 242), False, 1.7), ("paving taken for road", PAVEMENT, True, 1.7)])
def test_a_stripe_goes_on_under_a_car_but_not_over_a_pavement(over, colour, road, length):
    """A car is as light as the paint, or much darker than the asphalt; a pavement is neither, or no road."""
    street, cover = Street().paint(*zebra(n=14)), box(-0.3, 5.1, 4.4, 7.0)
    street = street.paint(cover, colour=colour) if road else street.pave(cover, colour=colour)
    (z,) = _read(street)
    last = max(_rings(street, z), key=lambda g: g.centroid.y)
    assert len(z["stripes"]) == 14
    assert last.bounds[2] - last.bounds[0] == pytest.approx(length, abs=0.35)


@pytest.mark.parametrize("last", ["two stripes", "one stripe", "one stripe, no car", "one stripe, paving"])
def test_the_stripes_seen_past_a_car_say_how_long_all_are(last):
    """The car stands on most of them, and their paint ends together where it begins. Where there is asphalt or paving
    instead, the others are as short as they look."""
    if last == "two stripes":
        stripes = zebra(first=-4.5, n=10, e0=-2.5, e1=2.5)
        street = Street().paint(*stripes).paint(box(0.2, -6, 4.8, 3.0), colour=(34, 35, 40))
    else:
        stripes = zebra(first=-2.5, n=5, e0=-2.2, e1=2.2)
        cut = box(0.5, -4.4, 4.9, 1.2)
        street = Street(half=3.5)
        if last == "one stripe":
            street.paint(*stripes).paint(cut, colour=(34, 35, 40))
        else:
            if last == "one stripe, paving":
                street.paint(box(0.5, -10, 9, 10), colour=PAVEMENT)
            street.paint(*[g.difference(cut) for g in stripes])
    (z,) = _read(street)
    assert len(z["stripes"]) == len(stripes)
    assert z["length_m"] == pytest.approx({"two stripes": 5.0, "one stripe": 4.4}.get(last, 2.7), abs=0.3)


@pytest.mark.parametrize("deg, askew", [(10, 2), (7, 3)])
def test_a_start_on_stripes_that_run_askew_does_not_shorten_the_crossing(deg, askew):
    """The freshest stripes run askew to the others: read their way, the crossing is a third shorter."""
    street = Street().paint(*zebra(first=-5.55 + askew, n=11, e0=-2.5, e1=2.5), left=0.12)
    street.paint(*[affinity.rotate(box(-2.5, -5.6 + k, 2.5, -5.1 + k), deg) for k in range(askew)])
    (z,) = _read(street)
    assert len(z["stripes"]) == 11 + askew and z["length_m"] == pytest.approx(5.0, abs=0.35)


def test_a_poor_reading_gives_way_to_a_better_one_from_the_crossings_middle():
    """Whichever way its stripes seemed to lean."""
    look = _look(Street().paint(*zebra(n=12)))
    whole = look.readings()[0]
    for leans in (0.0, 40.0):
        poor = {**whole, "leans": leans, "painted": 8, "worth": 8.0}
        again = look._again(poor)
        assert again is not poor and again["painted"] == 12
    better = {**whole, "painted": 14, "worth": 14.0}
    assert look._again(better) is better


@pytest.mark.parametrize("ground, to, left, stripes", [
    ("asphalt", 2, 0.1, 13), ("pavement", 2, 0.25, 12), ("pavement", 7, 0.5, 12),
    ("paving taken for road", 2, 0.25, 12)])
def test_a_strip_past_the_last_stripe_is_told_by_its_ground(ground, to, left, stripes):
    """On the crossing's own asphalt even a faint one is a worn stripe; past the kerb it is paving, or a line that runs
    on along the street."""
    street, beyond = Street().paint(*zebra(n=12)), box(-9, 4.2, 9, 9.5)
    if ground != "asphalt":
        street = street.pave(beyond) if ground == "pavement" else street.paint(beyond, colour=PAVEMENT)
    (z,) = _read(street.paint(box(-2, 4.5, to, 5.0), left=left))
    assert len(z["stripes"]) == stripes


def test_a_faint_strip_wider_than_a_stripe_is_none():
    (z,) = _read(Street().paint(*zebra(n=12)).paint(box(-2, 4.3, 2, 5.2), left=0.4))
    assert len(z["stripes"]) == 12


@pytest.mark.parametrize("what, stripes", [("tactile paving", 12), ("a worn stripe", 13)])
def test_tactile_paving_is_told_from_a_worn_stripe_in_the_blue_light_of_the_shade(what, stripes):
    """There the one is hardly yellow, and the other less blue than fresh paint."""
    street = Street().paint(*zebra(n=12)).paint(box(-2, 4.5, 2, 5.0), left=0.4 if stripes == 13 else 1.0,
                                                colour=PAINT if stripes == 13 else (212, 190, 120))
    (z,) = _read(street.shade(box(-16, -10, 16, 10), light=0.5, tint=BLUE))
    assert len(z["stripes"]) == stripes


def test_a_crossing_repainted_in_part_is_one_though_the_old_paint_is_yellower_than_the_new():
    """The asphalt changes from lane to lane, and the new stripes lie on the middling one."""
    stripes, new = zebra(), slice(5, 9)
    street = Street().paint(box(-16, -10, 16, -2.75), colour=(76, 76, 80))
    street.paint(box(-16, 2.25, 16, 10), colour=(116, 116, 120)).paint(*stripes, colour=(214, 200, 172))
    (z,) = _read(street.paint(*stripes[new]))
    assert len(z["stripes"]) == 16


def test_three_stripes_nobody_mapped_must_each_be_clear():
    """A kerb in the shade and the edges of the light beside it make two and a half."""
    street = Street(half=3.0).paint(box(-2, -1.5, 2, -1), box(-2, 0.5, 2, 1))
    street.paint(*[box(-2 + k, -0.5, -1.7 + k, 0) for k in np.arange(0, 4, 0.6)], left=0.2)  # flecks of a stripe
    assert _read(street) == [] and len(_read(street, known=[[0.0, 0.0]])) == 1
    (z,) = _read(street.paint(box(-2, -0.5, 2, 0)))
    assert len(z["stripes"]) == 3


def test_a_stripe_is_cut_no_shorter_than_the_one_further_out():
    """The kerb takes a little of the last stripe, and most of the one before it is worn away: it was painted as far
    as the last one at least."""
    stripes = zebra(n=14)
    street = Street().paint(*stripes[:12], box(0.2, 4.5, 2, 5.0), box(-0.9, 5.5, 2, 6.0))
    (z,) = _read(street)
    lengths = [g.bounds[2] - g.bounds[0] for g in sorted(_rings(street, z), key=lambda g: g.centroid.y)]
    assert len(lengths) == 14 and lengths[-1] == pytest.approx(2.9, abs=0.35)
    assert lengths[-2] >= lengths[-1] - 0.1 and lengths[-3] == pytest.approx(4.0, abs=0.3)


@pytest.mark.parametrize("skew", [0.3, -0.5])
def test_the_ends_of_a_zebra_that_runs_askew_are_followed(skew):
    street = Street().paint(*zebra(skew=skew))
    (z,) = _read(street)
    assert len(z["stripes"]) == 16 and _overlap(street, z, zebra(skew=skew)) > 0.75
    middles = np.array([g.centroid.coords[0] for g in _rings(street, z)])
    assert np.polyfit(middles[:, 1], middles[:, 0], 1)[0] == pytest.approx(skew, abs=0.06)


def test_an_island_parts_one_crossing_into_two():
    stripes = zebra()
    street = Street().paint(*stripes[:6], *stripes[10:]).paint(box(-6, -1.6, 6, 2.1), colour=(150, 142, 128))
    found = _read(street)
    assert [len(z["stripes"]) for z in found] == [6, 6] and all(z["added"] == 0 for z in found)


def test_a_zebra_over_tram_tracks_away_from_any_street_is_read():
    """The rails cut its stripes and no carriageway is mapped there."""
    street = Street(half=0.5)
    street.rails = [{"id": f"rail-{k}", "level": "rail", "kind": "tram", "line": street.at(
        [[-20.0, y], [20.0, y]]).tolist()} for k, y in enumerate((-1.6, 1.6))]
    street.paint(*zebra(first=-3.5, n=8), left=0.7)
    for y in (-2.3, -0.9, 0.9, 2.3):
        street.paint(box(-16, y - 0.05, 16, y + 0.05), colour=(60, 56, 52))
    (z,) = _read(street)
    assert len(z["stripes"]) == 8


def test_tactile_paving_beside_tram_rails_is_no_stripe():
    """Each stripe has a rail on one side, so that only the two strips of tactile paving lie on plain paving. They are
    warmer than the stripes but not brighter: the paint's colour is not taken from them."""
    street = Street(half=0.5).paint(box(-16, -10, 16, 10), colour=(150, 146, 140)).paint(*zebra(first=-3.0, n=6))
    street.rails = [{"id": "rail-0", "level": "rail", "kind": "tram", "line": street.at([[-20, 0], [20, 0]]).tolist()}]
    street.paint(*[box(-16, y - 0.1, 16, y + 0.1) for y in (-2.25, -0.25, 1.75)], colour=(66, 60, 56))
    street.paint(box(-2, -4.0, 2, -3.5), box(-2, 3.0, 2, 3.5), colour=(206, 184, 140))
    (z,) = _read(street)
    assert len(z["stripes"]) == 6


@pytest.mark.parametrize("red, left", [((204, 170, 170), 0.7), ((200, 130, 120), 0.5)])
def test_a_worn_zebra_on_red_surfacing_is_read(red, left):
    """In its red alone the surfacing is nearly as bright as what is left of the paint."""
    street = Street().paint(box(-2.3, -7.7, 2.3, 8.2), colour=red).paint(*zebra(), left=left)
    (z,) = _read(street)
    assert len(z["stripes"]) == 16 and z["added"] == 0 and _overlap(street, z, zebra()) > 0.8


def test_the_squares_of_a_cycle_crossing_do_not_lengthen_the_zebra_beside_them():
    squares = [box(2.6, y, 3.1, y + 0.5) for y in np.arange(-7.5, 8.0)]
    (z,) = _read(Street().paint(*zebra(), *squares))
    assert z["length_m"] == pytest.approx(4.0, abs=0.3)


@pytest.mark.parametrize("what", ["lane lines", "bays", "dashes", "paving", "arrow shafts"])
def test_other_marks_side_by_side_are_no_zebra(what):
    street = Street()
    if what == "lane lines":
        street.paint(*[box(-16, y - 0.06, 16, y + 0.06) for y in (-6, -3, 0, 3, 6)])
    elif what == "bays":
        street.paint(*[box(-2.5, y - 0.06, 2.5, y + 0.06) for y in np.arange(-7.5, 8, 2.5)])
    elif what == "dashes":
        street.paint(*[box(e, y - 0.06, e + 1, y + 0.06) for y in (-6, -3, 0, 3, 6) for e in np.arange(-15, 15, 2)])
    elif what == "paving":
        street.paint(*[box(-2, y, 2, y + 0.5) for y in np.arange(-7.5, 8.0)], left=0.03)
    else:
        street.paint(*[box(-2, y - 0.08, 2, y + 0.08) for y in (-5, -2, 1, 4)])
    assert _read(street) == []


def test_arrows_and_the_lane_lines_between_them_are_no_zebra():
    """Two lanes side by side, each with its arrow: a line or a shaft every metre and a half, all of one length."""
    arrows = [g for n in (-1.5, 1.5) for g in lay(symbols.drawing("P-8a", "short"), -2.5, n)]
    lanes = Street().paint(*arrows, *[box(-2.5, n - 0.06, 2.5, n + 0.06) for n in (-3, 0, 3)])

    def read(street):
        seen, painted = street.look(), [affinity.translate(g, E0, N0) for g in arrows]
        return zebras.Look(seen["bright"], seen["road"], seen["unseen"], seen["photo"], seen["roads"],
                           arrows=painted).find()

    assert len(_read(lanes)) == 1 and read(lanes) == []  # nothing but the arrows says so
    assert len(read(Street().paint(*zebra()))) == 1  # and an arrow read on a zebra by mistake does not undo it


def test_faint_stripes_on_ground_that_is_dark_and_bright_by_turns_are_a_car():
    by_turns = Street().paint(*zebra(first=-2.25, n=5)).shade(box(-16, -2, 16, -1), 0.5).shade(box(-16, 0, 16, 1), 0.5)
    from_sun_to_shade = Street().paint(*zebra(first=-2.25, n=5)).shade(box(-16, -10, 16, -0.5), 0.5)
    for street, said in ((by_turns, ["light"]), (from_sun_to_shade, [])):
        (z,) = [z for z in _look(street).readings() if not z["against"]]  # as clear as these they are a zebra anyway
        assert zebras.against({**z, "level": 0.35}) == said
        assert zebras.against({**z, "level": 0.35, "known": True}) == []


def test_many_stripes_may_be_short_and_a_few_only_where_openstreetmap_has_a_crossing():
    """Beside a viaduct there may be no room for more than two metres."""
    many, few = (Street().paint(*zebra(first=-n / 2, n=n, e0=-1.05, e1=1.05)) for n in (10, 6))
    assert [len(z["stripes"]) for z in _read(many)] == [10]
    assert _read(few) == [] and [len(z["stripes"]) for z in _read(few, known=[[0.0, 0.0]])] == [6]


def test_a_clear_crossing_of_a_cycle_path_needs_no_carriageway_where_openstreetmap_has_it():
    street = Street(half=3.0).pave(box(-1.7, -3, 1.7, 3), ASPHALT).paint(*zebra(first=-1.5, n=3))
    assert _read(street) == []
    (z,) = _read(street, known=[[0.0, 0.0]])
    assert len(z["stripes"]) == 3 and z["road"] is None  # the lane lines of the street beside it are not cut there


def test_a_crossing_away_from_any_street_is_looked_for_only_where_openstreetmap_has_it():
    street = Street(half=3.0).pave(box(-2.5, 4.5, 2.5, 9), ASPHALT).paint(*zebra(first=5.5, n=3))
    assert _read(street) == [] and _read(street, known=[[12.0, 6.75]]) == []
    (z,) = _read(street, known=[[0.0, 6.75]])
    assert len(z["stripes"]) == 3 and z["road"] is None


def test_a_poor_crossing_is_believed_where_openstreetmap_has_one():
    """Three stripes are left of it, and they do not end in line."""
    street = Street(half=3.0).paint(*[box(-2 + d, -2 + k, 2 + d, -1.5 + k) for k, d in enumerate((0.0, 0.3, -0.3))],
                                    left=0.6)
    assert _read(street) == [] and len(_read(street, known=[[0.5, 0.0]])) == 1


def test_plain_ground_is_told_from_ground_with_a_zebra():
    crossing = box(-2, -7.5, 2, 8)
    here = shapely.transform(crossing, lambda xy: xy + (E0, N0))
    assert _look(Street()).bare(here)  # open asphalt: what the map puts here was never painted, or is gone
    assert not _look(Street().paint(*zebra(), left=0.4)).bare(here)
    assert not _look(Street().shade(box(-16, -10, 16, 10), 0.3)).bare(here)  # too dark to say
    hidden = Street().look()
    look = zebras.Look(hidden["bright"], hidden["road"], ~hidden["unseen"], hidden["photo"], hidden["roads"])
    assert not look.bare(here)  # a tree over it
    assert min(ASPHALT) > zebras.BARE_V
