"""Which of GUGiK's photos a site gets: the newest one fine enough to show markings, with the year the picture was
really taken in, and a coarser one only where there is no fine one. A stand-in answers for the services."""

from __future__ import annotations

import io
import urllib.parse
from datetime import datetime, timezone

import numpy as np
import pytest
from PIL import Image

from archi.config import ArchiError, Deadline
from archi.site import services

Y = datetime.now(timezone.utc).year
E0, N0 = 360000.0, 500000.0
BBOX = (E0, N0, E0 + 40.0, N0 + 40.0)
WHITE = (255, 255, 255, 0)


class Gugik:
    """The sheet index and the two photo services. `index` lists the sheets per year as (pixel, colour); `fine` and
    `coarse` give the years each service really shows, each year's photo a flat grey of its own (`grey`); the
    fine photos end at the easting `ends_at`."""

    def __init__(self, index, fine=(), coarse=(), ends_at=None, index_down=False, dated_down=False):
        self.index, self.fine, self.coarse = index, fine, coarse
        self.ends_at, self.index_down, self.dated_down = ends_at, index_down, dated_down
        self.asked = []

    @staticmethod
    def grey(year, fine):
        return (Y - year) * 12 + (60 if fine else 65)

    def __call__(self, url, data=None, timeout=60, retries=2):
        base, _, query = url.partition("?")
        q = {k.upper(): v[0] for k, v in urllib.parse.parse_qs(query).items()}
        if q["SERVICE"] == "WFS":
            if self.index_down:
                raise ArchiError("no answer")
            year = int(q["TYPENAMES"][-4:])
            return "".join(f"<wfs:member><gugik:godlo>S-{year}-{px}</gugik:godlo><gugik:piksel>{px}</gugik:piksel>"
                           f"<gugik:kolor>{colour}</gugik:kolor></wfs:member>"
                           for px, colour in self.index.get(year, [])).encode()
        name = base.rsplit("/", 1)[1]
        dated = name.endswith("Time")
        if dated and self.dated_down:
            raise ArchiError("no answer")
        assert dated == ("TIME" in q)
        assert q["LAYERS"] == ("Image" if name == "HighResolutionTime" else "Raster")
        fine = name.startswith("HighResolution")
        until = int(q["TIME"][:4]) if dated else Y
        years = [y for y in (self.fine if fine else self.coarse) if y <= until]
        w, h = int(q["WIDTH"]), int(q["HEIGHT"])
        img = Image.new("RGBA", (w, h), WHITE)
        if years:
            g = self.grey(max(years), fine)
            n0, e0, n1, e1 = map(float, q["BBOX"].split(","))
            east = w if not fine or self.ends_at is None else round((self.ends_at - e0) / (e1 - e0) * w)
            if east > 0:
                img.paste((g, g, g, 255), (0, 0, min(w, east), h))
        self.asked.append((name, q.get("TIME"), w, h))
        out = io.BytesIO()
        if q["FORMAT"] == "image/png":
            img.save(out, "PNG")
        else:
            img.convert("RGB").save(out, "JPEG", quality=95)
        return out.getvalue()


def _fetch(monkeypatch, tmp_path, gugik):
    monkeypatch.setattr(services, "_request", gugik)
    info = services.orthophoto(BBOX, Deadline(30, "test"), tmp_path / "o.jpg")
    return info, np.asarray(Image.open(tmp_path / "o.jpg").convert("L"), dtype=int)


def test_a_fine_photo_wins_over_a_newer_coarse_one(monkeypatch, tmp_path):
    """The town was flown at 5 cm the year before the country was at 25 cm. The fine photo used to be fetched at the
    coarse one's pixel and named after its year."""
    gugik = Gugik({Y - 1: [(0.25, "RGB")], Y - 2: [(0.05, "RGB")], Y - 4: [(0.05, "RGB")]},
                  fine=(Y - 2, Y - 4), coarse=(Y - 1, Y - 2))
    info, picture = _fetch(monkeypatch, tmp_path, gugik)
    assert (info["year"], info["pixel_m"], info["native_pixel_m"]) == (Y - 2, 0.05, 0.05)
    assert info["size_px"] == [800, 800] and info["sheet"] == f"S-{Y - 2}-0.05" and "coarse" not in info
    assert abs(picture - Gugik.grey(Y - 2, True)).max() <= 2


def test_the_year_is_the_year_of_the_picture(monkeypatch, tmp_path):
    """The index lists this year's sheet, the service still shows last year's photo: that is the one named."""
    gugik = Gugik({Y: [(0.05, "RGB")], Y - 1: [(0.05, "RGB"), (0.1, "RGB")]}, fine=(Y - 1,))
    info, picture = _fetch(monkeypatch, tmp_path, gugik)
    assert (info["year"], info["native_pixel_m"]) == (Y - 1, 0.05)
    assert abs(picture - Gugik.grey(Y - 1, True)).max() <= 2


@pytest.mark.parametrize("fine_age, taken", [(services.ORTHO_FINE_LAG, True), (services.ORTHO_FINE_LAG + 1, False)])
def test_an_old_fine_photo_gives_way_to_a_new_coarse_one(monkeypatch, tmp_path, fine_age, taken):
    gugik = Gugik({Y - 1: [(0.25, "RGB")], Y - 1 - fine_age: [(0.07, "RGB")]}, fine=(Y - 1 - fine_age,), coarse=(Y - 1,))
    info, picture = _fetch(monkeypatch, tmp_path, gugik)
    assert (info["year"], info["native_pixel_m"]) == ((Y - 1 - fine_age, 0.07) if taken else (Y - 1, 0.25))
    assert abs(picture - Gugik.grey(info["year"], taken)).max() <= 2


def test_where_no_fine_photo_exists_the_coarse_one_is_fetched(monkeypatch, tmp_path):
    """The fine service answers with a blank white picture there, which used to be the site's photo."""
    info, picture = _fetch(monkeypatch, tmp_path, Gugik({Y - 1: [(0.25, "RGB")]}, coarse=(Y - 1,)))
    assert (info["year"], info["pixel_m"], info["size_px"]) == (Y - 1, 0.25, [160, 160]) and "coarse" not in info
    assert picture.max() < 100


def test_infrared_sheets_are_not_photos_to_look_at(monkeypatch, tmp_path):
    gugik = Gugik({Y - 1: [(0.05, "CIR")], Y - 2: [(0.1, "RGB"), (0.05, "CIR")]}, fine=(Y - 1, Y - 2))
    info, _ = _fetch(monkeypatch, tmp_path, gugik)
    assert (info["year"], info["pixel_m"]) == (Y - 2, 0.1)


def test_where_the_fine_photo_ends_the_coarse_one_goes_on(monkeypatch, tmp_path):
    gugik = Gugik({Y - 1: [(0.05, "RGB")]}, fine=(Y - 1,), coarse=(Y - 1,), ends_at=E0 + 28.0)
    info, picture = _fetch(monkeypatch, tmp_path, gugik)
    assert info["coarse"] == [[E0 + 25.0, N0, E0 + 40.0, N0 + 40.0]]  # from the grid line before the photo's end
    assert picture.max() < 100  # no white strip where the two meet
    assert abs(picture[:, :490] - Gugik.grey(Y - 1, True)).max() <= 4
    assert abs(picture[:, 510:] - Gugik.grey(Y - 1, False)).max() <= 4


def test_without_the_index_the_photo_has_no_year(monkeypatch, tmp_path):
    gugik = Gugik({}, fine=(Y - 1,), coarse=(Y - 1,), index_down=True)
    info, picture = _fetch(monkeypatch, tmp_path, gugik)
    assert info["year"] is None and info["pixel_m"] == 0.1
    assert abs(picture - Gugik.grey(Y - 1, True)).max() <= 2


def test_the_index_is_believed_when_the_dated_service_is_down(monkeypatch):
    """Two dates cannot be compared then; the sheet the index lists is still the best guess."""
    monkeypatch.setattr(services, "_request", Gugik({Y - 1: [(0.05, "RGB")]}, fine=(Y - 1,), dated_down=True))
    assert services.orthophoto_sheet(BBOX, Deadline(30, "test"))["year"] == Y - 1


def test_boxes_cover_exactly_the_marked_cells():
    cells = np.zeros((4, 5), dtype=bool)
    cells[0, 1:3] = cells[1, 1:3] = cells[2, 0:3] = True
    cells[1, 4] = True
    boxes = services._boxes(cells, (0.0, 0.0, 50.0, 40.0))
    assert sorted(boxes) == [[0.0, 10.0, 30.0, 20.0], [10.0, 20.0, 30.0, 40.0], [40.0, 20.0, 50.0, 30.0]]
    assert services._boxes(np.zeros((2, 2), dtype=bool), (0.0, 0.0, 1.0, 1.0)) == []
