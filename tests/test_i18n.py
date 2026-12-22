"""Languages: catalogs agree with each other and with the code, Polish files come out in Polish, others fall back."""

import json
import re
import string
from pathlib import Path

import pytest

from archi import i18n
from archi.site import services
from fixtures.make_models import build_house

PKG = Path(i18n.__file__).parent
# the image server keeps its messages in the same catalogs, so its calls are checked the same way
OTHER_PKGS = [PKG.parents[2] / "archi-image" / "src" / "archi_image",
              PKG.parents[2] / "archi-slicer" / "src" / "archi_slicer",
              PKG.parents[2] / "archi-printer" / "src" / "archi_printer",
              PKG.parents[2] / "archi-compliance" / "src" / "archi_compliance"]
PACKAGES = [PKG] + [p for p in OTHER_PKGS if p.is_dir()]
CATALOGS = {lang: i18n.catalog(lang) for lang in i18n.available()}
PLURAL_FORMS = {"en": {"one", "other"}, "pl": {"one", "few", "many"}}


def _fields(template: str) -> set[str]:
    return {name for _, name, _, _ in string.Formatter().parse(template) if name}


def _templates(entry) -> list[str]:
    return list(entry.values()) if isinstance(entry, dict) else [entry]


def _calls() -> dict[str, list[str]]:
    """Every literal-key translation call in the package: key -> the text of each call, brackets balanced."""
    out: dict[str, list[str]] = {}
    for path in [p for pkg in PACKAGES for p in pkg.rglob("*.py")]:
        src = path.read_text(encoding="utf-8")
        for m in re.finditer(r"(?<![A-Za-z0-9_.])tr?\(\"([a-z_]+(?:\.[a-z_]+)+)\"", src):
            depth, i = 0, m.start() + src[m.start():].index("(")
            for j in range(i, len(src)):
                depth += {"(": 1, ")": -1}.get(src[j], 0)
                if depth == 0:
                    out.setdefault(m.group(1), []).append(src[i:j + 1])
                    break
    return out


def test_english_and_polish_are_checked_translations():
    assert set(i18n.available()) >= {"en", "pl"}


@pytest.mark.parametrize("lang", sorted(CATALOGS))
def test_catalogs_have_the_same_messages(lang):
    assert set(CATALOGS[lang]) == set(CATALOGS["en"])


@pytest.mark.parametrize("lang", sorted(CATALOGS))
def test_plural_messages_have_every_form(lang):
    for key, entry in CATALOGS[lang].items():
        if isinstance(entry, dict):
            assert set(entry) == PLURAL_FORMS[lang], (lang, key)
            assert all("{n}" in v or "{n:" in v or key == "fetch.warnings" for v in entry.values()), (lang, key)


def test_every_key_the_code_uses_exists():
    calls = _calls()
    assert len(calls) > 80
    missing = sorted(k for k in calls if k not in CATALOGS["en"])
    assert not missing, missing


def test_every_source_of_a_site_has_a_name():
    """An export's README and a print's report list the sources by name, and fail without one. Roads from BDOT10k are
    kept as "roads"."""
    assert not [k for k in services.SOURCES if k != "roads_bdot10k" and f"layer.{k}" not in CATALOGS["en"]]


def test_every_placeholder_is_passed_by_every_call():
    """A translation may use a placeholder English doesn't (Polish counts as 'części: 3'); the code must pass it."""
    problems = []
    for key, texts in _calls().items():
        needed = set().union(*(_fields(tpl) for cat in CATALOGS.values() if key in cat for tpl in _templates(cat[key])))
        for text in texts:
            passed = set(re.findall(r"\b([a-z_]+)=", text))
            if missing := needed - passed:
                problems.append((key, sorted(missing)))
    assert not problems, problems


@pytest.mark.parametrize("raw, code", [("", "en"), ("pl", "pl"), ("pl-PL", "pl"), ("pl_PL", "pl"), ("Polish", "pl"),
                                        ("polski", "pl"), ("Deutsch", "de"), ("uk-UA", "uk"), ("EN", "en")])
def test_language_setting_is_normalized(raw, code):
    assert i18n.normalize(raw) == code


def test_unknown_language_falls_back_to_english(monkeypatch):
    monkeypatch.setenv("ARCHI_LANGUAGE", "de")
    assert i18n.current() == "en" and i18n.t("report.parts") == "## Parts"
    status = i18n.status()
    assert status["requested"] == "de" and status["files_in"] == "en" and "translate" in status["note"]
    monkeypatch.setenv("ARCHI_LANGUAGE", "${user_config.language}")
    assert i18n.current() == "en" and i18n.status()["note"] is None


def test_polish_plurals_and_decimal_comma():
    assert [i18n.t("n.parts", "pl", n=n) for n in (1, 2, 5, 12, 22, 25)] == [
        "1 część", "2 części", "5 części", "12 części", "22 części", "25 części"]
    # "płyta" alone reads as a floor slab to an architect, so a plate is always "płyta druku"
    assert [i18n.t("n.plates", "pl", n=n) for n in (1, 3, 5, 14, 24)] == [
        "1 płyta druku", "3 płyty druku", "5 płyt druku", "14 płyt druku", "24 płyty druku"]
    assert i18n.t("map.under", "pl", mm=0.8) == "poniżej 0,8 mm"
    assert i18n.t("map.under", "en", mm=0.8) == "under 0.8 mm"
    assert i18n.dims([67.3, 52.3, 18.0], "pl") == "67,3 x 52,3 x 18"


def test_parcel_labels_name_the_precinct():
    """A parcel number is unique only within its precinct (obręb), so labels give both."""
    label = i18n.t("site.label.parcel", "pl", number="173", precinct=i18n.precinct("5-03-05", "pl"),
                   commune="Śródmieście")
    assert label == "działka 173, obręb 5-03-05, Śródmieście"
    assert i18n.t("map.plot", "en", number="6", precinct=i18n.precinct("0056", "en")) == "Plot 6, precinct 0056"
    assert i18n.precinct("", "pl") == i18n.precinct("  ", "pl") == i18n.precinct(None, "en") == ""


def test_planning_limits_use_the_terms_of_the_general_plan():
    # the general plan caps above-ground intensity and sets shares, not areas
    assert i18n.t("map.limit_intensity", "pl", v=5.0) == "intensywność nadziemna do 5"
    assert i18n.t("map.limit_coverage", "pl", v=100.0) == "udział pow. zabudowy do 100 %"
    assert i18n.t("map.limit_bio", "pl", v=30.0) == "udział pow. biologicznie czynnej co najmniej 30 %"
    assert i18n.t("preview.cut_at", "pl", name="Parter", level=1.45) == "Parter · cięcie na poziomie +1,45 m"


def test_preview_font_draws_polish_letters():
    from archi import render

    font = render._font(20)
    # DejaVu has real glyphs for these; a font without them draws the same empty box for each
    boxes = {font.getmask(ch).getbbox() for ch in "ąęłśż"}
    assert len(boxes) > 1


@pytest.fixture
def polish_jobs(monkeypatch, tmp_path):
    monkeypatch.setenv("ARCHI_HOME", str(tmp_path))
    monkeypatch.setenv("ARCHI_LANGUAGE", "pl")
    monkeypatch.delenv("ARCHI_PRINTER", raising=False)
    build_house(tmp_path / "inbox" / "house.ifc")
    return tmp_path


def test_a_whole_job_in_polish(polish_jobs):
    from archi import core

    plan = core.plan_print("inbox/house.ifc", 200)
    assert plan.summary.startswith("W skali 1:200 model ma")
    assert any("zostanie pogrubiony do 1,2 mm" in i for i in plan.data["issues"])
    job = core.prepare_model("inbox/house.ifc", 200).data["job_id"]
    assert core.check_printability(job).summary.startswith("Drukowalność:")
    assert "Przekrój" not in core.render_preview(job, ["section"]).summary  # titles are in the image, not the text
    assert core.export_job(job).summary.startswith("Rozmieszczono części")
    report = core.job_report(job)
    for heading in ("# Zadanie druku", "## Części", "## Co się zmieniło", "## Uwagi", "## Drukowalność",
                    "## Płyty druku"):
        assert heading in report, heading
    assert "minimalna ścianka 0,8 mm" in report and "| tak |" in report


def test_site_files_in_polish(polish_jobs):
    from archi.site.tools import build_site, export_site_model
    from fixtures.make_site import write_site

    write_site(polish_jobs / "site-synthetic-00000000")
    built = build_site("site-synthetic-00000000", 200, terrain="contour")
    assert built.summary.startswith("Model terenu site-synthetic-00000000 w skali 1:200")
    assert any("segmenty (9)" in i for i in built.data["issues"])
    export_site_model("site-synthetic-00000000")
    readme = (polish_jobs / "site-synthetic-00000000" / "cad" / "README.txt").read_text(encoding="utf-8")
    assert readme.startswith("Eksport terenu z Archi") and "Źródła danych" in readme


def test_settings_resource_tells_claude_the_file_language(polish_jobs, monkeypatch):
    from archi.server import settings_resource

    s = json.loads(settings_resource())
    assert s["language"]["files_in"] == "pl" and s["language"]["note"] is None
    assert s["printer"] == "creality-k2-0.4" and s["jobs_dir"] == str(polish_jobs.resolve())
    monkeypatch.setenv("ARCHI_LANGUAGE", "uk")
    s = json.loads(settings_resource())
    assert s["language"]["requested"] == "uk" and s["language"]["files_in"] == "en" and s["language"]["note"]


def test_plugin_passes_the_language_setting():
    plugin = json.loads((Path(__file__).resolve().parents[1] / ".claude-plugin" / "plugin.json").read_text("utf-8"))
    assert "language" in plugin["userConfig"]
    assert plugin["mcpServers"]["archi"]["env"]["ARCHI_LANGUAGE"] == "${user_config.language}"
