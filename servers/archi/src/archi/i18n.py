"""Messages in the user's language: the plugin setting `language` (ARCHI_LANGUAGE).

Each language with checked translations has data/i18n/<code>.json, keyed by message id. A message is a
str.format template, or for counted things an object of plural forms ("one", "few", "many", "other").
Any other language falls back to English, and Claude translates what it shows the user.

Only text a person reads is translated: tool summaries, issues and notes, the job report, preview titles and
the site README. Errors stay in English; Claude explains them in the conversation's language.
"""

from __future__ import annotations

import json
import string
from functools import lru_cache
from importlib import resources
from typing import Any

from .config import _setting

DEFAULT = "en"

# Language names people may type instead of a code, in English and in the language itself.
NAMES = {
    "english": "en", "angielski": "en",
    "polish": "pl", "polski": "pl", "polnisch": "pl", "polska": "pl",
    "german": "de", "deutsch": "de", "niemiecki": "de",
    "ukrainian": "uk", "українська": "uk", "ukraiński": "uk",
    "spanish": "es", "español": "es", "french": "fr", "français": "fr", "italian": "it", "italiano": "it",
    "czech": "cs", "čeština": "cs", "lithuanian": "lt", "lietuvių": "lt",
}


def normalize(raw: str) -> str:
    """'pl', 'pl-PL', 'pl_PL', 'Polish' and 'polski' all become 'pl'; empty becomes 'en'."""
    value = raw.strip().lower()
    if not value:
        return DEFAULT
    if value in NAMES:
        return NAMES[value]
    return value.replace("_", "-").split("-")[0]


def requested() -> str:
    return normalize(_setting("ARCHI_LANGUAGE"))


@lru_cache(maxsize=1)
def available() -> tuple[str, ...]:
    folder = resources.files("archi").joinpath("data", "i18n")
    return tuple(sorted(p.name[:-5] for p in folder.iterdir() if p.name.endswith(".json")))


def current() -> str:
    """The language files are written in: the setting when it has a catalog, else English."""
    lang = requested()
    return lang if lang in available() else DEFAULT


_region: str | None = None


def set_region(region: str | None) -> None:
    """A region other than Poland has its own wording where a message names a source, a grid or a height system:
    the key "<message id>@<region>"."""
    global _region
    _region = region


def status() -> dict[str, Any]:
    lang = requested()
    return {"requested": lang, "files_in": current(), "translated": list(available()),
            "note": None if lang in available() else
            f"No checked translation for '{lang}': files are in English; translate what you show the user."}


@lru_cache(maxsize=8)
def catalog(lang: str) -> dict[str, Any]:
    text = resources.files("archi").joinpath("data", "i18n", f"{lang}.json").read_text(encoding="utf-8")
    return json.loads(text)


def plural_form(lang: str, n: int) -> str:
    n = abs(int(n))
    if lang == "pl":
        if n == 1:
            return "one"
        if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
            return "few"
        return "many"
    return "one" if n == 1 else "other"


class _Formatter(string.Formatter):
    def __init__(self, decimal: str):
        super().__init__()
        self.decimal = decimal

    def format_field(self, value: Any, format_spec: str) -> str:
        text = super().format_field(value, format_spec)
        if self.decimal != "." and isinstance(value, float):
            text = text.replace(".", self.decimal)
        return text


def t(key: str, lang: str | None = None, **values: Any) -> str:
    """The message `key` in the current language, filled in. Counted messages take the count as n."""
    lang = lang or current()
    cat = catalog(lang)
    if _region and f"{key}@{_region}" in catalog(DEFAULT):
        key = f"{key}@{_region}"
    if key not in cat:
        lang, cat = DEFAULT, catalog(DEFAULT)
    entry = cat[key]
    if isinstance(entry, dict):
        form = plural_form(lang, values["n"])
        entry = entry.get(form) or entry.get("other") or entry["many"]
    return _Formatter(cat.get("_decimal", ".")).vformat(entry, (), values)


def dims(values: list[float] | tuple[float, ...], lang: str | None = None) -> str:
    """Bed and part sizes as '260 x 260 x 260', with the language's decimal separator."""
    decimal = catalog(lang or current()).get("_decimal", ".")
    return " x ".join(f"{v:g}".replace(".", decimal) for v in values)


def source_name(layer: str, lang: str | None = None) -> str:
    """What a layer of a site's sources.json is called. A layer without a name is listed under its key: the list of
    sources comes last in an export, and a missing word must not cost the files already written."""
    key = f"layer.{layer}"
    return t(key, lang) if key in catalog(DEFAULT) else layer.replace("_", " ")


def precinct(region: str | None, lang: str | None = None) -> str:
    """', precinct 5-03-05' to follow a parcel number, or nothing when the register gives no precinct.

    A parcel number is unique only within its precinct (obręb), so labels name both."""
    return t("site.precinct", lang, region=region.strip()) if region and region.strip() else ""


tr = t  # the name modules use where a local variable is called t (thickness, loop items)
