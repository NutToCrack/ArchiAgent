"""Rules are data, not code.

Code knows how to measure (the `checks` package). A rule says which measure, which limit, for which buildings,
from which paragraph, and whether anyone has verified it. An edition is one file in data/rules/:
`pl-wt-2026.json` and `pl-wt-2002.json` are the two WT editions in force at once; `pl-other.json` holds the
rules that do not move with the WT (road setbacks, planning limits) and is loaded with every edition.

A rule ships `unverified` and stays so until an architect has read its paragraph in the consolidated text and
fixed its parameters. An unverified rule can only warn, whatever its severity says: Claude's recall of a
paragraph number is not verification, and neither is the trade press this data was first written from.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources
from typing import Any

from archi.config import ArchiError

FAMILIES = ("site", "limits", "rooms", "stairs", "egress", "fire", "sun")
KINDS = ("jednorodzinny", "wielorodzinny", "uzytecznosci_publicznej", "zamieszkania_zbiorowego", "gospodarczy",
         "rekreacji_indywidualnej", "massing", "inny")
STATES = ("verified", "unverified")
SEVERITIES = ("fail", "warn")
DEFAULT_EDITION = "pl-wt-2026"
SHARED = "pl-other"  # loaded with every edition


@dataclass(frozen=True)
class Rule:
    id: str
    edition: str
    family: str
    title: dict[str, str]
    source: dict[str, Any]
    applies_to: dict[str, Any]
    check: str
    params: dict[str, Any]
    severity: str
    status: dict[str, Any] = field(default_factory=lambda: {"state": "unverified"})

    @property
    def verified(self) -> bool:
        return self.status.get("state") == "verified"

    def title_in(self, lang: str) -> str:
        return self.title.get(lang) or self.title.get("en") or self.id

    @property
    def ref(self) -> str:
        act, ref = self.source.get("act", ""), self.source.get("ref", "")
        return f"{act} {ref}".strip()

    def cap(self, status: str) -> tuple[str, bool]:
        """The status a finding may carry: an unverified rule's failure is only a warning."""
        if status == "fail" and not self.verified:
            return "warn", True
        if status == "fail" and self.severity == "warn":
            return "warn", False
        return status, False


def _folder():
    return resources.files("archi_compliance").joinpath("data", "rules")


def _validate(raw: dict[str, Any], edition: str) -> Rule:
    where = f"rule {raw.get('id', '?')} in {edition}"
    for key in ("id", "family", "title", "source", "check", "params", "severity"):
        if key not in raw:
            raise ArchiError(f"{where}: missing '{key}'. This is a bug in Archi's rule data.")
    if raw["family"] not in FAMILIES:
        raise ArchiError(f"{where}: family must be one of {', '.join(FAMILIES)}.")
    if raw["severity"] not in SEVERITIES:
        raise ArchiError(f"{where}: severity must be fail or warn.")
    if not isinstance(raw["title"], dict) or "en" not in raw["title"]:
        raise ArchiError(f"{where}: title needs at least an English text.")
    if not isinstance(raw["source"], dict) or "ref" not in raw["source"]:
        raise ArchiError(f"{where}: source needs a ref, so the architect can open the paragraph.")
    status = raw.get("status") or {"state": "unverified"}
    if status.get("state") not in STATES:
        raise ArchiError(f"{where}: status.state must be verified or unverified.")
    if status.get("state") == "verified" and not status.get("verified_on"):
        raise ArchiError(f"{where}: a verified rule records when it was verified.")
    applies = raw.get("applies_to") or {}
    kinds = applies.get("kind")
    if kinds is not None and kinds != ["*"] and not set(kinds) <= set(KINDS):
        raise ArchiError(f"{where}: applies_to.kind names an unknown building kind: {kinds}.")
    return Rule(id=raw["id"], edition=edition, family=raw["family"], title=dict(raw["title"]),
                source=dict(raw["source"]), applies_to=dict(applies), check=raw["check"],
                params=dict(raw["params"]), severity=raw["severity"], status=dict(status))


@lru_cache(maxsize=8)
def _file(name: str) -> dict[str, Any]:
    path = _folder().joinpath(f"{name}.json")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ArchiError(f"No rule set '{name}'. Archi has: {', '.join(editions())}.") from None


def editions() -> list[str]:
    """The WT editions Archi knows, newest first. The shared file is not an edition."""
    names = sorted(p.name[:-5] for p in _folder().iterdir() if p.name.endswith(".json"))
    return [n for n in reversed(names) if n != SHARED]


def edition_info(name: str) -> dict[str, Any]:
    return dict(_file(name).get("_edition") or {"id": name})


def load(edition: str = DEFAULT_EDITION) -> list[Rule]:
    """Every rule of an edition plus the shared ones, validated."""
    if edition not in editions():
        raise ArchiError(f"No WT edition '{edition}'. Archi has: {', '.join(editions())}. "
                         "pl-wt-2026 is in force since 1 Dec 2026; pl-wt-2002 may be elected until 20 Mar 2028.")
    out = [_validate(r, edition) for r in _file(edition).get("rules", [])]
    out += [_validate(r, SHARED) for r in _file(SHARED).get("rules", [])]
    ids = [r.id for r in out]
    if len(ids) != len(set(ids)):
        raise ArchiError(f"Rule ids repeat in {edition}: {sorted({i for i in ids if ids.count(i) > 1})}.")
    return out


def select(rules: list[Rule], wanted: list[str] | None) -> list[Rule]:
    """The rules named, by id or by family. Nothing wanted means all of them."""
    if not wanted:
        return rules
    chosen = [r for r in rules if r.id in wanted or r.family in wanted]
    unknown = [w for w in wanted if not any(r.id == w or r.family == w for r in rules)]
    if unknown:
        raise ArchiError(f"No rule or family called {', '.join(unknown)}. Families: {', '.join(FAMILIES)}; "
                         "describe_rules lists the ids.")
    return chosen


def applicability(rule: Rule, facts: dict[str, Any], has_site: bool) -> tuple[str, str | None]:
    """'applies', 'skip' (a known fact rules it out) or 'unknown' (the deciding fact is missing, named)."""
    kinds = rule.applies_to.get("kind")
    if kinds and kinds != ["*"]:
        kind = facts.get("building_kind")
        if kind is None:
            return "unknown", "building_kind"
        if kind not in kinds:
            return "skip", None
    if rule.applies_to.get("site") and not has_site:
        return "unknown", "site"
    return "applies", None


def summary(edition: str) -> dict[str, Any]:
    """Counts a session can quote: how much of the rule set is checked law."""
    rules = load(edition)
    return {"edition": edition_info(edition), "rules": len(rules),
            "verified": sum(r.verified for r in rules), "unverified": sum(not r.verified for r in rules),
            "families": sorted({r.family for r in rules})}
