"""The checks: one function per `check` name a rule may use, each a measurement compared with the rule's limit.

A check returns one finding per rule, with the elements it measured in `details`. It never decides what the law
says: the limits and the paragraph come from the rule, and the finding's status is capped by the rule's
verification state after the check has run. A check that raises is reported as unchecked with the error, so one
bad element never hides the other rules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from archi.config import ArchiError
from archi.i18n import tr

from ..rules import Rule

STATUSES = ("pass", "warn", "fail", "unchecked")


@dataclass
class Finding:
    rule_id: str
    family: str
    title: str
    status: str
    message: str
    ref: str
    measured: Any = None
    required: Any = None
    where: str = ""
    details: list[dict[str, Any]] = field(default_factory=list)
    missing: str | None = None  # the fact or data an unchecked rule needs
    notes: list[str] = field(default_factory=list)
    capped: bool = False  # a failure shown as a warning because the rule is unverified
    verified: bool = False

    def as_dict(self, full: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {"rule": self.rule_id, "family": self.family, "title": self.title, "status": self.status,
                               "message": self.message, "ref": self.ref, "verified": self.verified}
        if self.measured is not None:
            out["measured"] = self.measured
        if self.required is not None:
            out["required"] = self.required
        if self.where:
            out["where"] = self.where
        if self.missing:
            out["missing"] = self.missing
        if self.capped:
            out["capped"] = True
        if self.notes:
            out["notes"] = list(self.notes)
        if full and self.details:
            out["details"] = list(self.details)
        return out


@dataclass
class Context:
    model: Any  # semantic.SemanticModel
    site: Any  # sitedata.SiteContext | None
    transform: Any  # sitedata.Transform | None
    facts: dict[str, Any]
    derived: dict[str, Any]
    limits: dict[str, dict[str, Any]]  # limit key -> {"value", "source", "zone", "status"}
    edition: str
    lang: str

    def placed(self) -> bool:
        return self.site is not None and self.transform is not None

    def site_shape(self):
        """The building's plan outline in site coordinates."""
        return self.transform.shape(self.model.footprint)


Check = Callable[[Rule, Context], Finding]
REGISTRY: dict[str, Check] = {}


def check(name: str) -> Callable[[Check], Check]:
    def wrap(fn: Check) -> Check:
        if name in REGISTRY:
            raise RuntimeError(f"two checks are called {name}")
        REGISTRY[name] = fn
        return fn
    return wrap


def finding(rule: Rule, ctx: Context, status: str, message: str, **kw: Any) -> Finding:
    assert status in STATUSES, status
    return Finding(rule_id=rule.id, family=rule.family, title=rule.title_in(ctx.lang), status=status, message=message,
                   ref=rule.ref, verified=rule.verified, **kw)


def unchecked(rule: Rule, ctx: Context, missing: str, message: str, **kw: Any) -> Finding:
    return finding(rule, ctx, "unchecked", message, missing=missing, **kw)


def run(rule: Rule, ctx: Context) -> Finding:
    """One rule, measured and capped. Never raises."""
    fn = REGISTRY.get(rule.check)
    if fn is None:
        return unchecked(rule, ctx, "check", tr("compliance.no_check", name=rule.check))
    if rule.applies_to.get("site") and ctx.site is not None and ctx.transform is None:
        return unchecked(rule, ctx, "placement", tr("compliance.not_placed"))
    try:
        result = fn(rule, ctx)
    except ArchiError as exc:
        return unchecked(rule, ctx, "data", tr("compliance.check_failed", error=str(exc)))
    except Exception as exc:  # noqa: BLE001 - one broken element must not hide the other rules
        return unchecked(rule, ctx, "data", tr("compliance.check_failed", error=f"{type(exc).__name__}: {exc}"))
    status, capped = rule.cap(result.status)
    result.status, result.capped = status, capped
    if capped:
        result.notes.append(tr("compliance.unverified_capped"))
    elif not rule.verified and status != "unchecked":
        result.notes.append(tr("compliance.unverified"))
    return result


from . import limits as _limits, site as _site  # noqa: E402,F401  (importing registers the checks)
