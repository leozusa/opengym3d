"""Shared pieces of the gates: statuses, thresholds, frame ranges, check records."""

from __future__ import annotations

import math

import numpy as np

from titere_motion import tables

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
ORDER = {PASS: 0, WARN: 1, FAIL: 2}
DIGITS = 6


def worst(statuses) -> str:
    out = PASS
    for s in statuses:
        if ORDER[s] > ORDER[out]:
            out = s
    return out


def th(group: str, key: str):
    """A gate threshold value from gate_thresholds."""
    return tables.load("gate_thresholds")[group][key]["value"]


def runs(mask) -> list:
    """Inclusive [start, end] ranges of True frames."""
    out, start = [], None
    for i, v in enumerate(list(mask) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append([start, i - 1])
            start = None
    return out


def num(x):
    """Rounded float for reports (fixed digits keep reports byte-stable); None stays None."""
    if x is None:
        return None
    x = float(x)
    if not math.isfinite(x):
        return None
    r = round(x, DIGITS)
    return 0.0 if r == 0 else r


def series(values) -> list:
    return [num(v) for v in values]


def check(status: str, *, threshold: dict, values=None, worst_value=None, worst_frame=None, fail_mask=None,
          warn_mask=None, unit: str = "", target: str | None = None, priority: str | None = None,
          residual=None, detail: dict | None = None) -> dict:
    """One check record. ``target``/``priority``/``residual`` describe it for the INFEASIBLE
    report when it fails (residual: amount beyond the threshold at the worst frame)."""
    out = {"status": status, "threshold": {k: (num(v) if isinstance(v, (int, float)) and not isinstance(v, bool)
                                                else v) for k, v in threshold.items()},
           "unit": unit, "worst": num(worst_value), "worst_frame": None if worst_frame is None else int(worst_frame)}
    if fail_mask is not None:
        out["fail_frames"] = runs(fail_mask)
    if warn_mask is not None:
        out["warn_frames"] = runs(warn_mask)
    if values is not None:
        out["per_frame"] = series(values)
    if status == FAIL and target is not None:
        out["infeasible"] = {"target": target, "priority": priority, "residual": num(residual), "unit": unit}
    if detail:
        out["detail"] = detail
    return out


def gate(checks: dict, not_applicable: list | None = None, notes: list | None = None) -> dict:
    out = {"status": worst(c["status"] for c in checks.values()), "checks": dict(sorted(checks.items()))}
    if not_applicable:
        out["not_applicable"] = sorted(not_applicable)
    if notes:
        out["notes"] = notes
    return out


def argworst(values, larger_is_worse: bool = True):
    v = np.asarray(values, float)
    if v.size == 0:
        return None, None
    i = int(np.nanargmax(v) if larger_is_worse else np.nanargmin(v))
    return float(v[i]), i
