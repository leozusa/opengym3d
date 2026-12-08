"""ROM gate: anatomical limits (hard), technique windows (warning), knee valgus rule.

anatomical.<measure>   every frame, every degree measure (both sides), against
                       anatomical_limits: a joint limit (with the palm_support condition on
                       frames where that palm bears weight on the floor or a pad), else the
                       sanity range of the motion's posture; > tolerance outside is FAIL
technique.<kp>.<m>     frames of each keypose against technique_windows of the motion's
                       template families, nearest first; outside is WARN
knee_valgus.<side>     > 10 deg: FAIL in the archetypes the rule lists, else WARN
"""

from __future__ import annotations

import numpy as np

from titere_motion import skeleton, tables
from titere_motion.gates.common import FAIL, PASS, WARN, argworst, check, gate
from titere_motion.gates.context import measure_base



def _bounds(ctx, name: str, i: int):
    base = measure_base(name)
    side = name.split(".")[1] if "." in name else None
    cond = "palm_support" if base in ("wrist_flex", "wrist_ext") and side and ctx.palm_support(side, i) else None
    lim = tables.limit(base, cond)
    if lim is not None:
        return lim["min"], lim["max"]
    hit = tables.orientation_range(base, ctx.motion.posture)
    if hit is None:
        return None
    return hit[1]["min"], hit[1]["max"]


def run(ctx) -> dict:
    mo, n = ctx.motion, ctx.motion.n
    meas = ctx.measures()
    tol = tables.load("anatomical_limits")["tolerance_deg"]
    checks, na = {}, []
    for name in sorted(meas):
        base = measure_base(name)
        if skeleton.MEASURES[base]["unit"] != "deg":
            continue
        vals = np.asarray(meas[name], float)
        judged = ~np.isnan(vals)   # undefined measures (shoulder plane near 0 elevation) are not judged
        excess = np.zeros(n)
        badness = np.full(n, -np.inf)     # > 0 outside; the closest approach to a bound otherwise
        lo_hi = []
        for i in range(n):
            b = _bounds(ctx, name, i)
            if b is None:
                raise ValueError(f"measure {name} has no anatomical limit or sanity range")
            lo_hi.append(b)
            if judged[i]:
                badness[i] = max(b[0] - vals[i], vals[i] - b[1])
                excess[i] = max(badness[i], 0.0)
        fail = judged & (excess > tol)
        w, wi = argworst(badness) if judged.any() else (None, None)
        checks[f"anatomical.{name}"] = check(
            FAIL if fail.any() else PASS,
            threshold={"min": min(b[0] for b in lo_hi), "max": max(b[1] for b in lo_hi), "tolerance_deg": tol},
            values=np.where(judged, vals, np.nan), worst_value=None if wi is None else vals[wi], worst_frame=wi,
            fail_mask=fail, unit="deg", target=f"rom:{name}", priority="P1",
            residual=None if wi is None else excess[wi])

    # technique windows at keyposes
    kf = mo.keypose_frames()
    windows = tables.load("technique_windows")["windows"]
    for kp, frames in sorted(kf.items()):
        for fam in mo.families:
            for m, w in windows.get(fam, {}).get(kp, {}).items():
                key = f"technique.{kp}.{m}"
                if key in checks:
                    continue  # nearest family wins
                names = [f"{m}.{s}" for s in ("L", "R")] if f"{m}.L" in meas else [m]
                worst_dev, worst_i, worst_v = 0.0, None, None
                warn = np.zeros(n, bool)
                for nm in names:
                    for i in frames:
                        v = meas[nm][i]
                        if np.isnan(v):
                            continue
                        dev = max(w["min"] - v, v - w["max"], 0.0)
                        if dev > 0:
                            warn[i] = True
                        if worst_i is None or dev > worst_dev:
                            worst_dev, worst_i, worst_v = dev, i, v
                checks[key] = check(WARN if warn.any() else PASS,
                                    threshold={"min": w["min"], "max": w["max"], "family": fam},
                                    worst_value=worst_v, worst_frame=worst_i, warn_mask=warn, unit="deg")
    if not kf:
        na.append("technique windows: the motion declares no keypose phases")

    rule = tables.load("anatomical_limits")["rules"]["knee_valgus_over_threshold"]
    for s in ("L", "R"):
        v = np.asarray(meas[f"knee_valgus.{s}"], float)
        over = np.nan_to_num(v, nan=-np.inf) > rule["above_deg"]
        sev = tables.knee_valgus_severity(float(np.nanmax(v)), mo.families) if over.any() else None
        status = FAIL if sev == "error" else WARN if sev == "warning" else PASS
        w, wi = argworst(np.nan_to_num(v, nan=-np.inf)) if not np.all(np.isnan(v)) else (None, None)
        checks[f"knee_valgus.{s}"] = check(
            status, threshold={"above_deg": rule["above_deg"], "fail_in": rule["fail_in"]},
            values=v, worst_value=w, worst_frame=wi,
            fail_mask=over if status == FAIL else None, warn_mask=over if status == WARN else None,
            unit="deg", target=f"rom:knee_valgus.{s}", priority="P1",
            residual=None if w is None else w - rule["above_deg"])
    return gate(checks, na)
