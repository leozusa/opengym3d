"""ROM gate: anatomical limits (hard), technique windows (warning), knee valgus rule.

anatomical.<measure>   every frame, every degree measure (both sides), against
                       anatomical_limits: a joint limit (with the palm_support condition on
                       frames where that palm bears weight on the floor or a pad; on the frames
                       of a sumo that stand wide with the feet turned out, the knee over the
                       foot by table bar_places sumo and not from the front), else the
                       sanity range of the motion's posture; > tolerance outside is FAIL
technique.<kp>.<m>     technique_windows of the motion's template families (nearest first) as
                       corridors over every frame of the phases that hold or reach keypose
                       kp: a hold phase stays in kp's window; a transition into kp stays in
                       the envelope of the windows of the keypose it leaves and of kp (no
                       overshoot past both mid-phase), or, when the keypose it leaves has no
                       window for that measure, reaches kp's window on its last frame.
                       Outside is WARN
knee_valgus.<side>     > 10 deg: FAIL in the archetypes the rule lists, else WARN (where the frontal
                       projection is undefined, knee_over_foot instead)
declared.<word>        what the spec says of the bar, the elbows and the stance is what the
                       frames show (gates.declared)
shoulder_load.<side>   the arm bears a load behind the trunk with the shoulder blade raised: WARN
"""

from __future__ import annotations

import numpy as np

from titere_motion import skeleton, tables
from titere_motion.gates import declared
from titere_motion.gates.common import FAIL, PASS, WARN, argworst, check, gate, th
from titere_motion.gates.context import measure_base
from titere_motion.model import bar_places



def _bounds(ctx, name: str, i: int):
    base = measure_base(name)
    side = name.split(".")[1] if "." in name else None
    cond = "palm_support" if base in ("wrist_flex", "wrist_ext") and side and ctx.palm_support(side, i) else None
    lim = tables.limit(base, cond)
    if lim is not None:
        if base in ("knee_valgus", "knee_over_foot") and declared.stands_wide(ctx)[i]:
            # the knees out over turned-out toes: a bent one is judged over its foot, not from the front
            wide = bar_places.sumo_table()
            if base == "knee_valgus":
                return min(wide["knee_valgus_min_deg"], lim["min"]), lim["max"]
            if ctx.measures()[f"knee_flex.{side}"][i] >= wide["knee_bent_deg"]:
                return lim["min"], wide["knee_in_max_deg"]
        return lim["min"], lim["max"]
    own = tables.own_range(base)
    if own is not None:
        return own["min"], own["max"]
    hit = tables.orientation_range(base, ctx.motion.posture)
    if hit is None:
        return None
    return hit[1]["min"], hit[1]["max"]


def corridors(mo, meas) -> dict:
    """technique.<kp>.<m> -> (family, {frame: (lo, hi, at the keypose)}, kp's window, measure names)."""
    out = {}
    phases = mo.phases
    for idx, ph in enumerate(phases):
        kp = ph.keypose
        prev = phases[idx - 1].keypose if idx > 0 else phases[-1].keypose
        a, b = ph.frames
        seen = set()
        for fam in mo.families:
            for m in tables.load("technique_windows")["windows"].get(fam, {}).get(kp, {}):
                if m in seen:
                    continue
                seen.add(m)
                hit = tables.window(mo.families, kp, m)
                fam_b, wb = hit
                key = f"technique.{kp}.{m}"
                names = [f"{m}.{s}" for s in ("L", "R")] if f"{m}.L" in meas else [m]
                entry = out.setdefault(key, (fam_b, {}, wb, names))
                if ph.name == "hold":
                    for i in range(a, b + 1):
                        entry[1][i] = (wb["min"], wb["max"], True)
                    continue
                wa = tables.window(mo.families, prev, m) if prev != kp else hit
                if wa is None:
                    entry[1][b] = (wb["min"], wb["max"], True)
                    continue
                wa = wa[1]
                lo, hi = min(wa["min"], wb["min"]), max(wa["max"], wb["max"])
                for i in range(a, b):
                    entry[1].setdefault(i, (lo, hi, False))
                entry[1][b] = (wb["min"], wb["max"], True)
    return out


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
        opens = (tables.limit(base) or {}).get("opens")
        if base == "knee_over_foot":
            judged &= np.array([ctx.foot_support(name[-1], i) for i in range(n)])
        for i in range(n):
            b = _bounds(ctx, name, i)
            if opens:
                b = float(tables.lower_bound(base, tables.limit(base), meas[f"{opens['below']}{name[-2:]}"][i])), b[1]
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

    # technique windows as corridors over every frame of each phase
    for key, (fam, lo_hi, kp_window, names) in sorted(corridors(mo, meas).items()):
        warn = np.zeros(n, bool)
        worst_dev, worst_i, worst_v = 0.0, None, None
        # keypose frames first: with nothing outside, the reported value is the keypose's
        for i, (lo, hi, _) in sorted(lo_hi.items(), key=lambda kv: (not kv[1][2], kv[0])):
            for nm in names:
                v = meas[nm][i]
                if np.isnan(v):
                    continue
                dev = max(lo - v, v - hi, 0.0)
                if dev > 0:
                    warn[i] = True
                if worst_i is None or dev > worst_dev:
                    worst_dev, worst_i, worst_v = dev, i, v
        checks[key] = check(WARN if warn.any() else PASS,
                            threshold={"min": kp_window["min"], "max": kp_window["max"], "family": fam,
                                       "corridor": "phase"},
                            worst_value=worst_v, worst_frame=worst_i, warn_mask=warn, unit="deg")
    if not mo.phases:
        na.append("technique windows: the motion declares no keypose phases")

    rule = tables.load("anatomical_limits")["rules"]["knee_valgus_over_threshold"]
    for s in ("L", "R"):
        # a deep knee, where the projection is undefined, by the same rule on the foot's own direction
        v = np.asarray(meas[f"knee_valgus.{s}"], float)
        stands = np.array([ctx.foot_support(s, i) for i in range(n)])
        v = np.where(np.isnan(v) & stands, meas[f"{rule['deep_measure']}.{s}"], v)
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
    for s in ("L", "R"):
        checks[f"shoulder_load.{s}"] = _shoulder_load(ctx, meas, s)
    checks.update(declared.checks(ctx, meas))
    return gate(checks, na)


def _shoulder_load(ctx, meas, s: str) -> dict:
    """An arm that carries something (a hand or forearm on a support, a load in the hand) drawn back past
    loaded_extension_deg while the shoulder blade is raised past loaded_blade_elevation_deg: the front of
    the shoulder takes the load with the blade out of place (a bench dip with shrugged shoulders)."""
    n = ctx.motion.n
    ext_max, up_max = th("rom", "loaded_extension_deg"), th("rom", "loaded_blade_elevation_deg")
    loaded = np.array([any(ctx.model.site_segment(c.site) in (f"hand.{s}", f"ulna.{s}")
                           for c in ctx.motion.active_contacts(i)) for i in range(n)])
    ext, up = np.asarray(meas[f"shoulder_ext.{s}"], float), np.asarray(meas[f"scap_elev.{s}"], float)
    warn = loaded & (ext > ext_max) & (up > up_max)
    w, wi = argworst(np.where(loaded & (ext > ext_max), up, -np.inf))
    return check(WARN if warn.any() else PASS, threshold={"extension_above_deg": ext_max, "blade_above_deg": up_max},
                 values=up, worst_value=w if np.isfinite(w) else None, worst_frame=wi if warn.any() else None,
                 warn_mask=warn if warn.any() else None, unit="deg",
                 detail={"loaded_frames": int(loaded.sum()), "extension_max_deg": round(float(ext[loaded].max()), 6)
                         if loaded.any() else None})
