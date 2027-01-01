"""Targets gate: the spec's keypose targets, measured from the frames of their keyposes.

target.<kp>.<name>   on every frame that holds or reaches keypose kp (its hold phases and
                     the last frame of each transition into it), the measured value (a
                     skeleton measure, both sides when the target names none; or a prop's
                     centre x, y, z in m or its tilt in deg) against the target: a value
                     within the tolerance of its unit, a bound ({min}/{max}) beyond it by no
                     more than the tolerance. A hard target (a bound, or a value without a
                     weight below 1) beyond it FAILs (P3, INFEASIBLE); a weighted value
                     (w < 1) the solver traded against other targets WARNs with its residual, up to
                     a miss no preference explains (``far``: less the more it weighs), which FAILs,
                     and a bound next to a weighted value is still hard (FAIL beyond it).
travel.<name>        between every two keyposes that both give the measure a weighted value (deg; a hard one is
                     met or fails by itself, as an angle set by hand in the studio) at least
                     ``travel`` asked_min_deg apart: the share of that way the body covers, the
                     least over them and over both sides. Under fail_below it FAILs (P3) and under
                     warn_below it WARNs (asked less than TRAVEL_FAILS_FROM_DEG it never
                     FAILs: a posture set a little differently is no range of motion): each keypose alone may miss by little of what a
                     preference allows, and the joint the exercise is about hardly move. The plane an arm
                     is raised in is a direction, not a way: near overhead a small move turns it round
scapula_set.<dof>.<side>
                     on every frame of a transition between two keyposes that both bound the
                     shoulder-blade set (a min or max on scap_retract or scap_elev), each
                     scapulothoracic DOF (retraction, elevation, upward rotation, winging)
                     within the envelope of its values on the frame the transition leaves and
                     on its last frame (the keyposes); beyond by more than the angle tolerance
                     FAILs (P3, INFEASIBLE): the blades stay set between the keyposes instead of
                     swinging to a joint limit and back.
"""

from __future__ import annotations

import numpy as np

from titere_motion import skeleton
from titere_motion.gates.common import FAIL, PASS, WARN, check, gate, th

SIDES = ("L", "R")


# a way this long (deg) is a range of motion, and covering less than half of it fails; a shorter one only warns.
# Own estimate: 15 to 22 deg between two keyposes' shoulder angles were a posture written by hand, not a movement
TRAVEL_FAILS_FROM_DEG = 30.0


def tolerance(unit: str) -> float:
    return {"deg": th("targets", "angle_tolerance_deg"), "H": th("targets", "length_tolerance_H"),
            "m": th("targets", "prop_tolerance_m")}[unit]


def far(w: float, unit: str, H: float = 1.0) -> float:
    """How far a value of weight ``w`` may be missed and still count as a preference (weighted_miss):
    deg, or ``unit`` H or m with the stature ``H`` in m."""
    lim = th("targets", "weighted_miss")
    base, most = (lim["angle_deg"], lim["angle_max_deg"]) if unit == "deg" else (lim["length_H"], lim["length_max_H"])
    return min(base / max(w, 1e-6), most) * (H if unit == "m" else 1.0)


def prop_series(ctx, name: str) -> np.ndarray:
    m = skeleton.PROP_TARGET.match(name)
    prop, axis = m.group(1), m.group(2)
    p = ctx.model.props[prop]
    if axis == "tilt":
        ax = ctx.xmat[:, p.body].reshape(-1, 3, 3)[:, :, 0]
        return np.degrees(np.arcsin(np.clip(np.abs(ax[:, 2]), 0.0, 1.0)))
    return ctx.xpos[:, p.body, "xyz".index(axis)]


def series(ctx, name: str) -> list:
    """[(label, (n,) values)] of a target's measure on every frame."""
    if name.startswith("prop."):
        return [(name, prop_series(ctx, name))]
    meas = ctx.measures()
    if name in meas:
        return [(name, np.asarray(meas[name], float))]
    return [(f"{name}.{s}", np.asarray(meas[f"{name}.{s}"], float)) for s in SIDES]


def run(ctx) -> dict:
    mo, n = ctx.motion, ctx.motion.n
    if not mo.targets:
        return gate({}, ["targets: the motion carries no keypose targets"])
    kf = mo.keypose_frames()
    checks = {}
    for kp, targets in sorted(mo.targets.items()):
        frames = kf.get(kp, [])
        for name, t in sorted(targets.items()):
            unit = "deg" if (t["unit"] == "deg") else t["unit"]
            tol = tolerance("deg" if name.endswith(".tilt") else unit)
            hard = "v" not in t or t.get("w") is None or t["w"] >= 1.0
            excess = np.full(n, np.nan)
            value = np.full(n, np.nan)
            bound = np.full(n, -np.inf)          # beyond a bound: always hard, also next to a weighted value
            for _, vals in series(ctx, name):
                for i in frames:
                    v = vals[i]
                    if np.isnan(v):
                        continue
                    dev = 0.0
                    if "v" in t:
                        dev = max(dev, abs(v - t["v"]))
                    over = max(t["min"] - v if "min" in t else -np.inf, v - t["max"] if "max" in t else -np.inf)
                    dev = max(dev, over)
                    bound[i] = max(bound[i], over - tol)
                    if np.isnan(excess[i]) or dev - tol > excess[i]:
                        excess[i], value[i] = dev - tol, v
            judged = ~np.isnan(excess)
            bad = judged & (excess > 0)
            wi = int(np.nanargmax(np.where(judged, excess, -np.inf))) if judged.any() else None
            if not hard and (bound > 0).any():
                # a weighted value with a bound passed: the bound fails, on its own frames
                bad = bound > 0
                wi = int(np.argmax(bound))
                excess = np.where(bad, bound, excess)
                status = FAIL
            else:
                status = PASS if not bad.any() else (FAIL if hard else WARN)
                if not hard:
                    gone = judged & (excess + tol > far(t["w"], "deg" if name.endswith(".tilt") else unit, ctx.H))
                    if gone.any():
                        bad, status = gone, FAIL
            thr = {k: t[k] for k in ("v", "w", "min", "max") if k in t}
            thr.update({"tolerance": tol, "hard": hard})
            if not hard:
                thr["far"] = round(far(t["w"], "deg" if name.endswith(".tilt") else unit, ctx.H), 6)
            checks[f"{kp}.{name}"] = check(
                status, threshold=thr, worst_value=None if wi is None else value[wi], worst_frame=wi,
                fail_mask=bad if status == FAIL else None, warn_mask=bad if status == WARN else None,
                unit=t["unit"], target=f"target:{kp}.{name}", priority="P3",
                residual=None if wi is None else float(excess[wi]),
                detail={"residual": None if wi is None else round(float(excess[wi] + tol), 6)})
    checks.update(travel(ctx))
    checks.update(scapula_set(ctx))
    return gate(checks)


def travel(ctx) -> dict:
    """travel.<name> checks (module docstring); none for a measure no two keyposes set that far apart."""
    mo, kf, lim = ctx.motion, ctx.motion.keypose_frames(), th("targets", "travel")
    checks = {}
    for name in sorted({n for t in mo.targets.values() for n in t if skeleton.measure_of(n) != "shoulder_plane"}):
        asked = [(kp, t[name]["v"]) for kp, t in sorted(mo.targets.items())
                 if kf.get(kp) and name in t and "v" in t[name] and t[name]["unit"] == "deg"
                 and t[name].get("w", 1.0) < 1.0]
        pairs = [(a, b) for k, a in enumerate(asked) for b in asked[k + 1:] if abs(b[1] - a[1]) >= lim["asked_min_deg"]]
        worst = None
        for _, vals in series(ctx, name) if pairs else ():
            for (a, va), (b, vb) in pairs:
                share = float((vals[kf[b][0]] - vals[kf[a][0]]) / (vb - va))
                if not np.isnan(share) and (worst is None or share < worst[0]):
                    worst = share, a, b, abs(vb - va)
        if worst is None:
            continue
        share, a, b, ask = worst
        status = WARN if share < lim["warn_below"] else PASS
        if share < lim["fail_below"] and ask >= TRAVEL_FAILS_FROM_DEG:
            status = FAIL
        on = np.zeros(mo.n, bool)
        on[kf[a] + kf[b]] = True
        checks[f"travel.{name}"] = check(
            status, threshold={"from": a, "to": b, "asked_deg": round(ask, 6), **lim}, worst_value=share,
            worst_frame=kf[b][0], fail_mask=on if status == FAIL else None, warn_mask=on if status == WARN else None,
            unit="fraction", target=f"target:travel.{name}", priority="P3",
            residual=max(0.0, lim["fail_below"] - share), detail={"covered_deg": round(share * ask, 6)})
    return checks


def scapula_set(ctx) -> dict:
    """scapula_set.<dof>.<side> checks (module docstring); none when no transition sets the blades."""
    mo, n = ctx.motion, ctx.motion.n
    spans = []
    for idx, ph in enumerate(mo.phases):
        if ph.name != "to":
            continue
        prev = mo.phases[idx - 1].keypose if idx > 0 else mo.phases[-1].keypose
        if skeleton.sets_blades(mo.targets.get(prev, {})) and skeleton.sets_blades(mo.targets.get(ph.keypose, {})):
            a, b = ph.frames
            spans.append((max(a - 1, 0), a, b))
    if not spans:
        return {}
    tol = th("targets", "angle_tolerance_deg")
    checks = {}
    for d in skeleton.SCAPULA_DOFS:
        for s in SIDES:
            v = ctx.joint_deg(f"{d}.{s}")
            excess = np.full(n, -np.inf)
            for start, a, b in spans:
                lo, hi = min(v[start], v[b]), max(v[start], v[b])
                for i in range(a, b + 1):
                    excess[i] = max(excess[i], lo - v[i], v[i] - hi)
            bad = excess > tol
            wi = int(np.argmax(excess))
            checks[f"scapula_set.{d}.{s}"] = check(
                FAIL if bad.any() else PASS, threshold={"envelope": "keyposes", "tolerance": tol},
                worst_value=v[wi], worst_frame=wi, fail_mask=bad, unit="deg", target=f"scapula:set.{d}.{s}",
                priority="P3", residual=float(excess[wi] - tol),
                detail={"outside_envelope": round(float(max(excess[wi], 0.0)), 6)})
    return checks
