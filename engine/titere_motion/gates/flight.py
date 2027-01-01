"""What a motion with a phase in the air is judged by, besides the checks of gates.dynamic (part of the dynamics gate,
thresholds in the table ``dynamics``). <k> counts the flights of the rep:

flight.<k>.parabola   from the last frame on the floor to the first one on it again the centre of mass of the body and
                      its loads is on the one parabola gravity allows between those two places in that time: a
                      body that floats, hangs or drops too fast leaves it
flight.<k>.momentum   the angular momentum about that centre stays what it was: nothing in the air turns a body
landing.<k>.<side>    the leg that lands gives: after a fall of fall_min_m or more the knee is bent at the touch, bends on
                      by knee_travel_min_deg and reaches knee_bend_min_deg before the body rises again; a lower hop WARNs
                      at a knee that does not give at all"""

from __future__ import annotations

import mujoco
import numpy as np

from titere_motion.gates.common import FAIL, PASS, WARN, argworst, check, num
from titere_motion.gates.dynamic import G, system_com, th

SIDES = ("L", "R")


def flights(motion) -> list:
    """[(last frame on the floor, first one on it again)] of the motion's flights."""
    return [(a - 1, b + 1) for a, b in (motion.dynamics or {}).get("flights", [])]


def angular_momentum(ctx, a: int, b: int) -> np.ndarray:
    """(b - a, 3) kg m^2/s about the centre of mass of the body and its loads, between each two frames from a to b."""
    m, mo = ctx.model.mj, ctx.motion
    d = mujoco.MjData(m)
    props = [(p.mass_kg, ctx.prop_com(k)) for k, p in ctx.model.props.items() if p.movable]
    com, out, v = system_com(ctx), [], np.zeros(m.nv)
    pelvis = ctx.model.segments["pelvis"]
    for i in range(a, b):
        mujoco.mj_differentiatePos(m, v, 1.0 / mo.fps, ctx.qpos[i], ctx.qpos[i + 1])
        d.qpos[:] = ctx.qpos[i]
        mujoco.mj_integratePos(m, d.qpos, v, 0.5 / mo.fps)
        d.qvel[:] = v
        mujoco.mj_forward(m, d)
        mujoco.mj_subtreeVel(m, d)
        body = d.subtree_com[pelvis]
        mid = 0.5 * (com[i] + com[i + 1])
        vel = (com[i + 1] - com[i]) * mo.fps
        L = d.subtree_angmom[pelvis] + ctx.model.body_mass * np.cross(body - mid, d.subtree_linvel[pelvis] - vel)
        for mass, c in props:
            L = L + mass * np.cross(0.5 * (c[i] + c[i + 1]) - mid, (c[i + 1] - c[i]) * mo.fps - vel)
        out.append(L)
    return np.array(out)


def rise(ctx, a: int, b: int) -> dict:
    """What gravity makes of a flight from frame a to frame b: its time, the speed it leaves with and lands with, and how
    far the centre of mass rises from the floor's last frame and falls to its first."""
    z, T = system_com(ctx)[:, 2], (b - a) / ctx.motion.fps
    v0 = (z[b] - z[a]) / T + 0.5 * G * T
    v1 = v0 - G * T
    return {"time_s": T, "takeoff_speed_m_s": v0, "landing_speed_m_s": v1, "rise_m": max(v0, 0.0) ** 2 / (2 * G),
            "fall_m": max(-v1, 0.0) ** 2 / (2 * G)}


def flight_checks(ctx, k: int, a: int, b: int) -> dict:
    n, fps = ctx.motion.n, ctx.motion.fps
    com = system_com(ctx)
    i = np.arange(a, b + 1)
    s = (i - a) / (b - a)
    want = com[a] + s[:, None] * (com[b] - com[a])
    want[:, 2] += 0.5 * G * (i - a) * (b - i) / fps ** 2
    off = np.full(n, np.nan)
    off[i] = np.linalg.norm(com[i] - want, axis=1)
    most = th("flight", "parabola_tolerance_m")
    bad = np.nan_to_num(off) > most
    w, wi = argworst(np.where(np.isnan(off), -np.inf, off))
    out = {"parabola": check(FAIL if bad.any() else PASS, threshold={"distance_max_m": most}, values=off, worst_value=w,
                             worst_frame=wi, fail_mask=bad, unit="m", target=f"flight:{k}.parabola", priority="P1",
                             residual=w - most, detail={x: num(y) for x, y in rise(ctx, a, b).items()})}
    L = angular_momentum(ctx, a, b)
    size = ctx.model.body_mass * ctx.H ** 2
    turn = np.full(n, np.nan)
    turn[a:b] = np.linalg.norm(L - L.mean(axis=0), axis=1) / size
    most = th("flight", "momentum_tolerance_per_s")
    bad = np.nan_to_num(turn) > most
    w, wi = argworst(np.where(np.isnan(turn), -np.inf, turn))
    out["momentum"] = check(FAIL if bad.any() else PASS, threshold={"change_max_per_s": most, "over": "mass x stature^2"},
                            values=turn, worst_value=w, worst_frame=wi, fail_mask=bad, unit="1/s",
                            target=f"flight:{k}.momentum", priority="P1", residual=w - most,
                            detail={"mean_kg_m2_s": [num(x) for x in L.mean(axis=0)]})
    return out


def landing(ctx, k: int, a: int, b: int) -> dict:
    """landing.<k>.<side> of each foot on the floor at the touch, until the body is at its lowest (window_s at most)."""
    mo, n = ctx.motion, ctx.motion.n
    fall = rise(ctx, a, b)["fall_m"]
    span = int(round(th("landing", "window_s") * mo.fps))
    z = system_com(ctx)[:, 2]
    low = b
    while low + 1 < n and low - b < span and z[low + 1] < z[low]:
        low += 1                                    # until the body is at its lowest
    out = {}
    for s in SIDES:
        if not ctx.foot_support(s, b):
            continue
        knee = np.asarray(ctx.measures()[f"knee_flex.{s}"])
        fr = np.arange(b, low + 1)
        touch, most = float(knee[b]), float(knee[fr].max())
        need = {"knee_touch_min_deg": touch, "knee_travel_min_deg": most - touch, "knee_bend_min_deg": most}
        lim = {x: th("landing", x) for x in need}
        high = fall >= th("landing", "fall_min_m")
        short = {x: lim[x] - v for x, v in need.items()} if high else \
            {"knee_travel_low_hop_deg": th("landing", "knee_travel_low_hop_deg") - (most - touch)}
        worst = max(short, key=short.get)
        mask = np.zeros(n, bool)
        mask[fr] = True
        status = PASS if short[worst] <= 0.0 else FAIL if high else WARN
        out[s] = check(status, threshold=lim if high else {"knee_travel_low_hop_deg": th("landing", "knee_travel_low_hop_deg")},
                       values=np.where(mask, knee, np.nan), worst_value=most, worst_frame=int(fr[np.argmax(knee[fr])]),
                       fail_mask=mask if status == FAIL else None, warn_mask=mask if status == WARN else None, unit="deg",
                       target=f"landing:{k}.knee_flex.{s}", priority="P2", residual=max(short[worst], 0.0),
                       detail={"fall_m": num(fall), "knee_at_touch_deg": num(touch), "knee_travel_deg": num(most - touch),
                               "knee_most_deg": num(most), "frames_to_lowest": int(low - b)})
    return out


def checks(ctx) -> dict:
    out = {}
    for k, (a, b) in enumerate(flights(ctx.motion), start=1):
        out.update({f"flight.{k}.{name}": c for name, c in flight_checks(ctx, k, a, b).items()})
        out.update({f"landing.{k}.{s}": c for s, c in landing(ctx, k, a, b).items()})
    return out
