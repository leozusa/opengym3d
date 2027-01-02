"""What a motion moved by forces is judged by (a compiled motion that carries ``dynamics``: params.dynamics).

A slow lift is a row of balanced poses: its centre of mass over the feet, its speeds low. Here the body leans on
its own acceleration, leaves the floor and comes back to it, and the checks are of the forces that takes
(thresholds in the table ``dynamics``). Part of the balance gate:

pressure_support      the centre of pressure the whole inverse dynamics asks for (gravity, the inertia of every
                      segment and of the held loads) lies inside the hull of the points that bear, by
                      pressure_margin_m. It is the zero-moment point, not the centre of what the contacts
                      could supply, which is inside by construction. A frame that hardly presses on the floor (under
                      pressure_min_share of the weight) is left to the residual checks of the dynamics gate

and of the dynamics gate:

ground.push           on every frame with a support the ground pushes: a body that the floor would have to hold down is in
                      the air already
ground.peak           the largest vertical force, in weights of the body and its loads (WARN, and FAIL further on)

and of the geometry gate:

leg_out.<side>        between two keyposes the thigh stays about the plane it has in them: its abduction goes no farther out
                      (or in) than theirs by more than leg_out_warn_deg, leg_out_fail_deg at most. A body that
                      is short of room for its feet can spread its legs instead of bending them, and every other check
                      would pass it
shake                 the joints do not tremble: the share of them, over all the frames, that turn back from one frame to the
                      next faster than shake_speed_deg_s on both sides. A motion the solver left half way moves every
                      joint like that, and its forces and contacts can all be right

posture.<level>       the lumbar and the thoracic spine flexed or extended beyond what the keyposes ask of them, zero included
                      (gates.trunk says the same of their bends to a side and turns): over spine_warn_deg WARNs, over
                      spine_fail_deg FAILs
posture.pelvis        the pelvis tipped against the ribs, both levels together, beyond what the keyposes ask of them together, or
                      of pelvis_tilt and trunk_incl: pelvis_warn_deg, pelvis_fail_deg. A trunk that is asked to be upright
                      can be, over a pelvis that swings 40 deg under it

Every frame counts, the first and the last too: the rep is a loop, and the frame before the first is the last but one
(moved back by the advance), in speed, acceleration and force."""

from __future__ import annotations

import numpy as np

from titere_motion import tables
from titere_motion.gates.common import FAIL, PASS, WARN, argworst, check, num

G = 9.81


def th(group: str, key: str) -> float:
    return float(tables.load("dynamics")[group][key]["value"])


def cap(motion, key: str) -> float:
    """A speed or acceleration cap of the geometry gate: the dynamics table's for a motion moved by forces."""
    from titere_motion.gates import common
    return th("caps", key) if motion.dynamics else common.th("geometry", key)


def shift(motion) -> np.ndarray:
    """(3,) m, from the first frame to the last of a rep that advances (forward is -Y, left +X); zeros without it."""
    fwd, left = (motion.dynamics or {}).get("advance_m", (0.0, 0.0))
    return np.array([left, -fwd, 0.0])


def weight(ctx) -> float:
    """N, of the body and its movable loads."""
    return G * (ctx.model.body_mass + sum(p.mass_kg for p in ctx.model.props.values() if p.movable))


def system_com(ctx) -> np.ndarray:
    """(n, 3) centre of mass of the body and its movable loads."""
    acc, tot = ctx.model.body_mass * ctx.com, ctx.model.body_mass
    for name, p in ctx.model.props.items():
        if p.movable:
            acc, tot = acc + p.mass_kg * ctx.prop_com(name), tot + p.mass_kg
    return acc / tot


def bearing_points(ctx, i: int) -> np.ndarray:
    from titere_motion.gates import balance
    return balance.support_points(ctx, i)


def pressure(ctx) -> dict:
    """balance.pressure_support (module docstring)."""
    from titere_motion.gates import balance, dynamics
    res, n, w = dynamics.inverse(ctx), ctx.motion.n, weight(ctx)
    dist, judged = np.full(n, np.nan), np.zeros(n, bool)
    points = np.full((n, 2), np.nan)
    for i in range(n):
        pts = bearing_points(ctx, i)
        F, M = res["required"][i, :3], res["required"][i, 3:]
        if not len(pts) or F[2] < th("balance", "pressure_min_share") * w:
            continue
        dz = float(pts[:, 2].mean()) - ctx.qpos[i, 2]
        r = ctx.qpos[i, :2]
        points[i] = r[0] + (dz * F[0] - M[1]) / F[2], r[1] + (M[0] + dz * F[1]) / F[2]
        judged[i] = True
        dist[i] = balance.signed_distance(points[i], balance.hull(pts[:, :2]))
    margin = th("balance", "pressure_margin_m")
    bad = judged & (np.nan_to_num(dist, nan=np.inf) < margin)
    at, wi = argworst(np.where(judged, dist, np.inf), larger_is_worse=False)
    return check(FAIL if bad.any() or not judged.any() else PASS, threshold={
        "margin_m": margin, "judged_above_share_of_weight": th("balance", "pressure_min_share")}, values=dist, worst_value=at,
        worst_frame=wi, fail_mask=bad, unit="m", target="balance:pressure_over_support", priority="P2",
        residual=None if at is None or not np.isfinite(at) else margin - at,
        detail={"judged_frames": int(judged.sum()), "forward_m": [num(-y) for y in points[:, 1]]})


def ground(ctx) -> dict:
    from titere_motion.gates import dynamics
    n, w = ctx.motion.n, weight(ctx)
    share = dynamics.inverse(ctx)["required"][:, 2] / w
    on = np.array([len(bearing_points(ctx, i)) > 0 for i in range(n)])
    least = th("ground", "push_min_share")
    bad = on & (share < least)
    at, wi = argworst(np.where(on, share, np.inf), larger_is_worse=False)
    out = {"push": check(FAIL if bad.any() else PASS, threshold={"min_share_of_weight": least}, values=np.where(on, share, np.nan),
                         worst_value=at, worst_frame=wi, fail_mask=bad, unit="weights", target="physics:ground.push",
                         priority="P2", residual=None if at is None else least - at)}
    warn, fail = th("ground", "peak_warn_weights"), th("ground", "peak_fail_weights")
    at, wi = argworst(share)
    status = FAIL if at > fail else WARN if at > warn else PASS
    out["peak"] = check(status, threshold={"warn_above_weights": warn, "fail_above_weights": fail}, values=share,
                        worst_value=at, worst_frame=wi, fail_mask=share > fail if status == FAIL else None,
                        warn_mask=share > warn if status == WARN else None, unit="weights", target="physics:ground.peak",
                        priority="P2", residual=at - fail, detail={"peak_N": num(at * w)})
    return out


def leg_out(ctx, side: str) -> dict:
    """geometry.leg_out.<side> (module docstring)."""
    mo, n = ctx.motion, ctx.motion.n
    v = np.asarray(ctx.measures()[f"hip_abd.{side}"], float)
    over = np.zeros(n)
    for ph in mo.phases:
        a, b = ph.frames
        if ph.name == "to":
            ends = v[max(a - 1, 0)], v[b]
            over[a:b + 1] = np.maximum(0.0, np.maximum(v[a:b + 1] - max(ends), min(ends) - v[a:b + 1]))
    warn, fail = th("limbs", "leg_out_warn_deg"), th("limbs", "leg_out_fail_deg")
    w, wi = argworst(over)
    status = FAIL if w > fail else WARN if w > warn else PASS
    return check(status, threshold={"warn_deg": warn, "fail_deg": fail}, values=over, worst_value=w, worst_frame=wi,
                 fail_mask=over > fail if status == FAIL else None, warn_mask=over > warn if status == WARN else None, unit="deg",
                 target=f"leg_out:{side}", priority="P3", residual=w - fail)


def shake(mo) -> dict:
    """geometry.shake (module docstring)."""
    d = np.diff(np.array([np.asarray(v, float) for v in mo.joints.values()]), axis=1) * mo.fps
    d = np.concatenate([d, d[:, :1]], axis=1)                    # the rep is a loop
    back = (d[:, 1:] * d[:, :-1] < 0) & (np.minimum(np.abs(d[:, 1:]), np.abs(d[:, :-1])) > th("limbs", "shake_speed_deg_s"))
    per = np.zeros(mo.n)
    per[1:] = back.mean(axis=0)
    per[0] = per[-1]
    share, wi = float(back.mean()) if back.size else 0.0, int(per.argmax())
    warn, fail = th("limbs", "shake_warn_share"), th("limbs", "shake_fail_share")
    status = FAIL if share > fail else WARN if share > warn else PASS
    count = back.sum(axis=1)
    worst = list(mo.joints)[int(count.argmax())]
    return check(status, threshold={"warn_share": warn, "fail_share": fail}, values=per, worst_value=share, worst_frame=wi,
                 fail_mask=per > fail if status == FAIL else None, warn_mask=per > warn if status == WARN else None, unit="share",
                 target=f"trajectory:{worst}", priority="P1", residual=share - fail,
                 detail={"worst_dof": worst, "its_turns": int(count.max())})


def posture(ctx) -> dict:
    """geometry.posture.<level> and posture.pelvis (module docstring); none for a motion that does not say what it is asked."""
    from titere_motion.gates import trunk
    mo = ctx.motion
    if not mo.targets:
        return {}
    out = {}

    def judge(name, v, lo, hi, kind):
        warn, fail = th("posture", f"{kind}_warn_deg"), th("posture", f"{kind}_fail_deg")
        over = np.maximum(np.maximum(v - hi, lo - v), 0.0)
        w, wi = argworst(over)
        status = FAIL if w > fail else WARN if w > warn else PASS
        out[f"posture.{name}"] = check(
            status, threshold={"asked_min": lo, "asked_max": hi, "warn_deg": warn, "fail_deg": fail}, values=v, worst_value=v[wi],
            worst_frame=wi, fail_mask=over > fail if status == FAIL else None, warn_mask=over > warn if status == WARN else None,
            unit="deg", target=f"trunk:posture.{name}", priority="P3", residual=w - fail, detail={"beyond_asked_deg": num(w)})

    for level in trunk.LEVELS:
        judge(f"{level}_flex", np.asarray(ctx.joint_deg(f"{level}_flex"), float), *trunk.asked(mo.targets, "flex", (level,)), "spine")
    lo, hi = trunk.asked_together(mo.targets, "flex")
    for tg in mo.targets.values():
        if "v" in tg.get("pelvis_tilt", {}) and "v" in tg.get("trunk_incl", {}):
            bent = tg["trunk_incl"]["v"] - tg["pelvis_tilt"]["v"]
            lo, hi = min(lo, bent), max(hi, bent)
    meas = ctx.measures()
    judge("pelvis", np.asarray(meas["trunk_incl"], float) - np.asarray(meas["pelvis_tilt"], float), lo, hi, "pelvis")
    return out
