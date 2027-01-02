"""How much a fast motion asks of the joints, where a peak torque alone does not say it (part of the dynamics gate, only for
a motion that carries ``dynamics``; thresholds in the table ``dynamics``, effort).

The capacity table holds isometric and slow isokinetic torques. They are still the limit of every joint (torque.<dof>),
but a muscle that shortens fast gives less: a jump of 0.8 m in the air passed every one of them, each joint near its
slow peak at 500 deg/s and more. So:

effort.power          the power the joints put into the body at once (the sum of active torque x speed of every joint
                      that shortens under load), per kg of body: WARN and FAIL by sex
effort.torque_speed   each active torque against the capacity at its own speed: the slow one's fail line (mean + 2 SD)
                      less what shortening takes off it, Hill's curve (1 - v) / (1 + v / k), v the share of
                      speed_zero_torque_deg_s. Lengthening under load takes nothing off. WARN only: the curve is ours and waits
                      for the physiotherapist
effort.axes.<dof>     the torques the capacity table has no study for (a hip pulled out to the side, the blades that bear
                      the arms, the trunk's bends and turns), against a bound of our own made from the axis of the same
                      region that has one (effort.axes): WARN over its mean, FAIL over mean + 2 SD. Without it a walk
                      with 130 kg in each hand was green: its effort went where no one looked"""

from __future__ import annotations

import numpy as np

from titere_motion import tables
from titere_motion.gates.common import FAIL, PASS, WARN, argworst, check, num
from titere_motion.gates.dynamic import shift, th


def at_speed(deg_s, zero: float, k: float):
    """Share of the slow torque left at a shortening speed (deg/s; 1 at rest and while lengthening)."""
    v = np.clip(np.asarray(deg_s, float) / zero, 0.0, 1.0)
    return (1.0 - v) / (1.0 + v / k)


def axes(model, sex: str) -> list:
    """[(dof, its joint names, directions judged, entry of the capacity table, times)] of effort.axes."""
    table, entries = tables.load("dynamics")["effort"]["axes"], tables.load("joint_torque_capacity")["entries"]
    out = []
    for key, e in table.items():
        dof = key.rstrip("+")
        names = [f"{dof}.{s}" for s in "LR"] if f"{dof}.L" in model.dadr else [dof]
        out.append((key, names, (1,) if key.endswith("+") else (1, -1), entries[e["as"]], float(e["times"])))
    return out


def axis_checks(ctx, res: dict) -> dict:
    from titere_motion.gates import common
    from titere_motion.gates.dynamics import capacity
    model, mo, n, sex = ctx.model, ctx.motion, ctx.motion.n, ctx.model.profile.sex
    spine = np.asarray(mo.joints["lumbar_flex"]) + np.asarray(mo.joints["thoracic_flex"])
    sds, out = common.th("dynamics", "torque_fail_sd"), {}
    for key, names, signs, e, times in axes(model, sex):
        mean, sd = np.array([capacity(e, sex, x if "posture" in e else None) for x in spine]).T * times
        fail = mean + sds * sd
        per = {nm: np.max([s * res["active"][:, model.dadr[nm]] for s in signs], axis=0) for nm in names}
        worst = max(names, key=lambda nm: float((per[nm] / fail).max()))
        tq = np.max(list(per.values()), axis=0)
        w, wi = argworst(per[worst] / fail)
        failm = tq > fail
        warnm = (tq > mean) & ~failm
        status = FAIL if failm.any() else WARN if warnm.any() else PASS
        out[f"axes.{key}"] = check(
            status, threshold={"warn_above_Nm": float(mean.min()), "fail_above_Nm": float(fail.min()), "as": e["action"], "times": times,
                               "sex": sex}, values=tq, worst_value=tq[wi], worst_frame=wi, fail_mask=failm if status == FAIL else None,
            warn_mask=warnm if warnm.any() else None, unit="N m", target=f"effort:axes.{worst}", priority="P2",
            residual=float(tq[wi] - fail[wi]), detail={"dof": worst, "share_of_fail": num(w)})
    return out


def checks(ctx, res: dict) -> dict:
    from titere_motion.gates.dynamics import capacity
    from titere_motion.physics.dynamics import finite_differences
    model, mo, n = ctx.model, ctx.motion, ctx.motion.n
    vel, _ = finite_differences(model.mj, ctx.qpos, 1.0 / mo.fps, shift(mo))
    sex = model.profile.sex
    dofs = np.array([model.dadr[name] for name in model.dof_names])
    power = np.maximum(res["active"][:, dofs] * vel[:, dofs], 0.0).sum(axis=1) / model.body_mass
    lim = tables.load("dynamics")["effort"]["power_per_kg"][sex]
    w, wi = argworst(power)
    status = FAIL if w > lim["fail"] else WARN if w > lim["warn"] else PASS
    out = {"power": check(status, threshold={"warn_W_per_kg": lim["warn"], "fail_W_per_kg": lim["fail"], "sex": sex}, values=power,
                          worst_value=w, worst_frame=wi, fail_mask=power > lim["fail"] if status == FAIL else None,
                          warn_mask=power > lim["warn"] if status == WARN else None, unit="W/kg",
                          target="effort:power", priority="P2", residual=w - lim["fail"])}
    cap, sd2 = tables.load("joint_torque_capacity"), 2.0
    zero, k = th("effort", "speed_zero_torque_deg_s"), th("effort", "hill_k")
    spine = np.asarray(mo.joints["lumbar_flex"]) + np.asarray(mo.joints["thoracic_flex"])
    share, which = np.zeros(n), [None] * n
    for key, e in cap["entries"].items():
        for name in [f"{e['dof']}.{s}" for s in "LR"] if f"{e['dof']}.L" in model.dadr else [e["dof"]]:
            a = model.dadr[name]
            torque, speed = e["direction"] * res["active"][:, a], np.degrees(e["direction"] * vel[:, a])
            for i in range(n):
                mean, sd = capacity(e, sex, spine[i] if "posture" in e else None)
                x = max(torque[i], 0.0) / max((mean + sd2 * sd) * float(at_speed(speed[i], zero, k)), 1e-6)
                if x > share[i]:
                    share[i], which[i] = x, (name, e["action"], torque[i], speed[i])
    w, wi = argworst(share)
    over = share > 1.0
    name, action, torque, speed = which[wi] or ("", "", 0.0, 0.0)
    out["torque_speed"] = check(WARN if over.any() else PASS, threshold={"share_max": 1.0, "speed_zero_torque_deg_s": zero, "hill_k": k},
                                values=share, worst_value=w, worst_frame=wi, warn_mask=over if over.any() else None,
                                unit="share", target="effort:torque_speed", priority="P4",
                                detail={"dof": name, "action": action, "torque_Nm": num(torque), "speed_deg_s": num(speed)})
    return {**out, **axis_checks(ctx, res)}
