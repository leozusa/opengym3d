"""Dynamics gate: gravity, declared loads and contacts must explain the motion.

residual_force    support forces inside the friction pyramids must balance the motion
residual_moment   (inverse dynamics with gravity and the props' loads); what they cannot
                  supply at the pelvis is the residual. Peak residual force <= 5 % of the
                  peak net external force (N) and residual moment <= 1 % of (CoM height x
                  that force) (N m) on every frame, with the body's CoM height above the
                  floor on that frame (Hicks et al. 2015), each
                  its own check with its own frames and excess. A failure means no contact
                  distribution exists: the motion is INFEASIBLE on those frames.
prop_equilibrium.<prop>.force, .moment
                  on every frame a movable prop needs the wrench m (a - g), no moment about
                  its centre: from its contacts (grips, load-bearing contacts) while the body
                  holds it, else from the floor under it (its lowest points within the
                  contact band [-1.0, +1.5] cm). Residual force and moment within the same
                  fractions of the prop's peak required force (and of CoM height x that
                  force). A prop resting on nothing it touches (floating, released in the
                  air, held by a contact that does not reach it) fails here.
pull.<band>.tension
                  a held band is stretched: a line of it (each hand's strand on its own) slack on
                  every frame loads nothing and is FAIL; slack on some frames is WARN there
guide.<bar>.force the push of a guided bar's rail, found with the support forces, over the vertical force
                  of those supports (the feet of a standing lift) on every frame: at most
                  guide_reaction_max_fraction, what the balance gate counts on (FAIL)
end_stops         no DOF past its model end stop by more than the anatomical tolerance:
                  inverse dynamics with constraints off would silently drop the stop's force
torque.<dof><+->  active joint torque (net torque minus what an end stop carries) against
                  joint_torque_capacity for the profile's sex: above the mean is WARN,
                  above mean + 2 SD is FAIL. DOFs without a verified entry are reported
                  in `not_judged`, never passed silently. Where an arm rests on a pad or on the thigh, its
                  support is given the forces that spare that arm's joints (physics.arm_rest): their torques are
                  then a lower bound, marked lower_bound in the check's detail and listed in
                  `lower_bound_torques`; a PASS there says the least the muscles may do, not what they do
"""

from __future__ import annotations

import numpy as np

from titere_motion import tables
from titere_motion.gates import dynamic, fast_effort, flight, machines
from titere_motion.gates import supports as supports_gate
from titere_motion.gates.common import FAIL, PASS, WARN, argworst, check, gate, num, series, th
from titere_motion.model import arm_supports, equipment
from titere_motion.physics import arm_rest, dynamics


def capacity(entry: dict, sex: str, posture_deg: float | None = None) -> tuple[float, float]:
    """(mean, sd) of an entry; posture-dependent entries are interpolated and clamped."""
    e = entry[sex]
    if "at" not in e:
        return float(e["mean"]), float(e["sd"])
    pts = sorted(e["at"])
    xs = [p[0] for p in pts]
    x = float(np.clip(posture_deg if posture_deg is not None else xs[0], xs[0], xs[-1]))
    return float(np.interp(x, xs, [p[1] for p in pts])), float(np.interp(x, xs, [p[2] for p in pts]))


def inverse(ctx) -> dict:
    """Inverse dynamics of the motion (physics.dynamics.run with the gate's thresholds), once per
    context: ``tau`` is the net joint torque per frame, ``active`` what is left after the end stops."""
    res = getattr(ctx, "dynamics", None)
    if res is None:
        res = ctx.dynamics = dynamics.run(ctx, th("dynamics", "friction_mu"), th("dynamics", "end_stop_band_deg"),
                                          th("dynamics", "end_stop_capacity_Nm"))
    return res


def pad_forces(ctx) -> list:
    """Per frame [(point, force on the body)] of the pads its arms rest on, each pose held still, once per
    context: what the static balance counts as outside forces."""
    out = getattr(ctx, "still_pad_forces", None)
    if out is None:
        res = dynamics.run(ctx, th("dynamics", "friction_mu"), th("dynamics", "end_stop_band_deg"),
                           th("dynamics", "end_stop_capacity_Nm"), still=True)
        out = ctx.still_pad_forces = res.get("pad_forces") or [[] for _ in range(ctx.motion.n)]
    return out


def pull_check(ctx, name: str) -> dict:
    """Tension (N) of a held band per frame, its slackest line's. A band pulls nothing until it is longer
    than its rest length: the motion would be judged, and look right, without its load."""
    lines = [ctx.held_pull(name, i) for i in range(ctx.motion.n)]
    t = np.array([x["tension"] for x in lines])
    length = [float(np.linalg.norm(q.anchor - q.attach)) for x in lines for q in x["pulls"]]
    slack = t <= 0.0
    never = slack.all(axis=0)
    least = t.min(axis=1)
    w, wi = argworst(least, larger_is_worse=False)
    fail = never.any()
    mask = slack.any(axis=1)
    return check(FAIL if fail else WARN if mask.any() else PASS, threshold={"tension_above_N": 0.0}, values=least,
                 worst_value=w, worst_frame=wi, fail_mask=mask & fail, warn_mask=mask & ~fail, unit="N",
                 target=f"pull:{name}.tension", priority="P2", residual=0.0,
                 detail={"peak_tension_N": [num(x) for x in t.max(axis=0)], "slack_frames": int(mask.sum()),
                         "longest_m": num(max(length)), "rest_length_m": num(ctx.model.props[name].data["pull"]["rest_m"])})


def guide_check(ctx, res: dict, name: str) -> dict:
    """The rail's reaction (N, res loads guide_N) as a fraction of the vertical force on the supports. A
    frame that hardly presses on them (under 1 % of the weight) is judged against that 1 %."""
    model = ctx.model
    push = np.array([abs(f.get(name, {}).get("guide_N", 0.0)) for f in res["loads"]])
    least = 0.01 * equipment.G * (model.body_mass + model.props[name].mass_kg)
    share = push / np.maximum(res["support_vertical"], least)
    most = equipment.threshold("guide_reaction_max_fraction")
    bad = share > most
    w, wi = argworst(share)
    return check(FAIL if bad.any() else PASS, threshold={"max_fraction": most}, values=share, worst_value=w, worst_frame=wi,
                 fail_mask=bad, unit="ratio", target=f"guide:{name}.force", priority="P2",
                 residual=None if w is None else w - most, detail={"peak_N": num(push.max()) if len(push) else None})


def run(ctx) -> dict:
    model, mo, n = ctx.model, ctx.motion, ctx.motion.n
    sex = model.profile.sex
    res = inverse(ctx)
    checks = {}

    fext = float(res["required_force"].max()) if n else 0.0
    h = np.asarray(ctx.com[:, 2], float)            # body CoM height above the floor, per frame
    ffrac, mfrac = th("dynamics", "residual_force_fraction"), th("dynamics", "residual_moment_fraction")
    flim = np.full(n, ffrac * fext)
    mlim = mfrac * h * fext
    rf, rm = res["residual_force"], res["residual_moment"]
    detail = {"peak_residual_force_N": num(rf.max()), "peak_residual_moment_Nm": num(rm.max()),
              "rms_residual_force_N": num(np.sqrt(np.mean(rf ** 2))),
              "rms_residual_moment_Nm": num(np.sqrt(np.mean(rm ** 2)))}
    for key, vals, lim, unit in (("residual_force", rf, flim, "N"), ("residual_moment", rm, mlim, "N m")):
        bad = vals > lim
        # worst frame: the largest excess over that frame's limit (the limits differ per frame)
        _, wi = argworst(vals - lim)
        w = None if wi is None else float(vals[wi])
        thr = {"force_limit_N": float(flim[0]) if n else 0.0,
               "moment_limit_Nm": float(mlim[wi]) if wi is not None else 0.0,
               "moment_limit_min_Nm": float(mlim.min()) if n else 0.0,
               "peak_external_force_N": fext, "com_height_m": float(h[wi]) if wi is not None else None,
               "force_fraction": ffrac, "moment_fraction": mfrac}
        extra = {"moment_limit_per_frame_Nm": series(mlim)} if key == "residual_moment" else {}
        checks[key] = check(FAIL if bad.any() else PASS, threshold=thr, values=vals, worst_value=w,
                            worst_frame=wi, fail_mask=bad, unit=unit,
                            target=f"physics:contact_equilibrium.{key.split('_')[1]}", priority="P2",
                            residual=None if wi is None else float(vals[wi] - lim[wi]),
                            detail={**detail, **extra, "frames": int(bad.sum())})
    hs = model.standing_com_height

    if mo.dynamics:
        checks.update({f"ground.{k}": v for k, v in dynamic.ground(ctx).items()})
        checks.update(flight.checks(ctx))
        checks.update({f"effort.{k}": v for k, v in fast_effort.checks(ctx, res).items()})
    for pname in sorted(res["prop_residual_force"]):
        req = res["prop_required_force"][pname]
        support = res["prop_support"][pname]
        counts = {f"{k}_frames": sum(1 for s in support if s == v)
                  for k, v in (("held", "body"), ("floor", "floor"), ("unsupported", "none"))}
        pext = float(np.nanmax(req))
        thr = {"force_limit_N": ffrac * pext, "moment_limit_Nm": mfrac * hs * pext, "peak_required_force_N": pext,
               "force_fraction": ffrac, "moment_fraction": mfrac, "com_height_m": hs}
        for part, unit, lim in (("force", "N", thr["force_limit_N"]), ("moment", "N m", thr["moment_limit_Nm"])):
            vals = res[f"prop_residual_{part}"][pname]
            judged = ~np.isnan(vals)
            bad = judged & (np.nan_to_num(vals) > lim)
            w, wi = argworst(np.where(judged, vals, -np.inf))
            checks[f"prop_equilibrium.{pname}.{part}"] = check(
                FAIL if bad.any() else PASS, threshold=thr, values=vals, worst_value=w, worst_frame=wi,
                fail_mask=bad, unit=unit, target=f"physics:prop_equilibrium.{pname}.{part}", priority="P2",
                residual=None if w is None else w - lim, detail=dict(counts))

    if "holds" in res:
        checks.update(supports_gate.force_checks(ctx, res))
    checks.update({f"machine.{n_}.force": machines.force(ctx, res, n_) for n_ in machines.names(ctx)})
    held = machines.hands(ctx, res) if machines.names(ctx) else None
    if held is not None:
        checks["machine.hands"] = held
    for pname, prop in sorted(model.props.items()):
        if prop.data.get("pull", {}).get("kind") == "band":
            checks[f"pull.{pname}.tension"] = pull_check(ctx, pname)
        if "guide" in prop.data:
            checks[f"guide.{pname}.force"] = guide_check(ctx, res, pname)

    tol = tables.load("anatomical_limits")["tolerance_deg"]
    past = np.zeros(n)
    which = [None] * n
    low = model.low_stops(lambda name: np.degrees(ctx.qpos[:, model.qadr[name]]))
    for name in model.dof_names:
        lo, hi = low[name], model.range_deg[name][1]
        v = np.degrees(ctx.qpos[:, model.qadr[name]])
        ex = np.maximum(lo - v, v - hi)
        for i in range(n):
            if ex[i] > past[i]:
                past[i], which[i] = ex[i], name
    bad = past > tol
    w, wi = argworst(past)
    stops_used = sorted({model.dof_names[j] for j in range(len(model.dof_names))
                         if np.any(res["stop"][:, model.dadr[model.dof_names[j]]] != 0)})
    checks["end_stops"] = check(FAIL if bad.any() else PASS, threshold={"tolerance_deg": tol}, values=past,
                                worst_value=w, worst_frame=wi, fail_mask=bad, unit="deg",
                                target=f"rom:{which[wi] if wi is not None and bad.any() else ''}", priority="P1",
                                residual=None if w is None else w - tol,
                                detail={"dofs_carried_by_a_stop": stops_used})

    cap = tables.load("joint_torque_capacity")
    fail_sd = th("dynamics", "torque_fail_sd")
    spared = arm_rest.spared(model, sorted({c.site for c in mo.contacts if arm_supports.rests(c, mo.contacts)}))
    spine = np.asarray(mo.joints["lumbar_flex"]) + np.asarray(mo.joints["thoracic_flex"])
    for key, e in cap["entries"].items():
        dof, sgn = e["dof"], e["direction"]
        names = [f"{dof}.{s}" for s in ("L", "R")] if f"{dof}.L" in model.dadr else [dof]
        for nm in names:
            tq = sgn * res["active"][:, model.dadr[nm]]
            mean = np.zeros(n)
            sd = np.zeros(n)
            for i in range(n):
                mean[i], sd[i] = capacity(e, sex, spine[i] if "posture" in e else None)
            failm = tq > mean + fail_sd * sd
            warnm = (tq > mean) & ~failm
            ratio = tq / mean
            w, wi = argworst(ratio)
            label = f"torque.{nm}{'+' if sgn > 0 else '-'}"
            checks[label] = check(
                FAIL if failm.any() else WARN if warnm.any() else PASS,
                threshold={"warn_above_Nm": float(mean.min()) if "posture" in e else float(mean[0]),
                           "fail_above_Nm": float((mean + fail_sd * sd).min()) if "posture" in e
                           else float(mean[0] + fail_sd * sd[0]),
                           "action": e["action"], "sex": sex, "source": e["source"]},
                values=tq, worst_value=None if wi is None else tq[wi], worst_frame=wi, fail_mask=failm,
                warn_mask=warnm, unit="N m", target=f"torque:{nm}:{e['action']}", priority="P2",
                residual=None if wi is None else tq[wi] - (mean[wi] + fail_sd * sd[wi]),
                detail={"peak_ratio_to_mean": num(w), **({"lower_bound": True} if nm in spared else {})})
    not_judged = {}
    for d in cap["not_judged"]["dofs"]:
        positive_only = d.endswith("+")       # e.g. lumbar_flex+: only the flexion direction
        base = d[:-1] if positive_only else d
        for nm in ([f"{base}.{s}" for s in ("L", "R")] if f"{base}.L" in model.dadr else [base]):
            a = res["active"][:, model.dadr[nm]]
            peak = np.maximum(a, 0.0).max() if positive_only else np.abs(a).max()
            not_judged[nm + ("+" if positive_only else "")] = num(peak)
    out = gate(checks)
    out["not_judged_peak_abs_torque_Nm"] = dict(sorted(not_judged.items()))
    if spared:
        out["lower_bound_torques"] = {
            "dofs": sorted(spared),
            "why": "the arm rests on a support, which is given the forces that spare these joints (physics.arm_rest): "
                   "their torques are the least the lifter's muscles may do, not what they do"}
    return out
