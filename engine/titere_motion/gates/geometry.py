"""Geometry gate: bone lengths, flips and jumps, bilateral symmetry, loop closure.

bone_length           joint-centre distances along each chain stay within 0.5 % of the
                      model's rest lengths (catches a retarget or a solver that stretches)
joint_speed           no DOF moves faster than the speed cap between frames (a flip or wrap)
joint_acceleration    no DOF's second difference over the frames exceeds the acceleration
                      cap (a one-frame pop below the speed cap, a phase starting or stopping
                      at speed in one frame)
root_speed/root_turn  the pelvis does not jump or spin between frames
root_acceleration     the second difference of the pelvis position, and of its orientation
root_angular_acc...   (world-frame rotation vectors between consecutive frames), stay under
                      their caps: a pelvis popping for one frame or thrashing with the feet
                      locked, which the speed caps let through
prop_acceleration     the second difference of the centre of every movable prop (the end of a lever's arm) stays under
                      its cap: a held load jerked where a constraint starts binding mid-phase
arm_path.<side>       between two keyposes the upper arm goes the way there: seen from the thorax, its
                      path is at most 8 % longer than the direct arc from one to the other (WARN, arcs
                      of 20 deg and more): an elbow that swings out sideways while the hand is pulled back
                      passes every other check
arm_out.<side>        an arm the spec gives a shoulder flexion and neither its elevation nor its plane stays
                      near the sagittal plane of the trunk: over 45 deg out of it WARNs, over 55 FAILs (P3). Judged on
                      every frame when no keypose says more of it, else on the frames of each keypose that gives the
                      flexion alone and of the movements between two that do: a fly whose top asked only for its flexion
                      was green with the arms at the sides
arm_unasked.<side>    a keypose that bends or straightens an arm with a free load in its hand and says nothing of its
                      shoulder or its forearm: the load near the vertical through the shoulder, as the angle a straight arm
                      would have to hold it there, over 45 deg WARNs and over 55 FAILs (P3, arm_out's limits). A press whose top
                      asked for the elbow alone ended with the arms out in a cross, where its bottom had them, and was green
twist.<measure>       the lumbar and thoracic spine, each and together, and the neck bent to a side or
                      turned beyond what the spec asks (gates/trunk.py): WARN, and FAIL further on
symmetry              for motions declared symmetric, |left - right| <= 5 deg per DOF
loop_closure          first and last frame agree: joints <= 1 deg; root and props <= 5 mm
"""

from __future__ import annotations

import numpy as np

from titere_motion import grip, skeleton
from titere_motion.gates import dynamic, machines, trunk
from titere_motion.gates.common import FAIL, PASS, WARN, argworst, check, gate, th

CHAINS = [("pelvis", "lumbar"), ("lumbar", "thorax"), ("thorax", "head")] + [
    (a + s, b + s) for s in (".L", ".R") for a, b in (
        ("humerus", "ulna"), ("ulna", "hand"), ("femur", "tibia"), ("tibia", "talus"), ("calcaneus", "toes"))]


def joint_centre(model, xpos: np.ndarray, xmat: np.ndarray, segment: str) -> np.ndarray:
    """(n, 3) world position of the point a segment's first joint turns about, per frame: the
    body origin plus the joint's offset in the body frame (zero unless a calibrated table moves a
    spine joint's pivot, ``model.mjcf.central_pivot_offset``)."""
    m = model.mj
    b = model.segments[segment]
    p = xpos[:, b]
    adr = int(m.body_jntadr[b])
    if adr < 0 or not np.any(m.jnt_pos[adr]):
        return p
    return p + xmat[:, b].reshape(-1, 3, 3) @ m.jnt_pos[adr]


def bone_length_check(lengths: np.ndarray, rest: np.ndarray, names: list) -> dict:
    """lengths (n, k) of k joint-centre distances against their rest values (k,)."""
    lim = th("geometry", "bone_length_drift_max")
    drift = np.abs(lengths / rest[None, :] - 1.0)
    per_frame = drift.max(axis=1)
    fail = per_frame > lim
    w, wi = argworst(per_frame)
    worst_bone = names[int(np.argmax(drift[wi]))] if wi is not None else None
    return check(FAIL if fail.any() else PASS, threshold={"drift_max": lim}, values=per_frame, worst_value=w,
                 worst_frame=wi, fail_mask=fail, unit="fraction", target=f"bone_length:{worst_bone}",
                 priority="P1", residual=None if w is None else w - lim, detail={"worst_bone": worst_bone})


def acceleration_check(joints: dict, fps: float, amax: float | None = None) -> dict:
    """Largest |second difference| x fps^2 of any DOF on each frame (0 on the first and last)."""
    amax = th("geometry", "joint_acceleration_max_deg_s2") if amax is None else amax
    acc = {k: np.abs(np.diff(np.asarray(v, float), 2)) * fps ** 2 for k, v in joints.items()}
    n = len(next(iter(joints.values())))
    per = np.zeros(n)
    if n > 2:
        per[1:-1] = np.max(np.stack(list(acc.values())), axis=0)
    fail = per > amax
    w, wi = argworst(per)
    dof = max(acc, key=lambda k: acc[k].max() if acc[k].size else 0.0)
    return check(FAIL if fail.any() else PASS, threshold={"max_deg_s2": amax}, values=per, worst_value=w,
                 worst_frame=wi, fail_mask=fail, unit="deg/s^2", target=f"trajectory:{dof}", priority="P1",
                 residual=None if w is None else w - amax, detail={"fastest_dof": dof})


def arm_path_check(ctx, side: str) -> dict:
    """The upper arm's path on every movement between keyposes, against the direct arc between its ends."""
    n = ctx.motion.n
    most, least = th("geometry", "arm_path_extra_max_fraction"), th("geometry", "arm_path_arc_min_deg")
    T = ctx.xmat[:, ctx.model.segments["thorax"]].reshape(-1, 3, 3)
    d = ctx.xpos[:, ctx.model.segments[f"ulna.{side}"]] - ctx.xpos[:, ctx.model.segments[f"humerus.{side}"]]
    d = np.einsum("nji,nj->ni", T, d)
    d /= np.linalg.norm(d, axis=1, keepdims=True)

    def angle(u, v):
        return np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v), axis=-1), np.sum(u * v, axis=-1)))

    extra, long = np.full(n, np.nan), np.zeros(n, bool)
    for ph in ctx.motion.phases:
        a, b = ph.frames
        a = max(a - 1, 0)
        if ph.name != "to" or angle(d[a], d[b]) < least:
            continue
        arc = angle(d[a], d[b])
        extra[a:b + 1] = np.sum(angle(d[a:b], d[a + 1:b + 1])) / arc - 1.0
        long[a:b + 1] = extra[b] > most
    w, wi = argworst(np.where(np.isnan(extra), -np.inf, extra))
    return check(WARN if long.any() else PASS, threshold={"extra_max_fraction": most, "arc_min_deg": least}, values=extra,
                 worst_value=w, worst_frame=wi, warn_mask=long, unit="fraction", target=f"arm_path:{side}", priority="P4",
                 detail={"per_frame_is": "how much longer than the direct arc the path of the movement the frame is in is"})


def arms_by_flexion(mo) -> dict:
    """side -> (n,) the frames on which the spec names an arm's flexion and nothing else of where it goes."""
    out = {}
    frames = mo.keypose_frames()
    for s in ("L", "R"):
        on = np.zeros(mo.n, bool)
        for kp, idx in frames.items():
            on[idx] |= s in skeleton.flexed_between(mo.targets, kp, kp)
        for k, ph in enumerate(mo.phases):
            if ph.name == "to" and s in skeleton.flexed_between(mo.targets, mo.phases[k - 1].keypose, ph.keypose):
                on[ph.frames[0]:ph.frames[1] + 1] = True
        if on.any():
            out[s] = on
    return out


def arm_out_check(ctx, side: str, on) -> dict:
    """How far the upper arm goes out of the sagittal plane of the trunk on the frames ``on``, where the spec names only
    its flexion."""
    warn, fail = th("geometry", "arm_out_warn_deg"), th("geometry", "arm_out_fail_deg")
    d = ctx.xpos[:, ctx.model.segments[f"ulna.{side}"]] - ctx.xpos[:, ctx.model.segments[f"humerus.{side}"]]
    across = ctx.xmat[:, ctx.model.segments["thorax"]].reshape(-1, 3, 3)[:, :, 0]
    out = np.degrees(np.arcsin(np.clip(np.abs(np.sum(d * across, axis=1)) / np.linalg.norm(d, axis=1), 0.0, 1.0)))
    out = np.where(on, out, np.nan)
    w, wi = argworst(np.where(on, out, -np.inf))
    status = FAIL if w > fail else WARN if w > warn else PASS
    return check(status, threshold={"warn_deg": warn, "fail_deg": fail}, values=out, worst_value=w, worst_frame=wi,
                 fail_mask=out > fail if status == FAIL else None, warn_mask=out > warn if status == WARN else None,
                 unit="deg", target=f"arm_out:{side}", priority="P3", residual=w - fail)


FREE_LOADS = ("barbell", "dumbbell", "kettlebell", "plate")
# targets that say where an arm or its hand is; the plane of an elevation nobody gives, or a rotation, does not
PLACE_ARM = ("shoulder_flex", "shoulder_ext", "shoulder_abd", "forearm_incl", "prop.", "palm_", "elbow_height", "elbow_lateral",
             "elbow_forward")


def unasked_arms(mo, model) -> dict:
    """side -> (n,) the frames of the keyposes whose targets bend or straighten an arm that holds a free load and say
    nothing of where its shoulder or its forearm goes: it stays wherever the keypose before had it."""
    out = {}
    for s in ("L", "R"):
        # an arm that lies on a pad or a thigh is where that is
        if any(model.site_segment(c.site) in (f"humerus.{s}", f"ulna.{s}", f"radius.{s}") or c.site == f"palm_center.{s}" and
               (c.prop is None or model.props[c.prop].kind not in FREE_LOADS) for c in mo.contacts) or \
                not any(c.site == f"palm_center.{s}" for c in mo.contacts):
            continue
        on = np.zeros(mo.n, bool)
        for kp, idx in mo.keypose_frames().items():
            names = {skeleton.measure_of(t) or t for t in mo.targets.get(kp, {}) if t[-2:] not in (".L", ".R") or t[-1] == s}
            placed = any(n.startswith(PLACE_ARM) for n in names)
            on[idx] |= "elbow_flex" in names and not placed
        if on.any():
            out[s] = on
    return out


def arm_unasked_check(ctx, side: str, on) -> dict:
    """arm_unasked.<side>: how far from the vertical through its shoulder a free load is, as the angle of a straight arm that
    would hold it there, on the frames ``on`` (unasked_arms); by the limits of arm_out."""
    warn, fail = th("geometry", "arm_out_warn_deg"), th("geometry", "arm_out_fail_deg")
    at = {k: ctx.xpos[:, ctx.model.segments[f"{k}.{side}"]] for k in ("humerus", "ulna")}
    palm = ctx.site(f"palm_center.{side}")
    reach = np.linalg.norm(at["ulna"] - at["humerus"], axis=1) + np.linalg.norm(palm - at["ulna"], axis=1)
    off = np.degrees(np.arcsin(np.clip(np.linalg.norm((palm - at["humerus"])[:, :2], axis=1) / reach, 0.0, 1.0)))
    off = np.where(on, off, np.nan)
    w, wi = argworst(np.where(on, off, -np.inf))
    status = FAIL if w > fail else WARN if w > warn else PASS
    return check(status, threshold={"warn_deg": warn, "fail_deg": fail}, values=off, worst_value=w, worst_frame=wi,
                 fail_mask=off > fail if status == FAIL else None, warn_mask=off > warn if status == WARN else None,
                 unit="deg", target=f"arm_unasked:{side}", priority="P3", residual=w - fail,
                 detail={"say": "the keypose asks the elbow and not the shoulder: name shoulder_flex, or shoulder_abd and shoulder_plane"})


def root_turns(quat) -> np.ndarray:
    """(n - 1, 3) world-frame rotation vectors (rad) from each frame's root orientation to the
    next: the convention of the solver's root rows (one implementation, solver.geometry)."""
    from titere_motion.solver.geometry import turns
    q = np.asarray(quat, float)
    return turns(q[:-1], q[1:])


def _angle_between_quats(q1, q2) -> float:
    dot = abs(float(np.dot(q1, q2)))
    return float(np.degrees(2.0 * np.arccos(min(1.0, dot))))


def run(ctx) -> dict:
    mo, model, n = ctx.motion, ctx.model, ctx.motion.n
    checks, na = {}, []

    # bone lengths from joint centres: where each body's first joint turns (its origin, unless a
    # calibrated table moves a spine joint's pivot off it)
    names = [f"{a}-{b}" for a, b in CHAINS]
    rest_d = model.forward(model.rest_qpos())
    rest_xpos = rest_d.xpos.copy()
    rest_xmat = rest_d.xmat.copy()
    rest = np.array([np.linalg.norm(joint_centre(model, rest_xpos[None], rest_xmat[None], b)[0]
                                    - joint_centre(model, rest_xpos[None], rest_xmat[None], a)[0])
                     for a, b in CHAINS])
    lengths = np.stack([np.linalg.norm(joint_centre(model, ctx.xpos, ctx.xmat, b)
                                       - joint_centre(model, ctx.xpos, ctx.xmat, a), axis=1) for a, b in CHAINS],
                       axis=1)
    checks["bone_length"] = bone_length_check(lengths, rest, names)

    def most(key):
        return dynamic.cap(mo, key)

    vmax = most("joint_speed_max_deg_s")
    if n > 1:
        speeds = {k: np.abs(np.diff(np.asarray(v, float))) * mo.fps for k, v in mo.joints.items()}
        per = np.max(np.stack(list(speeds.values())), axis=0)
        per = np.concatenate([[0.0], per])
        fail = per > vmax
        w, wi = argworst(per)
        dof = max(speeds, key=lambda k: speeds[k].max())
        checks["joint_speed"] = check(FAIL if fail.any() else PASS, threshold={"max_deg_s": vmax}, values=per,
                                      worst_value=w, worst_frame=wi, fail_mask=fail, unit="deg/s",
                                      target=f"trajectory:{dof}", priority="P1",
                                      residual=None if w is None else w - vmax, detail={"fastest_dof": dof})
        checks["joint_acceleration"] = acceleration_check(mo.joints, mo.fps, most("joint_acceleration_max_deg_s2"))
        checks.update({f"arm_path.{s}": arm_path_check(ctx, s) for s in ("L", "R")})
        checks.update({f"arm_out.{s}": arm_out_check(ctx, s, on) for s, on in arms_by_flexion(mo).items()})
        checks.update({f"arm_unasked.{s}": arm_unasked_check(ctx, s, on) for s, on in unasked_arms(mo, model).items()})
        if mo.dynamics:
            checks.update({f"leg_out.{s}": dynamic.leg_out(ctx, s) for s in ("L", "R")})
            checks["shake"] = dynamic.shake(mo)
            checks.update(dynamic.posture(ctx))
        rv = np.concatenate([[0.0], np.linalg.norm(np.diff(mo.root_pos, axis=0), axis=1) * mo.fps])
        rmax = most("root_speed_max_m_s")
        w, wi = argworst(rv)
        checks["root_speed"] = check(FAIL if (rv > rmax).any() else PASS, threshold={"max_m_s": rmax}, values=rv,
                                     worst_value=w, worst_frame=wi, fail_mask=rv > rmax, unit="m/s",
                                     target="trajectory:root", priority="P1", residual=None if w is None else w - rmax)
        turn = np.concatenate([[0.0], [_angle_between_quats(mo.root_quat[i], mo.root_quat[i + 1]) * mo.fps
                                       for i in range(n - 1)]])
        tmax = most("root_turn_max_deg_s")
        w, wi = argworst(turn)
        checks["root_turn"] = check(FAIL if (turn > tmax).any() else PASS, threshold={"max_deg_s": tmax},
                                    values=turn, worst_value=w, worst_frame=wi, fail_mask=turn > tmax, unit="deg/s",
                                    target="trajectory:root", priority="P1", residual=None if w is None else w - tmax)
        ra = np.zeros(n)
        rw = np.zeros(n)
        if n > 2:
            ra[1:-1] = np.linalg.norm(np.diff(mo.root_pos, 2, axis=0), axis=1) * mo.fps ** 2
            rw[1:-1] = np.degrees(np.linalg.norm(np.diff(root_turns(mo.root_quat), axis=0), axis=1)) * mo.fps ** 2
        for key, vals, cap, unit, thr in (
                ("root_acceleration", ra, most("root_acceleration_max_m_s2"), "m/s^2", "max_m_s2"),
                ("root_angular_acceleration", rw, most("root_angular_acceleration_max_deg_s2"), "deg/s^2",
                 "max_deg_s2")):
            w, wi = argworst(vals)
            checks[key] = check(FAIL if (vals > cap).any() else PASS, threshold={thr: cap}, values=vals,
                                worst_value=w, worst_frame=wi, fail_mask=vals > cap, unit=unit,
                                target="trajectory:root", priority="P1", residual=None if w is None else w - cap)
        movable = sorted(k for k in mo.prop_poses if k in model.props and model.props[k].movable)
        if movable:
            # the centre of every movable prop: the largest second difference among them per frame
            acc = {k: np.zeros(n) for k in movable}
            if n > 2:
                for k in movable:
                    acc[k][1:-1] = np.linalg.norm(np.diff(machines.moving_point(ctx, k), 2, axis=0),
                                                  axis=1) * mo.fps ** 2
            per = np.max(np.stack([acc[k] for k in movable]), axis=0)
            pcap = most("prop_acceleration_max_m_s2")
            w, wi = argworst(per)
            worst = max(movable, key=lambda k: acc[k].max())
            checks["prop_acceleration"] = check(FAIL if (per > pcap).any() else PASS, threshold={"max_m_s2": pcap},
                                                values=per, worst_value=w, worst_frame=wi, fail_mask=per > pcap,
                                                unit="m/s^2", target=f"trajectory:prop.{worst}", priority="P1",
                                                residual=None if w is None else w - pcap, detail={"worst_prop": worst})
        else:
            na.append("prop_acceleration: no movable prop")
    else:
        na.append("joint_speed, joint_acceleration, root_speed, root_turn, root_acceleration, "
                  "root_angular_acceleration, prop_acceleration: a single frame")

    if mo.symmetric:
        smax = th("geometry", "symmetry_max_deg")
        own = grip.ARM_DOFS if mo.arms_differ else ()          # a mixed grip: each arm turned its own way
        diffs = {k[:-2]: np.abs(np.asarray(mo.joints[k]) - np.asarray(mo.joints[k[:-2] + ".R"]))
                 for k in mo.joints if k.endswith(".L") and k[:-2] not in own}
        per = np.max(np.stack(list(diffs.values())), axis=0)
        fail = per > smax
        w, wi = argworst(per)
        dof = max(diffs, key=lambda k: diffs[k].max())
        checks["symmetry"] = check(FAIL if fail.any() else PASS, threshold={"max_deg": smax}, values=per,
                                   worst_value=w, worst_frame=wi, fail_mask=fail, unit="deg",
                                   target=f"symmetry:{dof}", priority="P3",
                                   residual=None if w is None else w - smax, detail={
                                       "worst_dof": dof, **({"not_compared": list(own)} if own else {})})
    else:
        na.append("symmetry: the motion is not declared symmetric")

    amax, pmax = th("geometry", "loop_angle_max_deg"), th("geometry", "loop_position_max_m")
    dj = {k: abs(float(v[-1] - v[0])) for k, v in mo.joints.items()}
    worst_dof = max(dj, key=dj.get)
    dpos = {"root": float(np.linalg.norm(mo.root_pos[-1] - mo.root_pos[0] - dynamic.shift(mo)))}
    for k, (p, _) in mo.prop_poses.items():
        dpos[f"prop.{k}"] = float(np.linalg.norm(p[-1] - p[0] - (dynamic.shift(mo) if model.props[k].movable else 0.0)))
    dturn = _angle_between_quats(mo.root_quat[0], mo.root_quat[-1])
    worst_pos = max(dpos, key=dpos.get)
    ang_bad = max(dj[worst_dof], dturn) > amax
    pos_bad = dpos[worst_pos] > pmax
    if ang_bad:
        target, unit, resid = (f"loop:{worst_dof}" if dj[worst_dof] >= dturn else "loop:root_turn"), "deg", \
            max(dj[worst_dof], dturn) - amax
    else:
        target, unit, resid = f"loop:{worst_pos}", "m", dpos[worst_pos] - pmax
    checks["loop_closure"] = check(
        FAIL if (ang_bad or pos_bad) else PASS, threshold={"angle_max_deg": amax, "position_max_m": pmax},
        worst_value=resid + (amax if unit == "deg" else pmax), worst_frame=n - 1, unit=unit,
        target=target, priority="P3", residual=resid,
        detail={"worst_dof": worst_dof, "worst_dof_deg": round(dj[worst_dof], 6), "worst_position": worst_pos,
                "worst_position_m": round(dpos[worst_pos], 6), "root_turn_deg": round(dturn, 6)})
    checks.update(trunk.checks(ctx))
    checks.update(machines.steady(ctx))
    return gate(checks, na)
