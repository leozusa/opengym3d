"""Posture seeds of the equipment in titere_motion.model.equipment (run.seed and run.solve_keyposes).

    held props with their own frame    standing: the lower body and the trunk incline as run's standing
                                       seed, the arms by a least-squares fit of the first keypose's own
                                       arm targets with the hands where the prop puts them
    posture hanging, arm_support       the hands on a static bar: the same arm fit, the trunk's pitch
                                       with it, the hips and knees at the keypose's targets, the body
                                       placed so that the hands are on the bar and its centre of mass is
                                       under it (between the bars). Every keypose starts from its own
                                       fit: the arms carry the body from one to the next, and solved
                                       from the pose before the top of a pull-up stopped half way

Deterministic: fixed starts, the best fit wins, ties to the earliest.
"""

from __future__ import annotations

import numpy as np

from titere_motion import skeleton, tables
from titere_motion.model import equipment
from titere_motion.motion import compose
from titere_motion.solver import geometry, settings

SIDES = ("L", "R")
HOLD_POSTURES = ("hanging", "arm_support")
ARM_DOFS = ("scap_abduction", "scap_elevation", "gh_plane_of_elevation", "gh_elevation", "gh_axial_rot",
            "elbow_flex", "forearm_pro", "wrist_flex", "wrist_dev")
# starting arms (ARM_DOFS order): hanging, elbows bent in front, raised in front, at the chest, out to
# the side, overhead, a retracted shoulder, overhead and bent
STARTS = ((0.0, 0.0, 80.0, 8.0, -80.0, 10.0, 0.0, 0.0, 0.0),
          (0.0, 0.0, 80.0, 10.0, -80.0, 95.0, 40.0, 0.0, 0.0),
          (5.0, 0.0, 80.0, 55.0, -80.0, 15.0, 40.0, 0.0, 0.0),
          (0.0, 0.0, 60.0, 30.0, -50.0, 125.0, 0.0, 0.0, 0.0),
          (0.0, 0.0, 15.0, 55.0, -15.0, 15.0, 40.0, 0.0, 0.0),
          (0.0, 15.0, 60.0, 112.0, -70.0, 10.0, 60.0, 0.0, 0.0),
          (-15.0, 0.0, -50.0, 35.0, 40.0, 90.0, 0.0, 0.0, 0.0),
          (-10.0, 0.0, 30.0, 50.0, -60.0, 120.0, 60.0, 0.0, 0.0))
ARM_MEASURES = ("shoulder_rot", "shoulder_plane", "shoulder_flex", "shoulder_ext", "shoulder_abd", "elbow_flex",
                "forearm_pro", "wrist_flex", "wrist_ext", "wrist_ulnar_dev", "scap_retract", "scap_elev", "forearm_incl")


def both(**dofs) -> dict:
    return {f"{k}.{s}": v for k, v in dofs.items() for s in SIDES}


def applies(solver) -> bool:
    return bool(solver.holds) or any("hands" in solver.model.props[n].data for n in solver.model.props)


def reseeds(solver) -> bool:
    """Whether every keypose starts from a fit of its own."""
    return bool(solver.holds) and solver.p.posture in HOLD_POSTURES


def _mid(targets: dict, name: str, default: float) -> float:
    t = targets.get(name) or targets.get(f"{name}.L") or targets.get(f"{name}.R")
    if t is None:
        return default
    if t.v is not None:
        return float(t.v)
    return float(np.mean([x for x in (t.lo, t.hi) if x is not None]))


def seed(solver, targets: dict) -> np.ndarray | None:
    """Seed of a keypose, or None when the spec uses none of this equipment (or lies or sits: the
    arms are then left to those seeds)."""
    if not applies(solver):
        return None
    if solver.p.posture in HOLD_POSTURES:
        return _on_bars(solver, targets)
    if solver.p.posture not in (None, "standing"):
        return None
    model = solver.model
    knee, trunk = _mid(targets, "knee_flex", 0.0), _mid(targets, "trunk_incl", 0.0)
    knee = max(knee, 0.0)
    ankle = min(0.5 * knee, 30.0)
    hip = _mid(targets, "hip_flex", trunk + knee - ankle)
    j = {**compose.zero_joints(), **both(knee_flex=knee, ankle_dorsi=ankle, hip_flex=hip)}

    def place(jj, _x):
        pos, quat = compose.feet_anchor(model, jj)
        return model.qpos(pos, quat, jj)

    best = _fit(solver, targets, j, place)
    return place({**j, **best[0]}, None)


def _on_bars(solver, targets: dict) -> np.ndarray:
    model = solver.model
    c = next(iter(solver.active_holds()), solver.holds[0])
    centre = solver.p.static_poses[c.prop][0]
    knee, hip = _mid(targets, "knee_flex", 0.0), _mid(targets, "hip_flex", 0.0)
    j = {**compose.zero_joints(), **both(knee_flex=knee, hip_flex=hip, ankle_dorsi=-20.0)}
    lumbar = _mid(targets, "lumbar_flex", 0.0)
    j["lumbar_flex"] = lumbar

    def place(jj, x):
        q = model.qpos(np.zeros(3), compose.axis_angle_quat((1.0, 0.0, 0.0), float(x[0])), jj)
        d = model.forward(q)
        palms = [d.site_xpos[model.sites[f"palm_center.{s}"]].copy() for s in SIDES]
        q[0:3] += centre - 0.5 * (palms[0] + palms[1])
        return q

    # the pull-up bar crosses above the body, dip bars lie beside it: start near the right shoulders
    single = model.props[c.prop].data["layout"] == "single" or solver.p.posture == "hanging"
    starts = [STARTS[k] for k in ((5, 7, 3) if single else (0, 6, 1))]
    arms, x = _fit(solver, targets, j, place, starts=starts, pitch=True)
    return place({**j, **arms}, x)


def _fit(solver, targets: dict, joints: dict, place, starts=STARTS, pitch: bool = False):
    """(arm joints, extra variables) of the least-squares arm fit. ``place(joints, extra)`` gives the
    pose; with ``pitch`` the trunk's pitch (deg) is fitted too and the body balances on its hands."""
    from scipy.optimize import least_squares

    model = solver.model
    active = [n for n in solver.held_general()]
    one = next((model.props[n].data["hands"] for n in active if len(model.props[n].data["hands"]) == 1), None)
    held = {s for n in active for s in model.props[n].data["hands"]} | {c.site.split(".")[1] for c in solver.holds}
    side = "L" if "L" in held or not held else (one or "L")
    lo = np.array([model.range_deg[f"{k}.{side}"][0] for k in ARM_DOFS]) + 1.0
    hi = np.array([model.range_deg[f"{k}.{side}"][1] for k in ARM_DOFS]) - 1.0
    k_x = 1 if pitch else 0
    lo, hi = np.concatenate([lo, [-60.0] * k_x]), np.concatenate([hi, [60.0] * k_x])
    limits = [(nm, a, b_) for nm, a, b_ in solver.limits if nm.endswith(f".{side}") and nm.split(".")[0] in ARM_MEASURES]
    wanted = [(name if name[-2:] in (".L", ".R") else f"{name}.{side}", t) for name, t in sorted(targets.items())
              if skeleton.measure_of(name) in ARM_MEASURES and not name.endswith(".R" if side == "L" else ".L")]
    central = [(name, t) for name, t in sorted(targets.items()) if name in ("trunk_incl", "pelvis_tilt")] if pitch else []
    cpl = tables.load("couplings")["couplings"]
    windows = [(k, w["min"], w["max"]) for k, w in ((m, cpl["neutral_wrist_under_load"][m])
                                                     for m in ("wrist_flex", "wrist_ulnar_dev"))]
    g_win = cpl["pronation_by_grip"]["grips"].get((solver.p.params.get("grip") or {}).get("type"))
    if g_win is not None and "min" not in g_win:
        g_win = cpl["pronation_by_grip"]["grips"][g_win[side]]
    if g_win is not None:
        windows.append(("forearm_pro", g_win["min"], g_win["max"]))
    two = bool(solver.bar) or len(solver.holds) == 2
    hw = solver.p.grip_half_width_m if two else None
    parallel = [model.props[c.prop].data for c in solver.holds if model.props[c.prop].data["layout"] == "parallel"]
    if parallel:
        hw = 0.5 * parallel[0]["spacing_m"]
    sg = 1.0 if side == "L" else -1.0

    def arm(x):
        out = both(**dict(zip(ARM_DOFS, (float(v) for v in x))))
        out.update(both(scap_upward_rot=0.5 * max(float(x[3]), 0.0)))
        return out

    def off(t, v, w):
        out = []
        if t.v is not None:
            out.append(w * (v - t.v))
        if t.lo is not None or t.hi is not None:
            out.append(0.05 * (max(0.0, v - t.hi if t.hi is not None else 0.0) + max(0.0, t.lo - v if t.lo is not None else 0.0)))
        return out

    def residual(x, x0):
        q = place({**joints, **arm(x)}, x[len(ARM_DOFS):])
        b = solver.kin.batch(q, perturb=False)
        meas = solver.measures(b)
        out = []
        for nm, a, b_ in limits:
            v = float(meas[nm][0])
            out.append(0.0 if np.isnan(v) else 0.05 * (max(0.0, v - b_ + 1.0) + max(0.0, a + 1.0 - v)))
        for nm, t in wanted + central:
            v = float(meas[nm][0])
            n_out = (t.v is not None) + (t.lo is not None or t.hi is not None)
            out += [0.0] * n_out if np.isnan(v) else off(t, v, 0.02 if t.hard else 0.01 * np.sqrt(float(t.w)))
        for nm, a, b_ in windows:
            v = float(meas[f"{nm}.{side}"][0])
            out.append(0.005 * (max(0.0, v - b_) + max(0.0, a - v)))
        pc = b.site_xpos[0, model.sites[f"palm_center.{side}"]]
        g = b.site_xmat[0, model.sites[f"grip_axis.{side}"]][[2, 5, 8]]
        if hw is not None:
            out.append(2.0 * (sg * pc[0] - hw))
        for n in active:
            data = model.props[n].data
            if data["hands"] == "LR" and not data.get("flexible"):
                R = solver.prop_frame(b, n)[1][0]
                out += list(0.3 * np.cross(g, R @ equipment.grip_line(data, side)[1]))
        for c in solver.holds[:1]:
            out += list(0.3 * np.cross(g, solver.hold_line(c)[1]))
        P1, P2 = geometry.capsule_ends(b.geom_xpos[:, solver.geom_ids], b.geom_xmat[:, solver.geom_ids], solver.geom_half)
        parts = solver.held_parts(b)
        if parts:
            over = -solver.held_distances(parts, P1, P2)[0] - solver.prop_limits(parts) + 2.0 * settings.PENETRATION_MARGIN_M
            out += list(3.0 * np.maximum(over, 0.0).max(axis=1))
        for _, depth in solver.static_bar_depths(P1, P2):
            out.append(3.0 * max(float(depth[0].max()), 0.0))
        if pitch:
            com = solver.system_com(b)[0]
            pts = solver.hold_points(b)
            out.append(5.0 * float(com[1] - np.concatenate(pts)[:, 1].mean()))
            out.append(2e-3 * float(x[-1]))
        return np.concatenate([out, 2e-4 * (x - x0)])

    best = None
    for st in starts:
        x0 = np.clip(np.array(list(st) + [0.0] * k_x), lo, hi)
        fit = least_squares(residual, x0, bounds=(lo, hi), args=(x0,), max_nfev=80)
        if best is None or fit.cost < best.cost - 1e-12:
            best = fit
    x = np.round(best.x, 6)
    arms = arm(x)
    for s in SIDES:
        if held and s not in held:
            # a hand that holds nothing hangs by the side, its elevation plane sagittal: the same pose as
            # with every angle 0, but the arm swings forward from it and not out to the side
            arms.update({f"{k}.{s}": 0.0 for k in ARM_DOFS + ("scap_upward_rot",)})
            arms.update({f"gh_plane_of_elevation.{s}": 80.0, f"gh_axial_rot.{s}": -80.0})
    return arms, x[len(ARM_DOFS):]


def hang_shifts(solver, frames: list, modes: dict, active) -> tuple[dict, dict]:
    """zmp_shifts of a body hanging from one bar: how far each transition frame of a pass should move
    across the bar so that the bar, which passes no moment about its axis, explains the motion. The
    moment about the bar the frame needs comes from its inverse dynamics (gravity, linear and angular
    inertia, by central differences) and a shift s of the body changes it by s times the bar's
    vertical force. Heights are the centre of mass's from the bar (negative)."""
    import mujoco

    from titere_motion.physics import contacts, dynamics

    model, m = solver.model, solver.model.mj
    d = mujoco.MjData(m)
    qvel, qacc = dynamics.finite_differences(m, np.array(frames), 1.0 / solver.p.timing.fps)
    need, height = {}, {}
    for i in modes:
        solver.set_active(active(i))
        b = solver.kin.batch(frames[i], perturb=False)
        o, ax, _ = solver.hold_line(solver.active_holds()[0])
        pc = b.site_xpos[0, model.sites[solver.active_holds()[0].site]]
        height[i] = float(solver.system_com(b)[0, 2] - pc[2])
        f = contacts.inverse_dynamics(m, d, frames[i], qvel[i], qacc[i])[model.root_dofs]
        R = d.xmat[model.segments["pelvis"]].reshape(3, 3)
        M = R @ f[3:6] + np.cross(frames[i][0:3] - pc, f[0:3])          # about the bar, world axes
        across = np.array([-ax[1], ax[0]])
        # r x F about the bar's axis: a shift s along ``across`` adds s F_z about it
        need[i] = -(M @ ax) / f[2] * across
    return need, height
