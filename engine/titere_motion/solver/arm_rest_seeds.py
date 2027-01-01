"""Posture seeds of a body whose arms rest on something (run.seed; model.arm_supports).

An arm on a pad or on the thigh ties the shoulder to where the support is, so the trunk, the hips and the arm are one
problem: fitted apart, the trunk sat upright and the elbow hung 20 cm over the thigh. From the rough poses below,
one per kind of rest, ``settle`` lets the solver's own rows (contacts, clearances, limits, balance, the posture's
bands, the keypose's targets) pull all at once as springs, stiffer the higher their level, so that a pose far
from every contact comes to all of them together instead of meeting the first and sticking there. The best of the
starts is the seed; the keypose solve then meets the rows by priority.

A later keypose starts from the one before it (next_pose).

Deterministic: fixed starts, a fixed number of steps, ties to the earliest.
"""

from __future__ import annotations

import numpy as np

from titere_motion import grip
from titere_motion.model import arm_supports
from titere_motion.motion import compose
from titere_motion.solver import settings

SIDES = ("L", "R")
STEPS = 120
STEP_MAX = 0.25                      # norm of a step, rad and m mixed
DAMPING = 0.05
STIFFNESS = {"P0": 10.0, "P1": 6.0, "P2": 4.0, "P3a": 4.0, "P3": 3.0, "P4": 1.0, "objective": 0.6}
# the resting arm to start from (gh plane, elevation, axial; elbow; the hips' flexion past upright), by site and what
# it rests on
ARM = {"upper_arm_back:pad": [dict(gh_plane_of_elevation=85.0, gh_elevation=40.0, gh_axial_rot=-85.0, scap_abduction=8.0, lean=8.0),
                              dict(gh_plane_of_elevation=70.0, gh_elevation=45.0, gh_axial_rot=-85.0, scap_abduction=8.0, lean=15.0)],
       "upper_arm_back:body": [dict(gh_plane_of_elevation=80.0, gh_elevation=50.0, gh_axial_rot=-30.0, scap_abduction=22.0, lean=26.0,
                                    lumbar_flex=15.0, thoracic_flex=18.0, hip_add=-25.0),
                               dict(gh_plane_of_elevation=85.0, gh_elevation=45.0, gh_axial_rot=-45.0, scap_abduction=22.0, lean=22.0,
                                    lumbar_flex=17.0, thoracic_flex=18.0, hip_add=-28.0)],
       "forearm:pad": [dict(gh_plane_of_elevation=85.0, gh_elevation=25.0, gh_axial_rot=-85.0, lean=15.0)],
       "forearm:body": [dict(gh_plane_of_elevation=90.0, gh_elevation=35.0, gh_axial_rot=-105.0, lean=20.0, lumbar_flex=16.0,
                             thoracic_flex=14.0, hip_add=-15.0)]}
HAND_ON_THIGH = dict(gh_plane_of_elevation=76.0, gh_elevation=18.0, gh_axial_rot=-62.0, scap_upward_rot=10.0, elbow_flex=95.0, forearm_pro=64.0,
                     wrist_flex=-25.0)
ELBOW = {"upper_arm_back": 30.0, "forearm": 92.0}
FOREARM = {"pronated": 65.0, "supinated": -65.0, "neutral": 0.0, None: 0.0}


def resting(solver) -> list:
    return [c for c in solver.p.contacts if arm_supports.rests(c, solver.p.contacts) and not c.site.startswith("palm_center.")]


def seed(solver, kp: str, targets: dict) -> np.ndarray | None:
    """Seed of the first keypose, or None when no arm rests on anything."""
    arms = resting(solver)
    if not arms:
        return None
    from titere_motion.solver.run import _seated_seed, _value

    model = solver.model
    mode = {"kp": kp, "targets": [(n, t, t.v, t.hard) for n, t in targets.items()], "prior_weight": settings.PRIOR_WEIGHT}
    if solver.p.posture == "seated":
        base = _seated_seed(solver, {k: t for k, t in targets.items() if k != "trunk_incl"})
        j0, root = {n: float(np.degrees(base[model.qadr[n]])) for n in model.dof_names}, (base[:3], base[3:7])
    else:
        knee = _value(targets, "knee_flex", 5.0)
        j0, root = {**compose.zero_joints(), **{f"{k}.{s}": v for s in SIDES for k, v in (
            ("knee_flex", knee), ("ankle_dorsi", 0.5 * knee), ("hip_flex", 0.5 * knee))}}, None
    held = {c.site[-1] for c in solver.grips}
    best = None
    for k in range(max(len(ARM[_kind(c)]) for c in arms)):
        j = dict(j0)
        for s in SIDES:
            c = next((c for c in arms if c.site[-1] == s), None)
            if c is None:
                if any(x.site == f"palm_center.{s}" for x in solver.rests):
                    j.update({f"{dof}.{s}": v for dof, v in HAND_ON_THIGH.items()})
                elif s not in held:
                    j.update({f"gh_plane_of_elevation.{s}": 80.0, f"gh_axial_rot.{s}": -80.0})      # hangs (equipment_seeds)
                continue
            st = dict(ARM[_kind(c)][min(k, len(ARM[_kind(c)]) - 1)])
            lean = st.pop("lean")
            j.update({f"hip_flex.{x}": j0[f"hip_flex.{x}"] + lean for x in SIDES})
            for dof, v in st.items():
                j.update({dof: v} if dof in model.dadr else {f"{dof}.{x}": v for x in (SIDES if dof == "hip_add" else (s,))})
            j[f"scap_upward_rot.{s}"] = 0.5 * st["gh_elevation"]
            j[f"elbow_flex.{s}"] = _value(targets, f"elbow_flex.{s}", _value(targets, "elbow_flex", ELBOW[c.site[:-2]]))
            j[f"forearm_pro.{s}"] = FOREARM[grip.types(solver.p.params)[s]]
        if root is None:
            q = model.qpos(*compose.feet_anchor(model, j), j)
        else:
            q = model.qpos(root[0], compose.quat_mul(compose.axis_angle_quat((1.0, 0.0, 0.0), lean), root[1]), j)
        q, cost = settle(solver, q, mode)
        if best is None or cost < best[1] - 1e-9:
            best = (q, cost)
    return best[0]


# measure -> the joint past the resting segment it is
MOVES = {"elbow_flex": "elbow_flex", "forearm_pro": "forearm_pro", "wrist_flex": "wrist_flex", "wrist_ulnar_dev": "wrist_dev"}


def next_pose(solver, targets: dict, q: np.ndarray) -> np.ndarray:
    """Seed of a later keypose: the one before it, its arms' joints past the resting segment at the values this
    keypose gives them. Everything else lies where it lay. Solved from the pose before, a curl stopped where the
    forearm passes the horizontal: there the load reaches farthest and the balance bound was in the way."""
    model, q = solver.model, q.copy()
    for name, t in targets.items():
        base, _, side = name.partition(".")
        if base == "wrist_ext" and t.v is not None:
            base, v = "wrist_flex", -t.v
        else:
            v = t.v
        for s in (side,) if side else SIDES:
            if base in MOVES and v is not None:
                q[model.qadr[f"{MOVES[base]}.{s}"]] = np.radians(v)
    return q


def _kind(c) -> str:
    return f"{c.site[:-2]}:{'body' if arm_supports.on_body(c.on) else 'pad'}"


def settle(solver, q: np.ndarray, mode: dict) -> tuple[np.ndarray, float]:
    """(pose, cost) after STEPS damped least-squares steps on every row at once (module docstring); balance counts
    from half way, once the arms are where their support can carry them, and so does the cost: the pose is the best
    one since then, as a row that binds and lets go by turns leaves the last one no better than another."""
    mode = {**mode, "prior": q.copy()}
    solver._mode_com, solver._mode_kp = None, mode["kp"]
    best = (q, np.inf)
    for n in range(STEPS):
        solver._sel = {}
        b = solver.kin.batch(q)
        meas = solver.measures(b)
        rows = solver._contact_rows(b) + solver._penetration_rows(b) + solver._limit_rows(q, b, meas, mode) \
            + (solver._balance_rows(b) if n >= STEPS // 2 else []) + solver._target_rows(b, meas, mode) + solver._style_rows(q, b, meas, mode)
        A, r = [], []
        for x in rows:
            w = STIFFNESS[x.level] * np.sqrt(x.w)
            on = np.ones(len(x.r), bool) if x.kind == "eq" else x.r > 0.0
            A.append(w * x.J[on])
            r.append(w * x.r[on])
        A, r = np.vstack(A), np.concatenate(r)
        if n >= STEPS // 2 and float(r @ r) < best[1]:
            best = (q, float(r @ r))
        dq = -np.linalg.solve(A.T @ A + DAMPING ** 2 * np.eye(solver.nv), A.T @ r)
        q = solver.kin.integrate(q, dq * min(1.0, STEP_MAX / max(float(np.linalg.norm(dq)), 1e-12)))
    return best
