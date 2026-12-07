"""Whole-body poses with the feet flat and fixed, built from a few joint angles.

Inputs are anatomical angles in degrees (positive = flexion; ankle positive =
dorsiflexion). Both sides get the same angle. The free root is then solved so
that the right calcaneus keeps exactly its quiet-standing pose (sole flat,
heel fixed); with symmetric angles the left foot follows. ``balanced`` also
solves the ankle so that the system centre of mass (body + barbell) is over the
midfoot, the quasi-static balance a slow lift needs.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
from scipy.optimize import brentq, least_squares

from . import spine
from .contacts import ContactPoint, world_point
from .model import Body, root_body

SIDES = ("r", "l")
JOINTS = {"hip": "hip_flexion", "knee": "knee_angle", "ankle": "ankle_angle", "elbow": "elbow_flexion"}


# ------------------------------------------------------------------ feet

def foot_contact_points(body: Body) -> list[ContactPoint]:
    """Heel and forefoot, medial and lateral, per foot: the lowest points of the two
    sole capsules of each calcaneus at quiet standing, fixed to the calcaneus."""
    m = body.model
    d = body.kinematics(body.standing_qpos())
    out = []
    for side in SIDES:
        cal = m.body(f"calcn_{side}").id
        R, p = d.xmat[cal].reshape(3, 3), d.xpos[cal]
        caps = [m.geom(f"foot_col{i}_{side}").id for i in (1, 3)]
        mid_x = [abs(d.geom_xpos[g][0]) for g in caps]
        for g, label in zip(caps, ("a", "b")):
            medial = abs(d.geom_xpos[g][0]) == min(mid_x)
            ax = d.geom_xmat[g].reshape(3, 3)[:, 2]
            ends = [d.geom_xpos[g] + s * m.geom_size[g][1] * ax for s in (1.0, -1.0)]
            ends.sort(key=lambda e: e[1])  # forward is -Y: smaller y is the forefoot
            for e, where in zip(ends, ("fore", "heel")):
                bottom = e - np.array([0.0, 0.0, m.geom_size[g][0]])
                out.append(ContactPoint(cal, R.T @ (bottom - p),
                                        f"{where}_{'med' if medial else 'lat'}_{side}"))
    return out


def midfoot(body: Body) -> np.ndarray:
    d = body.kinematics(body.standing_qpos())
    return np.mean([world_point(d, p) for p in foot_contact_points(body)], axis=0)


def toe_line_y(body: Body) -> float:
    """Most anterior foot contact point (world Y; forward is -Y)."""
    d = body.kinematics(body.standing_qpos())
    return float(min(world_point(d, p)[1] for p in foot_contact_points(body)))


def _pose_of(body: Body, q: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
    d = body.kinematics(q)
    b = body.model.body(name).id
    return d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()


def place_feet(body: Body, q: np.ndarray, ref: np.ndarray, anchor: str = "calcn_r") -> np.ndarray:
    """Move the free root so that ``anchor`` has the same world pose as in ``ref``."""
    q = q.copy()
    p_t, R_t = _pose_of(body, ref, anchor)
    p_c, R_c = _pose_of(body, q, anchor)
    d = body.kinematics(q)
    root = root_body(body.model)
    p_r, R_r = d.xpos[root].copy(), d.xmat[root].reshape(3, 3).copy()
    D = R_t @ R_c.T
    R_new = D @ R_r
    p_new = p_t + D @ (p_r - p_c)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R_new.ravel())
    q[0:3] = p_new
    q[3:7] = quat / np.linalg.norm(quat)
    return q


CLOSURE_JOINTS = ("hip_adduction", "hip_rotation", "subtalar_angle")


def _rotvec(R: np.ndarray) -> np.ndarray:
    v = np.zeros(3)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R.ravel())
    mujoco.mju_quat2Vel(v, quat, 1.0)
    return v


def close_feet(body: Body, q: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, dict]:
    """Both feet flat and fixed at once.

    The knee is not a pure sagittal hinge (tilted axis, coupled tibial rotation)
    and the model is mirror-symmetric only to a fraction of a millimetre, so
    anchoring one foot twists the pelvis and drags the other. Here the pelvis
    (6 DOF) and, per side, hip adduction, hip rotation and subtalar angle are
    solved together so both calcanei keep their quiet-standing pose: a square
    12 x 12 least-squares problem.
    """
    q = place_feet(body, q, ref)
    targets = {s: _pose_of(body, ref, f"calcn_{s}") for s in SIDES}
    R_start = body.frame(q, body.model.body(root_body(body.model)).name)
    p_start = q[0:3].copy()

    def build(x):
        qq = q.copy()
        dR = np.zeros(4)
        mujoco.mju_axisAngle2Quat(dR, x[0:3] / (np.linalg.norm(x[0:3]) or 1.0), float(np.linalg.norm(x[0:3])))
        Rd = np.zeros(9)
        mujoco.mju_quat2Mat(Rd, dR)
        R = Rd.reshape(3, 3) @ R_start
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, R.ravel())
        qq[0:3] = p_start + x[3:6]
        qq[3:7] = quat
        for i, side in enumerate(SIDES):
            for k, j in enumerate(CLOSURE_JOINTS):
                qq[body.qadr(f"{j}_{side}")] = x[6 + 3 * i + k]
        body.project(qq)
        return qq

    def resid(x):
        qq = build(x)
        out = []
        for side in SIDES:
            p, R = _pose_of(body, qq, f"calcn_{side}")
            p_t, R_t = targets[side]
            out.append(p - p_t)
            out.append(0.2 * _rotvec(R_t.T @ R))
        return np.concatenate(out)

    sol = least_squares(resid, np.zeros(12), xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=400)
    qq = build(sol.x)
    R = body.frame(qq, body.model.body(root_body(body.model)).name)
    info = {"pelvis_pitch_deg": math.degrees(math.atan2(R[2, 1], R[1, 1])),
            "closure_residual": float(np.max(np.abs(sol.fun)))}
    for i, side in enumerate(SIDES):
        for k, j in enumerate(CLOSURE_JOINTS):
            info[f"{j}_{side}_deg"] = math.degrees(sol.x[6 + 3 * i + k])
    return qq, info


def foot_error(body: Body, q: np.ndarray, ref: np.ndarray, side: str) -> dict:
    p1, R1 = _pose_of(body, q, f"calcn_{side}")
    p0, R0 = _pose_of(body, ref, f"calcn_{side}")
    c = (np.trace(R0.T @ R1) - 1.0) / 2.0
    return {"pos_m": float(np.linalg.norm(p1 - p0)),
            "rot_deg": math.degrees(math.acos(float(np.clip(c, -1.0, 1.0))))}


# ----------------------------------------------------------------- arms

def grip_point(body: Body, q: np.ndarray, side: str) -> np.ndarray:
    """Palm centre: midway along the third metacarpal (its base to the MCP joint)."""
    return 0.5 * (body.point(q, f"thirdmc_{side}", check=False) + body.point(q, f"3proxph_{side}", check=False))


def _set_shoulder(body: Body, q: np.ndarray, side: str, plane_deg: float, elev_deg: float,
                  rot_deg: float = 0.0) -> None:
    q[body.qadr(f"elv_angle_{side}")] = math.radians(plane_deg)
    q[body.qadr(f"shoulder_elv_{side}")] = math.radians(elev_deg)
    q[body.qadr(f"shoulder_rot_{side}")] = math.radians(rot_deg)


# Humerus axial rotation of a hanging arm. The elbow's carrying angle puts the palm about
# 7 cm lateral to the glenohumeral centre when the humerus itself hangs vertically; to
# bring the palm under the shoulder the arm must swing medially, which at small elevation
# needs a plane of elevation past the joint's 130 deg limit unless the humerus is rotated.
# At -75 deg the load line is vertical from upright to the deadlift bottom with every
# shoulder angle at least 1 deg inside its range (tested).
HANG_SHOULDER_ROT_DEG = -75.0
RANGE_MARGIN_DEG = 1.0


def _hang_arms(body: Body, q: np.ndarray) -> np.ndarray:
    """Solve plane of elevation and elevation so the load line hangs vertically.

    The load line runs from the glenohumeral centre (the humerus frame origin, where
    the three shoulder joints intersect) to the palm centre. With it vertical, a load
    hanging from the palm makes no moment about the glenohumeral joint, which is how an
    arm hangs under a load. The shoulder rotation is fixed (``HANG_SHOULDER_ROT_DEG``).
    """
    q = q.copy()
    m = body.model
    mg = math.radians(RANGE_MARGIN_DEG)
    for side in SIDES:
        lo, hi = [], []
        for j in ("elv_angle", "shoulder_elv"):
            r = m.jnt_range[m.joint(f"{j}_{side}").id]
            lo.append(math.degrees(r[0] + mg))
            hi.append(math.degrees(r[1] - mg))

        def resid(x, side=side):
            qq = q.copy()
            _set_shoulder(body, qq, side, x[0], x[1], HANG_SHOULDER_ROT_DEG)
            body.project(qq)
            u = grip_point(body, qq, side) - body.point(qq, f"humerus_{side}")
            u /= np.linalg.norm(u)
            return u[:2]
        sol = least_squares(resid, x0=[90.0, 20.0], bounds=(lo, hi), xtol=1e-15, ftol=1e-15, gtol=1e-15)
        _set_shoulder(body, q, side, sol.x[0], sol.x[1], HANG_SHOULDER_ROT_DEG)
        body.project(q)
    return q


# ---------------------------------------------------------------- poses

def pose(body: Body, angles: dict, ref: np.ndarray | None = None) -> np.ndarray:
    """A pose from anatomical angles (deg), feet placed as in ``ref`` (quiet standing)."""
    ref = body.standing_qpos() if ref is None else ref
    q = ref.copy()
    for side in SIDES:
        _set_shoulder(body, q, side, 0.0, 0.0)
        for key, joint in JOINTS.items():
            q[body.qadr(f"{joint}_{side}")] = math.radians(float(angles.get(key, 0.0)))
    body.project(q)
    q = spine.with_lumbar_flexion(body, q, float(angles.get("lumbar", 0.0)))
    q, _ = close_feet(body, q, ref)
    arms = angles.get("arms", "side")
    if arms == "hang":
        q = _hang_arms(body, q)
    elif arms == "forward":
        for side in SIDES:
            _set_shoulder(body, q, side, 90.0, 90.0)
        body.project(q)
    elif arms != "side":
        raise ValueError(f"unknown arms {arms!r}")
    return q


def system_com(body: Body, q: np.ndarray, bar_mass: float = 0.0) -> np.ndarray:
    com = body.com(q)
    if bar_mass <= 0.0:
        return com
    m = float(body.model.body_mass.sum())
    bar = 0.5 * (grip_point(body, q, "r") + grip_point(body, q, "l"))
    return (m * com + bar_mass * bar) / (m + bar_mass)


def balanced(body: Body, angles: dict, bar_mass: float = 0.0, target_y: float | None = None,
             bracket=(-40.0, 60.0)) -> np.ndarray:
    """``pose`` with the ankle solved so the system CoM is over ``target_y`` (default midfoot)."""
    ty = midfoot(body)[1] if target_y is None else target_y

    def f(ankle):
        a = dict(angles, ankle=ankle)
        return system_com(body, pose(body, a), bar_mass)[1] - ty

    ankle = brentq(f, *bracket, xtol=1e-12, rtol=1e-14, maxiter=200)
    return pose(body, dict(angles, ankle=ankle))


def ankle_angle_deg(body: Body, q: np.ndarray, side: str = "r") -> float:
    return math.degrees(q[body.qadr(f"ankle_angle_{side}")])
