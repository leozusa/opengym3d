"""Shoulder elevation and scapular rhythm of the MoBL-ARMS shoulder in MyoFullBody.

The arm is elevated with the master joints ``elv_angle`` (plane of elevation:
0 = abduction plane, 90 deg = flexion plane) and ``shoulder_elv``; clavicle and
scapula follow through ``mjEQ_JOINT`` couplings (a fixed rhythm, no
scapulothoracic muscles). Everything here is measured from body frames and
joint centres, not read back from joint values:

- humerothoracic elevation: angle between the humerus long axis (glenohumeral
  centre to elbow centre) and the thorax inferior axis;
- scapular upward rotation: change of the scapula orientation relative to the
  thorax from the arm-at-side pose, decomposed ISB-style (Y-X'-Z'', thorax
  axes X anterior, Y superior, Z right); upward (lateral) rotation is the X' angle,
  signed so that it is positive when the glenoid turns up.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

from .model import Body

PLANES = {"abduction": 0.0, "flexion": 90.0}


def _side(name: str, side: str) -> str:
    return f"{name}_{side}"


def with_elevation(body: Body, qpos: np.ndarray, deg: float, plane: str = "abduction", side: str = "r",
                   plane_deg: float | None = None) -> np.ndarray:
    q = qpos.copy()
    q[body.qadr(_side("elv_angle", side))] = math.radians(PLANES[plane] if plane_deg is None else plane_deg)
    q[body.qadr(_side("shoulder_elv", side))] = math.radians(deg)
    q[body.qadr(_side("shoulder_rot", side))] = 0.0
    body.project(q)
    return q


def _upward_rotation(body: Body, q: np.ndarray, q_rest: np.ndarray, side: str) -> dict:
    RT, RS = body.frame(q, "torso"), body.frame(q, _side("scapula", side))
    RT0, RS0 = body.frame(q_rest, "torso"), body.frame(q_rest, _side("scapula", side))
    rel = RT.T @ RS
    rel0 = RT0.T @ RS0
    delta = rel @ rel0.T  # rotation from rest to now, in thorax axes
    y, x, z = Rotation.from_matrix(delta).as_euler("YXZ", degrees=True)
    sgn = -1.0 if side == "r" else 1.0
    return {"scapular_upward_rotation_deg": sgn * x, "scapular_protraction_deg": sgn * y,
            "scapular_tilt_deg": z}


def measure(body: Body, qpos: np.ndarray, side: str = "r") -> dict:
    gh = body.point(qpos, _side("humerus", side))
    elbow = body.point(qpos, _side("ulna", side))
    down = -body.frame(qpos, "torso")[:, 1]
    u = (elbow - gh) / np.linalg.norm(elbow - gh)
    elev = math.degrees(math.acos(float(np.clip(u @ down, -1.0, 1.0))))
    rest = with_elevation(body, qpos, 0.0, side=side,
                          plane_deg=math.degrees(qpos[body.qadr(_side("elv_angle", side))]))
    out = {"humerothoracic_elevation_deg": elev}
    out.update(_upward_rotation(body, qpos, rest, side))
    return out


def shoulder_joints(body: Body, side: str = "r") -> list[int]:
    m = body.model
    names = ("sternoclavicular_r2", "sternoclavicular_r3", "unrotscap_r3", "unrotscap_r2",
             "acromioclavicular_r2", "acromioclavicular_r3", "acromioclavicular_r1",
             "unrothum_r1", "unrothum_r3", "unrothum_r2", "elv_angle", "shoulder_elv",
             "shoulder1_r2", "shoulder_rot")
    return [m.joint(_side(n, side)).id for n in names]


def out_of_range(body: Body, q: np.ndarray, joints: list[int]) -> list[str]:
    m = body.model
    bad = []
    for j in joints:
        lo, hi = m.jnt_range[j]
        v = q[m.jnt_qposadr[j]]
        if m.jnt_limited[j] and (v < lo - 1e-9 or v > hi + 1e-9):
            bad.append(m.joint(j).name)
    return bad


def max_elevation_within_ranges(body: Body, plane: str, side: str = "r", step_deg: float = 0.1) -> dict:
    joints = shoulder_joints(body, side)
    q0 = body.standing_qpos()
    best, deg, limiting = None, 0.0, []
    while deg <= 180.0 + 1e-9:
        q = with_elevation(body, q0, deg, plane, side)
        bad = out_of_range(body, q, joints)
        if bad:
            limiting = bad
            break
        best = (deg, measure(body, q, side)["humerothoracic_elevation_deg"])
        deg += step_deg
    return {"plane": plane, "commanded_deg": best[0], "max_elevation_deg": best[1], "limited_by": limiting}


def rhythm_table(body: Body, plane: str = "abduction", side: str = "r",
                 elevations=(0, 30, 60, 90, 120, 150, 170)) -> list[dict]:
    out = []
    for e in elevations:
        q = with_elevation(body, body.standing_qpos(), float(e), plane, side)
        row = {"commanded_deg": float(e)}
        row.update(measure(body, q, side))
        out.append(row)
    return out
