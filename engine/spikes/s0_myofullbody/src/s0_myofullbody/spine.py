"""Lumbar flexion through the coupled vertebrae of MyoBack.

MyoFullBody's spine moves only in the lumbar region: one master joint per
plane on L5 (``flex_extension``, ``lat_bending``, ``axial_rotation``) and the
L4-L5 .. L1-L2 joints written from it by ``mjEQ_JOINT`` polynomials. The
thorax (``torso``), neck and head are one rigid piece above L1. Every joint
axis follows OpenSim: about +Z (the body's right), positive is extension.

Flexion is measured as a geometric angle between body frames, never read back
from the joint values: the sagittal tilt of the superior axis of the upper
body (L1 or thorax) seen in the sacrum frame, relative to the model's zero pose.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from .model import Body

MASTER_FE = "flex_extension"
CHAIN_TOP = "lumbar1"
CHAIN_BOTTOM = "sacrum"
# A point on the thorax near the cervicothoracic junction (torso frame, m).
T1_LOCAL = (0.0, 0.37, 0.0)


def _sagittal_flexion(RA: np.ndarray, RB: np.ndarray, rest: np.ndarray) -> float:
    """Forward tilt (deg) of B's superior axis seen in A's frame, from the rest pose."""
    rel = rest.T @ (RA.T @ RB)
    up = rel[:, 1]
    return math.degrees(math.atan2(up[0], up[1]))


def _fe_chain(body: Body) -> list[int]:
    """Flexion-extension hinge joints between the sacrum and L1 (joint ids)."""
    m = body.model
    out = []
    b = m.body(CHAIN_TOP).id
    stop = m.body(CHAIN_BOTTOM).id
    while b != stop:
        for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and abs(m.jnt_axis[j][2]) > 0.999:
                out.append(j)
        b = int(m.body_parentid[b])
        if b == 0:
            raise ValueError("lumbar1 is not above the sacrum")
    return out


def fe_ratio(body: Body) -> float:
    """d(sacrum-to-L1 flexion) / d(master) along the couplings (linear couplings only)."""
    m = body.model
    c = body.couplings
    master = m.joint(MASTER_FE).id
    mq = m.jnt_qposadr[master]
    total = 0.0
    for j in _fe_chain(body):
        q = m.jnt_qposadr[j]
        if j == master:
            total += 1.0
            continue
        rows = np.flatnonzero(c.dep_qpos == q)
        if len(rows) != 1 or c.master_qpos[rows[0]] != mq:
            raise ValueError(f"{m.joint(j).name} is not coupled to {MASTER_FE}")
        coef = c.coef[rows[0]]
        if np.any(np.abs(coef[2:]) > 0) or abs(coef[0]) > 0:
            raise ValueError("non-linear lumbar coupling; command it numerically")
        total += float(coef[1]) * float(np.sign(m.jnt_axis[j][2]) * np.sign(m.jnt_axis[master][2]))
    return total


def with_lumbar_flexion(body: Body, qpos: np.ndarray, deg: float, project: bool = True) -> np.ndarray:
    """A copy of ``qpos`` with ``deg`` of sacrum-to-L1 flexion (positive = forward).

    With ``project=False`` only the master joint is written, which is what code
    that forgets the couplings would do; it exists so a test can prove the guard.
    """
    m = body.model
    q = qpos.copy()
    master = m.joint(MASTER_FE).id
    sign = -float(np.sign(m.jnt_axis[master][2]))  # +Z hinge: positive is extension
    q[m.jnt_qposadr[master]] = m.qpos0[m.jnt_qposadr[master]] + sign * math.radians(deg) / fe_ratio(body)
    if project:
        body.project(q)
    return q


def _rest(body: Body, a: str, b: str) -> np.ndarray:
    q0 = body.model.qpos0.copy()
    body.project(q0)
    return body.frame(q0, a).T @ body.frame(q0, b)


def measure(body: Body, qpos: np.ndarray, check_couplings: bool = True) -> dict:
    """Sagittal flexion (deg) of L1 and of the thorax relative to the sacrum."""
    if check_couplings:
        body.check_couplings(qpos)
    RS = body.frame(qpos, CHAIN_BOTTOM, check=False)
    RL = body.frame(qpos, CHAIN_TOP, check=False)
    RT = body.frame(qpos, "torso", check=False)
    return {
        "sacrum_lumbar1_deg": _sagittal_flexion(RS, RL, _rest(body, CHAIN_BOTTOM, CHAIN_TOP)),
        "sacrum_thorax_deg": _sagittal_flexion(RS, RT, _rest(body, CHAIN_BOTTOM, "torso")),
    }


def _within_ranges(body: Body, q: np.ndarray, joints: list[int]) -> bool:
    m = body.model
    for j in joints:
        if not m.jnt_limited[j]:
            continue
        v = q[m.jnt_qposadr[j]]
        lo, hi = m.jnt_range[j]
        if v < lo - 1e-9 or v > hi + 1e-9:
            return False
    return True


def flexion_range_within_limits(body: Body, step_deg: float = 0.1) -> dict:
    """Largest flexion and extension reachable with every lumbar joint inside its range."""
    m = body.model
    chain = _fe_chain(body)
    q0 = m.qpos0.copy()
    out = {}
    for key, sgn in (("max_flexion_deg", 1.0), ("max_extension_deg", -1.0)):
        best = 0.0
        deg = 0.0
        while deg < 180.0:
            deg += step_deg
            q = with_lumbar_flexion(body, q0, sgn * deg)
            if not _within_ranges(body, q, chain):
                break
            best = abs(measure(body, q)["sacrum_lumbar1_deg"])
        out[key] = best
    limiting = []
    q = with_lumbar_flexion(body, q0, out["max_flexion_deg"] + step_deg)
    for j in chain:
        lo, hi = m.jnt_range[j]
        v = q[m.jnt_qposadr[j]]
        if v < lo or v > hi:
            limiting.append(m.joint(j).name)
    out["flexion_limited_by"] = limiting
    out["fe_ratio"] = fe_ratio(body)
    return out
