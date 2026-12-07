"""Contact force distribution and the residual ("phantom force") gate.

Moved from the S0 spike (engine/spikes/s0_myofullbody/contacts.py), where it was
tested on a rigid box and on MyoFullBody; generalised here to a surface normal
per contact point (floor, bench pad).

The rows of the free root joint cannot be supplied by joints: they must come
from the environment. Known external loads (props held by the body) are moved
to the right-hand side; the rest is distributed over support points with
non-negative least squares on a 4-edge linearized friction pyramid per point.
Stage 1 (NNLS) finds the smallest residual, the distance from the required root
wrench to the cone the contacts can supply; stage 2 keeps that supplied wrench
and picks the minimum-norm pyramid coefficients, so the load is shared between
symmetric contacts instead of landing on one foot. Whatever the contacts cannot
supply is the residual, gated with Hicks et al. 2015:

    peak residual force  <= 5 % of the peak net external force
    peak residual moment <= 1 % of (CoM height at quiet standing x peak net external force)

Free-joint rows: 0..2 are a force in world axes, 3..5 a moment in the root body frame.
"""

from __future__ import annotations

import mujoco
import numpy as np
from scipy.optimize import nnls

TIE_BREAK_WEIGHT = 1.0e4


def pyramid(mu: float, normal=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Four edges of the linearized friction cone (unit vectors), rows."""
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    t1 = np.cross(n, [0.0, 1.0, 0.0] if abs(n[0]) > 0.9 else [1.0, 0.0, 0.0])
    t1 = np.cross(t1, n)
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(n, t1)
    E = np.array([n + mu * t1, n - mu * t1, n + mu * t2, n - mu * t2])
    return E / np.linalg.norm(E, axis=1, keepdims=True)


def root_dofs(m: mujoco.MjModel) -> np.ndarray:
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and m.body_parentid[m.jnt_bodyid[j]] == 0:
            a = m.jnt_dofadr[j]
            return np.arange(a, a + 6)
    raise ValueError("model has no floating root")


def inverse_dynamics(m: mujoco.MjModel, d: mujoco.MjData, qpos, qvel, qacc) -> np.ndarray:
    """Generalized force for (qpos, qvel, qacc) with gravity.

    Constraints are disabled on purpose: contacts are distributed by ``distribute`` and
    joint end stops are handled by the caller (a pose past a stop is a ROM failure; a DOF
    on its stop may hand torque to it), so nothing is dropped silently.
    """
    saved = m.opt.disableflags
    m.opt.disableflags = saved | mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
    try:
        d.qpos[:] = qpos
        d.qvel[:] = qvel
        d.qacc[:] = qacc
        mujoco.mj_inverse(m, d)
        return d.qfrc_inverse.copy()
    finally:
        m.opt.disableflags = saved


def point_jacobian(m: mujoco.MjModel, d: mujoco.MjData, body: int, point_world) -> np.ndarray:
    jacp = np.zeros((3, m.nv))
    mujoco.mj_jac(m, d, jacp, None, np.asarray(point_world, float), body)
    return jacp


def generalized_force(m, d, body: int, point_world, force_world) -> np.ndarray:
    """J^T f of a force applied at a world point fixed to ``body`` (kinematics in d)."""
    return point_jacobian(m, d, body, point_world).T @ np.asarray(force_world, float)


def distribute(m, d, points, mu: float, b: np.ndarray) -> dict:
    """Support forces in the friction pyramids that best supply the root rows of ``b``.

    ``points``: [(body id, world point, normal)]. ``b``: generalized force the supports
    must supply (inverse dynamics minus known loads). Kinematics in ``d`` match the pose.
    """
    rd = root_dofs(m)
    nv = m.nv
    if not points:
        r = b[rd].copy()
        return {"forces": np.zeros((0, 3)), "generalized": np.zeros(nv), "residual": r,
                "residual_force": float(np.linalg.norm(r[:3])), "residual_moment": float(np.linalg.norm(r[3:])),
                "required_force": float(np.linalg.norm(b[rd][:3]))}
    cols, edges = [], []
    for body, p, normal in points:
        E = pyramid(mu, normal)
        jac = point_jacobian(m, d, body, p)
        for e in E:
            cols.append(jac.T @ e)
        edges.append(E)
    A = np.array(cols).T
    Ar, br = A[rd], b[rd]
    k = A.shape[1]
    beta, _ = nnls(Ar, br, maxiter=50 * k)
    target = Ar @ beta
    beta, _ = nnls(np.vstack([TIE_BREAK_WEIGHT * Ar, np.eye(k)]),
                   np.concatenate([TIE_BREAK_WEIGHT * target, np.zeros(k)]), maxiter=50 * k)
    supplied = A @ beta
    r = br - supplied[rd]
    forces = np.array([beta[4 * i:4 * i + 4] @ E for i, E in enumerate(edges)])
    return {
        "forces": forces,
        "generalized": supplied,
        "residual": r,
        "residual_force": float(np.linalg.norm(r[:3])),
        "residual_moment": float(np.linalg.norm(r[3:])),
        "required_force": float(np.linalg.norm(br[:3])),
    }


def hicks_limits(peak_external_force: float, com_height: float, force_fraction: float,
                 moment_fraction: float) -> tuple[float, float]:
    return force_fraction * peak_external_force, moment_fraction * com_height * peak_external_force
