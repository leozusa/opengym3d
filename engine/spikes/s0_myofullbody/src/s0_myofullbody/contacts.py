"""Inverse dynamics, contact force distribution and the residual ("phantom force") gate.

For a pose with velocities and accelerations, ``mj_inverse`` with every
constraint disabled gives the generalized force the motion needs. The rows of
the free root joint cannot be supplied by muscles: they must come from the
environment. Known external loads (a barbell at the hands) are moved to the
right-hand side, and the rest is distributed over contact points with
non-negative least squares on a 4-edge linearized friction pyramid. Whatever
the contacts cannot supply is the residual, gated with Hicks et al. 2015:

    peak residual force  <= 5 % of the peak external force
    peak residual moment <= 1 % of (CoM height x peak external force)

The residual is the minimum-norm one (distance from the required root wrench to
the cone the contacts can supply); among the distributions that reach it, the
minimum-norm pyramid coefficients are kept, so load is shared between the feet.

Free-joint rows: 0..2 are a force in world axes, 3..5 a moment in the root
body frame about its origin.
"""

from __future__ import annotations

import dataclasses

import mujoco
import numpy as np
from scipy.optimize import nnls

FORCE_FRACTION = 0.05
MOMENT_FRACTION = 0.01


@dataclasses.dataclass(frozen=True)
class ContactPoint:
    body: int
    local: np.ndarray
    name: str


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
    """Generalized force for (qpos, qvel, qacc) with gravity and no constraints/contacts."""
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


def point_jacobian(m: mujoco.MjModel, d: mujoco.MjData, body: int, point_world: np.ndarray) -> np.ndarray:
    jacp = np.zeros((3, m.nv))
    mujoco.mj_jac(m, d, jacp, None, np.asarray(point_world, float), body)
    return jacp


def generalized_force(m, d, body: int, point_world, force_world) -> np.ndarray:
    """J^T f of a force applied at a world point fixed to ``body`` (current kinematics in d)."""
    return point_jacobian(m, d, body, point_world).T @ np.asarray(force_world, float)


def world_point(d: mujoco.MjData, cp: ContactPoint) -> np.ndarray:
    return d.xpos[cp.body] + d.xmat[cp.body].reshape(3, 3) @ cp.local


def distribute(m, d, points: list[ContactPoint], mu: float, b: np.ndarray) -> dict:
    """Contact forces (NNLS in the friction pyramids) that best supply the root rows of ``b``.

    ``b`` is the generalized force the contacts must supply (inverse dynamics minus
    known external loads). Kinematics in ``d`` must match the pose.
    """
    rd = root_dofs(m)
    E = pyramid(mu)
    cols, J = [], []
    for cp in points:
        jac = point_jacobian(m, d, cp.body, world_point(d, cp))
        J.append(jac)
        for e in E:
            cols.append(jac.T @ e)
    A = np.array(cols).T  # nv x (4 n)
    Ar, br = A[rd], b[rd]
    beta, _ = nnls(Ar, br, maxiter=50 * A.shape[1])
    # NNLS returns a vertex of the (usually large) set of exact distributions, e.g. one
    # foot carrying everything. Keep its residual and spread the load: minimum-norm
    # pyramid coefficients with the same supplied wrench (equality weighted 1e4).
    target = Ar @ beta
    W = 1.0e4
    beta, _ = nnls(np.vstack([W * Ar, np.eye(Ar.shape[1])]),
                   np.concatenate([W * target, np.zeros(Ar.shape[1])]), maxiter=50 * A.shape[1])
    supplied = A @ beta
    r = b[rd] - supplied[rd]
    forces = beta.reshape(len(points), 4) @ E
    return {
        "forces": forces,
        "generalized": supplied,
        "residual": r,
        "residual_force": float(np.linalg.norm(r[:3])),
        "residual_moment": float(np.linalg.norm(r[3:])),
        "required_force": float(np.linalg.norm(b[rd][:3])),
    }


def hicks_gate(res_force, res_moment, ext_force, com_height: float) -> dict:
    """Hicks et al. 2015 residual thresholds over a motion (peaks over frames)."""
    fmax = float(np.max(ext_force))
    pf = float(np.max(res_force))
    pm = float(np.max(res_moment))
    flim = FORCE_FRACTION * fmax
    mlim = MOMENT_FRACTION * com_height * fmax
    return {
        "peak_residual_force_N": pf,
        "peak_residual_moment_Nm": pm,
        "force_limit_N": flim,
        "moment_limit_Nm": mlim,
        "peak_external_force_N": fmax,
        "force_pass": pf <= flim,
        "moment_pass": pm <= mlim,
        "pass": pf <= flim and pm <= mlim,
    }
