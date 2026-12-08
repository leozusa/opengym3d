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

from functools import lru_cache

import mujoco
import numpy as np
from scipy.optimize import nnls

TIE_BREAK_WEIGHT = 1.0e4
GRIP_MOMENT_ARM_M = 0.05      # a grip moment of 1 N m weighs like 20 N of grip force


def cross(a, b) -> np.ndarray:
    """Cross product of two 3-vectors (the same arithmetic as numpy.cross, without its
    per-call overhead: the solver calls it thousands of times per iteration)."""
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def pyramid(mu: float, normal=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Four edges of the linearized friction cone (unit vectors), rows."""
    n = np.asarray(normal, float)
    return _pyramid(float(mu), float(n[0]), float(n[1]), float(n[2])).copy()


@lru_cache(maxsize=256)
def _pyramid(mu: float, nx: float, ny: float, nz: float) -> np.ndarray:
    n = np.array([nx, ny, nz])
    n = n / np.linalg.norm(n)
    t1 = cross(n, [0.0, 1.0, 0.0] if abs(n[0]) > 0.9 else [1.0, 0.0, 0.0])
    t1 = cross(t1, n)
    t1 /= np.linalg.norm(t1)
    t2 = cross(n, t1)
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


def generalized_moment(m, d, body: int, moment_world) -> np.ndarray:
    """J_r^T tau of a pure moment (world axes) applied to ``body`` (kinematics in d)."""
    jacr = np.zeros((3, m.nv))
    mujoco.mj_jacBody(m, d, None, jacr, body)
    return jacr.T @ np.asarray(moment_world, float)


def distribute_prop(centre, grips, bearing, mu: float, wrench) -> dict:
    """Contact forces on a held prop that supply the wrench it needs from the body.

    ``centre``: the prop's centre of mass (world). ``wrench``: (force, moment about the
    centre) the body must apply, i.e. m (a - g) and 0. ``grips``: [(site, body, point)], a
    palm wrapped round the prop: a bilateral force and a moment (scaled by
    GRIP_MOMENT_ARM_M so it is weighed like a force). ``bearing``: [(site, body, point,
    push)], a patch point touching the prop part without a grip: a force in the friction
    pyramid about ``push`` (the direction in which the body pushes the prop).

    Lexicographic: (1) NNLS, the smallest residual; (2) the smallest grip forces and
    moments that keep that supplied wrench, so a load-bearing contact (bar on the upper
    back) carries what it can and the hands only the rest; (3) with the grips fixed, the
    minimum-norm pyramid coefficients, shared between symmetric points. Returns the
    forces and moments ON THE PROP and the residual wrench (force N, moment N m).
    """
    c = np.asarray(centre, float)
    b = np.asarray(wrench, float)
    cols, owners = [], []          # owners: ("f", k, direction) or ("m", k, direction)
    for k, (_, _, p) in enumerate(grips):
        r = np.asarray(p, float) - c
        for e in np.vstack([np.eye(3), -np.eye(3)]):
            cols.append(np.concatenate([e, cross(r, e)]))
            owners.append(("gf", k, e))
        for e in np.vstack([np.eye(3), -np.eye(3)]):
            cols.append(np.concatenate([np.zeros(3), GRIP_MOMENT_ARM_M * e]))
            owners.append(("gm", k, GRIP_MOMENT_ARM_M * e))
    ng = len(cols)
    for k, (_, _, p, push) in enumerate(bearing):
        r = np.asarray(p, float) - c
        for e in pyramid(mu, push):
            cols.append(np.concatenate([e, cross(r, e)]))
            owners.append(("b", k, e))
    out = {"forces": [], "moments": []}
    if not cols:
        out.update(residual_force=float(np.linalg.norm(b[:3])), residual_moment=float(np.linalg.norm(b[3:])))
        return out
    A = np.array(cols).T
    k = A.shape[1]
    x, _ = nnls(A, b, maxiter=50 * k)
    target = A @ x
    T = TIE_BREAK_WEIGHT
    if ng:
        sel = np.zeros((ng, k))
        sel[:, :ng] = np.eye(ng)
        x, _ = nnls(np.vstack([T * A, sel]), np.concatenate([T * target, np.zeros(ng)]), maxiter=50 * k)
    if k > ng:
        As = A[:, ng:]
        rest = target - A[:, :ng] @ x[:ng]
        xs, _ = nnls(np.vstack([T * As, np.eye(k - ng)]), np.concatenate([T * rest, np.zeros(k - ng)]),
                     maxiter=50 * k)
        x = np.concatenate([x[:ng], xs])
    r = b - A @ x
    gf = [np.zeros(3) for _ in grips]
    gm = [np.zeros(3) for _ in grips]
    bf = [np.zeros(3) for _ in bearing]
    for (kind, j, e), v in zip(owners, x):
        {"gf": gf, "gm": gm, "b": bf}[kind][j] += v * e
    for (site, body, p), f, tau in zip(grips, gf, gm):
        out["forces"].append((site, body, np.asarray(p, float), f))
        out["moments"].append((site, body, tau))
    for (site, body, p, _), f in zip(bearing, bf):
        out["forces"].append((site, body, np.asarray(p, float), f))
    out.update(residual_force=float(np.linalg.norm(r[:3])), residual_moment=float(np.linalg.norm(r[3:])))
    return out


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
