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
symmetric contacts instead of landing on one foot. A palm that only rests on its
surface (lock ``none``: a supine bridge's hands) weighs REST_COST times as much in that
norm, so it carries what balance needs of it and no more. Whatever the contacts cannot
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
REST_COST = 10.0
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


def support_cost(contact) -> float:
    """Weight of a support contact's points in the load-sharing norm of ``distribute``: a palm
    without a lock rests, everything else bears."""
    return REST_COST if contact.lock == "none" and contact.site.startswith("palm_center.") else 1.0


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

    Lexicographic: (1) the smallest residual; (2) the smallest grip forces and moments that
    keep that supplied wrench, so a load-bearing contact (bar on the upper back) carries what
    it can and the hands only the rest; (3) with the grips fixed, the minimum-norm pyramid
    coefficients, shared between symmetric points. Returns the forces and moments ON THE PROP
    and the residual wrench (force N, moment N m).

    Grips are signed (bilateral) unknowns. With at least one grip they can supply any wrench
    (the residual is zero), and for the bearing coefficients x_b >= 0 the cheapest grips supply
    the rest r = b - A_b x_b with the minimum-norm solution x_g = A_g^T (A_g A_g^T)^-1 r, whose
    cost is r^T (A_g A_g^T)^-1 r: so (2) is one well-conditioned NNLS in x_b weighted by the
    Cholesky factor of (A_g A_g^T)^-1, then x_g in closed form.
    """
    c = np.asarray(centre, float)
    b = np.asarray(wrench, float)
    out = {"forces": [], "moments": []}
    if not grips and not bearing:
        out.update(residual_force=float(np.linalg.norm(b[:3])), residual_moment=float(np.linalg.norm(b[3:])))
        return out
    gcols = []
    for _, _, p in grips:
        r = np.asarray(p, float) - c
        for e in np.eye(3):
            gcols.append(np.concatenate([e, cross(r, e)]))
        for e in np.eye(3):
            gcols.append(np.concatenate([np.zeros(3), GRIP_MOMENT_ARM_M * e]))
    bcols, bown = [], []
    for k, (_, _, p, push) in enumerate(bearing):
        r = np.asarray(p, float) - c
        for e in pyramid(mu, push):
            bcols.append(np.concatenate([e, cross(r, e)]))
            bown.append((k, e))
    Ab = np.array(bcols).T if bcols else np.zeros((6, 0))
    nb = Ab.shape[1]
    T = TIE_BREAK_WEIGHT
    if gcols:
        Ag = np.array(gcols).T
        L = np.linalg.cholesky(np.linalg.inv(Ag @ Ag.T))
        if nb:
            xb, _ = nnls(L.T @ Ab, L.T @ b, maxiter=50 * nb)
        else:
            xb = np.zeros(0)
        xg = Ag.T @ np.linalg.solve(Ag @ Ag.T, b - Ab @ xb)
    else:
        xb, _ = nnls(Ab, b, maxiter=50 * nb)
        xg = np.zeros(0)
    if nb:
        supplied = Ab @ xb
        xb, _ = nnls(np.vstack([T * Ab, np.eye(nb)]), np.concatenate([T * supplied, np.zeros(nb)]), maxiter=50 * nb)
        if gcols:
            # the grips take up the tie-break's numerical slack
            xg = Ag.T @ np.linalg.solve(Ag @ Ag.T, b - Ab @ xb)
    res = b - Ab @ xb - (np.array(gcols).T @ xg if gcols else 0.0)
    for k, (site, body, p) in enumerate(grips):
        f = xg[6 * k:6 * k + 3]
        tau = GRIP_MOMENT_ARM_M * xg[6 * k + 3:6 * k + 6]
        out["forces"].append((site, body, np.asarray(p, float), f))
        out["moments"].append((site, body, tau))
    bf = [np.zeros(3) for _ in bearing]
    for (k, e), v in zip(bown, xb):
        bf[k] += v * e
    for (site, body, p, _), f in zip(bearing, bf):
        out["forces"].append((site, body, np.asarray(p, float), f))
    out.update(residual_force=float(np.linalg.norm(res[:3])), residual_moment=float(np.linalg.norm(res[3:])))
    return out


def guide_column(m, d, normal, holders) -> np.ndarray:
    """(nv,) generalized force on the body of 1 N of a rail pushing a guided bar along ``normal``
    (world), passed on through what holds the bar: ``holders`` [(body, world point)], in equal shares."""
    n = np.asarray(normal, float) / len(holders)
    return sum(generalized_force(m, d, body, p, n) for body, p in holders)


def distribute_rope(grips, knot, pull, own) -> dict:
    """distribute_prop for a rope's two strands: each pulls its hand along itself toward the clip (``knot``)
    and can do nothing else, so hands spread apart are also drawn together. ``pull``: the cable's
    force on the clip; ``own``: the force the rope's own mass needs, half from each hand. The strands'
    tensions are the non-negative ones that best balance the pull; the rest is the residual."""
    own = np.asarray(own, float)
    U = np.array([(np.asarray(knot) - p) / np.linalg.norm(np.asarray(knot) - p) for _, _, p in grips]).T
    t, _ = nnls(U, np.asarray(pull, float))
    return {"forces": [(site, body, np.asarray(p, float), own / len(grips) - t[k] * U[:, k])
                       for k, (site, body, p) in enumerate(grips)], "moments": [],
            "residual_force": float(np.linalg.norm(pull - U @ t)), "residual_moment": 0.0}


def distribute_strands(grips, forces, own) -> dict:
    """distribute_prop for a band whose two ends the hands hold: each hand opposes its own strand's pull
    (``forces``, left first) and carries half of what the band's mass needs (``own``)."""
    own = np.asarray(own, float)
    pull = {"L": forces[0], "R": forces[1]}
    return {"forces": [(site, body, np.asarray(p, float), own / len(grips) - pull[site[-1]]) for site, body, p in grips],
            "moments": [], "residual_force": 0.0, "residual_moment": 0.0}


def distribute(m, d, points, mu: float, b: np.ndarray, free: list | None = None) -> dict:
    """Support forces in the friction pyramids that best supply the root rows of ``b``.

    ``points``: [(body id, world point, normal[, cost])], the cost 1 unless given (support_cost).
    ``b``: generalized force the supports must supply (inverse dynamics minus known loads).
    ``free``: generalized forces (nv,) of unit outside forces of either sign that also help (a guided
    bar's rail): found with the support forces, at the same cost per newton, and returned as ``free`` (N).
    Kinematics in ``d`` match the pose.
    """
    rd = root_dofs(m)
    nv = m.nv
    if not points:
        r = b[rd].copy()
        return {"forces": np.zeros((0, 3)), "generalized": np.zeros(nv), "residual": r,
                "residual_force": float(np.linalg.norm(r[:3])), "residual_moment": float(np.linalg.norm(r[3:])),
                "required_force": float(np.linalg.norm(b[rd][:3]))}
    cols, edges, cost = [], [], []
    for body, p, normal, *w in points:
        cost += [float(w[0]) if w else 1.0] * 4
        E = pyramid(mu, normal)
        jac = point_jacobian(m, d, body, p)
        for e in E:
            cols.append(jac.T @ e)
        edges.append(E)
    for col in free or ():
        cols += [col, -col]
        cost += [1.0, 1.0]
    A = np.array(cols).T
    Ar, br = A[rd], b[rd]
    k = A.shape[1]
    beta, _ = nnls(Ar, br, maxiter=50 * k)
    target = Ar @ beta
    beta, _ = nnls(np.vstack([TIE_BREAK_WEIGHT * Ar, np.diag(cost)]),
                   np.concatenate([TIE_BREAK_WEIGHT * target, np.zeros(k)]), maxiter=50 * k)
    supplied = A @ beta
    r = br - supplied[rd]
    forces = np.array([beta[4 * i:4 * i + 4] @ E for i, E in enumerate(edges)])
    k0 = 4 * len(edges)
    return {
        **({"free": [float(beta[k0 + 2 * i] - beta[k0 + 2 * i + 1]) for i in range(len(free))]} if free else {}),
        "forces": forces,
        "generalized": supplied,
        "residual": r,
        "residual_force": float(np.linalg.norm(r[:3])),
        "residual_moment": float(np.linalg.norm(r[3:])),
        "required_force": float(np.linalg.norm(br[:3])),
    }


def support_level(points, mu: float, com, weight: float, forces: list) -> tuple[float, np.ndarray]:
    """(height, couple (2,)) of the supports' static reaction, for equipment.balance_point.

    ``points`` as in ``distribute`` [(body, world point, normal[, cost])]; ``com`` (3,) the centre of mass
    of the body and what it holds, ``weight`` (N) its weight, ``forces`` [(point, force)] the outside
    forces on it. The support forces inside the friction pyramids that hold it still are found as
    ``distribute`` finds them (smallest residual, then smallest norm); the height is where they carry the
    weight, on average, and the couple the moment (N m) of their horizontal parts about that height: a foot on
    the floor and a seat push at two heights, and a backrest pushes the back forward well above both."""
    pts = np.array([p[1] for p in points], float)
    if not len(pts):
        return 0.0, np.zeros(2)
    c = np.asarray(com, float)
    need = np.array([0.0, 0.0, weight, 0.0, 0.0, 0.0])
    for p, f in forces:
        need -= np.concatenate([f, cross(np.asarray(p) - c, f)])
    cols, cost = [], []
    for (_, _, normal, *w), p in zip(points, pts):
        cols += [np.concatenate([e, cross(p - c, e)]) for e in pyramid(mu, normal)]
        cost += [float(w[0]) if w else 1.0] * 4
    A = np.array(cols).T
    k = A.shape[1]
    beta, _ = nnls(A, need, maxiter=50 * k)
    beta, _ = nnls(np.vstack([TIE_BREAK_WEIGHT * A, np.diag(cost)]),
                   np.concatenate([TIE_BREAK_WEIGHT * (A @ beta), np.zeros(k)]), maxiter=50 * k)
    F = (A[:3] * beta).T.reshape(-1, 4, 3).sum(axis=1)
    up = float(F[:, 2].sum())
    height = float(F[:, 2] @ pts[:, 2] / up) if up > 1e-6 * weight else float(pts[:, 2].mean())
    return height, (pts[:, 2] - height) @ F[:, :2]


def hicks_limits(peak_external_force: float, com_height: float, force_fraction: float,
                 moment_fraction: float) -> tuple[float, float]:
    return force_fraction * peak_external_force, moment_fraction * com_height * peak_external_force
