"""Static optimization (level B): muscle activations that make the joint torques.

Per frame, in independent coordinates (coupled joints reduced by virtual work):

    minimize   sum(a^2) + sum(b^2) + w * sum(r^2)
    subject to R (T0 + a (T1 - T0)) + S b + r = tau,   0 <= a, b <= 1

with T0 the passive tension and T1 the tension at full activation of each
muscle at its current length and velocity (MuJoCo muscle curves, rigid tendon),
R the torque per newton of tension and r the reserve torques. S b are the
end-stop reactions of dofs held on a range end (see ``STOP_TOL_DEG``). The
equality is eliminated (r = tau - R T(a) - S b); with x = (a, b),
M = [R diag(T1 - T0), S] and c = tau - R T0 the problem is the bounded least
squares  min |x|^2 + w |M x - c|^2,  0 <= x <= 1.

It is solved through its dual, which has one unknown per joint coordinate (77)
instead of one per muscle (416). The optimality conditions are x = clip(M^T y, 0, 1)
with y = w (c - M x), i.e. the root of

    F(y) = y / w + M clip(M^T y, 0, 1) - c,

the gradient of a strongly convex, piecewise-quadratic function. A semismooth
Newton method with an exact line search (fixed order, no randomness), started
from the unbounded solution, identifies which muscles are silent, saturated or
free; the activations are then solved in the primal for that pattern and accepted
only when they satisfy the optimality conditions (``kkt_error``) to 1e-7.

It is about 10x faster than scipy's ``lsq_linear(method="bvls")``, which the
spike used first and which stops early on frames with large reserves: its
relative cost-change test fires while some activations are still off their
optimum by up to 0.85 (tested: this solver's cost is never higher).
"""

from __future__ import annotations

import dataclasses

import mujoco
import numpy as np

from .dynamics import coupling_jacobian
from .model import Body

RESERVE_WEIGHT = 1.0e4  # (N m)^-2: one N m of reserve costs as much as 100 muscles at full activation
# End stops. Inverse dynamics runs with constraints disabled, which drops joint-limit
# reactions; a joint held on its limit (a locked elbow or knee) would hand the stop's load
# to the muscles. A dof within STOP_TOL_DEG of a range end gets a one-sided reaction
# torque (into the range only, up to STOP_MAX_NM), costed like an activation of
# torque / STOP_MAX_NM: nearly free, so a passive stop carries what it can.
STOP_TOL_DEG = 0.1
STOP_MAX_NM = 1.0e3


@dataclasses.dataclass
class MuscleSystem:
    names: list[str]
    R: np.ndarray  # (n_ind, nu) torque per newton of tension
    T0: np.ndarray  # (nu,) passive tension, N
    T1: np.ndarray  # (nu,) tension at full activation, N
    cols: list[int]  # independent dof index of each row
    stop_sign: np.ndarray | None = None  # (n_ind,) +1 on the lower stop, -1 on the upper, 0 free

    @property
    def nu(self) -> int:
        return len(self.names)

    def index(self, name: str) -> int:
        return self.names.index(name)

    def torque(self, a: np.ndarray) -> np.ndarray:
        return self.R @ (self.T0 + a * (self.T1 - self.T0))


@dataclasses.dataclass
class Solution:
    activation: np.ndarray
    reserve: np.ndarray
    active_tension: np.ndarray
    stop_torque: np.ndarray  # (n_ind,) end-stop reaction torque per independent dof


def end_stops(body: Body, qpos: np.ndarray, cols: list[int]) -> np.ndarray:
    """+1 for a dof on (or past) its lower range end, -1 on its upper end, else 0."""
    m = body.model
    tol = np.radians(STOP_TOL_DEG)
    sign = np.zeros(len(cols))
    for k, dof in enumerate(cols):
        j = m.dof_jntid[dof]
        if not m.jnt_limited[j] or m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        q = qpos[m.jnt_qposadr[j]]
        lo, hi = m.jnt_range[j]
        sign[k] = 1.0 if q <= lo + tol else (-1.0 if q >= hi - tol else 0.0)
    return sign


def problem(sys: MuscleSystem, tau: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(M, c) of  min |x|^2 + w |M x - c|^2  on [0, 1]: one column per muscle (its torque at
    full activation above passive), then one per end stop (STOP_MAX_NM into the range)."""
    M = sys.R * (sys.T1 - sys.T0)
    if sys.stop_sign is not None and np.any(sys.stop_sign):
        k = np.flatnonzero(sys.stop_sign)
        S = np.zeros((len(tau), len(k)))
        S[k, np.arange(len(k))] = STOP_MAX_NM * sys.stop_sign[k]
        M = np.hstack([M, S])
    return M, tau - sys.R @ sys.T0


def muscle_system(body: Body, qpos: np.ndarray, qvel: np.ndarray,
                  strength: dict[str, float] | None = None) -> MuscleSystem:
    """Muscle torque model at a state. ``strength`` scales the active tension of whole
    anatomical groups (what-if analysis only; the model itself is never edited)."""
    m, d = body.model, body.data
    body.check_couplings(qpos)
    d.qpos[:] = qpos
    d.qvel[:] = qvel
    mujoco.mj_fwdPosition(m, d)
    mujoco.mj_fwdVelocity(m, d)
    moment = np.zeros((m.nu, m.nv))
    mujoco.mju_sparse2dense(moment, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind)
    G, cols = coupling_jacobian(body, qpos)
    T0 = np.empty(m.nu)
    T1 = np.empty(m.nu)
    for i in range(m.nu):
        L, V = d.actuator_length[i], d.actuator_velocity[i]
        lr, acc0 = m.actuator_lengthrange[i], m.actuator_acc0[i]
        bias = mujoco.mju_muscleBias(L, lr, acc0, m.actuator_biasprm[i, :9])
        gain = mujoco.mju_muscleGain(L, V, lr, acc0, m.actuator_gainprm[i, :9])
        T0[i] = -bias
        T1[i] = -(bias + gain)
    names = [m.actuator(i).name for i in range(m.nu)]
    if strength:
        from .muscles import group_of

        for i, n in enumerate(names):
            f = strength.get(group_of(n), 1.0)
            T1[i] = T0[i] + f * (T1[i] - T0[i])
    return MuscleSystem(names, -(moment @ G).T, T0, T1, cols, end_stops(body, qpos, cols))


def passive_tension(body: Body, qpos: np.ndarray, names: list[str]) -> np.ndarray:
    sys = muscle_system(body, qpos, np.zeros(body.model.nv))
    return np.array([sys.T0[sys.index(n)] for n in names])


MAX_NEWTON_STEPS = 500
KKT_TOL = 1e-7  # activation units


def _exact_step(y: np.ndarray, d: np.ndarray, M: np.ndarray, c: np.ndarray, w: float) -> float:
    """Exact minimizer t > 0 of the dual along ``y + t d``.

    Along the line the dual's derivative is piecewise linear and increasing in t, with
    breakpoints where a muscle starts or stops saturating; the root is found exactly on
    the segment where the derivative changes sign. (An Armijo test on the dual value
    fails here: the value reaches 1e9 while the decrease near the solution is < 1e-6.)
    """
    s, e = M.T @ y, M.T @ d
    a0, b0 = float(d @ y / w - c @ d), float(d @ d / w)
    with np.errstate(divide="ignore", invalid="ignore"):
        bp = np.concatenate([-s / e, (1.0 - s) / e])
    bp = np.unique(bp[np.isfinite(bp) & (bp > 0.0)])
    if len(bp):
        vals = a0 + bp * b0 + np.clip(s[None, :] + bp[:, None] * e[None, :], 0.0, 1.0) @ e
        k = int(np.searchsorted(vals >= 0.0, True))  # first breakpoint with derivative >= 0
    else:
        k = 0
    t0 = 0.0 if k == 0 else float(bp[k - 1])
    v0 = a0 + t0 * b0 + float(e @ np.clip(s + t0 * e, 0.0, 1.0))
    if v0 >= 0.0:
        return t0
    mid = t0 + (1.0 if k == len(bp) else 0.5 * (float(bp[k]) - t0))
    free = (s + mid * e > 0.0) & (s + mid * e < 1.0)
    slope = b0 + float(e[free] @ e[free])
    return t0 - v0 / slope


def _primal(M: np.ndarray, c: np.ndarray, w: float, pattern: np.ndarray) -> np.ndarray:
    """Activations for a given set of silent (-1), saturated (+1) and free (0) muscles.

    Solved in the primal, where the unknowns are O(1): the dual unknowns reach 1e6 on
    frames with large reserves and lose the precision the free activations need.
    """
    a = (pattern > 0).astype(float)
    F = pattern == 0
    if F.any():
        Mf = M[:, F]
        rhs = c - M @ a
        a[F] = np.linalg.solve(np.eye(int(F.sum())) + w * Mf.T @ Mf, w * Mf.T @ rhs)
    return a


def kkt_error(M: np.ndarray, c: np.ndarray, w: float, a: np.ndarray) -> float:
    """Largest violation of the optimality conditions a = clip(w M^T (c - M a), 0, 1)."""
    return float(np.max(np.abs(a - np.clip(w * M.T @ (c - M @ a), 0.0, 1.0))))


def solve(sys: MuscleSystem, tau: np.ndarray, w: float = RESERVE_WEIGHT) -> Solution:
    M, c = problem(sys, tau)
    x = solve_box(M, c, w)
    a = x[:sys.nu]
    stop = M[:, sys.nu:] @ x[sys.nu:]
    return Solution(a, tau - sys.torque(a) - stop, a * (sys.T1 - sys.T0), stop)


def solve_box(M: np.ndarray, c: np.ndarray, w: float = RESERVE_WEIGHT) -> np.ndarray:
    """argmin |x|^2 + w |M x - c|^2 on [0, 1]."""
    n = len(c)
    # The dual Newton iteration finds which columns are silent, saturated or free; x is
    # then solved in the primal for that pattern and accepted when it meets the
    # optimality conditions to KKT_TOL.
    y = np.linalg.solve(np.eye(n) / w + M @ M.T, c)  # nothing silent or saturated
    last = None
    for _ in range(MAX_NEWTON_STEPS):
        s = M.T @ y
        pattern = np.where(s <= 0.0, -1, np.where(s >= 1.0, 1, 0)).astype(np.int8)
        if last is not None and np.array_equal(pattern, last):
            x = _primal(M, c, w, pattern)
            if kkt_error(M, c, w, x) <= KKT_TOL:
                return x
        last = pattern
        g = y / w + M @ np.clip(s, 0.0, 1.0) - c
        free = pattern == 0
        Mf = M[:, free]
        J = np.eye(n) / w + Mf @ Mf.T
        dj = 1.0 / np.sqrt(np.diag(J))  # Jacobi scaling: rows with no free column are 1e8 x smaller
        step = -dj * np.linalg.solve(dj[:, None] * J * dj[None, :], dj * g)
        y = y + _exact_step(y, step, M, c, w) * step
    x = _primal(M, c, w, last)
    raise RuntimeError(f"static optimization did not converge (KKT error {kkt_error(M, c, w, x):.3g})")
