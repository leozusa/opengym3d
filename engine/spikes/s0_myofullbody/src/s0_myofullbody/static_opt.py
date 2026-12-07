"""Static optimization (level B): muscle activations that make the joint torques.

Per frame, in independent coordinates (coupled joints reduced by virtual work):

    minimize   sum(a^2) + w * sum(r^2)
    subject to R (T0 + a (T1 - T0)) + r = tau,   0 <= a <= 1

with T0 the passive tension and T1 the tension at full activation of each
muscle at its current length and velocity (MuJoCo muscle curves, rigid tendon),
R the torque per newton of tension and r the reserve torques. The equality is
eliminated (r = tau - R T(a)) and the bounded least squares solved with
scipy ``lsq_linear``.
"""

from __future__ import annotations

import dataclasses

import mujoco
import numpy as np
from scipy.optimize import lsq_linear

from .dynamics import coupling_jacobian
from .model import Body

RESERVE_WEIGHT = 1.0e4  # (N m)^-2: one N m of reserve costs as much as 100 muscles at full activation


@dataclasses.dataclass
class MuscleSystem:
    names: list[str]
    R: np.ndarray  # (n_ind, nu) torque per newton of tension
    T0: np.ndarray  # (nu,) passive tension, N
    T1: np.ndarray  # (nu,) tension at full activation, N
    cols: list[int]  # independent dof index of each row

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
    return MuscleSystem(names, -(moment @ G).T, T0, T1, cols)


def passive_tension(body: Body, qpos: np.ndarray, names: list[str]) -> np.ndarray:
    sys = muscle_system(body, qpos, np.zeros(body.model.nv))
    return np.array([sys.T0[sys.index(n)] for n in names])


def solve(sys: MuscleSystem, tau: np.ndarray, w: float = RESERVE_WEIGHT) -> Solution:
    dT = sys.T1 - sys.T0
    sw = np.sqrt(w)
    A = np.vstack([np.eye(sys.nu), sw * (sys.R * dT)])
    b = np.concatenate([np.zeros(sys.nu), sw * (tau - sys.R @ sys.T0)])
    res = lsq_linear(A, b, bounds=(0.0, 1.0), method="bvls", tol=1e-12, max_iter=5000)
    a = np.clip(res.x, 0.0, 1.0)
    return Solution(a, tau - sys.torque(a), a * dT)
