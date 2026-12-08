"""Batch forward kinematics: one pose and its finite-difference perturbations.

The solver linearizes every task by finite differences: the pose q and nv poses
q (+) eps e_k (one per tangent direction, mj_integratePos for the free root) go through
mj_kinematics together, and each task computes its residual on the whole batch. Row 0 of
every array is the pose itself.
"""

from __future__ import annotations

import dataclasses

import mujoco
import numpy as np

from titere_motion.solver import settings


@dataclasses.dataclass
class Batch:
    qpos: np.ndarray          # (B, nq)
    xpos: np.ndarray          # (B, nbody, 3)
    xmat: np.ndarray          # (B, nbody, 9)
    xipos: np.ndarray         # (B, nbody, 3)
    site_xpos: np.ndarray     # (B, nsite, 3)
    site_xmat: np.ndarray     # (B, nsite, 9)
    geom_xpos: np.ndarray     # (B, ngeom, 3)
    geom_xmat: np.ndarray     # (B, ngeom, 9)
    joints: dict              # hinge name -> (B,) degrees
    eps: float

    @property
    def size(self) -> int:
        return self.qpos.shape[0]

    def points(self, body: int, local) -> np.ndarray:
        """(B, 3) world positions of a body-local point."""
        R = self.xmat[:, body].reshape(-1, 3, 3)
        return self.xpos[:, body] + R @ np.asarray(local, float)

    def jac(self, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(value at the pose (k,), Jacobian (k, nv)) of a residual computed on the batch (B, k)."""
        r = np.asarray(r, float).reshape(self.size, -1)
        return r[0], ((r[1:] - r[0]) / self.eps).T


class Kinematics:
    def __init__(self, model):
        self.model = model
        self.m = model.mj
        self.d = mujoco.MjData(self.m)
        self.nv = self.m.nv
        self.hinges = [(n, model.qadr[n]) for n in model.dof_names]
        self.body_mass = np.array(self.m.body_mass)
        pelvis = model.segments["pelvis"]
        # bodies of the subject (the pelvis subtree), for the centre of mass
        self.subject = np.array([b for b in range(self.m.nbody)
                                 if b == pelvis or self._under(b, pelvis)], int)
        self.total_mass = float(self.body_mass[self.subject].sum())

    def _under(self, b: int, root: int) -> bool:
        while b > 0:
            b = int(self.m.body_parentid[b])
            if b == root:
                return True
        return False

    def perturbed(self, q: np.ndarray) -> np.ndarray:
        """(1 + nv, nq): q and its perturbations along each tangent direction."""
        eps = settings.FD_EPS
        out = np.repeat(q[None, :], self.nv + 1, axis=0)
        v = np.zeros(self.nv)
        for k in range(self.nv):
            v[:] = 0.0
            v[k] = eps
            mujoco.mj_integratePos(self.m, out[k + 1], v, 1.0)
        return out

    def batch(self, q: np.ndarray, prop_poses: dict | None = None, perturb: bool = True) -> Batch:
        Q = self.perturbed(q) if perturb else q[None, :].copy()
        B = Q.shape[0]
        m, d = self.m, self.d
        for name, (pos, quat) in (prop_poses or {}).items():
            p = self.model.props[name]
            d.mocap_pos[p.mocap] = pos
            d.mocap_quat[p.mocap] = quat
        xpos = np.empty((B, m.nbody, 3))
        xmat = np.empty((B, m.nbody, 9))
        xipos = np.empty((B, m.nbody, 3))
        sp = np.empty((B, m.nsite, 3))
        sm = np.empty((B, m.nsite, 9))
        gp = np.empty((B, m.ngeom, 3))
        gm = np.empty((B, m.ngeom, 9))
        for i in range(B):
            d.qpos[:] = Q[i]
            mujoco.mj_kinematics(m, d)
            xpos[i] = d.xpos
            xmat[i] = d.xmat
            xipos[i] = d.xipos
            sp[i] = d.site_xpos
            sm[i] = d.site_xmat
            gp[i] = d.geom_xpos
            gm[i] = d.geom_xmat
        joints = {n: np.degrees(Q[:, a]) for n, a in self.hinges}
        return Batch(Q, xpos, xmat, xipos, sp, sm, gp, gm, joints, settings.FD_EPS)

    def com(self, b: Batch) -> np.ndarray:
        """(B, 3) centre of mass of the subject."""
        w = self.body_mass[self.subject]
        return np.einsum("k,bkj->bj", w, b.xipos[:, self.subject]) / self.total_mass

    def integrate(self, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
        out = q.copy()
        mujoco.mj_integratePos(self.m, out, dq, 1.0)
        return out
