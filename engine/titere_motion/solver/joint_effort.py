"""The joint torques of a dynamic spec's frames, as rows of the trajectory (solver.trajectory).

The same torque the dynamics gate judges: the inverse dynamics of the frame (its own pose and the two beside it), less
what the floor and the held loads pass to the body through their contacts, shared as physics.contacts shares them.
Its derivative takes the sharing as it is at the frame: each contact's force follows the whole's in the
proportion it has now, and keeps pointing where it points while the joints move under it (the lever arms change).

Rows, per direction a joint is judged in (joint_torque_capacity, and the axes the dynamics table bounds, effort.axes):

    hard   under TORQUE_FRACTION of the gate's fail line (mean + 2 SD)
    soft   under the population's mean, where the gate starts to warn
    effort every torque small for its joint: of two ways to move alike, the one that costs less"""

from __future__ import annotations

import mujoco
import numpy as np

from titere_motion.gates.dynamics import capacity
from titere_motion.gates.fast_effort import axes

TORQUE_FRACTION = 0.93
HARD_WEIGHT = 30.0              # per share of the fail line beyond it
SOFT_WEIGHT = 0.6               # per share of the mean beyond it
EFFORT_WEIGHT = 0.02            # per share of the mean


def identity() -> dict:
    return {k: v for k, v in sorted(globals().items()) if k.isupper()}


class JointEffort:
    def __init__(self, trajectory):
        self.t, self.s = trajectory, trajectory.s
        self.q = self.s.torque
        self.m = self.q.m
        self.d = mujoco.MjData(self.m)
        # (dof address, direction, capacity entry, times it)
        self.entries = [(dof, sgn, e, 1.0) for _, dof, sgn, e, _ in self.q.entries]
        self.entries += [(self.s.model.dadr[nm], sgn, e, times) for _, names, signs, e, times in axes(self.s.model, self.q.sex)
                         for nm in names for sgn in signs]
        self.dofs = np.array(sorted({e[0] for e in self.entries}))
        self.at = {int(k): i for i, k in enumerate(self.dofs)}
        joint = self.m.dof_jntid[self.dofs]
        self.joint, self.body = joint, self.m.jnt_bodyid[joint]
        self.stop = {int(k): i for i, k in enumerate(self.q.dofs)}
        parent = self.m.body_parentid
        self.above = np.zeros((self.m.nbody, len(self.dofs)), bool)        # body -> the judged joints it hangs from
        for b in range(self.m.nbody):
            c = b
            while c > 0:
                self.above[b] |= self.body == c
                c = int(parent[c])

    def rows(self, i: int, q, v, a, acc: dict, tau_jac, wrench_jac, acc_jac: dict):
        """[(J (k, 3, nv), r (k,), equality?)] of frame i. ``tau_jac`` (judged, 3, nv): of the inverse dynamics alone;
        ``wrench_jac`` (6, 3, nv): of what the floor gives, about the world's origin; ``acc_jac``: of each load's force."""
        act = self.q.active(q, (v, a, acc))[self.dofs]
        forces, turns, ground = self.q.applied
        J = tau_jac.copy()
        J[:, 1] -= self.lever(q, forces + ground, turns)
        for name, D in acc_jac.items():
            own = [(b, p, f) for b, p, f, n in self.q.load_points if n == name]
            if own:
                J += np.einsum("ab,bcd->acd", self.follow(q, own, np.mean([p for _, p, _ in own], axis=0), 3), D)
        if ground:
            J -= np.einsum("ab,bcd->acd", self.follow(q, ground, np.zeros(3), 6), wrench_jac)
        hard, soft, effort = [], [], []
        spine = float(np.degrees(q[self.s.model.qadr["lumbar_flex"]] + q[self.s.model.qadr["thoracic_flex"]]))
        ang = np.degrees(q[self.q.qadr])
        for dof, sgn, e, times in self.entries:
            k, h = self.at[int(dof)], self.stop[int(dof)]
            mean, sd = (times * x for x in capacity(e, self.q.sex, spine if "posture" in e else None))
            line = mean + self.q.fail_sd * sd
            x = sgn * act[k]
            near = ang[h] >= self.q.hi[h] - 1.0 if sgn < 0 else ang[h] <= self.q.lo[h] + 1.0
            if near:
                continue                                  # the end stop carries a torque that way
            hard.append((sgn * J[k] * HARD_WEIGHT / line, HARD_WEIGHT * (x / line - TORQUE_FRACTION)))
            soft.append((sgn * J[k] * SOFT_WEIGHT / mean, SOFT_WEIGHT * (x / mean - 1.0)))
            if x > 0.0:
                effort.append((sgn * J[k] * EFFORT_WEIGHT / mean, EFFORT_WEIGHT * x / mean))
        out = []
        for group, eq in ((hard + soft, False), (effort, True)):
            if group:
                out.append((np.array([g[0] for g in group]), np.array([g[1] for g in group]), eq))
        return out

    def lever(self, q, forces: list, turns: list) -> np.ndarray:
        """(judged, nv) derivative of the contacts' torque about each joint as the pose changes under forces that do not."""
        Q = self.s.kin.perturbed(q)
        m, d = self.m, self.d
        out = np.zeros((len(Q), len(self.dofs)))
        local = None
        for k, x in enumerate(Q):
            d.qpos[:] = x
            mujoco.mj_kinematics(m, d)
            ax, o = d.xaxis[self.joint], d.xanchor[self.joint]
            if local is None:
                local = [d.xmat[b].reshape(3, 3).T @ (p - d.xpos[b]) for b, p, _ in forces]
            for (b, _, f), lp in zip(forces, local):
                r = d.xpos[b] + d.xmat[b].reshape(3, 3) @ lp - o
                mom = np.stack([r[:, 1] * f[2] - r[:, 2] * f[1], r[:, 2] * f[0] - r[:, 0] * f[2],
                                r[:, 0] * f[1] - r[:, 1] * f[0]], axis=1)
                out[k] += self.above[b] * np.sum(ax * mom, axis=1)
            for b, tau in turns:
                out[k] += self.above[b] * (ax @ tau)
        from titere_motion.solver import settings
        return ((out[1:] - out[0]) / settings.FD_EPS).T

    def follow(self, q, forces: list, origin, dims: int) -> np.ndarray:
        """(judged, dims) torque about each joint per unit of the whole force (and moment about ``origin``), shared
        over the points in the proportion they carry now."""
        m, d = self.m, self.d
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        ax, o = d.xaxis[self.joint], d.xanchor[self.joint]
        size = np.array([np.linalg.norm(f) for _, _, f in forces])
        if size.sum() <= 1e-9:
            return np.zeros((len(self.dofs), dims))
        share = np.repeat(size / size.sum(), 3)
        A = np.zeros((6, 3 * len(forces)))
        T = np.zeros((len(self.dofs), 3 * len(forces)))
        for k, (b, p, _) in enumerate(forces):
            r = p - origin
            A[:3, 3 * k:3 * k + 3] = np.eye(3)
            A[3:, 3 * k:3 * k + 3] = np.array([[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]])
            T[:, 3 * k:3 * k + 3] = self.above[b][:, None] * np.cross(ax, p - o)
        A = A[:dims]
        return T @ (share[:, None] * A.T) @ np.linalg.pinv(A @ (share[:, None] * A.T), rcond=1e-6)
