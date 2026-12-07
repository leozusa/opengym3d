"""Whole-body inverse dynamics of a compiled motion with gravity, declared loads and contacts.

Per frame:
  1. velocities and accelerations by central finite differences of the poses
     (mj_differentiatePos for the free root);
  2. ``mj_inverse`` with constraints disabled: the generalized force of the motion;
  3. declared loads: a movable prop (barbell, dumbbell) of mass m whose centre moves
     with acceleration a needs m (a - g) from the body; the body receives
     m (g - a) shared equally by the sites in contact with it on that frame, applied
     at those sites (J^T f moved to the right-hand side);
  4. support contacts (floor, bench pad) on their patch points, friction pyramid,
     two-stage NNLS (physics.contacts.distribute); the remainder on the root rows is
     the residual;
  5. joint end stops: a DOF within the band of a model range end hands the torque
     pushing it further into the stop to the stop (up to its capacity); the rest is
     the active torque the muscles must make. A frame past an end stop is flagged,
     because inverse dynamics with constraints off would silently drop the stop force.
"""

from __future__ import annotations

import mujoco
import numpy as np

from titere_motion.physics import contacts

GRAVITY = np.array([0.0, 0.0, -9.81])


def finite_differences(m: mujoco.MjModel, qpos: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """qvel and qacc per frame: central differences inside, one-sided at the ends."""
    n = qpos.shape[0]
    step = np.zeros((max(n - 1, 0), m.nv))
    for i in range(n - 1):
        mujoco.mj_differentiatePos(m, step[i], dt, qpos[i], qpos[i + 1])
    qvel = np.zeros((n, m.nv))
    qacc = np.zeros((n, m.nv))
    if n == 1:
        return qvel, qacc
    qvel[0], qvel[-1] = step[0], step[-1]
    for i in range(1, n - 1):
        qvel[i] = 0.5 * (step[i - 1] + step[i])
        qacc[i] = (step[i] - step[i - 1]) / dt
    if n > 2:
        qacc[0], qacc[-1] = qacc[1], qacc[-2]
    return qvel, qacc


def point_acc(p: np.ndarray, dt: float) -> np.ndarray:
    """Second difference of a point trajectory (n, 3), ends copied from their neighbours."""
    n = p.shape[0]
    a = np.zeros_like(p)
    if n < 3:
        return a
    a[1:-1] = (p[2:] - 2 * p[1:-1] + p[:-2]) / dt ** 2
    a[0], a[-1] = a[1], a[-2]
    return a


def run(ctx, mu: float, band_deg: float, stop_capacity: float) -> dict:
    """Inverse dynamics of every frame of ``ctx`` (gates.context.Context)."""
    model, motion = ctx.model, ctx.motion
    m = model.mj
    d = mujoco.MjData(m)
    dt = 1.0 / motion.fps
    qvel, qacc = finite_differences(m, ctx.qpos, dt)
    prop_acc = {k: point_acc(p, dt) for k, (p, _) in motion.prop_poses.items()}
    rd = model.root_dofs
    n = motion.n
    out = {
        "residual_force": np.zeros(n), "residual_moment": np.zeros(n), "required_force": np.zeros(n),
        "tau": np.zeros((n, m.nv)), "active": np.zeros((n, m.nv)), "stop": np.zeros((n, m.nv)),
        "support_force": np.zeros(n), "loads": [],
    }
    dof_idx = {name: model.dadr[name] for name in model.dof_names}
    lo = {name: model.range_deg[name][0] for name in model.dof_names}
    hi = {name: model.range_deg[name][1] for name in model.dof_names}
    for i in range(n):
        model.forward(ctx.qpos[i], motion.prop_pose(i), d=d)
        qfrc = contacts.inverse_dynamics(m, d, ctx.qpos[i], qvel[i], qacc[i])  # kinematics stay in d
        ext = np.zeros(m.nv)
        loads = {}
        active = motion.active_contacts(i)
        for pname, prop in model.props.items():
            if not prop.movable:
                continue
            holders = [c.site for c in active if c.prop == pname]
            if not holders:
                continue
            f = prop.mass_kg * (GRAVITY - prop_acc[pname][i]) / len(holders)
            for site in holders:
                sid = model.sites[site]
                ext += contacts.generalized_force(m, d, int(m.site_bodyid[sid]), d.site_xpos[sid], f)
            loads[pname] = {"force_per_site": f.tolist(), "sites": holders}
        points = []
        for c in active:
            normal = ctx.support_normal(c, d)
            if normal is None:
                continue
            for body, local in model.patch(c.site):
                points.append((body, model.world(d, body, local), normal))
        b = qfrc - ext
        sol = contacts.distribute(m, d, points, mu, b)
        tau = b - sol["generalized"]
        stop = np.zeros(m.nv)
        for name, k in dof_idx.items():
            ang = np.degrees(ctx.qpos[i][model.qadr[name]])
            if ang >= hi[name] - band_deg and tau[k] < 0:      # stop pushes back toward lower angles
                stop[k] = max(tau[k], -stop_capacity)
            elif ang <= lo[name] + band_deg and tau[k] > 0:
                stop[k] = min(tau[k], stop_capacity)
        act = tau - stop
        act[rd] = 0.0
        out["residual_force"][i] = sol["residual_force"]
        out["residual_moment"][i] = sol["residual_moment"]
        out["required_force"][i] = sol["required_force"]
        out["tau"][i] = tau
        out["stop"][i] = stop
        out["active"][i] = act
        out["support_force"][i] = float(np.linalg.norm(sol["forces"].sum(axis=0))) if len(sol["forces"]) else 0.0
        out["loads"].append(loads)
    return out
