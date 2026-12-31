"""Whole-body inverse dynamics of a compiled motion with gravity, declared loads and contacts.

Per frame:
  1. velocities and accelerations by central finite differences of the poses
     (mj_differentiatePos for the free root);
  2. ``mj_inverse`` with constraints disabled: the generalized force of the motion;
  3. declared loads: a movable prop (barbell, dumbbell) of mass m whose centre moves
     with acceleration a needs the wrench (m (a - g), 0 about its centre) from the body
     (its rotational inertia is ignored). physics.contacts.distribute_prop shares it
     over the prop's contacts on that frame: a grip (palm on a barbell or dumbbell) is
     bilateral and may pass a moment; a load-bearing contact without a grip (bar on the
     upper back) pushes through the patch points touching the prop part, inside their
     friction pyramids. Load-bearing contacts take what they can first, grips the rest.
     The body receives the opposite forces and moments (J^T f moved to the right-hand
     side); what no contact can supply is the prop's residual. A movable prop with no
     body contact on a frame (set down, released) needs the same wrench from what it
     rests on: its lowest points within the floor's contact band
     (gates.context.Context.prop_floor_points) push up inside their friction pyramids,
     and the floor's forces never reach the body. A prop resting on nothing keeps the
     whole m (a - g) as its residual;
  4. support contacts (floor, bench pad) on their load-bearing patch points (in the
     height band and over the pad), friction pyramid, two-stage NNLS
     (physics.contacts.distribute); the remainder on the root rows is the residual;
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
FLOOR_NORMAL = np.array([0.0, 0.0, 1.0])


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
        "prop_residual_force": {k: np.full(n, np.nan) for k, p in model.props.items() if p.movable},
        "prop_residual_moment": {k: np.full(n, np.nan) for k, p in model.props.items() if p.movable},
        "prop_required_force": {k: np.full(n, np.nan) for k, p in model.props.items() if p.movable},
        # what carries each movable prop per frame: "body" (a contact on it is active), "floor"
        # (no body contact; resting points on the floor) or "none" (no body contact, nothing under it)
        "prop_support": {k: [None] * n for k, p in model.props.items() if p.movable},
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
            held = [c for c in active if c.prop == pname]
            wrench = np.concatenate([prop.mass_kg * (prop_acc[pname][i] - GRAVITY), np.zeros(3)])
            out["prop_required_force"][pname][i] = float(np.linalg.norm(wrench[:3]))
            if not held:
                floor = [("floor", -1, w, FLOOR_NORMAL) for w in ctx.prop_floor_points(pname, i)]
                sol = contacts.distribute_prop(d.xpos[prop.body].copy(), [], floor, mu, wrench)
                out["prop_residual_force"][pname][i] = sol["residual_force"]
                out["prop_residual_moment"][pname][i] = sol["residual_moment"]
                out["prop_support"][pname][i] = "floor" if floor else "none"
                continue
            out["prop_support"][pname][i] = "body"
            grips, bearing = [], []
            for c in held:
                sid = model.sites[c.site]
                if ctx.is_grip(c):
                    grips.append((c.site, int(m.site_bodyid[sid]), d.site_xpos[sid].copy()))
                else:
                    bearing += [(c.site, body, w, push) for body, _, w, _, push in ctx.prop_bearing_points(c, i)]
            sol = contacts.distribute_prop(d.xpos[prop.body].copy(), grips, bearing, mu, wrench)
            on_body = {}
            for site, body, point, f in sol["forces"]:
                ext += contacts.generalized_force(m, d, body, point, -f)
                on_body[site] = on_body.get(site, np.zeros(3)) - f
            moments = {}
            for site, body, tau in sol["moments"]:
                ext += contacts.generalized_moment(m, d, body, -tau)
                moments[site] = (-tau).tolist()
            out["prop_residual_force"][pname][i] = sol["residual_force"]
            out["prop_residual_moment"][pname][i] = sol["residual_moment"]
            loads[pname] = {"force_on_body": {k: v.tolist() for k, v in sorted(on_body.items())},
                            "moment_on_body": dict(sorted(moments.items())),
                            "sites": sorted({c.site for c in held}),
                            "residual_force": sol["residual_force"], "residual_moment": sol["residual_moment"]}
        points = []
        for c in active:
            normal = ctx.support_normal(c, i)
            if normal is None:
                continue
            for body, _, w in ctx.support_points(c, i):
                points.append((body, w, normal, contacts.support_cost(c)))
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
