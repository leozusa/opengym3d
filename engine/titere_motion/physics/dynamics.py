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
     A cable or a band pulls its prop toward the anchor (model.equipment.pull_force): that force and
     its moment are taken off what the body must supply, and a band anchored under the feet
     pulls them the opposite way. A guided bar's rail pushes it across the rail: the push passes
     through the bar to what holds it (the bearing patch, else the hands) and is found with the
     support forces (one free force, contacts.guide_column);
     An arm resting on a pad or on the thigh lets it carry what spares its own joints (physics.arm_rest);
     those forces, and their opposite on the thigh, are known loads too;
  4. support contacts (floor, bench pad, a static bar in the hands) on their load-bearing patch points (in the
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

from titere_motion.gates import arm_rest as arm_rest_gate
from titere_motion.gates import supports as supports_gate
from titere_motion.gates.dynamic import shift
from titere_motion.model import arm_supports, equipment
from titere_motion.model.machines import MOVING
from titere_motion.physics import arm_rest, contacts, machines, supports

GRAVITY = np.array([0.0, 0.0, -9.81])
FLOOR_NORMAL = np.array([0.0, 0.0, 1.0])


def finite_differences(m: mujoco.MjModel, qpos: np.ndarray, dt: float, loop=None) -> tuple[np.ndarray, np.ndarray]:
    """qvel and qacc per frame: central differences inside, one-sided at the ends. ``loop`` (3,): the last frame is the
    first one of the next rep, moved by it, so the ends have frames beside them too."""
    if loop is not None and len(qpos) > 2:
        before, after = qpos[-2].copy(), qpos[1].copy()
        before[:3] -= loop
        after[:3] += loop
        v, a = finite_differences(m, np.vstack([before, qpos, after]), dt)
        return v[1:-1], a[1:-1]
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


def point_acc(p: np.ndarray, dt: float, loop=None) -> np.ndarray:
    """Second difference of a point trajectory (n, 3), ends copied from their neighbours, or, with ``loop``, from the
    reps before and after (finite_differences)."""
    if loop is not None and len(p) > 2:
        return point_acc(np.vstack([p[-2] - loop, p, p[1] + loop]), dt)[1:-1]
    n = p.shape[0]
    a = np.zeros_like(p)
    if n < 3:
        return a
    a[1:-1] = (p[2:] - 2 * p[1:-1] + p[:-2]) / dt ** 2
    a[0], a[-1] = a[1], a[-2]
    return a


def run(ctx, mu: float, band_deg: float, stop_capacity: float, still: bool = False) -> dict:
    """Inverse dynamics of every frame of ``ctx`` (gates.context.Context); ``still``: each frame held as a pose,
    without velocity or acceleration."""
    model, motion = ctx.model, ctx.motion
    m = model.mj
    d = mujoco.MjData(m)
    dt = 1.0 / motion.fps
    loop = shift(motion) if motion.dynamics else None
    qvel, qacc = finite_differences(m, ctx.qpos, dt, loop)
    # a prop's inertia acts at its centre of mass (its origin, unless its geometry says otherwise)
    prop_com = {k: (p if "com" not in model.props[k].data else ctx.prop_com(k)) for k, (p, _) in motion.prop_poses.items()}
    prop_acc = {k: point_acc(p, dt, loop) for k, p in prop_com.items()}
    if still:
        qvel, qacc = np.zeros_like(qvel), np.zeros_like(qacc)
        prop_acc = {k: np.zeros_like(a) for k, a in prop_acc.items()}
    rd = model.root_dofs
    n = motion.n
    loose = {k: p for k, p in model.props.items() if p.movable and p.kind not in MOVING}     # what nothing guides
    out = {
        "residual_force": np.zeros(n), "residual_moment": np.zeros(n), "required_force": np.zeros(n),
        "tau": np.zeros((n, m.nv)), "active": np.zeros((n, m.nv)), "stop": np.zeros((n, m.nv)),
        "required": np.zeros((n, 6)),              # the root wrench the supports must give: force, and moment about the root (world)
        "support_force": np.zeros(n), "support_vertical": np.zeros(n), "loads": [],
        "pressure": np.full((n, 2), np.nan),       # where the supports' vertical forces act (x, y)
        "machines": [], "hands": [],               # per frame, physics.machines.distribute's
        "prop_residual_force": {k: np.full(n, np.nan) for k in loose},
        "prop_residual_moment": {k: np.full(n, np.nan) for k in loose},
        "prop_required_force": {k: np.full(n, np.nan) for k in loose},
        # what carries each movable prop per frame: "body" (a contact on it is active), "floor"
        # (no body contact; resting points on the floor) or "none" (no body contact, nothing under it)
        "prop_support": {k: [None] * n for k in loose},
    }
    dof_idx = {name: model.dadr[name] for name in model.dof_names}
    low = model.low_stops(lambda name: np.degrees(ctx.qpos[:, model.qadr[name]]))
    hi = {name: model.range_deg[name][1] for name in model.dof_names}
    special = supports_gate.uses(ctx)
    if special:
        out["holds"], out["pressed"] = [], []
    for i in range(n):
        model.forward(ctx.qpos[i], motion.prop_pose(i), d=d)
        qfrc = contacts.inverse_dynamics(m, d, ctx.qpos[i], qvel[i], qacc[i])  # kinematics stay in d
        ext = np.zeros(m.nv)
        loads = {}
        active = motion.active_contacts(i)
        rail = []
        for pname, prop in loose.items():
            held = [c for c in active if c.prop == pname]
            wrench = np.concatenate([prop.mass_kg * (prop_acc[pname][i] - GRAVITY), np.zeros(3)])
            centre = d.xpos[prop.body].copy() if "com" not in prop.data else prop_com[pname][i].copy()
            pull = ctx.held_pull(pname, i) if "pull" in prop.data else None
            if pull is not None:
                # the line's pull is an outside force on the prop: the body supplies the rest of what it
                # needs, and holds the anchor when that is under its feet
                for q in pull["pulls"]:
                    wrench -= np.concatenate([q.force, contacts.cross(q.attach - centre, q.force)])
            out["prop_required_force"][pname][i] = float(np.linalg.norm(wrench[:3]))
            if not held:
                floor = [("floor", -1, w, FLOOR_NORMAL) for w in ctx.prop_floor_points(pname, i)]
                sol = contacts.distribute_prop(centre, [], floor, mu, wrench)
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
            if "strand_m" in prop.data:
                sol = contacts.distribute_rope(grips, pull["pulls"][0].attach, pull["force"],
                                               prop.mass_kg * (prop_acc[pname][i] - GRAVITY))
            elif equipment.own_strand(prop.data):
                sol = contacts.distribute_strands(grips, [q.force for q in pull["pulls"]],
                                                  prop.mass_kg * (prop_acc[pname][i] - GRAVITY))
            else:
                sol = contacts.distribute_prop(centre, grips, bearing, mu, wrench)
            on_body = {}
            for site, body, point, f in sol["forces"]:
                ext += contacts.generalized_force(m, d, body, point, -f)
                on_body[site] = on_body.get(site, np.zeros(3)) - f
            moments = {}
            for site, body, tau in sol["moments"]:
                ext += contacts.generalized_moment(m, d, body, -tau)
                moments[site] = (-tau).tolist()
            for site, body, point, f in pull["reactions"] if pull is not None else ():
                ext += contacts.generalized_force(m, d, body, point, f)
                on_body[site] = on_body.get(site, np.zeros(3)) + f
            out["prop_residual_force"][pname][i] = sol["residual_force"]
            out["prop_residual_moment"][pname][i] = sol["residual_moment"]
            loads[pname] = {"force_on_body": {k: v.tolist() for k, v in sorted(on_body.items())},
                            "moment_on_body": dict(sorted(moments.items())),
                            "sites": sorted({c.site for c in held}),
                            "residual_force": sol["residual_force"], "residual_moment": sol["residual_moment"]}
            if pull is not None:
                loads[pname].update(pull_N=pull["force"].tolist(), tension_N=pull["tension"])
            if "guide" in prop.data:
                rail.append((pname, contacts.guide_column(m, d, prop.data["guide"][1],
                                                          [(b_, w) for _, b_, w, _ in bearing] or
                                                          [(b_, w) for _, b_, w in grips])))
        points, guided = [], machines.loads(ctx, i, still)
        for c in active:
            if ctx.is_static_grip(c):
                points += [] if guided else ctx.hold_contacts(c, i)
                continue
            normal = ctx.support_normal(c, i)
            if normal is None or arm_supports.rests(c, motion.contacts):
                continue
            for body, _, w in ctx.support_points(c, i):
                points.append((body, w, normal, *(machines.grounded(c, mu) if guided else (contacts.support_cost(c),))))
        b = qfrc - ext
        resting = [p for c in active if arm_supports.rests(c, motion.contacts) for p in arm_rest_gate.bearing(ctx, c, i)]
        if resting:
            rest = arm_rest.relax(model, d, resting, mu, b)
            b = b - rest["generalized"]
            out.setdefault("pad_forces", [[] for _ in range(n)])[i] = rest["outside"]
            out.setdefault("arm_rests", [{} for _ in range(n)])[i] = {k: v.tolist() for k, v in sorted(rest["forces"].items())}
        hands = machines.held(ctx, i) if guided else ()
        if special:
            # the supports of model.supports, and a machine beside them if there is one, in one balance
            points = supports_gate.points(ctx, i)
            sol = supports.distribute(m, d, points, mu, b, [col for _, col in rail], supports_gate.balls(ctx, i), guided, hands)
            out["holds"].append(sol["holds"])
            out["pressed"].append(sol["pressed"])
            points = [(p.body, p.at) for p in points]
        else:
            sol = machines.distribute(m, d, points, mu, b, [col for _, col in rail], guided, hands)
        out["machines"].append(sol.get("machines", {}))
        out["hands"].append(sol.get("hands", []))
        for (pname, _), f in zip(rail, sol.get("free", ())):
            loads[pname]["guide_N"] = float(f)
        out["required"][i, :3] = b[rd[:3]]
        out["required"][i, 3:] = d.xmat[model.segments["pelvis"]].reshape(3, 3) @ b[rd[3:]]
        tau = b - sol["generalized"]
        stop = np.zeros(m.nv)
        for name, k in dof_idx.items():
            ang = np.degrees(ctx.qpos[i][model.qadr[name]])
            if ang >= hi[name] - band_deg and tau[k] < 0:      # stop pushes back toward lower angles
                stop[k] = max(tau[k], -stop_capacity)
            elif ang <= low[name][i] + band_deg and tau[k] > 0:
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
        out["support_vertical"][i] = float(sol["forces"][:, 2].sum()) if len(sol["forces"]) else 0.0
        if out["support_vertical"][i] > 0.0:
            out["pressure"][i] = sol["forces"][:, 2] @ np.array([p[1][:2] for p in points]) / out["support_vertical"][i]
        out["loads"].append(loads)
    return out
