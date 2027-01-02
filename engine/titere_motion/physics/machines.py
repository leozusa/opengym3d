"""What a machine's moving part and the body do to each other (model.machines).

The part has one degree of freedom, so its equation of motion is one line: the forces the body puts on it,
each times the way its point moves with the part's coordinate, plus the load's generalized force, make its
inertia accelerate. Turned round, the contact forces ON THE BODY must satisfy

    sum f_i . g_i  =  Q_load - I u''          g_i = d(point i) / d(coordinate)

and the axis or the rail answers for everything else. ``distribute`` finds the support forces as
physics.contacts.distribute does, with the contacts of every machine among them and one such equation per
machine next to the six of the free root: nothing is decided about a contact's force beforehand, and no
load is counted twice.

Contacts: a pad (a plate under the feet, a pad behind the back) pushes inside a friction pyramid about its
normal, as any support. A roller turns on its own axle: it pushes from its axis toward the limb and nothing
else. A hand on a handle pulls or pushes along the way the handle moves, and passes no moment: the arm of a
machine would take a force across its way, and hold up a lifter who leans back on it or has nothing behind
them, but that is hanging from the machine and not working it. A support the body only touches (lock ``none``:
the thighs on a seat they sweep over) bears without friction, so it never helps what slides on it along.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.optimize import nnls

from titere_motion.model import machines, supports
from titere_motion.physics import contacts


class Push(NamedTuple):
    """One contact point between the body and a moving part (world)."""

    site: str
    body: int
    point: np.ndarray
    normal: np.ndarray | None          # into the body; None for a hand on a handle
    mu: float                          # 0: a roller
    way: np.ndarray                    # d(point)/d(coordinate)


class Load(NamedTuple):
    prop: str
    pushes: list
    need: float                        # Q_load - I u'' (N m on a lever, N on a carriage)
    scale: float                       # m: a lever's arm, so its equation is in newtons at its end (1 on a carriage)
    still: float = 0.0                 # Q_load: what the load alone needs


def _columns(p: Push):
    """([unit force, ...], [cost, ...]) of a contact point."""
    if p.normal is not None:
        return ([np.asarray(p.normal, float)], [1.0]) if p.mu == 0.0 else (list(contacts.pyramid(p.mu, p.normal)), [1.0] * 4)
    t = p.way / np.linalg.norm(p.way)
    return [t, -t], [1.0, 1.0]


def grounded(contact, mu: float) -> tuple:
    """(cost, friction) of a support contact's points in a motion with a machine: ``distribute``'s last two."""
    return contacts.support_cost(contact), 0.0 if contact.lock == "none" else mu


def distribute(m, d, points, mu: float, b: np.ndarray, free, loads: list, hands=()) -> dict:
    """contacts.distribute with the contacts of the machines (``points`` may carry a friction of their own after the
    cost): the same keys (``forces`` of the static supports alone), plus ``machines`` {prop: {forces [(site, point, force on the body)], residual (N)}} and
    ``hands`` [(site, point, force)]. ``hands``: [(site, body, point)] of the palms closed on a machine's own
    fixed handles, by which the lifter keeps the seat: a force either way, no moment, no more than balance needs."""
    if not loads:
        return contacts.distribute(m, d, points, mu, b, free)
    rd = contacts.root_dofs(m)
    cols, units, cost = [], [], []
    rows = []                                            # per column, (machine, coefficient)
    for body, p, normal, *w in points:
        J = contacts.point_jacobian(m, d, body, p)
        for e in contacts.pyramid(w[1] if len(w) > 1 else mu, normal):
            cols.append(J.T @ e)
            units.append(e)
            cost.append(float(w[0]) if w else 1.0)
            rows.append(None)
    for col in free or ():
        cols += [col, -col]
        cost += [1.0, 1.0]
        units += [None, None]
        rows += [None, None]
    spans = []
    for site, body, p in hands:
        J = contacts.point_jacobian(m, d, body, p)
        spans.append((None, Push(site, body, p, None, 0.0, None), len(cols), 6))
        for e in (*np.eye(3), *-np.eye(3)):
            cols.append(J.T @ e)
            units.append(e)
            cost.append(contacts.REST_COST)
            rows.append(None)
    for k, ld in enumerate(loads):
        for p in ld.pushes:
            J = contacts.point_jacobian(m, d, p.body, p.point)
            es, cs = _columns(p)
            spans.append((k, p, len(cols), len(es)))
            for e, c in zip(es, cs):
                cols.append(J.T @ e)
                units.append(e)
                cost.append(c)
                rows.append((k, float(e @ p.way) / ld.scale))
    n = len(cols)
    if not n:
        out = contacts.distribute(m, d, [], mu, b)
        out["machines"] = {ld.prop: _share(ld, abs(ld.need) / ld.scale) for ld in loads}
        out["hands"] = []
        return out
    A = np.array(cols).T
    M = np.zeros((len(loads), n))
    for j, r in enumerate(rows):
        if r is not None:
            M[r[0], j] = r[1]
    Ar = np.vstack([A[rd], M])
    br = np.concatenate([b[rd], [ld.need / ld.scale for ld in loads]])
    beta, _ = nnls(Ar, br, maxiter=50 * n)
    beta, _ = nnls(np.vstack([contacts.TIE_BREAK_WEIGHT * Ar, np.diag(cost)]),
                   np.concatenate([contacts.TIE_BREAK_WEIGHT * (Ar @ beta), np.zeros(n)]), maxiter=50 * n)
    supplied = A @ beta
    r = b[rd] - supplied[rd]
    off = br[6:] - M @ beta
    k0 = 4 * len(points)
    out = {
        "forces": np.array([sum(beta[4 * i + j] * units[4 * i + j] for j in range(4)) for i in range(len(points))]).reshape(-1, 3),
        "generalized": supplied, "residual": r, "residual_force": float(np.linalg.norm(r[:3])),
        "residual_moment": float(np.linalg.norm(r[3:])), "required_force": float(np.linalg.norm(b[rd][:3])),
        "machines": {ld.prop: _share(ld, abs(float(off[k]))) for k, ld in enumerate(loads)}, "hands": []}
    if free:
        out["free"] = [float(beta[k0 + 2 * i] - beta[k0 + 2 * i + 1]) for i in range(len(free))]
    for k, p, j, size in spans:
        f = sum(beta[j + i] * units[j + i] for i in range(size))
        (out["hands"] if k is None else out["machines"][loads[k].prop]["forces"]).append((p.site, p.point, f))
    return out


def _share(ld: Load, residual: float) -> dict:
    return {"forces": [], "residual": residual, "need_N": float(ld.need / ld.scale), "load_N": float(ld.still / ld.scale)}


# ------------------------------------------------------------------ the loads of a compiled motion


def held(ctx, i: int) -> list:
    """[(site, body, point)] of the palms closed on a fixed handle on frame i, where the handle is in the hand."""
    return [(c.site, int(ctx.model.mj.site_bodyid[ctx.model.sites[c.site]]), ctx.site(c.site)[i].copy())
            for c in ctx.motion.active_contacts(i) if ctx.is_static_grip(c) and ctx.support_points(c, i)]


def coordinates(ctx, name: str) -> np.ndarray:
    """(n,) coordinate of a moving part on every frame, from its pose (an angle unwrapped)."""
    p = ctx.model.props[name]
    u = machines.coordinate(p.data, ctx.xpos[:, p.body], ctx.xmat[:, p.body].reshape(-1, 3, 3))
    return np.unwrap(u) if p.kind == "lever" else u


def accelerations(u: np.ndarray, fps: float) -> np.ndarray:
    from titere_motion.physics.dynamics import point_acc
    return point_acc(u[:, None], 1.0 / fps)[:, 0]


def pushes(ctx, name: str, i: int) -> list:
    """The points where the body and a moving part touch on frame i: a palm on its handle, a limb against
    its roller, the patch points of a pad that touch it."""
    from titere_motion.gates.common import th
    model = ctx.model
    p = model.props[name]
    data, o, R = p.data, ctx.xpos[i, p.body], ctx.xmat[i, p.body].reshape(3, 3)
    lo, hi = th("contact", "support_height_min_m"), th("contact", "support_height_max_m")
    out = []
    for c in ctx.motion.active_contacts(i):
        if c.prop != name:
            continue
        sid = model.sites[c.site]
        body, x = int(model.mj.site_bodyid[sid]), ctx.site_xpos[i, sid]
        if p.kind == "carriage":
            normal = ctx.pad_frame(c, i)[2][:, 2]
            out += [Push(c.site, b_, w, normal, supports.pad_friction(model, c, th("dynamics", "friction_mu"), lambda _: R), data["rail"])
                    for b_, _, w in ctx.support_points(c, i)]
            continue
        way = machines.motion_direction(data, o, x)
        if data["end"] == "handle":
            q, a = equipment_line(data, c.site[-1])
            q, a = o + R @ q, R @ a
            if np.linalg.norm(x - q - ((x - q) @ a) * a) <= th("contact", "grip_axis_distance_max_m"):
                out.append(Push(c.site, body, x.copy(), None, 0.0, way))
            continue
        gap, n = roller_gap(data, o, R, x)
        if lo <= gap <= hi:
            out.append(Push(c.site, body, x.copy(), n, 0.0, way))
    return out


def equipment_line(data: dict, side: str):
    from titere_motion.model import equipment
    return equipment.grip_line(data, side if side in data["grips"] else next(iter(data["grips"])))


def roller_gap(data: dict, o, R, x):
    """(distance (m) from a skin point to a roller's surface, unit direction from its axis to the point)."""
    v = np.asarray(x) - (o + data["arm_m"] * R[:, 0])
    v = v - (v @ R[:, 2]) * R[:, 2]
    n = float(np.linalg.norm(v))
    return n - data["end_radius_m"], v / max(n, 1e-9)


def loads(ctx, i: int, still: bool = False) -> list:
    """Load of every machine on frame i; ``still``: with nothing moving."""
    cache = getattr(ctx, "_machine_u", None)
    names = [n for n, p in sorted(ctx.model.props.items()) if p.kind in machines.MOVING]
    if cache is None:
        cache = ctx._machine_u = {n: (u, accelerations(u, ctx.motion.fps)) for n in names for u in [coordinates(ctx, n)]}
    out = []
    for n in names:
        data, (u, acc) = ctx.model.props[n].data, cache[n]
        arm = data.get("arm_m", 1.0)
        load = machines.load_force(data, float(u[i]), arm, data["drive"])
        need = load - (0.0 if still else machines.inertia(data, arm) * float(acc[i]))
        out.append(Load(n, pushes(ctx, n, i), need, arm if data["kind"] == "lever" else 1.0, load))
    return out
