"""What the gates ask of the supports of model.supports: the forces they give, where the body they hold may
stand, and how hard the feet are held down.

hold.<prop>.<part>.<side>  (dynamics gate) the force a roller presses one foot or shin with, the least that
                    explains the motion, at most hold_force_max_W of the body's weight: more needs another
                    exercise, or a lighter one. Square to the roller, as the region caps it; its detail has it with
                    the friction along it
strap.<site>@<prop> (contact gate) the strap taut, its end at its length from where it is tied within the contact slip: a
                    shorter way leaves it slack, and a slack strap holds nothing; a hand's grip across it
line.<prop>         (collision gate) the straps, straight lines, off every other prop and off the body but for the limb that
                    holds their end
over.<site>@<prop>  (contact gate) a foot_hold is not under what it holds: where its roller touches, it does not push up
legs_held           (contact gate) a trunk that lies head down on a pad, of whatever prop, has a leg held by some contact:
                    its friction alone is no way to stay there
com_support         (balance gate) of a motion with one of these supports: the centre of mass inside the places the
                    supports can hold the body still at (physics.supports.region), by the same margin as inside the polygon
                    on flat ground. Without what holds the feet the region shrinks to what the rest can do. A
                    motion that also has a machine is judged here too, its load in the same balance, and not by
                    gates.machines.still: a ball, a strap and a cap have no place in that one
"""

from __future__ import annotations

import mujoco
import numpy as np

from titere_motion.gates.common import FAIL, PASS, argworst, check, num, th
from titere_motion.model import arm_supports, equipment, machines, supports
from titere_motion.physics import contacts
from titere_motion.physics import machines as machine_physics
from titere_motion.physics import supports as physics

G = 9.81
LEVEL = 1.0e-3                     # own: a push this far (sine) above level is rounding, 0.06 deg


def uses(ctx) -> bool:
    return supports.used(ctx.model, ctx.motion.contacts, stands(ctx))


def stands(ctx):
    """prop -> its turn (3, 3) in the world, the same on every frame for what a trunk lies on."""
    return lambda name: ctx.xmat[0, ctx.model.props[name].body].reshape(3, 3)


def on_a_machine(model) -> bool:
    """The motion has a machine too: as in gates.machines, what it only touches (lock none) bears without friction and
    the fixed bars are the machine's handles, held either way."""
    return any(p.kind in machines.MOVING for p in model.props.values())


def friction(model, contact, mu: float, machine: bool, stands) -> float:
    mu = supports.pad_friction(model, contact, mu, stands)
    return machine_physics.grounded(contact, mu)[1] if machine else mu


def hold_name(contact) -> str:
    """The name a contact's force is capped under, "" for one that holds nothing down."""
    if contact.on == "floor" or contact.on.count(".") < 2:
        return ""
    _, prop, part = contact.on.split(".", 2)
    return f"{prop}.{part}.{contact.site[-1]}"


def holds_down(data: dict, part: str | None) -> bool:
    s = supports.shape_of(data, part)
    return s is not None and s["holds"]


def roller_cost(prop, part: str | None) -> float | None:
    """contacts.REST_COST on a roller, which carries the legs or holds them and not the trunk: what balance needs
    of it and no more; None on anything else."""
    return contacts.REST_COST if prop is not None and supports.shape_of(prop.data, part) is not None else None


def points(ctx, i: int) -> list:
    """[physics.supports.Point] of every contact that bears the body on frame i."""
    plain, out = th("dynamics", "friction_mu"), []
    machine = on_a_machine(ctx.model)
    for c in ctx.motion.active_contacts(i):
        mu = friction(ctx.model, c, plain, machine, stands(ctx))
        if ctx.is_static_grip(c):
            out += [] if machine else [physics.Point(body, w, n, 1.0, mu) for body, w, n in ctx.hold_contacts(c, i)]
            continue
        normal = ctx.support_normal(c, i)
        if normal is None or arm_supports.rests(c, ctx.motion.contacts):
            continue
        if ctx.tether(c, i) is not None:
            out += [physics.Point(body, w, normal, 1.0, 0.0) for body, _, w in ctx.support_points(c, i)]
            continue
        on = ctx.round_shape(c, i)
        if on is not None and on[0]["kind"] == "sphere":
            out += [physics.Point(body, w, supports.normal(*on, w), contacts.support_cost(c), mu, "", c.prop)
                    for body, _, w in ctx.support_points(c, i)]
            continue
        down = c.prop is not None and holds_down(ctx.model.props[c.prop].data, c.part)
        cost = roller_cost(ctx.model.props.get(c.prop), c.part) or contacts.support_cost(c)
        out += [physics.Point(body, w, normal, cost, mu, hold_name(c) if down else "") for body, _, w in ctx.support_points(c, i)]
    return out


def ball_of(data: dict, centre) -> physics.Ball:
    return physics.Ball(np.array([centre[0], centre[1], 0.0]), data["ball_kg"] * G, supports.table()["ball"]["floor_patch_m"])


def balls(ctx, i: int) -> dict:
    """name -> physics.supports.Ball of every ball the body touches on frame i."""
    used = {c.prop for c in ctx.motion.active_contacts(i)}
    return {k: ball_of(p.data, ctx.xpos[i, p.body]) for k, p in ctx.model.props.items() if p.kind == "ball" and k in used}


def force_cap(model) -> float:
    """The most (N) one foot may be held down with."""
    return supports.threshold("hold_force_max_W") * model.body_mass * G


def region(ctx, i: int, mass: float, forces: list, guided=None, near=None) -> np.ndarray:
    """physics.supports.region of frame i, exact on the sides close to the centre of mass ``near`` (x, y); ``guided``: the
    PropInfo of a guided bar the hands hold."""
    rails = []
    if guided is not None:
        rails = [(ctx.xpos[i, guided.body], guided.data["guide"][1],
                  equipment.threshold("guide_reaction_max_fraction") * mass * G)]
    loads = machine_physics.loads(ctx, i, still=True)
    return physics.region(points(ctx, i), mass * G, force_cap(ctx.model), forces, rails, balls=balls(ctx, i), mu=th("dynamics", "friction_mu"),
                          loads=loads, hands=machine_physics.held(ctx, i) if loads else (), hand_cap=hand_cap(ctx.model),
                          near=near, room=th("balance", "com_margin_m"))


def hand_cap(model) -> float:
    """The most (N) one hand pulls on a machine's fixed handle."""
    return machines.threshold("hand_force_max_W") * model.body_mass * G


def strap_check(ctx, c) -> dict:
    """A strap in a hand or round a foot on every frame that holds it: how far its end is from its length."""
    n, slip = ctx.motion.n, th("contact", "slip_max_m")
    most = supports.threshold("strap_across_max_deg")
    off, turn = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(n):
        if not c.active(i):
            continue
        a, length = ctx.tether(c, i)
        v = a - ctx.site(c.site)[i]
        off[i] = np.inf if length is None else float(np.linalg.norm(v)) - length
        if c.site.startswith("palm_center."):
            g = ctx.site_xmat[i, ctx.model.sites[c.site.replace("palm_center", "grip_axis")]].reshape(3, 3)[:, 2]
            turn[i] = float(np.degrees(np.arcsin(min(1.0, abs(float(g @ v)) / np.linalg.norm(v)))))
    act = ~np.isnan(off)
    bad = act & (np.abs(np.nan_to_num(off)) > slip) | (np.nan_to_num(turn) > most)
    w, wi = argworst(np.where(act, np.abs(off), -np.inf))
    return check(FAIL if bad.any() else PASS, threshold={"length_slip_max_m": slip, "across_max_deg": most}, values=off,
                 worst_value=w, worst_frame=wi, fail_mask=bad, unit="m", target=f"contact:{c.site}@{c.on}", priority="P0",
                 residual=None if w is None else w - slip,
                 detail={"slack_frames": int((act & (np.nan_to_num(off) < -slip)).sum()),
                         "across_max_deg": num(np.nanmax(turn)) if (~np.isnan(turn)).any() else None})


def strap_lines(ctx, i: int) -> list:
    """[(prop, side, end at the limb, where it is tied)] of the straps in use on frame i."""
    return [(c.prop, c.site[-1], ctx.site(c.site)[i].copy(), ctx.tether(c, i)[0]) for c in ctx.motion.active_contacts(i)
            if ctx.tether(c, i) is not None]


def strap_exempt(seg: str, site_segment: str) -> bool:
    """A segment a strap may touch: the limb end that holds it (the whole foot for a loop)."""
    feet = ("talus", "calcaneus", "toes")
    return seg == site_segment or seg[-2:] == site_segment[-2:] and seg[:-2] in feet and site_segment[:-2] in feet


def solid_distance(m, d, g: int, points) -> np.ndarray:
    """Distance (m) from world points (k, 3) to a solid of the model, negative inside it."""
    p, size, kind = (np.asarray(points) - d.geom_xpos[g]) @ d.geom_xmat[g].reshape(3, 3), m.geom_size[g], m.geom_type[g]
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        return np.linalg.norm(p, axis=1) - size[0]
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return np.linalg.norm(p - np.clip(p[:, 2:], -size[1], size[1]) * [0.0, 0.0, 1.0], axis=1) - size[0]
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        q = np.stack([np.linalg.norm(p[:, :2], axis=1) - size[0], np.abs(p[:, 2]) - size[1]], axis=1)
    elif kind == mujoco.mjtGeom.mjGEOM_BOX:
        q = np.abs(p) - size
    else:
        raise ValueError(f"no distance to a prop solid of type {kind}")
    return np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0)


def head_down_check(ctx) -> dict:
    """legs_held: the frames on which the trunk lies head down on a leaning pad and no contact holds a leg."""
    n, low = ctx.motion.n, [c for c in ctx.motion.contacts if supports.head_down(ctx.model, c, stands(ctx))]
    if not low:
        return {}
    legs = [c for c in ctx.motion.contacts if ctx.model.site_segment(c.site).split(".")[0] in supports.LEGS]
    bad = np.array([any(c.active(i) for c in low) and not any(c.active(i) for c in legs) for i in range(n)])
    w, wi = argworst(bad.astype(float))
    return {"legs_held": check(FAIL if bad.any() else PASS, threshold={"head_down_from_deg": supports.LEAN_DEG}, values=bad.astype(float),
                               worst_value=w, worst_frame=wi, fail_mask=bad, target=f"contact:{low[0].site}@{low[0].on}", priority="P0",
                               residual=w if bad.any() else None)}


def over_check(ctx, c) -> dict:
    """over.<site>@<prop>: the upward part of the way a foot_hold pushes the limb at it, which may not be up. A roller set
    against the front of the shins of a body lying face down is under them, and holds nothing down. One level with the limb,
    behind the heels of flat feet, holds by what they pull against it: level means within LEVEL, since at 0 the rounding of
    the pose decided it frame by frame."""
    up = np.array([ctx.support_normal(c, i)[2] if c.active(i) else np.nan for i in range(ctx.motion.n)])
    bad = np.nan_to_num(up, nan=-1.0) > LEVEL
    w, wi = argworst(np.where(np.isnan(up), -np.inf, up))
    return check(FAIL if bad.any() else PASS, threshold={"upward_max": LEVEL}, values=up, worst_value=w, worst_frame=wi,
                 fail_mask=bad, target=f"contact:{c.site}@{c.on}", priority="P0", residual=w)


def line_checks(ctx) -> dict:
    """line.<prop> of every prop with straps: the deepest solid a strap goes through on each frame, of the body or of
    another prop."""
    from titere_motion.solver import geometry
    m, n, lim = ctx.model.mj, ctx.motion.n, th("collision", "prop_overlap_max_m")
    out = {}
    for name, p in sorted(ctx.model.props.items()):
        if "tethers" not in p.data:
            continue
        ids = np.array([g for g, _ in ctx.model.body_geoms])
        solids = [g for other, x in sorted(ctx.model.props.items()) if other != name for g in x.geoms.values()]
        half = np.array([m.geom_size[g][1] if m.geom_type[g] == 3 else 0.0 for g in ids])
        rad = np.array([m.geom_size[g][0] for g in ids])
        excess, pair = np.zeros(n), [None] * n
        for i in range(n):
            d = ctx.data(i)
            P1, P2 = geometry.capsule_ends(d.geom_xpos[ids][None], d.geom_xmat[ids][None], half)
            for c in ctx.motion.active_contacts(i):
                if c.prop != name:
                    continue
                own = ctx.model.site_segment(c.site)
                a, b = ctx.site(c.site)[i], ctx.tether(c, i)[0]
                depth = p.data["line_radius_m"] + rad - geometry.seg_dist_any(a[None, None], b[None, None], P1, P2)[0]
                depth[[strap_exempt(s, own) for _, s in ctx.model.body_geoms]] = -1.0
                hits = [(float(depth.max()), int(ids[int(np.argmax(depth))]))]
                along = a + np.linspace(0.0, 1.0, int(np.linalg.norm(b - a) / 0.01) + 2)[:, None] * (b - a)
                hits += [(p.data["line_radius_m"] - float(solid_distance(m, d, g, along).min()), g) for g in solids]
                deep, g = max(hits)
                if deep - lim > excess[i]:
                    excess[i], pair[i] = deep - lim, f"prop.{name}.strap.{c.site[-1]}|{m.geom(g).name}:{deep:.4f}"
        bad = excess > 0
        w, wi = argworst(excess)
        out[f"line.{name}"] = check(FAIL if bad.any() else PASS, threshold={"overlap_max_m": lim}, values=excess, worst_value=w,
                                    worst_frame=wi, fail_mask=bad, unit="m", target=f"collision:line.{name}", priority="P0",
                                    residual=w, detail={"worst_pair": pair[wi] if bad.any() else None})
    return out


def force_checks(ctx, res: dict) -> dict:
    """The dynamics gate's hold checks, from physics.dynamics.run's ``holds``."""
    out, n = {}, ctx.motion.n
    cap = force_cap(ctx.model)
    for name in sorted({hold_name(c) for c in ctx.motion.contacts if c.prop is not None
                        and holds_down(ctx.model.props[c.prop].data, c.part)}):
        f = np.array([h.get(name, 0.0) for h in res["pressed"]])
        whole = [float(np.linalg.norm(h.get(name, np.zeros(3)))) for h in res["holds"]]
        bad = f > cap
        w, wi = argworst(f)
        out[f"hold.{name}"] = check(FAIL if bad.any() else PASS, threshold={"force_max_N": cap}, values=f, worst_value=w,
                                    worst_frame=wi, fail_mask=bad, unit="N", target=f"physics:hold.{name}", priority="P2",
                                    residual=None if w is None else w - cap,
                                    detail={"frames_it_holds": int((f > 1.0).sum()), "with_friction_max_N": num(max(whole, default=0.0)),
                                            "share_of_weight": num(f.max() / (ctx.model.body_mass * G)) if n else None})
    return out
