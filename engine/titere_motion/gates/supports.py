"""What the gates ask of the supports of model.supports: the forces they give, where the body they hold may
stand, and how hard the feet are held down.

hold.<prop>.<part>.<side>  (dynamics gate) the force a roller holds one foot or shin down with, the least that
                    explains the motion, at most hold_force_max_W of the body's weight: more needs another
                    exercise, or a lighter one
com_support         (balance gate) of a motion with one of these supports: the centre of mass inside the places the
                    supports can hold the body still at (physics.supports.region), by the same margin as inside the polygon
                    on flat ground. Without what holds the feet the region shrinks to what the rest can do
"""

from __future__ import annotations

import numpy as np

from titere_motion.gates.common import FAIL, PASS, argworst, check, num, th
from titere_motion.model import arm_supports, equipment, supports
from titere_motion.physics import contacts
from titere_motion.physics import supports as physics

G = 9.81


def uses(ctx) -> bool:
    return any(p.kind in supports.KINDS for p in ctx.model.props.values())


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
    mu, out = th("dynamics", "friction_mu"), []
    for c in ctx.motion.active_contacts(i):
        if ctx.is_static_grip(c):
            out += [physics.Point(body, w, n, 1.0, mu) for body, w, n in ctx.hold_contacts(c, i)]
            continue
        normal = ctx.support_normal(c, i)
        if normal is None or arm_supports.rests(c, ctx.motion.contacts):
            continue
        down = c.prop is not None and holds_down(ctx.model.props[c.prop].data, c.part)
        cost = roller_cost(ctx.model.props.get(c.prop), c.part) or contacts.support_cost(c)
        out += [physics.Point(body, w, normal, cost, mu, hold_name(c) if down else "") for body, _, w in ctx.support_points(c, i)]
    return out


def force_cap(model) -> float:
    """The most (N) one foot may be held down with."""
    return supports.threshold("hold_force_max_W") * model.body_mass * G


def region(ctx, i: int, mass: float, forces: list, guided=None) -> np.ndarray:
    """physics.supports.region of frame i; ``guided``: the PropInfo of a guided bar the hands hold."""
    rails = []
    if guided is not None:
        rails = [(ctx.xpos[i, guided.body], guided.data["guide"][1],
                  equipment.threshold("guide_reaction_max_fraction") * mass * G)]
    return physics.region(points(ctx, i), mass * G, force_cap(ctx.model), forces, rails)


def force_checks(ctx, res: dict) -> dict:
    """The dynamics gate's hold checks, from physics.dynamics.run's ``holds``."""
    out, n = {}, ctx.motion.n
    cap = force_cap(ctx.model)
    for name in sorted({hold_name(c) for c in ctx.motion.contacts if c.prop is not None
                        and holds_down(ctx.model.props[c.prop].data, c.part)}):
        f = np.array([float(np.linalg.norm(h.get(name, np.zeros(3)))) for h in res["holds"]])
        bad = f > cap
        w, wi = argworst(f)
        out[f"hold.{name}"] = check(FAIL if bad.any() else PASS, threshold={"force_max_N": cap}, values=f, worst_value=w,
                                    worst_frame=wi, fail_mask=bad, unit="N", target=f"physics:hold.{name}", priority="P2",
                                    residual=None if w is None else w - cap,
                                    detail={"frames_it_holds": int((f > 1.0).sum()), "share_of_weight": num(f.max() / (ctx.model.body_mass * G)) if n else None})
    return out
