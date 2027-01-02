"""How long a contact goes on carrying the body into the phase that leaves it, and from when it does
before the keypose that puts it down.

A contact listed for some keyposes is released on the first frame of the phase that leaves them, and
the keypose before is balanced over the contacts that stay (Problem.transition_supports). A foot that
steps can be unloaded that way: the body shifts over the other foot first. A sacrum the hips curl off
the floor cannot: the legs' weight rests on it until the curl has carried it toward the shoulders, and
the keypose gave up its own targets to balance without it (hips asked 88 deg went to 110, arms asked
18 deg off the trunk to 80).

``worth_it`` finds the keyposes that pay so; they are balanced over all their own contacts instead, and
``schedule`` keeps each contact on the frames next to them until the centre of mass is over the
contacts that stay (Problem.carry). On those frames ``handover`` asks the centre of mass to come over
the contacts that stay little by little, so the release finds it there. Every other keypose and phase
stays as it was."""

from __future__ import annotations

import numpy as np

from titere_motion.gates.common import th
from titere_motion.model import rolling
from titere_motion.motion import compose
from titere_motion.solver import geometry, settings


def worst_miss(solver, q, targets: dict) -> float:
    """How far (deg) the pose is from the farthest of its angle targets."""
    b = solver.kin.batch(q, perturb=False)
    meas = solver.measures(b)
    out = 0.0
    for name, t in targets.items():
        if t.unit != "deg" or name.startswith("prop."):
            continue
        for _, v in solver.target_values(b, meas, name):
            v = float(v[0])
            if np.isnan(v):
                continue
            off = [abs(v - t.v)] if t.v is not None else []
            off += [t.lo - v] if t.lo is not None else []
            off += [v - t.hi] if t.hi is not None else []
            out = max([out, *off])
    return out


def worth_it(solver, q, own_q, targets: dict) -> bool:
    """Whether balancing a keypose over the contacts that stay costs its targets: one is missed by more
    than settings.CARRY_MISS_DEG, and by that much less with the keypose's own contacts (``own_q``)."""
    return worst_miss(solver, q, targets) - worst_miss(solver, own_q, targets) > settings.CARRY_MISS_DEG


def rounded(solver, q) -> np.ndarray:
    """The pose with the small of the back rounded as far as the body rolls on it (model.rolling) where a
    contact that stays brings a roll and the pose, flat, has none: the pelvis tilted back by half the bend
    and the lumbar segment the other way by the other half, the chest and the hips where they were."""
    q = np.asarray(q, float).copy()
    b = solver.kin.batch(q, perturb=False)
    for act in solver.next_supports:
        for c in solver.supports:
            roll = solver.roll_points(b, c, act) if c.key in act else None
            if roll is None or roll[1][0]:
                continue
            half = 0.5 * rolling.table()[c.site]["min_bend_deg"] + settings.CARRY_BEND_DEG
            at = solver.model.qadr
            tilt = compose.axis_angle_quat((1.0, 0.0, 0.0), -half)
            q[3:7] = compose.quat_mul(tilt, q[3:7])
            q[at["lumbar_flex"]] += np.radians(2.0 * half)
            q[at["thoracic_flex"]] -= np.radians(half)
            return q
    return q


def _hull(solver, q, keys) -> np.ndarray:
    solver.set_active(keys)
    if solver.special:
        return solver.region(solver.kin.batch(q, perturb=False))
    pts = solver.support_points(solver.kin.batch(q, perturb=False))
    return geometry.hull(pts[:, :2]) if len(pts) >= 3 else np.zeros((0, 2))


def handover(solver, Q: dict) -> dict:
    """frame -> (the contacts that stay, how far (m) the centre of mass may still be from their support):
    on the frames a contact goes on carrying (schedule), from what the keypose lacks to nothing at the
    release, with no speed at either end."""
    from titere_motion.gates.balance import signed_distance
    p = solver.p
    full = th("balance", "com_margin_m") + settings.BALANCE_BUFFER_M
    out = {}
    for sp in p.timing.spans:
        held = p.carry.get(sp.start, {})
        stay = frozenset(c.key for c in p.contacts if c.active_in(sp.source) and c.active_in(sp.keypose))
        for kp, leaving in ((sp.source, True), (sp.keypose, False)) if held and sp.name == "to" else ():
            k = max([held.get(c.key, 0) for c in p.contacts if c.active_in(kp) and c.key not in stay] or [0])
            if not k:
                continue
            hull = _hull(solver, Q[kp], stay)
            solver.set_active(stay)
            com = solver.balance_com(solver.kin.batch(Q[kp], perturb=False))[0, :2]
            lack = max(0.0, full - signed_distance(com, hull)) if len(hull) >= 3 else 0.0
            for j in range(k):
                i = sp.start + j if leaving else sp.end - 1 - j
                t = (j + 1) / (k + 1)
                out[i] = (stay, lack * (1.0 - t * t * (3.0 - 2.0 * t)))
    return out


def schedule(solver, Q: dict, keyposes) -> dict:
    """first frame -> {contact key: frames} for every transition next to ``keyposes`` (the same two keyposes may
    come again at another pace): over how many frames after the source (the contact it leaves) or before the keypose (the one it puts down) the
    contact still carries. The blend of the two keyposes gives the centre of mass of each frame; the
    contact is let go at the first from which it stays over the others by the gate's margin and
    settings.CARRY_ROOM_M more."""
    from titere_motion.gates.balance import signed_distance
    p = solver.p
    need = th("balance", "com_margin_m") + settings.CARRY_ROOM_M
    out = {}
    for sp in p.timing.spans:
        a, b = sp.source, sp.keypose
        if sp.name != "to" or not {a, b} & set(keyposes):
            continue
        stay = [c.key for c in p.contacts if c.active_in(a) and c.active_in(b)]
        leaving = [c.key for c in p.contacts if c.active_in(a) and not c.active_in(b)] if a in keyposes else []
        landing = [c.key for c in p.contacts if c.active_in(b) and not c.active_in(a)] if b in keyposes else []
        if not (leaving or landing):
            continue
        over = []
        for i in range(sp.start, sp.end):
            alpha = p.timing.frame(i)[2]
            q = (1.0 - alpha) * Q[a] + alpha * Q[b]
            q[3:7] /= np.linalg.norm(q[3:7])
            hull = _hull(solver, q, stay)
            com = solver.balance_com(solver.kin.batch(q, perturb=False))[0, :2]
            over.append(len(hull) >= 3 and signed_distance(com, hull) >= need)
        n = len(over)
        after = next((k for k in range(n) if all(over[k:])), n)
        before = next((k for k in range(n) if all(over[:n - k])), n)
        out[sp.start] = {**{key: after for key in leaving}, **{key: before for key in landing}}
    return out
