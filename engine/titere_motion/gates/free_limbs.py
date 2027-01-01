"""Feet, hands and knees without an active contact: where they are over the floor and the pads.

A contact says where a limb bears weight; between two contacts, or with none declared, no contact
check looks at it. Here the limb's own patches are measured against the nearest surface under them (the
floor, or the pad of a static prop the point is over): the contact gate judges them (``free.<limb>.<side>``)
and the solver keeps them clear (Solver._free_limb_rows).

A limb that rests on a surface, or slides over it on purpose, is a contact: lock 'none' touches and may
slide.
"""

from __future__ import annotations

import numpy as np

from titere_motion.gates.common import FAIL, PASS, argworst, check, th
from titere_motion.model import pads

SIDES = ("L", "R")
# limb -> (the segments whose contacts, grips included, put it down; the sites whose patches are measured)
LIMBS = {
    "foot": (("calcaneus", "toes"), ("sole", "forefoot", "toe_tip", "instep", "heel_back")),
    "hand": (("hand", "ulna"), ("palm_center",)),
    "knee": (("tibia",), ("knee",)),
}


def in_contact(model, contacts, limb: str, side: str) -> bool:
    """Whether one of ``contacts`` (anything with a ``site``) is on this limb."""
    own = {f"{s}.{side}" for s in LIMBS[limb][0]}
    return any(model.site_segment(c.site) in own for c in contacts)


def patch(model, limb: str, side: str) -> list:
    """[(body id, local point)] of the limb's patches."""
    return [p for site in LIMBS[limb][1] for p in model.patch(f"{site}.{side}")]


def surface_under(static_pads, point) -> tuple:
    """(origin, normal) of the surface under a world point: the floor, or the highest pad (an entry of
    ``static_pads``: (pad, world origin, world axes)) whose rectangle it is over and whose underside it
    is not below."""
    best, height = (np.zeros(3), np.array([0.0, 0.0, 1.0])), float(point[2])
    for pad, o, R in static_pads:
        loc = R.T @ (np.asarray(point, float) - o)
        if abs(loc[0]) <= 0.5 * pad["width_m"] and abs(loc[1]) <= 0.5 * pad["length_m"] and \
                -pad["thickness_m"] < loc[2] < height:
            best, height = (o, R[:, 2]), float(loc[2])
    return best


def _pads(ctx, i: int) -> list:
    return [(pad, *pads.frame(pad, ctx.xpos[i, p.body], ctx.xmat[i, p.body]))
            for p in ctx.model.props.values() if not p.movable for pad in p.data.get("pads", {}).values()]


def checks(ctx) -> dict:
    """free.<limb>.<side> for every foot, hand and knee without an active contact on some frame: its
    lowest patch point under the surface by more than free_limb_depth_max_m on any frame, or within
    free_limb_near_m of it while it moves along it faster than free_limb_speed_max_m_s (it drags), except
    within free_limb_grace_s of a contact it leaves or takes."""
    mo, model, n = ctx.motion, ctx.model, ctx.motion.n
    depth, near = th("contact", "free_limb_depth_max_m"), th("contact", "free_limb_near_m")
    fast = th("contact", "free_limb_speed_max_m_s")
    grace = int(round(th("contact", "free_limb_grace_s") * mo.fps))
    surfaces = [_pads(ctx, i) for i in range(n)]
    active = [mo.active_contacts(i) for i in range(n)]
    out = {}
    for limb in LIMBS:
        for s in SIDES:
            air = np.array([not in_contact(model, active[i], limb, s) for i in range(n)])
            if not air.any():
                continue
            height, speed = np.full(n, np.nan), np.zeros(n)
            pts = [np.array([ctx.xpos[i, b] + ctx.xmat[i, b].reshape(3, 3) @ lc for b, lc in patch(model, limb, s)])
                   for i in range(n)]
            for i in np.flatnonzero(air):
                under = [surface_under(surfaces[i], p) for p in pts[i]]
                h = [float((p - o) @ nrm) for p, (o, nrm) in zip(pts[i], under)]
                k = int(np.argmin(h))
                height[i] = h[k]
                steps = [pts[i][k] - pts[i - 1][k]] if i else []
                steps += [pts[i + 1][k] - pts[i][k]] if i + 1 < n else []
                nrm = under[k][1]
                # a hold beside a movement is at rest: the slower of its two sides
                speed[i] = min([float(np.linalg.norm(d - (d @ nrm) * nrm)) for d in steps] or [0.0]) * mo.fps
            down = np.flatnonzero(~air)
            settling = np.array([len(down) > 0 and np.abs(down - i).min() <= grace for i in range(n)])
            low = np.where(air, height, np.inf)
            sunk = low < -depth
            drag = (low < near) & (speed > fast) & ~settling
            fail = sunk | drag
            w, wi = argworst(np.where(air, height, np.inf), larger_is_worse=False)
            excess = max(-w - depth, 0.0) if sunk.any() else float((near - low[drag]).max()) if drag.any() else 0.0
            out[f"free.{limb}.{s}"] = check(
                FAIL if fail.any() else PASS,
                threshold={"depth_max_m": depth, "near_m": near, "speed_max_m_s": fast, "grace_frames": grace},
                values=height, worst_value=w, worst_frame=wi, fail_mask=fail, unit="m",
                target=f"contact:free.{limb}.{s}", priority="P0", residual=excess,
                detail={"sunk_frames": int(sunk.sum()), "drag_frames": int(drag.sum()),
                        "drag_speed_max_m_s": round(float(speed[drag].max()), 6) if drag.any() else None,
                        "per_frame_is": "height of the limb's lowest patch point over the surface under it, on "
                                        "the frames without a contact of its own"})
    return out
