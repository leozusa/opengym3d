"""What each hand does on every frame, for a viewer to draw (scene bundle, ``hands``).

It is derived from the motion's contacts and drawn only: the model keeps its one capsule per hand, and no
joint, mass or gate knows about it. Per side, frame ranges with a ``state``:

    fist      closed around what it holds: ``on`` names the part, ``radius`` (m) is its radius, ``point`` and
              ``axis`` its centre line in the hand's body frame (mean of the range; the axis toward the thumb),
              ``style`` how it closes (titere_motion.grip.CLOSED) and ``styles`` the ones that suit what it
              holds, for a viewer that lets them be compared: none of them changes the motion
    open      flat, the fingers straight: a palm on the floor, a mat, a bench or a box
    relaxed   the fingers half bent

A spec's ``params.grip.style`` (carried by the motion) names the style, or ``open`` or ``relaxed`` for the whole
rep; ``full`` also closes a hand that holds nothing (a fist without ``on``).

``shape`` places the drawing: the hand's body and the geom it stands for (the wrist is the body's origin), the
direction the palm faces, the thumb's side and the fingers' in that frame, the length from the wrist to the
knuckles and how far in front of the bones the palm's surface is.
"""

from __future__ import annotations

import numpy as np

from titere_motion import grip
from titere_motion.gates.common import runs
from titere_motion.model import equipment

SIDES = ("L", "R")
# what each kind of held part suits: a straight bar takes any closed hand; a handle, a horn or a kettlebell has
# no length beside the hand for the thumb or a strap; a rope or a band bends over the hand
BAR_STYLES = grip.CLOSED
HANDLE_STYLES = ("full", "thumbless")
SOFT_STYLES = ("full",)


def held_part(ctx, contact):
    """(radius of the part a palm holds, the closed styles that suit it) or None for a contact that is no grip."""
    p = ctx.model.props.get(contact.prop)
    if p is not None and "tethers" in p.data and contact.site.startswith("palm_center."):
        return p.data["grip_radius_m"], HANDLE_STYLES
    if p is None or not (ctx.is_grip(contact) or ctx.is_static_grip(contact)):
        return None
    data = p.data
    if data.get("hold") in ("end", "goblet") and p.kind == "dumbbell":
        return None                                              # its head rests on the open palms
    if data.get("flexible"):
        return data["grip_radius_m"], SOFT_STYLES
    if "holds" in data:
        return data["radius_m"], BAR_STYLES
    geoms = {g[0]: g for g in data["geoms"]}
    side = contact.site[-1]
    part = f"handle.{side}" if f"handle.{side}" in geoms else "horn.a" if "horn.a" in geoms and "grips" in data else \
        f"grip.{side}" if f"grip.{side}" in geoms else data["grip_part"]
    straight = p.kind in ("barbell", "dumbbell") or data.get("attachment") == "bar"
    return float(geoms[part][3]), BAR_STYLES if straight else HANDLE_STYLES


def grip_line(ctx, contact, i: int):
    """(point, unit axis toward the thumb) of the held part's centre line at the palm, in the hand's body frame."""
    m = ctx.model
    side = contact.site[-1]
    body = m.segments[f"hand.{side}"]
    R, o = ctx.xmat[i, body].reshape(3, 3), ctx.xpos[i, body]
    pc = ctx.site(contact.site)[i]
    across = ctx.site_xmat[i, m.sites[f"grip_axis.{side}"]].reshape(3, 3)[:, 2]
    p = m.props[contact.prop]
    if ctx.is_static_grip(contact):
        q, ax, _ = ctx.hold_line(contact, i)
    elif p.data.get("flexible") or "tethers" in p.data:
        q, ax = pc, across                                      # it bends to lie across the palm
    else:
        c, Rp = ctx.xpos[i, p.body], ctx.xmat[i, p.body].reshape(3, 3)
        pl, al = equipment.grip_line(p.data, side)
        q, ax = c + Rp @ pl, Rp @ al
    q = q + ((pc - q) @ ax) * ax                                 # the point of the line beside the palm
    ax = R.T @ ax
    return R.T @ (q - o), ax if ax @ thumb_side(ctx) > 0 else -ax


def thumb_side(ctx) -> np.ndarray:
    """The thumb's side in a hand's body frame: forward (-Y) at rest, where the palms face each other."""
    return np.array([0.0, -1.0, 0.0])


def shape(ctx) -> dict:
    out = {}
    m = ctx.model
    for s in SIDES:
        body = m.segments[f"hand.{s}"]
        geom = next(g for g, seg in m.body_geoms if seg == f"hand.{s}")
        palm = np.array(m.mj.site_pos[m.sites[f"palm_center.{s}"]])
        knuckles = float(m.anth.landmarks["wjc"][2] - m.anth.landmarks["met3"][2])
        out[s] = {"body": m.mj.body(body).name, "geom": int(geom), "palm": [-1.0 if s == "L" else 1.0, 0.0, 0.0],
                  "thumb": thumb_side(ctx).tolist(), "fingers": [0.0, 0.0, -1.0], "length": round(knuckles, 5),
                  "surface": round(abs(float(palm[0])), 5)}
    return out


def states(ctx) -> dict:
    """side -> [{frames, state, ...}] covering every frame, consecutive equal frames joined."""
    mo = ctx.motion
    declared = (mo.grip or {}).get("style") or {}
    out = {}
    for s in SIDES:
        style = declared.get(s)
        on = [None] * mo.n                                        # the palm contact that shapes the hand
        for i in range(mo.n):
            act = [c for c in mo.active_contacts(i) if c.site == f"palm_center.{s}"]
            grips = [c for c in act if held_part(ctx, c) is not None]
            on[i] = (grips or act or [None])[0]
        rows = []
        for key in dict.fromkeys(None if c is None else c.on for c in on):
            for a, b in runs([(None if c is None else c.on) == key for c in on]):
                rows.append((a, b, on[a]))
        out[s] = [_state(ctx, a, b, c, style) for a, b, c in sorted(rows, key=lambda r: r[0])]
    return out


def _state(ctx, a: int, b: int, contact, style) -> dict:
    e = {"frames": [int(a), int(b)]}
    if style in ("open", "relaxed"):
        return {**e, "state": style}
    held = None if contact is None else held_part(ctx, contact)
    if held is None:
        if style == "full" and contact is None:
            return {**e, "state": "fist", "style": "full"}
        return {**e, "state": "relaxed" if contact is None else "open"}
    radius, styles = held
    pts, axes = zip(*(grip_line(ctx, contact, i) for i in range(a, b + 1)))
    axis = np.mean(axes, axis=0)
    # a style that does not suit the part is drawn as a full hand
    return {**e, "state": "fist", "on": contact.on, "radius": round(float(radius), 5), "style": style if style in styles else "full",
            "styles": list(styles), "point": [round(float(v), 5) + 0.0 for v in np.mean(pts, axis=0)],
            "axis": [round(float(v), 6) + 0.0 for v in axis / np.linalg.norm(axis)]}


def export(ctx) -> dict:
    return {"shape": shape(ctx), **states(ctx)}
