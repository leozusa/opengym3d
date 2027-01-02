"""Contact gate: grips on props, support contacts on the floor or a pad, and load-bearing
contacts on a movable prop without a grip.

grip.<site>@<prop>     palm centre to the prop axis <= 1.0 cm; the nearest axis point on the
                        grip segment (shaft between the inner collars, dumbbell handle); the
                        prop axis across the palm (angle to the hand's grip axis); with lock
                        'full', the grip slips <= 5 mm from where the contact started: the
                        palm centre's coordinate along the prop axis, and the hand's roll
                        about it as an arc on the grip part's surface (radius x angle; the
                        palm centre sits on the axis, so its own roll would not show it).
                        On an angled bar, a goblet hold or two hands on one handle each hand has
                        its own grip line. A rope or a band held in the hand bends over it: only
                        its distance and place are judged. An attachment on its swivel, or a load
                        swinging free under the hand, turns about its grip: only its slip along it
palms_face.<prop>      a dumbbell held in both hands by its end: each palm faces the head it carries, within
                        equipment dumbbell_hold end_facing_max_deg
static_grip.<site>@<prop>  a palm gripping a static bar that carries the body: the same distance,
                        place on the bar, angle and slip (along the bar, and the hand's roll about it as
                        an arc on the bar's surface)
guide.<prop>            a guided bar (Smith machine): its middle and both its ends on the plane of its rails,
                        one end no higher than the other and the middle where the machine has it from
                        side to side, all within the contact slip
support.<site>@<surf>  lowest support point of the patch (sole: heel medial and lateral,
                        first and fifth metatarsal heads) within [-1.0, +1.5] cm of the
                        surface; on a static prop every patch point over the pad's rectangle
                        (within 1 cm of its edge: the pad's plane is not the pad). Lock
                        'full' fixes position and orientation: every patch point (not only
                        the lowest) lies in the height band; the patch is flat on its
                        surface, the spread of its point heights (highest minus lowest)
                        <= 5 mm on every frame, so a heel lifted with the metatarsal heads
                        down fails even when it was lifted from the first frame; and each
                        point drifts <= 5 mm in any direction from where the contact
                        started. Lock 'position' lets the patch pivot: the contact site
                        drifts <= 5 mm along the surface, and the side of the body the site is on
                        (Model.outward) faces the surface within 60 deg: the top of a foot whose
                        toes point into a box is not on it. Lock 'none' only touches
rest.<site>@body.<part>.<side>  an arm or a hand resting on the lifter's own body (gates.arm_rest)
prop_contact.<site>@<prop>  a non-grip contact with a movable prop (bar on the upper back):
                        the closest patch point within [-1.0, +1.5] cm of the named prop
                        part's surface (on a place of table bar_places, within its own
                        band and its tilt_any_frame_deg of the normal); with lock
                        'full', each patch point drifts <= 5 mm on
                        the prop (in the prop frame, normal component removed)
band_foot.<prop>.<side>  a band held down by the feet: the foot of its hand stands (its sole or its
                        forefoot has an active contact) on every frame; whether it touches is the
                        contact's own check
never_active.<site>@<surf>  a contact with no active frame fails: it holds nothing
free.<limb>.<side>     a foot, hand or knee without an active contact (free_limbs): never under
                        the floor or a pad, and not within 1 cm of it while it moves along it,
                        3 frames around its contacts' release and touch-down excepted
"""

from __future__ import annotations

import mujoco
import numpy as np

from titere_motion.gates import arm_rest, free_limbs, machines
from titere_motion.gates import supports as supports_gate
from titere_motion.gates.common import FAIL, PASS, argworst, check, gate, th
from titere_motion.model import arm_supports, bar_places, equipment


def _grip(ctx, c) -> dict:
    model, mo = ctx.model, ctx.motion
    prop = model.props[c.prop]
    side = c.site.split(".")[1]
    dmax = th("contact", "grip_axis_distance_max_m")
    amax = th("contact", "grip_axis_angle_max_deg")
    half = prop.data["grip_half_length_m"]
    n = mo.n
    dist = np.full(n, np.nan)
    along = np.full(n, np.nan)
    angle = np.full(n, np.nan)
    slip = np.full(n, np.nan)
    slip_max = th("contact", "slip_max_m")
    radius = prop.data.get("grip_radius_m") or \
        next(size for part, _, _, size in prop.data["geoms"] if part == prop.data["grip_part"])
    flexible = bool(prop.data.get("flexible"))
    turns = prop.data.get("roll") in ("pull", "plumb")        # free to turn about its grip
    own_line = "hands" in prop.data or "grips" in prop.data
    p_loc, a_loc = equipment.grip_line(prop.data, side)
    anchor = None
    for i in range(n):
        if not c.active(i):
            anchor = None
            continue
        pc = ctx.site_xpos[i, model.sites[c.site]]
        o = ctx.xpos[i, prop.body]
        ax = ctx.xmat[i, prop.body].reshape(3, 3)[:, 0]
        if own_line:
            Rp = ctx.xmat[i, prop.body].reshape(3, 3)
            ax = Rp @ a_loc
            o = o if flexible else o + Rp @ p_loc
        rel = pc - o
        t = rel @ ax
        dist[i] = np.linalg.norm(rel - t * ax)
        along[i] = abs(t)
        G = ctx.site_xmat[i, model.sites[f"grip_axis.{side}"]].reshape(3, 3)
        g = G[:, 2]
        if not flexible:
            angle[i] = np.degrees(np.arccos(min(1.0, abs(float(g @ ax)))))
        if c.lock == "full" and own_line:
            loc = ctx.xmat[i, prop.body].reshape(3, 3).T @ G[:, 0]
            e1 = np.cross(a_loc, [0.0, 0.0, 1.0]) if abs(a_loc[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            e2 = np.cross(a_loc, e1)
            roll = 0.0 if flexible or turns else float(np.arctan2(loc @ e2, loc @ e1))
            if anchor is None:
                anchor = (0.0 if flexible else t, roll)
            droll = (roll - anchor[1] + np.pi) % (2 * np.pi) - np.pi
            slip[i] = 0.0 if flexible else float(np.hypot(t - anchor[0], radius * droll))
        elif c.lock == "full":
            # the hand's direction normal to its grip axis, in the prop frame about the prop axis
            loc = ctx.xmat[i, prop.body].reshape(3, 3).T @ G[:, 0]
            roll = float(np.arctan2(loc[2], loc[1]))
            if anchor is None:
                anchor = (t, roll)
            droll = (roll - anchor[1] + np.pi) % (2 * np.pi) - np.pi
            slip[i] = float(np.hypot(t - anchor[0], radius * droll))
    act = ~np.isnan(dist)
    bad_d = act & (dist > dmax)
    bad_seg = act & (along > half)
    bad_a = act & (angle > amax)
    bad_s = ~np.isnan(slip) & (slip > slip_max)
    fail = bad_d | bad_seg | bad_a | bad_s
    w, wi = argworst(np.where(act, dist, -np.inf))
    status = FAIL if fail.any() else PASS
    resid = None
    if bad_d.any():
        resid = float(np.nanmax(np.where(bad_d, dist, np.nan)) - dmax)
    elif bad_seg.any():
        resid = float(np.nanmax(np.where(bad_seg, along, np.nan)) - half)
    elif bad_a.any():
        resid = float(np.nanmax(np.where(bad_a, angle, np.nan)) - amax)
    elif bad_s.any():
        resid = float(np.nanmax(slip) - slip_max)
    return check(status, threshold={"axis_distance_max_m": dmax, "grip_half_length_m": half, "axis_angle_max_deg": amax,
                                    "slip_max_m": slip_max},
                 values=dist, worst_value=w, worst_frame=wi, fail_mask=fail, unit="m",
                 target=f"contact:{c.site}@{c.on}", priority="P0", residual=resid,
                 detail={"axis_off_grip_frames": int(bad_seg.sum()), "axis_angle_max_deg": _nmax(angle),
                         "axis_distance_frames": int(bad_d.sum()), "axis_angle_frames": int(bad_a.sum()),
                         "grip_radius_m": radius, "slip_max_m": _nmax(slip), "slip_frames": int(bad_s.sum()),
                         "slip_per_frame": [None if np.isnan(x) else round(float(x), 6) for x in slip]})


def _static_grip(ctx, c) -> dict:
    """A palm gripping a static bar: on its axis, on the bar, the bar across the palm, without slip."""
    model, mo = ctx.model, ctx.motion
    side = c.site.split(".")[1]
    dmax, amax = th("contact", "grip_axis_distance_max_m"), th("contact", "grip_axis_angle_max_deg")
    slip_max, radius = th("contact", "slip_max_m"), model.props[c.prop].data["radius_m"]
    n = mo.n
    dist, along, angle, slip = (np.full(n, np.nan) for _ in range(4))
    anchor = None
    half = 0.0
    for i in range(n):
        if not c.active(i):
            anchor = None
            continue
        pc = ctx.site_xpos[i, model.sites[c.site]]
        o, ax, half = ctx.hold_line(c, i)
        t = float((pc - o) @ ax)
        dist[i], along[i] = float(np.linalg.norm(pc - o - t * ax)), abs(t)
        G = ctx.site_xmat[i, model.sites[f"grip_axis.{side}"]].reshape(3, 3)
        angle[i] = float(np.degrees(np.arccos(min(1.0, abs(float(G[:, 2] @ ax))))))
        e1 = np.cross(ax, [0.0, 0.0, 1.0])
        roll = float(np.arctan2(G[:, 0] @ np.cross(ax, e1), G[:, 0] @ e1)) if c.lock == "full" else 0.0
        if c.lock != "none":
            if anchor is None:
                anchor = (t, roll)
            droll = (roll - anchor[1] + np.pi) % (2 * np.pi) - np.pi
            slip[i] = float(np.hypot(t - anchor[0], radius * droll))
    act = ~np.isnan(dist)
    bad = {"axis_distance": act & (dist > dmax), "off_bar": act & (along > half), "axis_angle": act & (angle > amax),
           "slip": ~np.isnan(slip) & (slip > slip_max)}
    fail = np.any(list(bad.values()), axis=0)
    over = {"axis_distance": dist - dmax, "off_bar": along - half, "axis_angle": angle - amax, "slip": slip - slip_max}
    resid = next((float(np.nanmax(over[k][m])) for k, m in bad.items() if m.any()), None)
    w, wi = argworst(np.where(act, dist, -np.inf))
    return check(FAIL if fail.any() else PASS,
                 threshold={"axis_distance_max_m": dmax, "bar_half_length_m": half, "axis_angle_max_deg": amax,
                            "slip_max_m": slip_max, "lock": c.lock},
                 values=dist, worst_value=w, worst_frame=wi, fail_mask=fail, unit="m",
                 target=f"contact:{c.site}@{c.on}", priority="P0", residual=resid,
                 detail={"axis_angle_max_deg": _nmax(angle), "slip_max_m": _nmax(slip), "grip_radius_m": radius,
                         **{f"{k}_frames": int(m.sum()) for k, m in bad.items()}})


def _support(ctx, c) -> dict:
    mo = ctx.motion
    lo, hi = th("contact", "support_height_min_m"), th("contact", "support_height_max_m")
    slip_max = th("contact", "slip_max_m")
    flat_max = th("contact", "support_flatness_max_m")
    edge = th("contact", "support_pad_edge_tolerance_m")
    n = mo.n
    height = np.full(n, np.nan)
    top = np.full(n, np.nan)
    slip = np.full(n, np.nan)
    drift = np.full(n, np.nan)
    overhang = np.full(n, np.nan)
    site = ctx.model.sites[c.site]
    facing_max = th("contact", "support_facing_max_deg")
    turned = np.full(n, np.nan)
    body, out = ctx.model.outward(c.site)
    anchor = None
    for i in range(n):
        if not c.active(i):
            anchor = None
            continue
        pts = ctx.patch_points(c.site, i)
        turned[i] = np.degrees(np.arccos(np.clip(-(ctx.xmat[i, body].reshape(3, 3) @ out) @ ctx.support_normal(c, i),
                                                 -1.0, 1.0)))
        hs = [ctx.surface_height(c, i, p) for p in pts]
        top[i] = max(hs)
        height[i] = min(hs if ctx.round_shape(c, i) is None else [*hs, ctx.surface_height(c, i, ctx.site_xpos[i, site])])
        overhang[i] = max(ctx.pad_overhang(c, i, p) for p in pts)
        normal = ctx.support_normal(c, i)
        if c.lock == "full":
            if anchor is None:
                anchor = pts.copy()
            delta = pts - anchor
            tang = delta - np.outer(delta @ normal, normal)
            slip[i] = float(np.max(np.linalg.norm(tang, axis=1)))
            drift[i] = float(np.max(np.linalg.norm(delta, axis=1)))
        elif c.lock == "position":
            p = ctx.site_xpos[i, site]
            if anchor is None:
                anchor = p.copy()
            delta = p - anchor
            slip[i] = drift[i] = float(np.linalg.norm(delta - (delta @ normal) * normal))
    act = ~np.isnan(height)
    bad_h = act & ((height < lo) | (height > hi))
    full = c.lock == "full"
    spread = top - height
    bad_f = act & (top > hi) if full else np.zeros(n, bool)
    bad_t = act & (spread > flat_max) if full else np.zeros(n, bool)
    bad_o = act & (overhang > edge)
    bad_s = ~np.isnan(drift) & (drift > slip_max)
    bad_n = act & (turned > facing_max) if c.lock == "position" else np.zeros(n, bool)
    fail = bad_h | bad_f | bad_t | bad_o | bad_s | bad_n
    status = FAIL if fail.any() else PASS
    dev = np.where(height < lo, lo - height, np.where(height > hi, height - hi, 0.0))
    resid = None
    if bad_h.any():
        resid = float(np.nanmax(np.where(bad_h, dev, np.nan)))
    elif bad_f.any():
        resid = float(np.nanmax(np.where(bad_f, top, np.nan)) - hi)
    elif bad_t.any():
        resid = float(np.nanmax(np.where(bad_t, spread, np.nan)) - flat_max)
    elif bad_o.any():
        resid = float(np.nanmax(overhang) - edge)
    elif bad_s.any():
        resid = float(np.nanmax(drift) - slip_max)
    elif bad_n.any():
        # as a length, like the others: how far the surface leaves the patch per metre at that angle
        resid = float(np.radians(np.nanmax(turned) - facing_max))
    w, wi = argworst(np.where(act, np.abs(height - 0.5 * (lo + hi)), -np.inf))
    thr = {"height_min_m": lo, "height_max_m": hi, "slip_max_m": slip_max, "pad_edge_tolerance_m": edge,
           "lock": c.lock}
    if c.lock == "position":
        thr["facing_max_deg"] = facing_max
    if full:
        thr["flatness_max_m"] = flat_max
    return check(status, threshold=thr,
                 values=height, worst_value=None if wi is None else height[wi], worst_frame=wi, fail_mask=fail,
                 unit="m", target=f"contact:{c.site}@{c.on}", priority="P0", residual=resid,
                 detail={"slip_max_m": _nmax(slip), "drift_max_m": _nmax(drift), "height_frames": int(bad_h.sum()),
                         "patch_top_max_m": _nmax(top), "flat_frames": int(bad_f.sum()),
                         "patch_spread_max_m": _nmax(spread), "spread_frames": int(bad_t.sum()),
                         "slip_frames": int(bad_s.sum()),
                         "facing_max_deg": _nmax(turned), "facing_frames": int(bad_n.sum()),
                         "off_pad_max_m": _nmax(overhang), "off_pad_frames": int(bad_o.sum()),
                         "slip_per_frame": [None if np.isnan(x) else round(float(x), 6) for x in drift]})


def _prop_contact(ctx, c) -> dict:
    """A load-bearing contact on a movable prop without a grip: it must touch the prop part."""
    mo = ctx.motion
    own = c.site != bar_places.UPPER_BACK and c.site in bar_places.names()
    lo, hi = bar_places.gap_band(c.site, th("contact", "support_height_min_m"), th("contact", "support_height_max_m"))
    tilt_max = bar_places.rest()["tilt_any_frame_deg"] if own else None
    slip_max = th("contact", "slip_max_m")
    prop = ctx.model.props[c.prop]
    n = mo.n
    dist = np.full(n, np.nan)
    tilt = np.full(n, np.nan)
    slip = np.full(n, np.nan)
    anchor = normals = None
    for i in range(n):
        if not c.active(i):
            anchor = None
            continue
        pts = ctx.prop_contact_points(c, i)
        dist[i] = min(p[3] for p in pts)
        R = ctx.xmat[i, prop.body].reshape(3, 3)
        if own:
            tilt[i] = _rest_tilt(ctx, c, pts, R[:, 0], i)
        loc = np.array([R.T @ (p[2] - ctx.xpos[i, prop.body]) for p in pts])
        if c.lock == "full":
            if anchor is None:
                anchor = loc.copy()
                normals = np.array([R.T @ p[4] for p in pts])
            delta = loc - anchor
            tang = delta - normals * np.sum(delta * normals, axis=1, keepdims=True)
            slip[i] = float(np.max(np.linalg.norm(tang, axis=1)))
    act = ~np.isnan(dist)
    bad_d = act & ((dist < lo) | (dist > hi))
    bad_s = ~np.isnan(slip) & (slip > slip_max)
    bad_t = ~np.isnan(tilt) & (tilt > (tilt_max or 0.0))
    fail = bad_d | bad_s | bad_t
    dev = np.where(dist < lo, lo - dist, np.where(dist > hi, dist - hi, 0.0))
    resid = None
    if bad_d.any():
        resid = float(np.nanmax(np.where(bad_d, dev, np.nan)))
    elif bad_s.any():
        resid = float(np.nanmax(slip) - slip_max)
    w, wi = argworst(np.where(act, np.abs(dist - 0.5 * (lo + hi)), -np.inf))
    return check(FAIL if fail.any() else PASS,
                 threshold={"distance_min_m": lo, "distance_max_m": hi, "slip_max_m": slip_max,
                            **({"tilt_max_deg": tilt_max} if own else {})},
                 values=dist, worst_value=None if wi is None else dist[wi], worst_frame=wi, fail_mask=fail,
                 unit="m", target=f"contact:{c.site}@{c.on}", priority="P0", residual=resid,
                 detail={**({"tilt_max_deg": _nmax(tilt), "tilt_frames": int(bad_t.sum())} if own else {}),
                         "slip_max_m": _nmax(slip), "distance_frames": int(bad_d.sum()),
                         "slip_frames": int(bad_s.sum()),
                         "slip_per_frame": [None if np.isnan(x) else round(float(x), 6) for x in slip]})


def _rest_tilt(ctx, c, pts, axis, i: int) -> float:
    """Angle (deg) between a bar place's normal and the direction from its patch to the bar's axis, across the
    bar: 0 with the bar square on its place, 90 with it beside it."""
    body = pts[0][0]
    up = ctx.xmat[i, body].reshape(3, 3) @ ctx.model.bar_normal(c.site)
    out = 0.0
    for p in pts:
        off = ctx.xpos[i, ctx.model.props[c.prop].body] - p[2]
        off, u = (v - (v @ axis) * axis for v in (off, up))
        cos = float(off @ u) / max(float(np.linalg.norm(off) * np.linalg.norm(u)), 1e-9)
        out = max(out, float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))))
    return out


def _never_active(ctx, c) -> dict:
    """A contact the motion declares and no frame has: whatever it was to hold, nothing did."""
    return check(FAIL, threshold={"active_frames_min": 1}, fail_mask=np.ones(ctx.motion.n, bool), unit="frames",
                 target=f"contact:{c.site}@{c.on}", priority="P0", residual=1.0, detail={"active_frames": 0})


def _nmax(a):
    a = np.asarray(a, float)
    return None if np.all(np.isnan(a)) else round(float(np.nanmax(a)), 6)


def _guide(ctx, name: str) -> dict:
    """The whole of a guided bar where its rails hold it, on every frame."""
    p = ctx.model.props[name]
    point, normal = p.data["guide"]
    middle = np.abs((ctx.xpos[:, p.body] - point) @ normal)
    axis = ctx.xmat[:, p.body].reshape(-1, 3, 3)[:, :, 0]
    ends, side = (np.array(v) for v in zip(*(equipment.off_the_rail(p.data, c, a) for c, a in zip(ctx.xpos[:, p.body], axis))))
    off = np.max(np.stack([middle, ends, side]), axis=0)
    slip = th("contact", "slip_max_m")
    bad = off > slip
    k = int(np.argmax(off))
    return check(FAIL if bad.any() else PASS, threshold={"rail_distance_max_m": slip}, values=off, worst_value=off[k],
                 worst_frame=k, fail_mask=bad, unit="m", target=f"contact:guide@prop.{name}", priority="P0",
                 residual=off[k] - slip, detail={"middle_max_m": _nmax(middle), "ends_max_m": _nmax(ends),
                                                 "side_max_m": _nmax(side)})


def _band_foot(ctx, name: str, side: str) -> dict:
    """A band under a foot pulls from it while it stands on it, and only then."""
    n = ctx.motion.n
    feet = [c for c in ctx.motion.contacts if c.site in (f"sole.{side}", f"forefoot.{side}") and ctx.is_support(c)]
    loose = np.array([not any(c.active(i) for c in feet) for i in range(n)])
    pull = np.array([sum(ctx.held_pull(name, i)["tension"]) if loose[i] else 0.0 for i in range(n)])
    k = int(np.argmax(pull)) if loose.any() else None
    return check(FAIL if loose.any() else PASS, threshold={"foot_contacts_min": 1}, values=pull, worst_value=pull[k or 0],
                 worst_frame=k, fail_mask=loose, unit="N", target=f"contact:foot.{side}@prop.{name}", priority="P0",
                 residual=float(pull.max()), detail={"per_frame_is": "the band's pull on the frames without the foot"})


def _palms_face(ctx, name: str) -> dict:
    """How far (deg) the palms under a dumbbell's head are turned from facing it, the worse hand of each frame
    that holds it."""
    p, m = ctx.model.props[name], ctx.model
    most = p.data["palms_face"]
    held = np.array([all(any(c.site == f"palm_center.{s}" and c.prop == name for c in ctx.motion.active_contacts(i))
                         for s in "LR") for i in range(ctx.motion.n)])
    z = ctx.xmat[:, p.body].reshape(-1, 3, 3)[:, :, 2]
    n = [equipment.palm_normal(s, ctx.site_xmat[:, m.sites[f"grip_axis.{s}"]][:, [2, 5, 8]],
                               ctx.xmat[:, m.segments[f"hand.{s}"]][:, [2, 5, 8]]) for s in "LR"]
    off = np.degrees(np.arccos(np.clip([np.sum(v * z, axis=1) for v in n], -1.0, 1.0))).max(axis=0)
    bad = held & (off > most + 0.5)
    w, wi = argworst(np.where(held, off, -np.inf))
    return check(FAIL if bad.any() else PASS, threshold={"palm_to_head_max_deg": most}, values=np.where(held, off, np.nan),
                 worst_value=w, worst_frame=wi, fail_mask=bad, unit="deg", target=f"contact:grip@prop.{name}:facing",
                 priority="P0", residual=w - most)


def _hang_clearance(ctx):
    """Height (m) of the lowest body proxy over the floor on the frames whose only support is a static bar:
    within the contact band the body touches the floor, which carries it in part though no contact says so
    (a bar too low to hang from). None when no frame is carried by the hands alone."""
    n = ctx.motion.n
    m = ctx.model.mj
    low = np.full(n, np.nan)
    where = [None] * n
    for i in range(n):
        act = [c for c in ctx.motion.active_contacts(i) if ctx.is_support(c)]
        if not act or not all(ctx.is_static_grip(c) for c in act):
            continue
        d = ctx.data(i)
        z = []
        for g, seg in ctx.model.body_geoms:
            half = m.geom_size[g][1] if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.0
            z.append((float(d.geom_xpos[g][2] - half * abs(d.geom_xmat[g][8]) - m.geom_size[g][0]), seg))
        low[i], where[i] = min(z)
    judged = ~np.isnan(low)
    if not judged.any():
        return None
    least = th("contact", "support_height_max_m")
    bad = judged & (np.nan_to_num(low) <= least)
    w, wi = argworst(np.where(judged, low, np.inf), larger_is_worse=False)
    return check(FAIL if bad.any() else PASS, threshold={"floor_clearance_min_m": least}, values=low, worst_value=w,
                 worst_frame=wi, fail_mask=bad, unit="m", target="contact:hang_clearance", priority="P0", residual=least - w,
                 detail={"lowest_segment": where[wi]})


def run(ctx) -> dict:
    checks = {f"guide.{n}": _guide(ctx, n) for n, p in sorted(ctx.model.props.items()) if "guide" in p.data}
    checks.update({f"band_foot.{n}.{s}": _band_foot(ctx, n, s) for n, p in sorted(ctx.model.props.items())
                   if "anchor" in p.data and equipment.on_feet(p.data) for s in p.data["hands"]})
    checks.update(machines.contact_checks(ctx))
    checks.update({f"palms_face.{n}": _palms_face(ctx, n) for n, p in sorted(ctx.model.props.items()) if "palms_face" in p.data})
    clear = _hang_clearance(ctx)
    if clear is not None:
        checks["hang_clearance"] = clear
    seen: dict = {}
    for c in ctx.motion.contacts:
        key = f"{c.site}@{c.on}"
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > 1:
            key += f"#{seen[key]}"           # the same site on the same surface again, somewhere else
        if not any(c.active(i) for i in range(ctx.motion.n)):
            checks[f"never_active.{key}"] = _never_active(ctx, c)
        elif arm_supports.on_body(c.on):
            checks[f"rest.{key}"] = arm_rest.run(ctx, c)
        elif ctx.is_static_grip(c):
            checks[f"static_grip.{key}"] = _static_grip(ctx, c)
        elif ctx.tether(c, 0) is not None:
            checks[f"strap.{key}"] = supports_gate.strap_check(ctx, c)
        elif ctx.is_support(c):
            checks[f"support.{key}"] = _support(ctx, c)
            if c.prop is not None and ctx.model.props[c.prop].kind == "foot_hold":
                checks[f"over.{key}"] = supports_gate.over_check(ctx, c)
        elif ctx.is_grip(c):
            checks[f"grip.{key}"] = _grip(ctx, c)
        elif machines.on_machine(ctx, c):
            name, rec = machines.contact_check(ctx, c)
            checks[name] = rec
        else:
            checks[f"prop_contact.{key}"] = _prop_contact(ctx, c)
    checks.update(free_limbs.checks(ctx))
    checks.update(supports_gate.head_down_check(ctx))
    return gate(checks)
