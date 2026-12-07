"""Contact gate: grips on props and support contacts on the floor or a pad.

grip.<site>@<prop>     palm centre to the prop axis <= 1.0 cm; the nearest axis point on the
                        grip segment (shaft between the inner collars, dumbbell handle); the
                        prop axis across the palm (angle to the hand's grip axis)
support.<site>@<surf>  lowest support point of the patch (sole: heel medial and lateral,
                        first and fifth metatarsal heads) within [-1.0, +1.5] cm of the
                        surface; with lock 'full', each point drifts <= 5 mm along the
                        surface from where the contact started
"""

from __future__ import annotations

import numpy as np

from titere_motion.gates.common import FAIL, PASS, argworst, check, gate, th

GRIP_KINDS = ("barbell", "dumbbell")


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
    for i in range(n):
        if not c.active(i):
            continue
        pc = ctx.site_xpos[i, model.sites[c.site]]
        o = ctx.xpos[i, prop.body]
        ax = ctx.xmat[i, prop.body].reshape(3, 3)[:, 0]
        rel = pc - o
        t = rel @ ax
        dist[i] = np.linalg.norm(rel - t * ax)
        along[i] = abs(t)
        g = ctx.site_xmat[i, model.sites[f"grip_axis.{side}"]].reshape(3, 3)[:, 2]
        angle[i] = np.degrees(np.arccos(min(1.0, abs(float(g @ ax)))))
    act = ~np.isnan(dist)
    bad_d = act & (dist > dmax)
    bad_seg = act & (along > half)
    bad_a = act & (angle > amax)
    fail = bad_d | bad_seg | bad_a
    w, wi = argworst(np.where(act, dist, -np.inf))
    status = FAIL if fail.any() else PASS
    resid = None
    if bad_d.any():
        resid = float(np.nanmax(np.where(bad_d, dist, np.nan)) - dmax)
    elif bad_seg.any():
        resid = float(np.nanmax(np.where(bad_seg, along, np.nan)) - half)
    elif bad_a.any():
        resid = float(np.nanmax(np.where(bad_a, angle, np.nan)) - amax)
    return check(status, threshold={"axis_distance_max_m": dmax, "grip_half_length_m": half, "axis_angle_max_deg": amax},
                 values=dist, worst_value=w, worst_frame=wi, fail_mask=fail, unit="m",
                 target=f"contact:{c.site}@{c.on}", priority="P0", residual=resid,
                 detail={"axis_off_grip_frames": int(bad_seg.sum()), "axis_angle_max_deg": _nmax(angle),
                         "axis_distance_frames": int(bad_d.sum()), "axis_angle_frames": int(bad_a.sum())})


def _support(ctx, c) -> dict:
    mo = ctx.motion
    lo, hi = th("contact", "support_height_min_m"), th("contact", "support_height_max_m")
    slip_max = th("contact", "slip_max_m")
    n = mo.n
    height = np.full(n, np.nan)
    slip = np.full(n, np.nan)
    anchor = None
    d = None
    for i in range(n):
        if not c.active(i):
            anchor = None
            continue
        pts = ctx.patch_points(c.site, i)
        height[i] = min(ctx.surface_height(c, i, p) for p in pts)
        if c.lock == "full":
            d = ctx.data(i) if c.on != "floor" else None
            normal = ctx.support_normal(c, d)
            if anchor is None:
                anchor = pts.copy()
            delta = pts - anchor
            tang = delta - np.outer(delta @ normal, normal)
            slip[i] = float(np.max(np.linalg.norm(tang, axis=1)))
    act = ~np.isnan(height)
    bad_h = act & ((height < lo) | (height > hi))
    bad_s = ~np.isnan(slip) & (slip > slip_max)
    fail = bad_h | bad_s
    status = FAIL if fail.any() else PASS
    dev = np.where(height < lo, lo - height, np.where(height > hi, height - hi, 0.0))
    resid = None
    if bad_h.any():
        resid = float(np.nanmax(np.where(bad_h, dev, np.nan)))
    elif bad_s.any():
        resid = float(np.nanmax(slip) - slip_max)
    w, wi = argworst(np.where(act, np.abs(height - 0.5 * (lo + hi)), -np.inf))
    return check(status, threshold={"height_min_m": lo, "height_max_m": hi, "slip_max_m": slip_max},
                 values=height, worst_value=None if wi is None else height[wi], worst_frame=wi, fail_mask=fail,
                 unit="m", target=f"contact:{c.site}@{c.on}", priority="P0", residual=resid,
                 detail={"slip_max_m": _nmax(slip), "height_frames": int(bad_h.sum()), "slip_frames": int(bad_s.sum()),
                         "slip_per_frame": [None if np.isnan(x) else round(float(x), 6) for x in slip]})


def _nmax(a):
    a = np.asarray(a, float)
    return None if np.all(np.isnan(a)) else round(float(np.nanmax(a)), 6)


def run(ctx) -> dict:
    checks, na = {}, []
    for c in ctx.motion.contacts:
        key = f"{c.site}@{c.on}"
        if c.on == "floor" or (c.prop in ctx.model.props and not ctx.model.props[c.prop].movable):
            checks[f"support.{key}"] = _support(ctx, c)
        elif ctx.model.props[c.prop].kind in GRIP_KINDS and c.site.startswith("palm_center."):
            checks[f"grip.{key}"] = _grip(ctx, c)
        else:
            na.append(f"{key}: load-bearing contact on a movable prop without a grip (judged by collision only)")
    return gate(checks, na)
