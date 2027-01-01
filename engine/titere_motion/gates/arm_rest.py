"""Contact gate of a site resting on the lifter's own body (gates.contact calls it).

rest.<site>@body.<part>.<side>  the nearest point of the site (table arm_supports) within the contact band
                        [-1.0, +1.5] cm of the proxies' surface, the other end of a forearm lying along it within
                        others_within_m; locked, they keep their place on the
                        segment they rest on within the contact slip (lock 'full' every point, 'position' the
                        site). They lie on the surface between its joints (within the pad edge's tolerance), not
                        round its end, a forearm or a hand on its upper side (from_above_max_deg) and an
                        upper arm against its inner face (from_inside_max_deg)
"""

from __future__ import annotations

import numpy as np

from titere_motion.gates.common import FAIL, PASS, argworst, check, th
from titere_motion.model import arm_supports


def points(ctx, contact, i: int) -> list:
    """[(body id, world point, distance to the surface, outward normal, body id of the surface)] of frame i."""
    model = ctx.model
    pts, _ = arm_supports.body_points(model, contact.site)
    seg = arm_supports.surface_segment(contact.on)
    d = ctx.data(i)
    w = np.array([ctx.xpos[i, b] + ctx.xmat[i, b].reshape(3, 3) @ lc for b, lc in pts])
    dist, nrm = arm_supports.surface_distance(w, d.geom_xpos, d.geom_xmat, arm_supports.capsules(model, seg))
    return [(b, w[k], float(dist[k]), nrm[k], model.segments[seg]) for k, (b, _) in enumerate(pts)]


def bearing(ctx, contact, i: int) -> list:
    """physics.arm_rest points of a rest on frame i: on the body, or on a static pad."""
    if arm_supports.on_body(contact.on):
        lo, hi = th("contact", "support_height_min_m"), th("contact", "support_height_max_m")
        return [(contact.site, b, w, n, other) for b, w, dist, n, other in points(ctx, contact, i) if lo <= dist <= hi]
    normal = ctx.support_normal(contact, i)
    return [(contact.site, b, w, normal, None) for b, _, w in ctx.support_points(contact, i)]


def run(ctx, c) -> dict:
    n = ctx.motion.n
    lo, hi, slip_max = (th("contact", k) for k in ("support_height_min_m", "support_height_max_m", "slip_max_m"))
    within = arm_supports.body_points(ctx.model, c.site)[1]
    dist, off, slip = (np.full(n, np.nan) for _ in range(3))
    edge, up = th("contact", "support_pad_edge_tolerance_m"), arm_supports.upright_min(c.site)
    inner, seg = arm_supports.inward_min(c.site), arm_supports.surface_segment(c.on)
    long = arm_supports.surface_length(ctx.model, c.on)
    bad_o = np.zeros(n, bool)
    anchor = None
    for i in range(n):
        if not c.active(i):
            anchor = None
            continue
        pts = points(ctx, c, i)
        h = np.array([p[2] for p in pts])
        k = [int(np.argmin(h))]
        along = np.array([(pts[j][1] - ctx.xpos[i, pts[j][4]]) @ ctx.xmat[i, pts[j][4]].reshape(3, 3)[:, 2] for j in k])
        bad_o[i] = max(along.max(), -along.min() - long) > edge or (up is not None and min(p[3][2] for p in (pts if within is not None else [pts[k[0]]])) < up - 0.01) \
            or (inner is not None and min(pts[j][3] @ arm_supports.inward(ctx.model, ctx.xpos[i], seg) for j in k) < inner - 0.01)
        off[i] = max(lo - h.min(), h.min() - hi, -np.inf if within is None else h.max() - within)
        dist[i] = h.min()
        if c.lock == "none":
            continue
        other = pts[0][4]
        w = np.array([p[1] for p in pts]) if c.lock == "full" else ctx.site_xpos[i, ctx.model.sites[c.site]][None]
        loc = (w - ctx.xpos[i, other]) @ ctx.xmat[i, other].reshape(3, 3)
        anchor = loc if anchor is None else anchor
        slip[i] = float(np.linalg.norm(loc - anchor, axis=1).max())
    bad_d, bad_s = np.nan_to_num(off, nan=-1.0) > 0, np.nan_to_num(slip) > slip_max
    fail = bad_d | bad_s | bad_o
    w, wi = argworst(np.where(np.isnan(dist), -np.inf, np.abs(dist)))
    resid = float(np.nanmax(off)) if bad_d.any() else float(np.nanmax(slip) - slip_max) if bad_s.any() else \
        edge if bad_o.any() else None
    return check(FAIL if fail.any() else PASS, threshold={"distance_min_m": lo, "distance_max_m": hi, "slip_max_m": slip_max, "lock": c.lock},
                 values=dist, worst_value=dist[wi] if wi is not None else None, worst_frame=wi, fail_mask=fail, unit="m",
                 target=f"contact:{c.site}@{c.on}", priority="P0", residual=resid,
                 detail={"slip_max_m": None if np.all(np.isnan(slip)) else round(float(np.nanmax(slip)), 6),
                         "distance_frames": int(bad_d.sum()), "off_surface_frames": int(bad_o.sum()), "slip_frames": int(bad_s.sum())})
