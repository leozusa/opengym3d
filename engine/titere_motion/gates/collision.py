"""Collision gate: capsule proxies against each other, the props and the floor (mj_geomDistance).

self          proxy pairs on different segments overlapping more than 1 cm fail, unless
              the pair is in collision_allowlist.self (then up to its own max_overlap_m)
prop.<name>   a body proxy entering a prop proxy by more than 1 cm fails, unless the
              allow-list names (prop kind, segment) AND a contact between that segment
              and the prop is scheduled on that frame (then up to the entry's max_overlap_m,
              when it has one). The bar can never pass through
              the legs: a barbell part may not overlap a thigh or shank proxy at all
              (barbell_leg_overlap_max_m = 0, project QA policy), contact or not.
floor         body proxies below the floor by more than 1 cm fail unless the segment is in
              a scheduled floor contact (the support check judges it); props below the
              floor by more than 1 cm always fail
"""

from __future__ import annotations

import mujoco
import numpy as np

from titere_motion import tables
from titere_motion.gates.common import FAIL, PASS, argworst, check, gate, th


def _base(seg: str) -> tuple[str, str | None]:
    b, *s = seg.split(".")
    return b, (s[0] if s else None)


def self_allowance(seg1: str, seg2: str):
    """(allowed, max_overlap_m) for a pair of model segments."""
    (b1, s1), (b2, s2) = _base(seg1), _base(seg2)
    for e in tables.load("collision_allowlist")["self"]:
        if sorted(e["pair"]) == sorted([b1, b2]):
            if e.get("same_side") and s1 != s2:
                continue
            return True, e["max_overlap_m"]
    return False, None


def prop_allowed(ctx, kind: str, prop_name: str | None, seg: str, i: int) -> bool:
    """A body segment may enter a prop (or the floor) on frame i when the allow-list has
    (kind, segment) and a contact of the right segment with that prop is scheduled."""
    return prop_allowance(ctx, kind, prop_name, seg, i) is not None


def prop_allowance(ctx, kind: str, prop_name: str | None, seg: str, i: int):
    """How deep (m) a body segment may enter a prop (or the floor) on frame i: the allow-list
    entry's max_overlap_m (inf without one) when the list has (kind, segment) and a contact of the
    right segment with that prop is scheduled; None when it is not allowed."""
    b, side = _base(seg)
    for e in tables.load("collision_allowlist")["prop"]:
        if e["prop"] != kind or e["segment"] != b:
            continue
        of = e.get("contact_of")
        for c in ctx.motion.active_contacts(i):
            if (kind == "floor") != (c.on == "floor"):
                continue
            if kind != "floor" and c.prop != prop_name:
                continue
            cseg = ctx.model.site_segment(c.site)
            cb, cside = _base(cseg)
            mx = e.get("max_overlap_m")
            mx = np.inf if mx is None else float(mx)
            if of is None and cseg == seg:
                return mx
            if of is not None and cb in of and (side is None or cside is None or cside == side):
                return mx
    return None


def leg_segment(seg: str) -> bool:
    """A thigh or shank segment, which a barbell may never overlap."""
    return _base(seg)[0] in tables.load("gate_thresholds")["collision"]["barbell_leg_overlap_max_m"]["segments"]


def prop_overlap_limit(kind: str, seg: str) -> tuple[float, bool]:
    """(allowed overlap in m, whether the allow-list may waive it) of a body segment in a prop."""
    if kind == "barbell" and leg_segment(seg):
        return th("collision", "barbell_leg_overlap_max_m"), False
    return th("collision", "prop_overlap_max_m"), True


def run(ctx) -> dict:
    model, mo, n = ctx.model, ctx.motion, ctx.motion.n
    m = model.mj
    self_max = th("collision", "self_overlap_max_m")
    prop_max = th("collision", "prop_overlap_max_m")
    cutoff = th("collision", "distance_cutoff_m")
    ft = np.zeros(6)

    pairs = []
    bg = model.body_geoms
    for a in range(len(bg)):
        for b in range(a + 1, len(bg)):
            (g1, s1), (g2, s2) = bg[a], bg[b]
            if s1 == s2:
                continue
            allowed, mx = self_allowance(s1, s2)
            limit = (np.inf if mx is None else mx) if allowed else self_max
            if np.isfinite(limit):
                pairs.append((g1, g2, s1, s2, limit))

    self_excess = np.zeros(n)
    self_worst = [None] * n
    prop_excess = {k: np.zeros(n) for k in model.props}
    prop_worst = {k: [None] * n for k in model.props}
    floor_excess = np.zeros(n)
    floor_worst = [None] * n
    for i in range(n):
        d = ctx.data(i)
        for g1, g2, s1, s2, limit in pairs:
            dist = mujoco.mj_geomDistance(m, d, g1, g2, cutoff, ft)
            ex = -dist - limit
            if ex > self_excess[i]:
                self_excess[i] = ex
                self_worst[i] = f"{m.geom(g1).name}|{m.geom(g2).name}:{-dist:.4f}"
        for pname, p in model.props.items():
            for part, pg in p.geoms.items():
                for g, seg in bg:
                    lim, waivable = prop_overlap_limit(p.kind, seg)
                    dist = mujoco.mj_geomDistance(m, d, pg, g, cutoff, ft)
                    if -dist <= lim:
                        continue
                    if waivable:
                        allow = prop_allowance(ctx, p.kind, pname, seg, i)
                        if allow is not None:
                            if -dist <= allow:
                                continue
                            lim = allow
                    ex = -dist - lim
                    if ex > prop_excess[pname][i]:
                        prop_excess[pname][i] = ex
                        prop_worst[pname][i] = f"{m.geom(pg).name}|{m.geom(g).name}:{-dist:.4f}"
        for g, seg in bg:
            dist = mujoco.mj_geomDistance(m, d, model.floor_geom, g, cutoff, ft)
            if -dist > prop_max and not prop_allowed(ctx, "floor", None, seg, i):
                ex = -dist - prop_max
                if ex > floor_excess[i]:
                    floor_excess[i] = ex
                    floor_worst[i] = f"floor|{m.geom(g).name}:{-dist:.4f}"
        for p in model.props.values():
            if not p.movable:
                continue
            for pg in p.geoms.values():
                dist = mujoco.mj_geomDistance(m, d, model.floor_geom, pg, cutoff, ft)
                if -dist > prop_max:
                    ex = -dist - prop_max
                    if ex > floor_excess[i]:
                        floor_excess[i] = ex
                        floor_worst[i] = f"floor|{m.geom(pg).name}:{-dist:.4f}"

    checks = {}

    def add(key, excess, worst_pairs, target, thr):
        fail = excess > 0
        w, wi = argworst(excess)
        pair = worst_pairs[wi] if wi is not None and fail.any() else None
        checks[key] = check(FAIL if fail.any() else PASS, threshold=thr, values=excess, worst_value=w,
                            worst_frame=wi, fail_mask=fail, unit="m",
                            target=f"{target}:{pair.split(':')[0] if pair else ''}", priority="P0",
                            residual=w, detail={"worst_pair": pair, "per_frame_is": "overlap beyond the allowed depth"})

    add("self", self_excess, self_worst, "collision", {"overlap_max_m": self_max, "allowlist": "collision_allowlist.self"})
    for pname in sorted(model.props):
        thr = {"overlap_max_m": prop_max, "allowlist": "collision_allowlist.prop"}
        if model.props[pname].kind == "barbell":
            thr["leg_overlap_max_m"] = th("collision", "barbell_leg_overlap_max_m")
        add(f"prop.{pname}", prop_excess[pname], prop_worst[pname], "collision", thr)
    add("floor", floor_excess, floor_worst, "collision", {"overlap_max_m": prop_max})
    return gate(checks)
