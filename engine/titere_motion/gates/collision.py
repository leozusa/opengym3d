"""Collision gate: capsule proxies against each other, the props and the floor (mj_geomDistance).

self          proxy pairs on different segments overlapping more than 1 cm fail, unless
              the pair is in collision_allowlist.self (then up to its own max_overlap_m); an arm that
              rests on a thigh enters that thigh no deeper than arm_supports arm_overlap_max_m
prop.<name>   a body proxy entering a prop proxy by more than 1 cm fails, unless the
              allow-list names (prop kind, segment) AND a contact between that segment
              and the prop is scheduled on that frame (then up to the entry's max_overlap_m,
              when it has one). The bar can never pass through
              the legs or the head: a barbell part may not overlap a thigh, shank, head or neck
              proxy at all (barbell_leg_overlap_max_m and barbell_head_overlap_max_m = 0, project
              QA policy), contact or not.
line.<name>   a cable, a band or a rope of a held prop, as the straight line it is, entering a body
              proxy by more than 1 cm fails (it would run through the body); the hands holding it
              and, for a band anchored under the feet, the feet are left out
floor         body proxies below the floor by more than 1 cm fail unless the segment is in
              a scheduled floor contact (the support check judges it; up to the entry's
              max_overlap_m, when it has one); props below the floor by more than 1 cm always fail
prop_pair     any overlap of a part of a movable prop with a part of another prop (the two
              dumbbells converging over the head), solid to solid, fails on every frame
              (prop_pair_overlap_max_m = 0, project QA policy); no contact or allow-list waives it.
              Its detail carries the closest approach on each frame (clearance_m)
fixed         what does not move, looked at once: two props in the same place, a roller in the pad it belongs to,
              or any of them under the floor, beyond the plain limit
dumbbells     prop.<name> again: a dumbbell may not overlap the head at all (dumbbell_head_overlap_max_m = 0,
              project QA policy), nor, held in both hands, a forearm (table equipment dumbbell_hold)
allowance     what the allow-list waived, never hidden: for each (prop or floor, segment) that
              entered deeper than the plain limit (1 cm) because an entry allowed it, the depth
              used against the entry's max_overlap_m (none: any depth) on each frame, the worst
              frame and whether the segment carries a contact force there (its own contact on
              that prop) or not (an entry granted through contact_of: the thighs in a seat while
              the sitting bones are on it). WARN when a segment without a contact force of its
              own uses an allowance: a penetration the dynamics gives no reaction, for review
"""

from __future__ import annotations

import mujoco
import numpy as np

from titere_motion import tables
from titere_motion.gates import supports as supports_gate
from titere_motion.gates.common import FAIL, PASS, WARN, argworst, check, gate, num, runs, series, th
from titere_motion.gates import machines
from titere_motion.model import arm_supports, equipment


BARBELL_POLICIES = ("barbell_leg_overlap_max_m", "barbell_head_overlap_max_m")


def _base(seg: str) -> tuple[str, str | None]:
    b, *s = seg.split(".")
    return b, (s[0] if s else None)


def self_allowance(seg1: str, seg2: str, contacts=()):
    """(allowed, max_overlap_m) for a pair of model segments; an arm that one of the ``contacts`` rests on a
    thigh has a limit of its own there (arm_supports.overlap_limits)."""
    own = arm_supports.overlap_limits(contacts).get(frozenset((seg1, seg2)))
    if own is not None:
        return True, own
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
    on = [c for c in ctx.motion.active_contacts(i)
          if (c.on == "floor" if kind == "floor" else c.on != "floor" and c.prop == prop_name)]
    return contact_allowance(ctx.model, kind, on, seg)


def contact_allowance(model, kind: str, contacts, seg: str):
    """How deep (m) a segment may enter a surface of this kind that ``contacts`` are on (inf: any
    depth), or None: the deepest that one of them grants. For each contact the entries that name its
    site decide; without one, the entries that name no site."""
    b, side = _base(seg)
    entries = [e for e in equipment.allow_entries() if e["prop"] == kind and e["segment"] == b]
    out = None
    for c in contacts if entries else ():
        cseg = model.site_segment(c.site)
        cb, cside = _base(cseg)
        grants = [e for e in entries if (cseg == seg if e.get("contact_of") is None else
                                         cb in e["contact_of"] and (side is None or cside is None or cside == side))]
        own = [e for e in grants if _base(c.site)[0] in e.get("contact_site", ())]
        for e in own or [e for e in grants if not e.get("contact_site")]:
            mx = np.inf if e.get("max_overlap_m") is None else float(e["max_overlap_m"])
            out = mx if out is None else max(out, mx)
    return out


def bears_on(ctx, prop_name: str | None, seg: str, i: int) -> bool:
    """Whether a scheduled contact of a site on this segment is on that prop (or the floor) on
    frame i: the segment carries that contact's force."""
    for c in ctx.motion.active_contacts(i):
        if (prop_name is None) != (c.on == "floor"):
            continue
        if prop_name is not None and c.prop != prop_name:
            continue
        if ctx.model.site_segment(c.site) == seg:
            return True
    return False


def barbell_policy(seg: str) -> str | None:
    """The threshold of a segment a barbell may never overlap (a thigh or shank, the head and neck), or None."""
    t = tables.load("gate_thresholds")["collision"]
    return next((k for k in BARBELL_POLICIES if _base(seg)[0] in t[k]["segments"]), None)


def prop_overlap_limit(kind: str, seg: str) -> tuple[float, bool]:
    """(allowed overlap in m, whether the allow-list may waive it) of a body segment in a prop."""
    policy = barbell_policy(seg) if kind == "barbell" else None
    if policy is not None:
        return th("collision", policy), False
    return th("collision", "prop_overlap_max_m"), True


def dumbbell_limit(data: dict, seg: str) -> float | None:
    """Overlap (m) of a body segment with a dumbbell that nothing waives: the head, and for one held in both hands
    the forearms; None for the others, judged as with any prop."""
    base = _base(seg)[0]
    if base in tables.load("gate_thresholds")["collision"]["dumbbell_head_overlap_max_m"]["segments"]:
        return th("collision", "dumbbell_head_overlap_max_m")
    return data.get("forearm_overlap_max_m") if base == "ulna" else None


def line_exempt(data: dict, seg: str) -> bool:
    """A segment a held prop's line may touch: a hand that holds it, a foot that stands on its band."""
    b, side = _base(seg)
    return (b == "hand" and side in data["hands"]) or \
        (equipment.on_feet(data) and b in ("talus", "calcaneus", "toes"))


def _lines(ctx, name: str) -> tuple:
    """(excess (n,), worst pair per frame) of a held prop's lines beyond the allowed overlap."""
    from titere_motion.solver import geometry
    m, n = ctx.model.mj, ctx.motion.n
    data = ctx.model.props[name].data
    lim, r = th("collision", "prop_overlap_max_m"), data["line_radius_m"]
    bg = [(g, s) for g, s in ctx.model.body_geoms if not line_exempt(data, s)]
    ids = np.array([g for g, _ in bg])
    half = np.array([m.geom_size[g][1] if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.0 for g in ids])
    rad = np.array([m.geom_size[g][0] for g in ids])
    names = [m.geom(int(g)).name for g in ids]
    hips = _hips(ctx, ids, [s for _, s in bg])
    if hips is not None:
        rad, names = np.append(rad, min(rad[hips[0][0]], rad[hips[1][0]])), names + ["pelvis:between_thighs"]
    excess, worst_pair = np.zeros(n), [None] * n
    for i in range(n):
        d = ctx.data(i)
        P1, P2 = geometry.capsule_ends(d.geom_xpos[ids][None], d.geom_xmat[ids][None], half)
        if hips is not None:
            a, b = ((P1, P2)[end][:, k:k + 1] for k, end in hips)
            P1, P2 = np.concatenate([P1, a], axis=1), np.concatenate([P2, b], axis=1)
        for part, a, b in ctx.held_pull(name, i)["lines"]:
            depth = r + rad - geometry.seg_dist_any(a[None, None], b[None, None], P1, P2)[0]
            k = int(np.argmax(depth))
            if depth[k] - lim > excess[i]:
                excess[i] = depth[k] - lim
                worst_pair[i] = f"prop.{name}.{part}|{names[k]}:{depth[k]:.4f}"
    return excess, worst_pair


def _fixed(ctx):
    """(excess (n,), worst pair per frame) of the props that do not move into one another or under the floor; None
    without any. The beams of a machine are left out, as they are beside a movable prop."""
    m, d, model, lim = ctx.model.mj, ctx.data(0), ctx.model, th("collision", "prop_overlap_max_m")
    solids = [(name, part, g) for name, p in sorted(model.props.items()) if not p.movable
              for part, g in p.geoms.items() if part not in p.data.get("structural", ())]
    if not solids:
        return None
    worst, pair, ft = 0.0, None, np.zeros(6)
    for k, (name, part, g) in enumerate(solids):
        round_ = model.props[name].data.get("shapes") or {}
        others = [(None, None, model.floor_geom)] + [
            x for x in solids[k + 1:] if x[0] != name or (part in round_) != (x[1] in round_)]
        for other, _, h in others:
            depth = -mujoco.mj_geomDistance(m, d, h, g, th("collision", "distance_cutoff_m"), ft)
            if depth - lim > worst:
                worst, pair = depth - lim, f"{'floor' if other is None else m.geom(h).name}|{m.geom(g).name}:{depth:.4f}"
    return np.full(ctx.motion.n, worst), [pair] * ctx.motion.n


def _hips(ctx, ids, segments):
    """[(index of the thigh proxy nearest its hip joint, 0 or 1: the end at the hip)] left and right. The
    proxies leave a gap where the thighs meet the pelvis; a line through it would run through the body, so a
    line is also kept off the capsule that joins the two upper thighs."""
    m, d = ctx.model.mj, ctx.data(0)
    from titere_motion.solver import geometry
    out = []
    for s in ("L", "R"):
        near = []
        for k, (g, seg) in enumerate(zip(ids, segments)):
            if seg == f"femur.{s}":
                h = np.array([m.geom_size[g][1] if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.0])
                ends = geometry.capsule_ends(d.geom_xpos[[g]][None], d.geom_xmat[[g]][None], h)
                near += [(float(np.linalg.norm(e[0, 0] - d.xpos[ctx.model.segments[seg]])), k, i) for i, e in enumerate(ends)]
        if not near:
            return None
        out.append(min(near)[1:])
    return out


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
            allowed, mx = self_allowance(s1, s2, ctx.motion.contacts)
            limit = (np.inf if mx is None else mx) if allowed else self_max
            if np.isfinite(limit):
                pairs.append((g1, g2, s1, s2, limit))

    self_excess = np.zeros(n)
    self_worst = [None] * n
    prop_excess = {k: np.zeros(n) for k in model.props}
    prop_worst = {k: [None] * n for k in model.props}
    floor_excess = np.zeros(n)
    floor_worst = [None] * n
    pp_max = th("collision", "prop_pair_overlap_max_m")
    pp_excess = np.zeros(n)
    pp_worst = [None] * n
    pp_clear = np.full(n, np.inf)       # closest approach of two props (m), capped at the distance cutoff
    names = sorted(model.props)
    prop_pairs = [(a, b) for x, a in enumerate(names) for b in names[x + 1:]
                  if model.props[a].movable or model.props[b].movable]
    used: dict = {}            # (surface, segment) -> {"allowed": m or inf, "depth": (n,), "unborne": (n,) bool}

    def use(where, seg, allowed, depth, i, borne):
        u = used.setdefault((where, seg), {"allowed": allowed, "depth": np.zeros(n), "unborne": np.zeros(n, bool)})
        if depth > u["depth"][i]:
            u["depth"][i] = depth
        u["unborne"][i] |= not borne

    on_machine = bool(machines.names(ctx))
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
                    never = dumbbell_limit(p.data, seg) if p.kind == "dumbbell" else None
                    if never is not None:
                        lim, waivable = never, False
                    dist = mujoco.mj_geomDistance(m, d, pg, g, cutoff, ft)
                    if -dist <= lim:
                        continue
                    if waivable:
                        allow = prop_allowance(ctx, p.kind, pname, seg, i)
                        if allow is not None:
                            allow = max(min(allow, machines.part_limit(p.kind, part, p.data, seg, on_machine)), lim)
                            use(f"prop.{pname}", seg, allow, -dist, i, bears_on(ctx, pname, seg, i))
                            if -dist <= allow:
                                continue
                            lim = allow
                    ex = -dist - lim
                    if ex > prop_excess[pname][i]:
                        prop_excess[pname][i] = ex
                        prop_worst[pname][i] = f"{m.geom(pg).name}|{m.geom(g).name}:{-dist:.4f}"
        for g, seg in bg:
            dist = mujoco.mj_geomDistance(m, d, model.floor_geom, g, cutoff, ft)
            allow = prop_allowance(ctx, "floor", None, seg, i) if -dist > prop_max else None
            if allow is not None:
                use("floor", seg, allow, -dist, i, bears_on(ctx, None, seg, i))
            if -dist > prop_max and (allow is None or -dist > allow):
                ex = -dist - (prop_max if allow is None else allow)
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

        for a, b in prop_pairs:
            for pa, ga in model.props[a].geoms.items():
                for pb, gb in model.props[b].geoms.items():
                    if pa in model.props[a].data.get("structural", ()) or pb in model.props[b].data.get("structural", ()):
                        continue                 # a machine's beams pass by its own seat; the body is kept off them
                    dist = mujoco.mj_geomDistance(m, d, ga, gb, cutoff, ft)
                    pp_clear[i] = min(pp_clear[i], dist)
                    ex = -dist - pp_max
                    if ex > 0 and ex > pp_excess[i]:
                        pp_excess[i] = ex
                        pp_worst[i] = f"{m.geom(ga).name}|{m.geom(gb).name}:{-dist:.4f}"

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
            thr["leg_overlap_max_m"], thr["head_overlap_max_m"] = (th("collision", k) for k in BARBELL_POLICIES)
        add(f"prop.{pname}", prop_excess[pname], prop_worst[pname], "collision", thr)
    for pname in sorted(model.props):
        if "pull" in model.props[pname].data:
            add(f"line.{pname}", *_lines(ctx, pname), "collision", {"overlap_max_m": prop_max})
    checks.update(supports_gate.line_checks(ctx))
    fixed = _fixed(ctx)
    if fixed is not None:
        add("fixed", *fixed, "collision", {"overlap_max_m": prop_max})
    add("floor", floor_excess, floor_worst, "collision", {"overlap_max_m": prop_max})
    if prop_pairs:
        add("prop_pair", pp_excess, pp_worst, "collision", {"overlap_max_m": pp_max})
        cf = int(np.argmin(pp_clear))
        checks["prop_pair"]["detail"].update({
            "clearance_is": "closest approach of two props on each frame, solid to solid (m; the distance "
                            "cutoff when farther)",
            "clearance_m": series(np.minimum(pp_clear, cutoff)),
            "min_clearance_m": num(min(pp_clear[cf], cutoff)), "min_clearance_frame": cf})
    checks["allowance"] = allowance_check(used, prop_max, n)
    return gate(checks)


def allowance_check(used: dict, plain: float, n: int) -> dict:
    """What the allow-list waived beyond the plain limit, per (surface, segment): the depth used on
    each frame against the entry's max_overlap_m. Only depths beyond the plain limit count as a
    use. WARN when a segment uses it on a frame where it has no contact of its own on that surface
    (no contact force: the depth has no reaction in the dynamics)."""
    pairs, worst_all, warn = {}, np.zeros(n), np.zeros(n, bool)
    for (where, seg), u in sorted(used.items()):
        depth = np.where(u["depth"] > plain, u["depth"], 0.0)
        if not depth.any():
            continue
        unborne = u["unborne"] & (depth > 0)
        w, wi = argworst(depth)
        allowed = None if not np.isfinite(u["allowed"]) else float(u["allowed"])
        pairs[f"{where}|{seg}"] = {
            "allowed_m": num(allowed), "worst_m": num(w), "worst_frame": int(wi),
            "used_of_allowed": num(w / allowed) if allowed else None,
            "frames": runs(depth > 0), "no_contact_force_frames": runs(unborne),
            "per_frame": series(depth)}
        worst_all = np.maximum(worst_all, np.where(unborne, depth, 0.0))
        warn |= unborne
    w, wi = argworst(worst_all)
    return check(WARN if warn.any() else PASS, threshold={"plain_overlap_max_m": plain,
                                                          "allowlist": "collision_allowlist.prop"},
                 values=worst_all, worst_value=w, worst_frame=wi if warn.any() else None,
                 warn_mask=warn if warn.any() else None, unit="m",
                 detail={"per_frame_is": "deepest overlap the allow-list waived (beyond the plain limit) on a "
                                         "segment without a contact force of its own there; every waived pair, "
                                         "with or without a contact, is listed in pairs",
                         "pairs": pairs,
                         "warn_is": "a segment with no contact of its own on that surface uses an allowance: "
                                    "a penetration without a reaction force"})
