"""Balance gate: quasi-static centre of mass over the support, barbell tilt, bar path.

com_support    the centre of mass of the body and the props it holds, projected on the
               floor, lies inside the convex hull of the active load-bearing support points
               (sole and palm patches, back or sacrum on a pad: only the patch points within
               the contact height band of their surface and over the pad) by at least the
               margin (2 cm). Design section 7 lists the margin among the hard gates: inside
               by less, or outside, is FAIL
               A cable, a band anchored to the ground or a machine, or a guided bar's rail also
               pushes the body: then the point judged is the static centre of pressure, where the
               supports' resultant acts with nothing moving (balance_point: the centre of mass
               shifted by the moment of those forces about the height the supports answer at, a seat's
               or a bench's as much as the floor's, and with a backrest's push; exactly the centre of
               mass without them). A
               rail counts for at most guide_reaction_max_fraction of the weight on the feet
com_hang       a body hanging from one static bar, its hands the only support (no machine carries part of it), has no polygon:
               that point stays within hang_tolerance_H x stature of the bar between the hands,
               horizontally (P2); com_support does not judge those frames
com_midfoot    when the motion carries the spec's balance {com_over: midfoot, tol_H} and both
               soles are on the floor: the horizontal distance of that centre of mass from
               the midpoint of the two midfoot sites stays within tol_H x stature on every
               frame (the solver keeps it as a P2 row); beyond it is FAIL, P2
bar_tilt.<p>   barbell axis within 3 deg of horizontal, every frame
bar_turn.<p>   barbell held in both hands across the way the lifter faces, within 3 deg, every frame
               it is held (on uneven feet nothing else keeps it from turning); not judged when a
               target of the spec turns the trunk
bar_path.<p>   with bar_path {kind: vertical, over: midfoot}, the bar centre stays within
               0.03 H (horizontally) of the midfoot (half the heel-to-toe length), or of the line
               forward_of_midfoot ahead of it, while held;
               with a bench J (kind j_curve, keyposes top and bottom), its place along the body
               at the ends and its arc between them within 0.03 H (see _j_curve)
bar_chest.<p>  with a bench J, the bar rests on the chest on the bottom keypose: its gap to the
               chest proxy within the contact height band [-1.0, +1.5] cm (P0)
dumbbell_path.<p>  with a dumbbell press path (the motion's dumbbell_path), each dumbbell
               at its declared offsets from its shoulder joint on the rack and lockout keyposes
               and, between them, within 0.03 H (horizontally) of its path (see _dumbbell_path)
"""

from __future__ import annotations

import numpy as np

from titere_motion.gates import machines
from titere_motion.gates.common import FAIL, PASS, argworst, check, gate, th
from titere_motion.gates import dynamics as dynamics_gate
from titere_motion.gates import dynamic, trunk
from titere_motion.gates import supports as supports_gate
from titere_motion.model import arm_supports, equipment
from titere_motion.physics import contacts


def hull(points: np.ndarray) -> np.ndarray:
    """2-D convex hull (monotone chain), counter-clockwise, no repeated end point."""
    pts = sorted({(round(float(x), 12), round(float(y), 12)) for x, y in points})
    if len(pts) <= 2:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def _seg_dist(p, a, b) -> float:
    ab = b - a
    t = 0.0 if ab @ ab == 0 else float(np.clip((p - a) @ ab / (ab @ ab), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def signed_distance(p, poly: np.ndarray) -> float:
    """Distance from p to the polygon boundary, positive inside, negative outside."""
    p = np.asarray(p, float)
    if len(poly) == 0:
        return -np.inf
    if len(poly) == 1:
        return -float(np.linalg.norm(p - poly[0]))
    if len(poly) == 2:
        return -_seg_dist(p, poly[0], poly[1])
    k = len(poly)
    dmin = min(_seg_dist(p, poly[i], poly[(i + 1) % k]) for i in range(k))
    inside = all((poly[(i + 1) % k][0] - poly[i][0]) * (p[1] - poly[i][1])
                 - (poly[(i + 1) % k][1] - poly[i][1]) * (p[0] - poly[i][0]) >= 0 for i in range(k))
    return dmin if inside else -dmin


def held_props(ctx, i: int) -> list:
    return sorted({c.prop for c in ctx.motion.active_contacts(i) if c.prop in ctx.model.props
                   and ctx.model.props[c.prop].movable and not machines.on_machine(ctx, c)})


def on_arm_pad(ctx, contact) -> bool:
    """A pad an arm rests on (model.arm_supports): it carries the arm, it does not hold up the body."""
    return ctx.is_support(contact) and arm_supports.rests(contact, ctx.motion.contacts)


def system_com(ctx, i: int) -> np.ndarray:
    m_body = ctx.model.body_mass
    tot, c = m_body, m_body * ctx.com[i]
    for name in held_props(ctx, i):
        p = ctx.model.props[name]
        tot += p.mass_kg
        c = c + p.mass_kg * (ctx.xpos[i, p.body] if "com" not in p.data else ctx.prop_com(name)[i])
    return c / tot


def support_level(ctx, i: int, com, mass: float, forces: list):
    """contacts.support_level of frame i; the floor itself (0) when nothing else supports the body."""
    act = [c for c in ctx.motion.active_contacts(i) if ctx.is_support(c) and not on_arm_pad(ctx, c)]
    if all(c.on == "floor" for c in act):
        return 0.0, np.zeros(2)
    points = [(body, w, ctx.support_normal(c, i), contacts.support_cost(c)) for c in act
              for body, _, w in ctx.support_points(c, i)]
    return contacts.support_level(points, th("dynamics", "friction_mu"), com, mass * equipment.G, forces)


def balance_point(ctx, i: int, reach=None) -> np.ndarray:
    """(x, y) of the static centre of pressure: the centre of mass of the body and its held props,
    moved by the pull of every cable or band anchored off the body, with moments about the supports'
    own height (support_level). With a guided bar the rail holds the body fore and aft with whatever
    horizontal force it needs, up to guide_reaction_max_fraction of the weight on its supports: the
    point nearest to ``reach`` (x, y) such a force allows."""
    com = system_com(ctx, i)
    held = [ctx.model.props[name] for name in held_props(ctx, i)]
    mass = ctx.model.body_mass + sum(p.mass_kg for p in held)
    forces = []
    for p in held:
        if "pull" in p.data and not equipment.on_feet(p.data):
            forces += [(q.attach, q.force) for q in ctx.held_pull(p.name, i)["pulls"]]
    if any(on_arm_pad(ctx, c) for c in ctx.motion.active_contacts(i)):
        # what a pad carries of the arms: an outside force like a cable's
        forces += dynamics_gate.pad_forces(ctx)[i]
    guided = next((p for p in held if "guide" in p.data), None)
    height, couple = support_level(ctx, i, com, mass, forces) if forces or guided is not None else (0.0, 0.0)
    point = equipment.balance_point(com, mass, forces, height, couple) if forces else com[:2].copy()
    if guided is not None and reach is not None:
        most = equipment.threshold("guide_reaction_max_fraction") * (float(ctx.xpos[i, guided.body][2]) - height)
        point[1] += float(np.clip(reach[1] - point[1], -most, most))
    return point


def held_still(ctx, i: int) -> float:
    """How far (m) inside the places its supports can hold it still at the centre of mass is (gates.supports), for a motion
    with a support of model.supports."""
    com = system_com(ctx, i)
    held = [ctx.model.props[name] for name in held_props(ctx, i)]
    forces = [(q.attach, q.force) for p in held if "pull" in p.data and not equipment.on_feet(p.data)
              for q in ctx.held_pull(p.name, i)["pulls"]]
    if any(on_arm_pad(ctx, c) for c in ctx.motion.active_contacts(i)):
        forces += dynamics_gate.pad_forces(ctx)[i]
    poly = supports_gate.region(ctx, i, ctx.model.body_mass + sum(p.mass_kg for p in held), forces,
                                next((p for p in held if "guide" in p.data), None), com[:2])
    return signed_distance(com[:2], hull(poly) if len(poly) else poly)


def hangs(ctx, i: int) -> bool:
    """The hands on one static bar are the only support: the support points lie on a line. What a machine, a strap, a
    ball or a roller carries of the body counts too: the hands then have not all of it, and it need not be under the bar."""
    active = ctx.motion.active_contacts(i)
    if any(machines.on_machine(ctx, c) for c in active):
        return False
    act = [c for c in active if ctx.is_support(c)]
    return bool(act) and all(ctx.is_static_grip(c) and ctx.model.props[c.prop].data["layout"] == "single" for c in act)


def support_points(ctx, i: int) -> np.ndarray:
    """World points that bear load on frame i (Context.support_points of each support contact)."""
    pts = []
    for c in ctx.motion.active_contacts(i):
        if ctx.is_support(c) and not on_arm_pad(ctx, c):
            pts.extend(w for _, _, w in ctx.support_points(c, i))
    return np.array(pts).reshape(-1, 3)


def run(ctx) -> dict:
    mo, n = ctx.motion, ctx.motion.n
    checks, na = {}, []
    margin = th("balance", "com_margin_m")
    dist = np.zeros(n)
    n_pts = []
    hang = np.full(n, np.nan)
    special = supports_gate.uses(ctx)
    for i in range(n) if not mo.dynamics else ():
        sp = support_points(ctx, i)
        n_pts.append(len(sp))
        if hangs(ctx, i):
            dist[i] = np.nan
            hang[i] = -signed_distance(balance_point(ctx, i), hull(sp[:, :2])) if len(sp) else np.inf
            continue
        if special:
            dist[i] = held_still(ctx, i)
            continue
        mid = sp[:, :2].mean(axis=0) if len(sp) else None
        dist[i] = signed_distance(balance_point(ctx, i, mid), hull(sp[:, :2]) if len(sp) else np.zeros((0, 2)))
    if (~np.isnan(hang)).any():
        lim = equipment.threshold("hang_tolerance_H") * ctx.H
        bad = ~np.isnan(hang) & (hang > lim)
        w, wi = argworst(np.where(np.isnan(hang), -np.inf, hang))
        checks["com_hang"] = check(FAIL if bad.any() else PASS, threshold={"tolerance_m": lim},
                                   values=np.where(np.isfinite(hang), hang, np.nan), worst_value=w if np.isfinite(w) else None,
                                   worst_frame=wi, fail_mask=bad, unit="m", target="balance:com_under_bar", priority="P2",
                                   residual=w - lim if np.isfinite(w) else None)
    fail = dist < margin
    w, wi = argworst(np.where(np.isnan(dist), np.inf, dist), larger_is_worse=False)
    if mo.dynamics:
        # moved by forces: what the floor has to push against, not where the centre of mass is
        checks["pressure_support"] = dynamic.pressure(ctx)
        na.append("com_support: the motion carries dynamics (pressure_support)")
    elif machines.names(ctx) and not special:
        checks["still"] = machines.still(ctx)
        na.append("com_support: a machine holds part of the body, whose supports are not one polygon on the floor (still)")
    elif np.isnan(dist).all():
        na.append("com_support: the body hangs from one bar on every frame (com_hang)")
    else:
        checks["com_support"] = check(FAIL if fail.any() else PASS,
                                      threshold={"margin_m": margin}, values=np.where(np.isfinite(dist), dist, np.nan),
                                      worst_value=w if w is None or np.isfinite(w) else None, worst_frame=wi,
                                      fail_mask=fail, unit="m", target="balance:com_over_support",
                                      priority="P2", residual=None if w is None or not np.isfinite(w) else margin - w,
                                      detail={"support_points_min": int(min(n_pts)) if n else 0,
                                              **({"support_is": "the places the supports can hold the body still at" +
                                                 (", the machine loaded" if machines.names(ctx) else "")} if special else {})})

    bal = mo.balance or {}
    if bal.get("com_over") == "midfoot":
        tol = float(bal["tol_H"]) * ctx.H
        dev = np.full(n, np.nan)
        for i in range(n):
            soles = {c.site for c in mo.active_contacts(i) if c.on == "floor"}
            if not {"sole.L", "sole.R"} <= soles:
                continue
            mid = 0.5 * (ctx.site_xpos[i, ctx.model.sites["midfoot.L"]] + ctx.site_xpos[i, ctx.model.sites["midfoot.R"]])
            dev[i] = float(np.linalg.norm(balance_point(ctx, i, mid[:2]) - mid[:2]))
        bad = ~np.isnan(dev) & (dev > tol)
        w, wi = argworst(np.where(np.isnan(dev), -np.inf, dev))
        checks["com_midfoot"] = check(FAIL if bad.any() else PASS, threshold={"tolerance_m": tol, "tol_H": bal["tol_H"]},
                                      values=dev, worst_value=None if w is None or not np.isfinite(w) else w,
                                      worst_frame=wi, fail_mask=bad, unit="m", target="balance:com_over_midfoot",
                                      priority="P2", residual=None if w is None or not np.isfinite(w) else w - tol)
    elif bal.get("com_over") == "base_of_support":
        na.append("com_midfoot: balance com_over base_of_support (the com_support check)")
    else:
        na.append("com_midfoot: no balance block carried by the motion")

    tilt_max = th("balance", "bar_tilt_max_deg")
    tol = th("balance", "bar_path_tolerance_H") * ctx.H
    bars = [p for p in ctx.model.props.values() if p.kind == "barbell"]
    if not bars:
        na.append("bar_tilt, bar_path: no barbell")
    for p in bars:
        ax = ctx.xmat[:, p.body].reshape(n, 3, 3)[:, :, 0]
        tilt = np.degrees(np.arcsin(np.clip(np.abs(ax[:, 2]), 0.0, 1.0)))
        w, wi = argworst(tilt)
        checks[f"bar_tilt.{p.name}"] = check(FAIL if (tilt > tilt_max).any() else PASS,
                                             threshold={"max_deg": tilt_max}, values=tilt, worst_value=w,
                                             worst_frame=wi, fail_mask=tilt > tilt_max, unit="deg",
                                             target=f"prop.{p.name}.tilt", priority="P3",
                                             residual=None if w is None else w - tilt_max)
        held = [c for c in mo.contacts if c.prop == p.name and c.site.startswith("palm_center.")]
        if len(held) < 2 or trunk.asked(mo.targets, "axial_rot") != (0.0, 0.0):
            na.append(f"bar_turn.{p.name}: not in both hands, or a target turns the trunk")
        else:
            on = np.array([all(c.active(i) for c in held) for i in range(n)])
            turn = np.where(on, np.degrees(np.arcsin(np.clip(np.abs(ax[:, 1]), 0.0, 1.0))), np.nan)
            turn_max = th("balance", "bar_turn_max_deg")
            bad = on & (np.nan_to_num(turn) > turn_max)
            w, wi = argworst(np.where(on, turn, -np.inf))
            checks[f"bar_turn.{p.name}"] = check(FAIL if bad.any() else PASS, threshold={"max_deg": turn_max}, values=turn,
                                                 worst_value=w, worst_frame=wi, fail_mask=bad, unit="deg",
                                                 target=f"prop.{p.name}.turn", priority="P3",
                                                 residual=None if w is None else w - turn_max)
        bp = mo.bar_path or {}
        if bp.get("kind") == "vertical" and bp.get("over") == "midfoot":
            dev = np.full(n, np.nan)
            ahead = bp.get("forward_of_midfoot_m", 0.0)
            for i in range(n):
                if p.name not in held_props(ctx, i):
                    continue
                mid = 0.5 * (ctx.site_xpos[i, ctx.model.sites["midfoot.L"]]
                             + ctx.site_xpos[i, ctx.model.sites["midfoot.R"]])
                dev[i] = float(np.linalg.norm((ctx.xpos[i, p.body] - mid)[:2] + np.array([0.0, ahead])))
            bad = ~np.isnan(dev) & (dev > tol)
            w, wi = argworst(np.where(np.isnan(dev), -np.inf, dev))
            checks[f"bar_path.{p.name}"] = check(FAIL if bad.any() else PASS,
                                                 threshold={"tolerance_m": tol, "kind": "vertical over midfoot",
                                                            **({"forward_of_midfoot_m": ahead} if ahead else {})},
                                                 values=dev, worst_value=w, worst_frame=wi, fail_mask=bad, unit="m",
                                                 target=f"prop.{p.name}.path", priority="P3",
                                                 residual=None if w is None else w - tol)
        elif bp.get("kind") == "j_curve" and {"top", "bottom"} <= set(mo.keypose_frames()):
            checks.update(_j_curve(ctx, p, bp, tol))
        elif bp.get("kind") == "around_head" and {"behind", "in_front"} & set(bp):
            checks[f"bar_path.{p.name}"] = _beside_head(ctx, p, {k: bp[k] for k in ("behind", "in_front") if k in bp})
        else:
            na.append(f"bar_path.{p.name}: no checkable bar_path declared ({bp.get('kind', 'none')})")
    dp = mo.dumbbell_path
    if dp and {dp["rack"], dp["lockout"]} <= set(mo.keypose_frames()):
        for side, name in sorted(dp["sides"].items()):
            if name in ctx.model.props:
                checks[f"dumbbell_path.{name}"] = _dumbbell_path(ctx, ctx.model.props[name], side, dp, tol)
    return gate(checks, na)


def _dumbbell_path(ctx, p, side: str, dp: dict, tol: float):
    """A dumbbell press path judged on the frames (the solver's rows are not trusted): on
    the rack and lockout keyposes every offset the path declares (measures.dumbbell_offsets: from
    the glenohumeral centre of the side holding it, world axes) within the bar path tolerance;
    between them, while held, the dumbbell centre's horizontal distance from its path at its
    progress in height from rack to lockout (measures.dumbbell_path_progress, from the keyposes'
    own places) within it."""
    from titere_motion import measures
    mo = ctx.motion
    n = mo.n
    kf = mo.keypose_frames()
    centre = ctx.xpos[:, p.body]
    at = measures.dumbbell_offsets(ctx.model, ctx.xpos, centre, side)
    held = np.array([p.name in held_props(ctx, i) for i in range(n)])
    dev = np.full(n, np.nan)
    declared = {}
    for field, (end, _, measure) in measures.DUMBBELL_PATH_FIELDS.items():
        if f"{field}_m" in dp:
            declared[field] = dp[f"{field}_m"]
            for i in kf[dp[end]]:
                d = abs(float(at[measure][i]) - dp[f"{field}_m"])
                dev[i] = d if np.isnan(dev[i]) else max(dev[i], d)
    r0, l0 = kf[dp["rack"]][0], kf[dp["lockout"]][0]
    zr, zl = centre[r0, 2], centre[l0, 2]
    ends = set(kf[dp["rack"]]) | set(kf[dp["lockout"]])
    for i in range(n):
        if i in ends or not held[i] or abs(zl - zr) < 1e-9:
            continue
        h = float(np.clip((centre[i, 2] - zr) / (zl - zr), 0.0, 1.0))
        want = []
        for k, axis in ((0, "x"), (1, "y")):
            pk = measures.dumbbell_path_progress(dp, axis, h)
            want.append(centre[i, k] if pk is None else centre[r0, k] + pk * (centre[l0, k] - centre[r0, k]))
        dev[i] = float(np.hypot(centre[i, 0] - want[0], centre[i, 1] - want[1]))
    bad = ~np.isnan(dev) & (dev > tol)
    w, wi = argworst(np.where(np.isnan(dev), -np.inf, dev))
    return check(FAIL if bad.any() else PASS,
                 threshold={"tolerance_m": tol, "kind": "dumbbell_press", "side": side,
                            **{k: dp[k] for k in ("lateral_exponent", "horizontal_exponent") if k in dp},
                            **{f"{k}_m": v for k, v in sorted(declared.items())}},
                 values=dev, worst_value=w, worst_frame=wi, fail_mask=bad, unit="m", target=f"prop.{p.name}.path",
                 priority="P3", residual=None if w is None else w - tol)


def _beside_head(ctx, p, sides: dict) -> dict:
    """The bar wholly on its declared side of the skull on every frame of that keypose: ``behind`` it, no higher than
    its middle, or ``in_front`` of it."""
    from titere_motion.solver.bar_head_path import beyond
    n, (g, r) = ctx.motion.n, ctx.model.skull()
    tol = th("balance", "bar_beside_head_tolerance_m")
    skull = np.array([ctx.data(i).geom_xpos[g].copy() for i in range(n)])
    dev, on = np.full(n, np.nan), np.zeros(n, bool)
    for side, kp in sides.items():
        fr = ctx.motion.keypose_frames().get(kp, [])
        dev[fr] = beyond(side, skull[fr], r, ctx.xpos[fr, p.body], p.data["geoms"][0][3]).max(axis=1)
        on[fr] = True
    bad = on & (np.nan_to_num(dev) > tol)
    w, wi = argworst(np.where(on, dev, -np.inf))
    return check(FAIL if bad.any() else PASS, threshold={"tolerance_m": tol, "kind": "around the head", **sides},
                 values=dev, worst_value=w, worst_frame=wi, fail_mask=bad, unit="m",
                 target=f"prop.{p.name}.path", priority="P3", residual=None if w is None else w - tol)


def _j_curve(ctx, p, bp: dict, tol: float) -> dict:
    """A bench J judged on the frames (the solver's rows are not trusted): on the keyposes 'top'
    and 'bottom' the bar centre's place along the body (from the midpoint of the shoulder joints;
    toward the feet by the declared offsets, else over the shoulders at the top and level with the
    xiphoid at the bottom) within the bar path tolerance; between them, while held, its place
    along the body within that tolerance of the declared path (progress along the body = progress
    in height to the horizontal exponent, 1 when absent); on the bottom keypose its gap to the
    chest proxy within the contact height band (resting on the chest: neither above it nor into
    it)."""
    from titere_motion import measures
    mo = ctx.motion
    n = mo.n
    kf = mo.keypose_frames()
    centre = ctx.xpos[:, p.body]
    at = measures.bench_bar(ctx.model, ctx.xpos, ctx.xmat, centre, p.data["geoms"][0][3])
    held = np.array([p.name in held_props(ctx, i) for i in range(n)])
    dev = np.full(n, np.nan)
    top_off = bp.get("top_toward_feet_of_shoulder_m", 0.0)
    for i in kf["top"]:
        dev[i] = abs(at["along"][i] + top_off)
    for i in kf["bottom"]:
        dev[i] = abs(at["along"][i] + bp["bottom_toward_feet_of_shoulder_m"]) \
            if "bottom_toward_feet_of_shoulder_m" in bp else abs(at["level"][i])
    t0, b0 = kf["top"][0], kf["bottom"][0]
    ex = bp.get("horizontal_exponent", 1.0)
    zt, zb, yt, yb = centre[t0, 2], centre[b0, 2], centre[t0, 1], centre[b0, 1]
    ends = set(kf["top"]) | set(kf["bottom"])
    for i in range(n):
        if i in ends or not held[i] or abs(zt - zb) < 1e-9:
            continue
        depth = float(np.clip((zt - centre[i, 2]) / (zt - zb), 0.0, 1.0))
        dev[i] = abs(centre[i, 1] - (yt + depth ** ex * (yb - yt)))
    bad = ~np.isnan(dev) & (dev > tol)
    w, wi = argworst(np.where(np.isnan(dev), -np.inf, dev))
    out = {f"bar_path.{p.name}": check(
        FAIL if bad.any() else PASS, threshold={"tolerance_m": tol, "kind": "j_curve", "horizontal_exponent": ex,
                                                "top_toward_feet_of_shoulder_m": top_off,
                                                **({"bottom_toward_feet_of_shoulder_m":
                                                    bp["bottom_toward_feet_of_shoulder_m"]}
                                                   if "bottom_toward_feet_of_shoulder_m" in bp else
                                                   {"bottom": "level with the xiphoid"})},
        values=dev, worst_value=w, worst_frame=wi, fail_mask=bad, unit="m", target=f"prop.{p.name}.path",
        priority="P3", residual=None if w is None else w - tol)}
    lo, hi = th("contact", "support_height_min_m"), th("contact", "support_height_max_m")
    gap = np.full(n, np.nan)
    for i in kf["bottom"]:
        gap[i] = at["gap"][i]
    off = np.where(np.isnan(gap), -np.inf, np.maximum(lo - gap, gap - hi))
    bad = off > 0
    w, wi = argworst(off)
    out[f"bar_chest.{p.name}"] = check(
        FAIL if bad.any() else PASS, threshold={"min_m": lo, "max_m": hi, "keypose": "bottom"}, values=gap,
        worst_value=None if wi is None else float(gap[wi]), worst_frame=wi, fail_mask=bad, unit="m",
        target=f"prop.{p.name}.chest", priority="P0", residual=None if w is None else max(w, 0.0))
    return out
