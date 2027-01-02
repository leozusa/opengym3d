"""What the gates check on a lever or a carriage (model.machines); each belongs to the gate that calls it.

contact   track.<prop>            the part's pose is one its axis or its rail allows (track_max_m), every frame
          joint_axis.<prop>       a lever set to a joint: the joint's centre within joint_axis_max_m of the axis, in the
                                  plane the arm turns in
          roller.<site>@<prop>    the skin within the contact band of the roller's surface, the limb beside the roller's
                                  length, the roller within roller_slide_max_m of where on the limb it started and the limb
                                  within roller_axial_max_m of where on the roller, the side of the body it pushes facing it
                                  (within support_facing_max_deg round the roller) and not turned toward the roller's end
                                  (roller_turn_max_deg): a hip that rolls lays the roller on the edge of the shin
          pad.<site>@<prop>       as a support on a static pad (height band, flatness, the pad's edge, slip), all of it
                                  measured on the moving pad
          (a hand on a handle is a grip: gates.contact)
dynamics  machine.<prop>.force    the contacts give the part exactly the force its load needs (its one equation), within
                                  the residual fraction the whole body has, and that force is never the other way from
                                  the load's: a stack's cable goes slack, plates are thrown; the peak in the detail
          machine.hands           on the machine's own fixed handles no hand holds more than hand_force_max_W
geometry  steady.<measure>        the spine bends, or the trunk tips, no farther than the targets ask (steady_warn_deg, WARN); on
                                the supports of model.supports too, the spine alone
collision                         the trunk no deeper in a seat, a backrest or a pad than trunk_overlap_max_m; a hand
                                  enters a handle, no beam
balance   still                   in place of com_support for a body a seat, a back pad or a plate holds: held still
                                  on every frame, its supports, the pads its arms rest on and the machine hold it, also
                                  with its centre of mass weight_margin_m forward, back, left or right
"""

from __future__ import annotations

import mujoco
import numpy as np

from titere_motion.gates import arm_rest as arm_rest_gate
from titere_motion.gates.common import FAIL, PASS, WARN, argworst, check, num, th
from titere_motion.model import arm_supports, machines, supports
from titere_motion.physics import arm_rest, contacts
from titere_motion.physics import machines as physics


def names(ctx) -> list:
    return sorted(n for n, p in ctx.model.props.items() if p.kind in machines.MOVING)


def on_machine(ctx, contact) -> bool:
    p = ctx.model.props.get(contact.prop)
    return p is not None and p.kind in machines.MOVING


def moving_point(ctx, name: str) -> np.ndarray:
    """(n, 3) the point of a prop whose acceleration is the load's: its origin, or the end of a lever's arm, whose
    origin is on the axis and never moves."""
    pos, p = np.asarray(ctx.motion.prop_poses[name][0], float), ctx.model.props[name]
    return pos + p.data["arm_m"] * ctx.xmat[:, p.body].reshape(-1, 3, 3)[:, :, 0] if p.kind == "lever" else pos


# ------------------------------------------------------------------ contact


def _simple(off, most: float, target: str, unit: str = "m", detail: dict | None = None, priority: str = "P0") -> dict:
    off = np.asarray(off, float)
    bad = np.nan_to_num(off, nan=-np.inf) > most
    w, wi = argworst(np.where(np.isnan(off), -np.inf, off))
    return check(FAIL if bad.any() else PASS, threshold={"max": most}, values=off, worst_value=w, worst_frame=wi,
                 fail_mask=bad, unit=unit, target=target, priority=priority, residual=w - most, detail=detail)


def track(ctx, name: str) -> dict:
    p = ctx.model.props[name]
    off = machines.off_track(p.data, ctx.xpos[:, p.body], ctx.xmat[:, p.body].reshape(-1, 3, 3))
    u = physics.coordinates(ctx, name)
    u = np.degrees(u) if p.kind == "lever" else u
    return _simple(off, machines.threshold("track_max_m"), f"contact:track@prop.{name}",
                   detail={"travel": num(u.max() - u.min()), "travel_unit": "deg" if p.kind == "lever" else "m"})


def joint_axis(ctx, name: str) -> dict:
    p = ctx.model.props[name]
    seg = machines.JOINTS[p.data["joint"]]
    sides = [s for s in p.data["sides"] if s in "LR"] or ["L", "R"]
    segs = [seg] if seg in ctx.model.segments else [f"{seg}.{s}" for s in sides]
    off = np.max([np.linalg.norm(machines.in_plane(p.data, ctx.body_pos(s) - ctx.xpos[:, p.body]), axis=1) for s in segs], axis=0)
    return _simple(off, machines.threshold("joint_axis_max_m"), f"contact:joint@prop.{name}", detail={"joint": p.data["joint"]})


def roller(ctx, c) -> dict:
    p, n = ctx.model.props[c.prop], ctx.motion.n
    lo, hi = th("contact", "support_height_min_m"), th("contact", "support_height_max_m")
    most, turn = machines.threshold("roller_slide_max_m"), th("contact", "support_facing_max_deg")
    across, roll = machines.threshold("roller_axial_max_m"), machines.threshold("roller_turn_max_deg")
    x = ctx.site(c.site)
    body, out = ctx.model.outward(c.site)
    ends = next(g[2] for g in p.data["geoms"] if g[0] == "roller")
    gap, slide, beside, facing, axial, turned = (np.full(n, np.nan) for _ in range(6))
    start = z0 = None
    for i in range(n):
        if not c.active(i):
            continue
        o, R = ctx.xpos[i, p.body], ctx.xmat[i, p.body].reshape(3, 3)
        gap[i], way = physics.roller_gap(p.data, o, R, x[i])
        Rb = ctx.xmat[i, body].reshape(3, 3)
        facing[i] = np.degrees(np.arccos(np.clip(-(Rb @ out) @ way, -1.0, 1.0)))
        # where the roller is on the limb: its centre in the segment's frame, off the skin's normal
        centre = Rb.T @ (o + p.data["arm_m"] * R[:, 0] - x[i])
        k = Rb.T @ R[:, 2]
        centre = centre - (centre @ k) * k
        centre = centre - (centre @ out) * out
        start = centre if start is None else start
        slide[i] = np.linalg.norm(centre - start)
        z = float((x[i] - o) @ R[:, 2])
        beside[i] = max(ends[0][2] - z, z - ends[1][2], 0.0)
        z0 = z if z0 is None else z0
        axial[i] = abs(z - z0)
        turned[i] = np.degrees(np.arcsin(min(1.0, abs(float((Rb @ out) @ R[:, 2])))))
    bad = {"gap": (gap < lo) | (gap > hi), "slide": slide > most, "beside": beside > 0.0, "facing": facing > turn,
           "axial": axial > across, "turned": turned > roll}
    fail = np.any(list(bad.values()), axis=0)
    over = {"gap": np.maximum(lo - gap, gap - hi), "slide": slide - most, "beside": beside, "facing": np.radians(facing - turn),
            "axial": axial - across, "turned": np.radians(turned - roll)}
    resid = next((float(np.nanmax(over[k][m])) for k, m in bad.items() if m.any()), None)
    w, wi = argworst(np.where(np.isnan(gap), -np.inf, np.abs(gap)))
    return check(FAIL if fail.any() else PASS,
                 threshold={"gap_min_m": lo, "gap_max_m": hi, "slide_max_m": most, "facing_max_deg": turn,
                            "axial_max_m": across, "turned_max_deg": roll}, values=gap,
                 worst_value=None if wi is None else gap[wi], worst_frame=wi, fail_mask=fail, unit="m",
                 target=f"contact:{c.site}@{c.on}", priority="P0", residual=resid,
                 detail={"slide_max_m": num(np.nanmax(slide)), "facing_max_deg": num(np.nanmax(facing)),
                         "axial_max_m": num(np.nanmax(axial)), "turned_max_deg": num(np.nanmax(turned)),
                         "slide_per_frame": [num(v) if np.isfinite(v) else None for v in slide],
                         **{f"{k}_frames": int(m.sum()) for k, m in bad.items()}})


def pad(ctx, c) -> dict:
    p, n = ctx.model.props[c.prop], ctx.motion.n
    lo, hi = th("contact", "support_height_min_m"), th("contact", "support_height_max_m")
    slip_max, flat = th("contact", "slip_max_m"), th("contact", "support_flatness_max_m")
    edge, turn = th("contact", "support_pad_edge_tolerance_m"), th("contact", "support_facing_max_deg")
    body, out = ctx.model.outward(c.site)
    low, spread, off, slip, facing = (np.full(n, np.nan) for _ in range(5))
    start = None
    for i in range(n):
        if not c.active(i):
            continue
        pts = ctx.patch_points(c.site, i)
        h = np.array([ctx.surface_height(c, i, x) for x in pts])
        low[i], spread[i] = h.min(), h.max() - h.min()
        off[i] = max(ctx.pad_overhang(c, i, x) for x in pts)
        facing[i] = np.degrees(np.arccos(np.clip(-(ctx.xmat[i, body].reshape(3, 3) @ out) @ ctx.pad_frame(c, i)[2][:, 2], -1.0, 1.0)))
        if c.lock != "none":
            held = pts if c.lock == "full" else ctx.site(c.site)[i][None]
            held = (held - ctx.xpos[i, p.body]) @ ctx.xmat[i, p.body].reshape(3, 3)
            start = held if start is None else start
            slip[i] = np.linalg.norm(held - start, axis=1).max()
    full = c.lock == "full"
    bad = {"height": (low < lo) | (low > hi), "flat": (spread > flat) & full, "off_pad": off > edge, "slip": slip > slip_max,
           "facing": facing > turn}
    fail = np.any(list(bad.values()), axis=0)
    over = {"height": np.maximum(lo - low, low - hi), "flat": spread - flat, "off_pad": off - edge, "slip": slip - slip_max,
            "facing": np.radians(facing - turn)}
    resid = next((float(np.nanmax(over[k][m])) for k, m in bad.items() if m.any()), None)
    w, wi = argworst(np.where(np.isnan(low), -np.inf, np.abs(low)))
    return check(FAIL if fail.any() else PASS,
                 threshold={"height_min_m": lo, "height_max_m": hi, "slip_max_m": slip_max, "pad_edge_tolerance_m": edge,
                            "lock": c.lock}, values=low, worst_value=None if wi is None else low[wi], worst_frame=wi,
                 fail_mask=fail, unit="m", target=f"contact:{c.site}@{c.on}", priority="P0", residual=resid,
                 detail={"slip_max_m": num(np.nanmax(slip)) if c.lock != "none" else None,
                         "patch_spread_max_m": num(np.nanmax(spread)), "facing_max_deg": num(np.nanmax(facing)),
                         **{f"{k}_frames": int(m.sum()) for k, m in bad.items()}})


def contact_checks(ctx) -> dict:
    """The checks of the parts themselves."""
    out = {f"track.{n}": track(ctx, n) for n in names(ctx)}
    out.update({f"joint_axis.{n}": joint_axis(ctx, n) for n in names(ctx) if ctx.model.props[n].data.get("joint")})
    return out


def contact_check(ctx, c) -> tuple:
    """(name, check) of a contact on a moving part that is not a hand on a handle."""
    return (f"roller.{c.site}@{c.on}", roller(ctx, c)) if ctx.model.props[c.prop].kind == "lever" else \
        (f"pad.{c.site}@{c.on}", pad(ctx, c))


# ------------------------------------------------------------------ dynamics, balance


def force(ctx, res: dict, name: str) -> dict:
    """How far (N, at the end of a lever's arm) the contacts are from giving the part what its load needs, or how hard
    they would have to work with the load: a stack that must be pushed down hangs from a slack cable."""
    got = [m[name] for m in res["machines"]]
    along = np.array([g["need_N"] * (1.0 if g["load_N"] >= 0 else -1.0) for g in got])        # with the load's sign
    need = np.abs(along)
    lim = th("dynamics", "residual_force_fraction") * max(float(need.max()), 1.0)
    slack = np.where(along < -lim, -along, 0.0)
    off = np.maximum([g["residual"] for g in got], slack)
    return _simple(off, lim, f"physics:machine.{name}.force", "N", priority="P2",
                   detail={"peak_need_N": num(need.max()), "least_need_N": num(along.min()), "slack_frames": int((slack > 0).sum()),
                           "peak_on_body_N": num(max(float(np.linalg.norm(sum(f for _, _, f in g["forces"]))) if g["forces"]
                                                     else 0.0 for g in got))})


def hands(ctx, res: dict) -> dict | None:
    """The hardest a hand holds one of the machine's fixed handles (N): what keeps the lifter on the seat has to be
    something a grip can do."""
    peak = np.array([max((float(np.linalg.norm(f)) for _, _, f in h), default=0.0) for h in res["hands"]])
    if not any(ctx.is_static_grip(c) for c in ctx.motion.contacts):
        return None
    lim = machines.threshold("hand_force_max_W") * ctx.model.body_mass * machines.G
    return _simple(peak, lim, "physics:machine.hands", "N", priority="P2")


def steady(ctx) -> dict:
    """steady.<measure> of a motion on a machine: a lumbar or thoracic spine that bends, or a trunk that tips, farther
    than the targets ask moves the load with what should hold still. WARN only: a squat's trunk may tip as it must. On the
    supports of model.supports the spine alone: a bridge off a ball went up with the small of the back and was green."""
    mo = ctx.motion
    on_machine = bool(names(ctx))
    if not (on_machine or any(p.kind in supports.KINDS for p in ctx.model.props.values())) or not mo.targets:
        return {}
    meas, warn = ctx.measures(), machines.threshold("steady_warn_deg")

    def series(name):
        """A curve by its name; one without a side, on a body that moves each side its own way, is the left's."""
        name = name if name in mo.joints or name in meas else f"{name}.L"
        return np.asarray(ctx.joint_deg(name) if name in mo.joints else meas[name], float)

    def asked(*measures) -> float:
        total, first = 0.0, mo.targets.get(mo.phases[0].keypose, {})
        for m in measures:
            v = [x for t in mo.targets.values() for k, tg in t.items() if k.split(".")[0] == m
                 for x in ([tg["v"]] if "v" in tg else [tg[b] for b in ("min", "max") if b in tg])]
            # from where the motion starts to what it asks later, on the side it asks it of
            named = {k for t in mo.targets.values() for k in t if k.split(".")[0] == m}
            v += [float(series(k)[0]) for k in sorted(named) if k not in first and m not in first]
            total += max(v) - min(v) if v else 0.0
        return total

    want = {"lumbar_flex": ("lumbar_flex",), "thoracic_flex": ("thoracic_flex", "lumbar_flex"),
            "trunk_incl": ("trunk_incl", "lumbar_flex", "thoracic_flex", "hip_flex")}
    if not on_machine:
        del want["trunk_incl"]
    out = {}
    for name, by in want.items():
        v = series(name)
        most = asked(*by)
        over = np.abs(v - v[0]) - most
        w, wi = argworst(over)
        out[f"steady.{name}"] = check(
            WARN if (over > warn).any() else PASS, threshold={"asked_deg": num(most), "warn_deg": warn}, values=v,
            worst_value=num(v[wi]), worst_frame=wi, warn_mask=over > warn if (over > warn).any() else None, unit="deg",
            target=f"trunk:steady.{name}", priority="P3", residual=float(w - warn), detail={"range_deg": num(np.ptp(v))})
    return out


TRUNK = ("pelvis", "lumbar", "thorax")


def part_limit(kind: str, part: str, data: dict, seg: str, on_machine: bool) -> float:
    """The most (m) the allow-list may let a segment into a prop's part: a hand closes on a handle and not on the
    beams, and on a machine the trunk does not sink into what it sits on or leans against; inf without one."""
    if part in data.get("structural", ()):
        return 0.0
    if on_machine and kind in ("bench", "adjustable_bench", "decline_bench", "box", "pad") and seg.split(".")[0] in TRUNK:
        return machines.threshold("trunk_overlap_max_m")
    return np.inf


def still(ctx) -> dict:
    """Moment (N m) about the pelvis that nothing supplies with the body held still, its weight shifted each way."""
    model, n = ctx.model, ctx.motion.n
    m = model.mj
    d = mujoco.MjData(m)
    mu, margin = th("dynamics", "friction_mu"), machines.threshold("weight_margin_m")
    W = model.body_mass * machines.G
    least = np.zeros(n)
    limit = th("dynamics", "residual_moment_fraction") * W * np.asarray(ctx.com[:, 2])
    zero = np.zeros(m.nv)
    for i in range(n):
        model.forward(ctx.qpos[i], ctx.motion.prop_pose(i), d=d)
        b = contacts.inverse_dynamics(m, d, ctx.qpos[i], zero, zero)
        points, resting = [], []
        for c in ctx.motion.active_contacts(i):
            if arm_supports.rests(c, ctx.motion.contacts):
                resting += arm_rest_gate.bearing(ctx, c, i)
            elif not ctx.is_static_grip(c) and ctx.support_normal(c, i) is not None:
                points += [(body, w, ctx.support_normal(c, i), *physics.grounded(c, mu)) for body, _, w in ctx.support_points(c, i)]
        if resting:
            # the arms laid on a pad or on the thighs: what carries them is known before the rest (physics.dynamics)
            b = b - arm_rest.relax(model, d, resting, mu, b)["generalized"]
        loads = physics.loads(ctx, i, still=True)
        for way in (np.zeros(3), *(margin * s * e for e in np.eye(3)[:2] for s in (-1.0, 1.0))):
            moved = b + contacts.generalized_moment(m, d, model.segments["pelvis"], np.cross(way, [0.0, 0.0, W]))
            got = physics.distribute(m, d, points, mu, moved, None, loads, physics.held(ctx, i))
            short = float(got["residual_moment"]) + float(got["residual_force"]) * ctx.com[i, 2]
            least[i] = max(least[i], short)
    bad = least > limit
    w, wi = argworst(least - limit)
    return check(FAIL if bad.any() else PASS, threshold={"moment_limit_Nm": float(limit.min()), "weight_margin_m": margin},
                 values=least, worst_value=None if wi is None else least[wi], worst_frame=wi, fail_mask=bad, unit="N m",
                 target="balance:still", priority="P2", residual=w)
