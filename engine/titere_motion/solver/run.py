"""Keyposes, then every frame; the solver's own INFEASIBLE audit; the compiled motion.

Posture seeds (the start of the first keypose solve, never part of the answer: the solver
moves away from them until every higher-priority row is met):

    standing (or none)  rest pose; arms hanging forward of the thighs with a pronated
                        hand when the spec grips a barbell
    prone_plank         straight body on palms and toes: palms flat with the fingers forward
                        under the shoulders, toe tips level with the palms, pitched as close
                        to the first keypose's body_incl target (15 deg without one) as that
                        allows (least squares over arm flexion, pronation, wrist, ankle,
                        toes and pitch)
"""

from __future__ import annotations

import numpy as np

from titere_motion import skeleton, tables
from titere_motion.gates.balance import signed_distance
from titere_motion.gates.common import runs, th
from titere_motion.motion import compose
from titere_motion.motion.format import CompiledMotion, Contact, Phase
from titere_motion.solver import geometry, settings
from titere_motion.solver.problem import Problem, Target
from titere_motion.solver.solve import Solution, Solver

SIDES = ("L", "R")
# the patch direction is judged against the solver's 30 deg with this numerical allowance (the
# solver meets its inequality to the linearization error of its last iterations)
ORIENT_AUDIT_TOLERANCE_DEG = 0.5


def both(**dofs) -> dict:
    return {f"{k}.{s}": v for k, v in dofs.items() for s in SIDES}


SEED_JOINTS = {
    "prone_plank": both(gh_plane_of_elevation=90.0, gh_axial_rot=-75.0, ankle_dorsi=-20.0, mtp_ext=40.0),
    "grip_barbell": both(gh_plane_of_elevation=90.0, gh_axial_rot=-75.0, gh_elevation=12.0, forearm_pro=75.0),
}


def _plank_seed(solver: Solver, beta: float) -> np.ndarray:
    """Straight body on palms and toes. Least squares over the arm (flexion with a 2:1
    scapulohumeral share, plane of elevation, axial rotation), pronation, wrist flexion and
    deviation, ankle, toes and the body's pitch, so that: the palm patch is flat with the
    fingers forward, the palm centre is at its placement's lateral offset, the toe tips are
    level with the palms, the wrist is under the shoulder (fore-aft); the pitch, ankle (-5),
    toes (55) and elbow straightness are pulled weakly toward ``beta`` and a planted plank."""
    from scipy.optimize import least_squares

    model = solver.model
    sh, wr = model.segments["humerus.L"], model.segments["hand.L"]
    x_palm = solver.p.placement.get("palm_center.L", {}).get("x")

    def joints(x):
        f, plane, axial, pro, w, dev, ank, mtp, _ = (float(v) for v in x)
        return {**compose.zero_joints(), **SEED_JOINTS["prone_plank"],
                **both(gh_plane_of_elevation=plane, gh_elevation=2.0 * f / 3.0, scap_upward_rot=f / 3.0,
                       gh_axial_rot=axial, forearm_pro=pro, wrist_flex=-w, wrist_dev=dev, ankle_dorsi=ank,
                       mtp_ext=mtp)}

    def pose(x):
        return model.qpos(np.zeros(3), compose.axis_angle_quat((1, 0, 0), 90.0 - float(x[8])), joints(x))

    def residual(x):
        d = model.forward(pose(x))
        pts = np.array([model.world(d, b, p) for b, p in model.patch("palm_center.L")])
        z = pts[:, 2]
        fingers = 0.5 * (pts[0] + pts[2]) - 0.5 * (pts[1] + pts[3])
        fingers /= np.linalg.norm(fingers)
        toe = d.site_xpos[model.sites["toe_tip.L"]][2]
        pc = d.site_xpos[model.sites["palm_center.L"]]
        out = [z - z.mean(), [z.mean() - toe, 0.2 * fingers[0], d.xpos[sh][1] - d.xpos[wr][1],
                               1e-3 * (x[8] - beta), 1e-3 * (x[6] + 5.0), 1e-3 * (x[7] - 55.0)]]
        if x_palm is not None:
            out.append([pc[0] - x_palm])
        return np.concatenate(out)

    lo = [60.0, 45.0, -120.0, 40.0, 50.0, -18.0, -45.0, 20.0, 0.0]
    hi = [150.0, 120.0, -40.0, 79.0, 94.0, 27.0, 30.0, 63.0, 45.0]
    x = least_squares(residual, [100.0, 90.0, -75.0, 75.0, 85.0, 0.0, -5.0, 55.0, beta], bounds=(lo, hi)).x
    q = pose(np.round(x, 6))
    d = model.forward(q)
    palms = [d.site_xpos[model.sites[f"palm_center.{s}"]] for s in SIDES]
    surf = max([solver.surface_z(c) for c in solver.supports] + [0.0])
    low = min(model.world(d, b, x_)[2] for s in SIDES for b, x_ in model.patch(f"palm_center.{s}"))
    mid = 0.5 * (palms[0] + palms[1])
    tgt = solver.p.placement.get("palm_center.L", {})
    q[0:3] += np.array([-mid[0], tgt.get("y", mid[1]) - mid[1], surf - low])
    return q


def seed(solver: Solver) -> np.ndarray:
    p, model = solver.p, solver.model
    j = compose.zero_joints()
    if p.posture == "prone_plank":
        first = p.timing.keypose_order()[0]
        t = p.keyposes.get(first, {}).get("body_incl")
        return _plank_seed(solver, t.v if t is not None and t.v is not None else 15.0)
    if solver.bar:
        j.update(SEED_JOINTS["grip_barbell"])
    return model.qpos(model.anth.landmarks["midh"], np.array([1.0, 0.0, 0.0, 0.0]), j)


def _measured(solver: Solver, q, names) -> dict:
    b = solver.kin.batch(q, perturb=False)
    meas = solver.measures(b)
    out = {}
    for name in names:
        for row, v in solver.target_values(b, meas, name):
            out[row] = float(v[0])
    return out


def solve(problem: Problem) -> Solution:
    solver = Solver(problem)
    tm = problem.timing
    order = tm.keypose_order()
    Q, measured = {}, {}
    q = seed(solver)
    for k, kp in enumerate(order):
        targets = problem.keyposes.get(kp, {})
        mode = {"kp": kp, "targets": [(n, t, t.v, t.hard) for n, t in targets.items()], "prior": q.copy(),
                "prior_weight": settings.SEED_PRIOR_WEIGHT if k == 0 else settings.PRIOR_WEIGHT}
        q = solver.solve_pose(q, mode, settings.KEYPOSE_ITERS)
        if k == 0:
            solver.fix_anchors(q)
            q = solver.solve_pose(q, mode, settings.FRAME_ITERS)
        Q[kp] = q.copy()
    for kp in order:
        names = set(problem.keyposes.get(kp, {}))
        for other in order:
            names |= set(problem.keyposes.get(other, {}))
        measured[kp] = _measured(solver, Q[kp], sorted(names))

    frames = []
    frame_targets = {}                 # transition frame -> [(row, unit, value)] of its hard rows
    prev = prev2 = None
    for i in range(tm.n):
        a, bkp, alpha, span = tm.frame(i)
        if alpha >= 1.0:
            q = Q[bkp].copy()
        elif alpha <= 0.0:
            q = Q[a].copy()
        else:
            rows = []
            ta, tb = problem.keyposes.get(a, {}), problem.keyposes.get(bkp, {})
            for row in sorted(set(measured[a]) & set(measured[bkp])):
                base = _target_of(row, ta, tb)
                if base is None:
                    continue
                v = (1.0 - alpha) * measured[a][row] + alpha * measured[bkp][row]
                hard = any(t.hard for t in base)
                w = 1.0 if hard else max(float(t.w) for t in base)
                rows.append((row, Target(row, base[0].unit, v=v, w=None if hard else w), v, hard))
                if hard:
                    frame_targets.setdefault(i, []).append((row, base[0].unit, v))
            prior = (1.0 - alpha) * Q[a] + alpha * Q[bkp]
            mode = {"targets": rows, "prior": prior, "prev": prev, "prev2": prev2, "bounds": False,
                    "prior_weight": settings.FRAME_PRIOR_WEIGHT}
            q = solver.solve_pose(prev.copy(), mode, settings.FRAME_ITERS)
        frames.append(q)
        prev2, prev = prev, q
    sol = Solution(frames=frames, keyposes=Q, anchors=dict(solver.anchors), measured=measured, items=[],
                   diagnostics={"unused_params": problem.unused_params, "frame_targets": frame_targets})
    sol.items = audit(solver, sol)
    return sol


def _target_of(row: str, ta: dict, tb: dict):
    """Targets (of either keypose) a measured row belongs to: 'elbow_flex.L' -> elbow_flex."""
    out = []
    for t in (ta, tb):
        hit = t.get(row)
        if hit is None and row[-2:] in (".L", ".R"):
            hit = t.get(row[:-2])
        if hit is not None:
            out.append(hit)
    return out or None


# ------------------------------------------------------------------ audit

# Every row family the solver builds (solve.Solver.rows, families named by row_family) at a
# blocking level (P0-P3), and the audit item it becomes when it is unmet on the result, judged
# with the gates' thresholds. A test fails when the solver builds a blocking family missing here.
ROW_AUDIT = {
    "contact": "contact:<site>@<on>: a locked point beyond the slip from its anchor, a patch point "
               "below the height band, a full lock's patch not flat",
    "contact:above": "contact:<site>@<on>: a patch point below the height band",
    "contact:x": "contact:<site>@<on>:placement: off the params' offsets on the first keypose",
    "contact:y": "contact:<site>@<on>:placement: off the params' offsets on the first keypose",
    "contact:orient": "contact:<site>@<on>:orient: fingers or toes turned beyond 30 deg on the first keypose",
    "contact:on_pad": "contact:<site>@<on>:on_pad: a patch point beyond the pad's edge",
    "contact:axis": "contact:palm_center.<s>@prop.<bar>.shaft: the grip axis off the bar",
    "contact:grip:width": "contact:grip@prop.<bar>: the hands off the declared grip width",
    "contact:grip:centre": "contact:grip@prop.<bar>:centre: the bar off centre on the first keypose",
    "collision:props": "collision:prop.<p>.<part>|<segment>: a held prop into a body proxy",
    "collision:prop_floor": "collision:prop.<bar>|floor: the plates into the floor",
    "collision:floor": "collision:<floor|prop.<mat>>|<segment>: a proxy without a contact into the surface",
    "collision:self": "collision:<segment>|<segment>: a proxy pair deeper than the collision gate allows",
    "rom:end_stops": "rom:end_stop.<dof>: a hinge past the model's end stop",
    "rom:limits": "rom:<measure>: past its anatomical limit",
    "trajectory:joint_speed": "trajectory:joint_speed.<dof>",
    "trajectory:joint_acceleration": "trajectory:joint_acceleration.<dof>",
    "trajectory:root_speed": "trajectory:root_speed",
    "trajectory:root_turn": "trajectory:root_turn",
    "trajectory:root_acceleration": "trajectory:root_acceleration",
    "trajectory:root_angular_acceleration": "trajectory:root_angular_acceleration",
    "balance:com_over_support": "balance:com_over_support",
    "balance:com_over_midfoot": "balance:com_over_midfoot",
    "torque": "torque:<dof>:<action>: quasi-static torque beyond the fail line, on every frame",
    "symmetry": "symmetry:<dof>: left and right apart by more than the geometry gate allows",
    "symmetry:spine": "symmetry:<dof>: lateral bend or axial rotation of a symmetric spec",
    "symmetry:pelvis": "symmetry:pelvis: the pelvis tilted or turned out of the sagittal plane",
    "symmetry:midline": "symmetry:midline: the pelvis off the midline",
    "posture": "posture:<posture>.<dof>: outside the posture's band",
    "target": "target:<kp>.<name>: a hard keypose target on the frames of its keypose",
    "target:transition": "target:transition.<row>: a transition frame off the eased interpolation",
    "prop.path": "prop.<bar>.path: the bar off its declared path",
}
# Families below P3, and what becomes of them: never a blocking item.
NOT_BLOCKING = {
    "technique": "P4 style: technique windows warn (design 7); the ROM gate judges them on every frame",
    "couplings": "P4 style: couplings shape what the contacts leave free; not a gate yet",
    "comfort": "P4 style: hinges kept out of the outer 10 % of their range when nothing needs them there",
    "target:weighted": "objective: a weighted P3 target; unmet, it is a weighted item that does not block",
    "prior": "objective: the posture prior is the solver's, not a requirement of the spec",
}


def row_family(name: str, level: str | None = None) -> str:
    """Family of a solver row name: what ROW_AUDIT and NOT_BLOCKING are keyed by."""
    if name.startswith("contact:"):
        body = name[len("contact:"):]
        if body.startswith("grip@"):
            return "contact:grip:" + body.split(":", 1)[1] if ":" in body else "contact:grip"
        return "contact" + (":" + body.split(":", 1)[1] if ":" in body else "")
    if name.startswith("collision:prop.") and name.endswith("|floor"):
        return "collision:prop_floor"
    if name.startswith("target:"):
        if level == "objective":
            return "target:weighted"
        return "target:transition" if name.startswith("target:frame.") else "target"
    if name.startswith("technique:"):
        return "technique"
    if name.startswith("posture:"):
        return "posture"
    if name.startswith("prop.") and name.endswith(".path"):
        return "prop.path"
    return name


def _orient_angle(d) -> float:
    """Angle (deg) of a patch's unit long direction from forward (-Y), as the solver bounds it:
    the lateral component |d_x| as a sine, past 90 deg when it points backward."""
    a = float(np.degrees(np.arcsin(min(1.0, abs(float(d[0]))))))
    return a if d[1] <= 0.0 else 180.0 - a


def audit(solver: Solver, sol: Solution) -> list:
    """What the solver could not satisfy, with the gates' own thresholds: one item per unmet row
    family and target, at its priority (ROW_AUDIT lists them). Every item blocks except a
    weighted keypose target (w < 1) beyond the targets gate's tolerance on a frame of its
    keypose: a P3 target like any other (design 5.2) whose weight declares it negotiable, listed
    with its residual and weighted true, never dropped and never blocking."""
    p, model = solver.p, solver.model
    n = len(sol.frames)
    items = {}

    def add(target, prio, unit, i, excess, weighted=False):
        it = items.setdefault(target, {"target": target, "priority": prio, "unit": unit, "mask": np.zeros(n, bool),
                                       "residual": 0.0, "weighted": weighted})
        it["mask"][i] = True
        it["residual"] = max(it["residual"], float(excess))

    slip = th("contact", "slip_max_m")
    vmax = th("geometry", "joint_speed_max_deg_s")
    amax = th("geometry", "joint_acceleration_max_deg_s2")
    rvmax = th("geometry", "root_speed_max_m_s")
    ramax = th("geometry", "root_acceleration_max_m_s2")
    rtmax = th("geometry", "root_turn_max_deg_s")
    rwmax = th("geometry", "root_angular_acceleration_max_deg_s2")
    overlap = th("collision", "prop_overlap_max_m")
    sym_max = th("geometry", "symmetry_max_deg")
    ang_tol = th("targets", "angle_tolerance_deg")
    fps = p.timing.fps
    frames = np.array(sol.frames)
    joints = np.degrees(frames[:, solver.hinge_q])                               # (n, hinges)
    names = model.dof_names
    lo_band = th("contact", "support_height_min_m")
    flat = th("contact", "support_flatness_max_m")
    pad_tol = th("contact", "support_pad_edge_tolerance_m")
    tol_rom = 2.0
    margin = th("balance", "com_margin_m")
    kf = {}
    for sp in p.timing.spans:
        fr = range(sp.start, sp.end + 1) if sp.name == "hold" else [sp.end]
        for i in fr:
            kf.setdefault(i, set()).add(sp.keypose)
    first = p.timing.keypose_order()[0]
    placing = {i for i, kps in kf.items() if first in kps}           # frames of the first keypose
    bands = (tables.load("postures")["postures"].get(p.posture) or {}).get("bands", {})
    bal = p.balance or {}
    midfoot = bal.get("com_over") == "midfoot" and "tol_H" in bal and \
        {"sole.L", "sole.R"} <= {c.site for c in solver.supports}
    mat = next((pn for pn in p.static_poses if model.props[pn].kind == "mat"), None)
    floor_allowed = set(solver.allowed["floor"]) | (set(solver.allowed["mat"]) if mat else set())
    frame_targets = sol.diagnostics.get("frame_targets", {})
    root_turn = geometry.turns(frames[:-1, 3:7], frames[1:, 3:7]) if n > 1 else np.zeros((0, 3))
    for i, q in enumerate(sol.frames):
        b = solver.kin.batch(q, perturb=False)
        meas = solver.measures(b)
        # P0 contacts: anchors, height band, flatness, the pad, and on the first keypose the
        # params' placement and the patch direction
        for c in solver.supports:
            key = f"contact:{c.site}@{c.on}"
            s = solver.surface_z(c)
            pts = np.stack([b.points(body, local)[0] for body, local in model.patch(c.site)])
            a = sol.anchors[c.site]
            site = b.site_xpos[0, model.sites[c.site]]
            dev = float(np.max(np.linalg.norm(pts - a, axis=-1))) if c.lock == "full" else \
                float(np.linalg.norm(site - a))
            if dev > slip:
                add(key, "P0", "m", i, dev - slip)
            h = pts[:, 2] - s
            if h.min() < lo_band:
                add(key, "P0", "m", i, lo_band - h.min())
            if c.lock == "full" and np.ptp(h) > flat:
                add(key, "P0", "m", i, float(np.ptp(h)) - flat)       # a full lock keeps the patch flat
            if c.prop is not None:
                pd = model.props[c.prop].data
                cx, cy = p.static_poses[c.prop][0][:2]
                out = max(float(np.max(np.abs(pts[:, 0] - cx) - 0.5 * pd["pad_width_m"])),
                          float(np.max(np.abs(pts[:, 1] - cy) - 0.5 * pd["pad_length_m"])))
                if out > pad_tol:
                    add(key + ":on_pad", "P0", "m", i, out - pad_tol)
            if i in placing:
                pl = p.placement.get(c.site, {})
                off = max([abs(float(site[ax]) - pl[k]) for k, ax in (("x", 0), ("y", 1)) if k in pl] or [0.0])
                if off > slip:
                    add(key + ":placement", "P0", "m", i, off - slip)
                d = solver._direction(c.site, pts[None]) if c.lock == "full" else None
                if d is not None:
                    ang = _orient_angle(d[0])
                    if ang > settings.ORIENT_TOLERANCE_DEG + ORIENT_AUDIT_TOLERANCE_DEG:
                        add(key + ":orient", "P0", "deg", i, ang - settings.ORIENT_TOLERANCE_DEG)
        if solver.bar and solver.grips:
            c, ax, wdt = solver.grip_frame(b)
            if p.grip_half_width_m is not None and abs(wdt[0] - 2 * p.grip_half_width_m) > 2 * slip:
                add(f"contact:grip@prop.{solver.bar}", "P0", "m", i, abs(wdt[0] - 2 * p.grip_half_width_m) - 2 * slip)
            if i in placing and abs(float(c[0, 0])) > slip:
                add(f"contact:grip@prop.{solver.bar}:centre", "P0", "m", i, abs(float(c[0, 0])) - slip)
            for s in SIDES:
                g = b.site_xmat[0, model.sites[f"grip_axis.{s}"]][[2, 5, 8]]
                ang = np.degrees(np.arccos(min(1.0, abs(float(g @ ax[0])))))
                if ang > th("contact", "grip_axis_angle_max_deg"):
                    add(f"contact:palm_center.{s}@prop.{solver.bar}.shaft", "P0", "deg", i,
                        ang - th("contact", "grip_axis_angle_max_deg"))
            pr = model.props[solver.bar].data.get("plate_radius_m")
            if pr and pr - float(c[0, 2]) > overlap:
                add(f"collision:prop.{solver.bar}|floor", "P0", "m", i, pr - float(c[0, 2]) - overlap)
            bp = p.bar_path or {}
            if bp.get("kind") == "vertical" and bp.get("over") == "midfoot":
                mid = 0.5 * (b.site_xpos[0, model.sites["midfoot.L"]] + b.site_xpos[0, model.sites["midfoot.R"]])
                dev = float(np.linalg.norm((c[0] - mid)[:2]))
                tol = th("balance", "bar_path_tolerance_H") * solver.H
                if dev > tol:
                    add(f"prop.{solver.bar}.path", "P3", "m", i, dev - tol)
        # P0 non-penetration: held props, the floor (or the mat), proxy pairs
        P1, P2 = geometry.capsule_ends(b.geom_xpos[:, solver.geom_ids], b.geom_xmat[:, solver.geom_ids],
                                       solver.geom_half)
        parts = solver.held_parts(b)
        if parts:
            lim = solver.prop_limits(parts)
            for k, (name, pa, pb, r, _, _) in enumerate(parts):
                d = geometry.seg_dist(pa[0][None], pb[0][None], P1[0], P2[0]) - r - solver.geom_r
                over = -d - lim[k]
                j = int(np.argmax(over))
                if over[j] > 0:
                    add(f"collision:{name}|{solver.geoms[j][1]}", "P0", "m", i, over[j])
        low = np.minimum(P1[0, :, 2], P2[0, :, 2]) - solver.geom_r
        surf, where = np.zeros(len(solver.geoms)), ["floor"] * len(solver.geoms)
        if mat:
            pos, dat = p.static_poses[mat][0], model.props[mat].data
            mid = 0.5 * (P1[0] + P2[0])
            on = (np.abs(mid[:, 0] - pos[0]) <= 0.5 * dat["pad_width_m"]) & \
                 (np.abs(mid[:, 1] - pos[1]) <= 0.5 * dat["pad_length_m"])
            surf = np.where(on, pos[2], 0.0)
            where = [f"prop.{mat}" if o else "floor" for o in on]
        for k, (_, seg) in enumerate(solver.geoms):
            ex = surf[k] - low[k] - overlap
            if seg not in floor_allowed and ex > 0:
                add(f"collision:{where[k]}|{seg}", "P0", "m", i, ex)
        if solver.self_pairs:
            ia, ib = solver.self_pairs_arr[:, 0], solver.self_pairs_arr[:, 1]
            d = geometry.seg_dist(P1[0, ia], P2[0, ia], P1[0, ib], P2[0, ib]) - solver.geom_r[ia] - solver.geom_r[ib]
            for k in np.flatnonzero(-d - solver.self_lim > 0):
                add(f"collision:{solver.geoms[ia[k]][1]}|{solver.geoms[ib[k]][1]}", "P0", "m", i,
                    float(-d[k] - solver.self_lim[k]))
        # P1 limits and trajectory sanity (hinges and the root)
        for k in range(len(names)):
            ex = max(solver.end_lo[k] - joints[i, k], joints[i, k] - solver.end_hi[k])
            if ex > tol_rom:
                add(f"rom:end_stop.{names[k]}", "P1", "deg", i, ex - tol_rom)
        if i > 0:
            sp_ = np.abs(joints[i] - joints[i - 1]) * fps
            for k in np.flatnonzero(sp_ > vmax):
                add(f"trajectory:joint_speed.{names[k]}", "P1", "deg/s", i, sp_[k] - vmax)
            rv = float(np.linalg.norm(frames[i, 0:3] - frames[i - 1, 0:3])) * fps
            if rv > rvmax:
                add("trajectory:root_speed", "P1", "m/s", i, rv - rvmax)
            rt = float(np.degrees(np.linalg.norm(root_turn[i - 1]))) * fps
            if rt > rtmax:
                add("trajectory:root_turn", "P1", "deg/s", i, rt - rtmax)
        if 0 < i < n - 1:
            ac = np.abs(joints[i + 1] - 2.0 * joints[i] + joints[i - 1]) * fps ** 2
            for k in np.flatnonzero(ac > amax):
                add(f"trajectory:joint_acceleration.{names[k]}", "P1", "deg/s^2", i, ac[k] - amax)
            ra = float(np.linalg.norm(frames[i + 1, 0:3] - 2.0 * frames[i, 0:3] + frames[i - 1, 0:3])) * fps ** 2
            if ra > ramax:
                add("trajectory:root_acceleration", "P1", "m/s^2", i, ra - ramax)
            rw = float(np.degrees(np.linalg.norm(root_turn[i] - root_turn[i - 1]))) * fps ** 2
            if rw > rwmax:
                add("trajectory:root_angular_acceleration", "P1", "deg/s^2", i, rw - rwmax)
        for nm, lo, hi in solver.limits:
            v = float(meas[nm][0])
            if np.isnan(v):
                continue
            ex = max(lo - v, v - hi)
            if ex > tol_rom:
                add(f"rom:{nm}", "P1", "deg", i, ex - tol_rom)
        # P2 torque (every frame, though the rows are keypose rows) and balance
        tq = solver.torque.values(solver.torque.active(q))
        for (label, _, _, _, _), v, line in zip(solver.torque.entries, tq, solver.torque.fail_lines(q)):
            if v > line:
                add(label, "P2", "N m", i, v - line)
        com = solver.system_com(b)[0, :2]
        sp = solver.support_points(b)
        if len(sp) >= 3:
            dist = signed_distance(com, geometry.hull(sp[:, :2]))
            if dist < margin:
                add("balance:com_over_support", "P2", "m", i, margin - dist)
        if midfoot:
            mid = 0.5 * (b.site_xpos[0, model.sites["midfoot.L"]] + b.site_xpos[0, model.sites["midfoot.R"]])[:2]
            dev, tol = float(np.linalg.norm(com - mid)), float(bal["tol_H"]) * solver.H
            if dev > tol:
                add("balance:com_over_midfoot", "P2", "m", i, dev - tol)
        # P3: symmetry and the posture's bands (P3a), the hard targets on their keyposes and the
        # eased interpolation on transition frames; weighted targets as weighted P3 items
        if p.symmetric:
            for k, nm in enumerate(names):
                if nm.endswith(".L"):
                    dv = abs(joints[i, k] - float(np.degrees(q[model.qadr[nm[:-2] + ".R"]])))
                    if dv > sym_max:
                        add(f"symmetry:{nm[:-2]}", "P3", "deg", i, dv - sym_max)
                elif ("lat_bend" in nm or "axial_rot" in nm) and "." not in nm and abs(joints[i, k]) > sym_max:
                    add(f"symmetry:{nm}", "P3", "deg", i, abs(joints[i, k]) - sym_max)
            pel = b.xmat[0, model.segments["pelvis"]][[0, 3, 6]]
            tilt = float(np.degrees(np.arcsin(min(1.0, float(np.linalg.norm(pel[1:3]))))))
            if tilt > sym_max:
                add("symmetry:pelvis", "P3", "deg", i, tilt - sym_max)
            off, tol = abs(float(b.xpos[0, model.segments["pelvis"], 0])), th("targets", "length_tolerance_H") * solver.H
            if off > tol:
                add("symmetry:midline", "P3", "m", i, off - tol)
        for dof, bd in sorted(bands.items()):
            for nm in ([f"{dof}.{s}" for s in SIDES] if f"{dof}.L" in model.dadr else [dof]):
                v = float(np.degrees(q[model.qadr[nm]]))
                ex = max(bd["min"] - v, v - bd["max"])
                if ex > ang_tol:
                    add(f"posture:{p.posture}.{nm}", "P3", "deg", i, ex - ang_tol)
        for row, unit, val in frame_targets.get(i, ()):
            v = float(solver.target_values(b, meas, row)[0][1][0])
            tol = solver.target_tolerance(row, Target(row, unit, v=val))
            if abs(v - val) > tol:
                add(f"target:transition.{row}", "P3", unit, i, abs(v - val) - tol)
        for kp in sorted(kf.get(i, ())):
            for name, t in p.keyposes.get(kp, {}).items():
                for row, v in solver.target_values(b, meas, name):
                    v = float(v[0])
                    unit = t.unit
                    tol = solver.target_tolerance(name, t)
                    dev = 0.0
                    if t.v is not None:
                        dev = abs(v - t.v)
                    if t.lo is not None:
                        dev = max(dev, t.lo - v)
                    if t.hi is not None:
                        dev = max(dev, v - t.hi)
                    if dev > tol:
                        add(f"target:{kp}.{name}", "P3", unit, i, dev - tol, weighted=not t.hard)
    out = []
    for it in items.values():
        item = {"target": it["target"], "priority": it["priority"], "residual": round(it["residual"], 6),
                "unit": it["unit"], "frame_ranges": runs(it["mask"]), "gate": "solver",
                "check": it["target"].split(":", 1)[0], "blocking": not it["weighted"]}
        if it["weighted"]:
            item["weighted"] = True
        out.append(item)
    order = {f"P{k}": k for k in range(5)}
    out.sort(key=lambda it: (order[it["priority"]], it.get("weighted", False), it["target"]))
    return out

# ------------------------------------------------------------------ emission

def emit(problem: Problem, sol: Solution) -> CompiledMotion:
    model = problem.model
    n = len(sol.frames)
    root_pos = np.array([q[0:3] for q in sol.frames])
    root_quat = np.array([q[3:7] / np.linalg.norm(q[3:7]) for q in sol.frames])
    joints = {name: np.array([np.degrees(q[model.qadr[name]]) for q in sol.frames]) for name in model.dof_names}
    prop_poses = {}
    for name, cfg in problem.props.items():
        if name in problem.static_poses:
            pos, quat = problem.static_poses[name]
            prop_poses[name] = (np.repeat(pos[None], n, 0), np.repeat(quat[None], n, 0))
        elif cfg["kind"] == "barbell":
            poses = [compose.bar_between_palms(model, q) for q in sol.frames]
            prop_poses[name] = (np.array([p for p, _ in poses]), np.array([r for _, r in poses]))
        elif cfg["kind"] == "dumbbell":
            side = next(c.site.split(".")[1] for c in problem.contacts if c.prop == name)
            poses = [compose.dumbbell_in_palm(model, q, side) for q in sol.frames]
            prop_poses[name] = (np.array([p for p, _ in poses]), np.array([r for _, r in poses]))
    contacts = [Contact(c.site, c.on, c.lock, [(0, n - 1)]) for c in problem.contacts]
    phases = [Phase(sp.name, sp.keypose, (sp.start, sp.end)) for sp in problem.timing.spans]
    H = model.profile.stature_m
    targets = {}
    for kp, ts in problem.keyposes.items():
        out = {}
        for name, t in ts.items():
            d = t.as_dict()
            if not name.startswith("prop.") and skeleton.MEASURES[skeleton.measure_of(name)]["unit"] == "H":
                d = {k: (v / H if k in ("v", "min", "max") else v) for k, v in d.items()}
                d["unit"] = "H"
            out[name] = d
        targets[kp] = out
    bp = problem.bar_path if isinstance(problem.bar_path, dict) else None
    return CompiledMotion(fps=float(problem.timing.fps), root_pos=root_pos, root_quat=root_quat, joints=joints,
                          prop_poses=prop_poses, props={k: dict(v) for k, v in model.props_config.items()},
                          contacts=contacts, phases=phases, motion_key=problem.motion_key, slug=problem.slug,
                          profile=problem.profile, families=list(problem.families), posture=problem.posture,
                          symmetric=problem.symmetric, bar_path=bp, targets=targets,
                          balance=_balance_of(problem))


def _balance_of(problem: Problem):
    """The spec's balance block as the compiled motion carries it (the balance gate judges it)."""
    bal = problem.balance or {}
    if bal.get("com_over") not in ("midfoot", "base_of_support"):
        return None
    return {k: bal[k] for k in ("com_over", "tol_H") if k in bal}
