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

from titere_motion import skeleton
from titere_motion.gates.common import runs, th
from titere_motion.motion import compose
from titere_motion.motion.format import CompiledMotion, Contact, Phase
from titere_motion.solver import geometry, settings
from titere_motion.solver.problem import Problem, Target
from titere_motion.solver.solve import Solution, Solver

SIDES = ("L", "R")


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
            prior = (1.0 - alpha) * Q[a] + alpha * Q[bkp]
            mode = {"targets": rows, "prior": prior, "prev": prev, "prev2": prev2, "bounds": False,
                    "prior_weight": settings.FRAME_PRIOR_WEIGHT}
            q = solver.solve_pose(prev.copy(), mode, settings.FRAME_ITERS)
        frames.append(q)
        prev2, prev = prev, q
    sol = Solution(frames=frames, keyposes=Q, anchors=dict(solver.anchors), measured=measured, items=[],
                   diagnostics={"unused_params": problem.unused_params})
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

def audit(solver: Solver, sol: Solution) -> list:
    """What the solver could not satisfy, with the gates' own thresholds: one item per
    unmet row family, priority of its level. A weighted keypose target (w < 1) beyond the
    targets gate's tolerance on a frame of its keypose is a P5 item that does not block (its
    weight declares it negotiable; it is listed with its residual, never dropped); every
    other item blocks."""
    p = solver.p
    n = len(sol.frames)
    items = {}

    def add(target, prio, unit, i, excess):
        it = items.setdefault(target, {"target": target, "priority": prio, "unit": unit, "mask": np.zeros(n, bool),
                                       "residual": 0.0})
        it["mask"][i] = True
        it["residual"] = max(it["residual"], float(excess))

    slip = th("contact", "slip_max_m")
    vmax = th("geometry", "joint_speed_max_deg_s")
    amax = th("geometry", "joint_acceleration_max_deg_s2")
    fps = p.timing.fps
    joints = np.degrees(np.array([q[solver.hinge_q] for q in sol.frames]))       # (n, hinges)
    names = solver.model.dof_names
    lo_band = th("contact", "support_height_min_m")
    flat = th("contact", "support_flatness_max_m")
    tol_rom = 2.0
    margin = th("balance", "com_margin_m")
    kf = {}
    for sp in p.timing.spans:
        fr = range(sp.start, sp.end + 1) if sp.name == "hold" else [sp.end]
        for i in fr:
            kf.setdefault(i, set()).add(sp.keypose)
    for i, q in enumerate(sol.frames):
        b = solver.kin.batch(q, perturb=False)
        meas = solver.measures(b)
        for c in solver.supports:
            key = f"contact:{c.site}@{c.on}"
            s = solver.surface_z(c)
            pts = np.stack([b.points(body, local)[0] for body, local in solver.model.patch(c.site)])
            a = sol.anchors[c.site]
            dev = float(np.max(np.linalg.norm(pts - a, axis=-1))) if c.lock == "full" else \
                float(np.linalg.norm(b.site_xpos[0, solver.model.sites[c.site]] - a))
            if dev > slip:
                add(key, "P0", "m", i, dev - slip)
            h = pts[:, 2] - s
            if h.min() < lo_band:
                add(key, "P0", "m", i, lo_band - h.min())
            if c.lock == "full" and np.ptp(h) > flat:
                add(key, "P0", "m", i, float(np.ptp(h)) - flat)       # a full lock keeps the patch flat
        if solver.bar and solver.grips:
            c, ax, wdt = solver.grip_frame(b)
            if p.grip_half_width_m is not None and abs(wdt[0] - 2 * p.grip_half_width_m) > 2 * slip:
                add(f"contact:grip@prop.{solver.bar}", "P0", "m", i, abs(wdt[0] - 2 * p.grip_half_width_m) - 2 * slip)
            for s in SIDES:
                g = b.site_xmat[0, solver.model.sites[f"grip_axis.{s}"]][[2, 5, 8]]
                ang = np.degrees(np.arccos(min(1.0, abs(float(g @ ax[0])))))
                if ang > th("contact", "grip_axis_angle_max_deg"):
                    add(f"contact:palm_center.{s}@prop.{solver.bar}.shaft", "P0", "deg", i,
                        ang - th("contact", "grip_axis_angle_max_deg"))
            bp = p.bar_path or {}
            if bp.get("kind") == "vertical" and bp.get("over") == "midfoot":
                mid = 0.5 * (b.site_xpos[0, solver.model.sites["midfoot.L"]] + b.site_xpos[0, solver.model.sites["midfoot.R"]])
                dev = float(np.linalg.norm((c[0] - mid)[:2]))
                tol = th("balance", "bar_path_tolerance_H") * solver.H
                if dev > tol:
                    add(f"prop.{solver.bar}.path", "P3", "m", i, dev - tol)
        parts = solver.held_parts(b)
        if parts:
            P1, P2 = geometry.capsule_ends(b.geom_xpos[:, solver.geom_ids], b.geom_xmat[:, solver.geom_ids],
                                           solver.geom_half)
            lim = solver.prop_limits(parts)
            for k, (name, pa, pb, r, _, _) in enumerate(parts):
                d = geometry.seg_dist(pa[0][None], pb[0][None], P1[0], P2[0]) - r - solver.geom_r
                over = -d - lim[k]
                j = int(np.argmax(over))
                if over[j] > 0:
                    add(f"collision:{name}|{solver.geoms[j][1]}", "P0", "m", i, over[j])
        if i > 0:
            sp_ = np.abs(joints[i] - joints[i - 1]) * fps
            for k in np.flatnonzero(sp_ > vmax):
                add(f"trajectory:joint_speed.{names[k]}", "P1", "deg/s", i, sp_[k] - vmax)
        if 0 < i < n - 1:
            ac = np.abs(joints[i + 1] - 2.0 * joints[i] + joints[i - 1]) * fps ** 2
            for k in np.flatnonzero(ac > amax):
                add(f"trajectory:joint_acceleration.{names[k]}", "P1", "deg/s^2", i, ac[k] - amax)
        for nm, lo, hi in solver.limits:
            v = float(meas[nm][0])
            if np.isnan(v):
                continue
            ex = max(lo - v, v - hi)
            if ex > tol_rom:
                add(f"rom:{nm}", "P1", "deg", i, ex - tol_rom)
        tq = solver.torque.values(solver.torque.active(q))
        for (label, _, _, _, _), v, line in zip(solver.torque.entries, tq, solver.torque.fail_lines(q)):
            if v > line:
                add(label, "P2", "N m", i, v - line)
        sp = solver.support_points(b)
        if len(sp) >= 3:
            from titere_motion.gates.balance import signed_distance
            poly = geometry.hull(sp[:, :2])
            dist = signed_distance(solver.system_com(b)[0, :2], poly)
            if dist < margin:
                add("balance:com_over_support", "P2", "m", i, margin - dist)
        for kp in sorted(kf.get(i, ())):
            for name, t in p.keyposes.get(kp, {}).items():
                for row, v in solver.target_values(b, meas, name):
                    v = float(v[0])
                    unit = t.unit
                    tol = th("targets", "angle_tolerance_deg") if unit == "deg" else th("targets", "prop_tolerance_m") \
                        if name.startswith("prop.") else th("targets", "length_tolerance_H") * solver.H
                    dev = 0.0
                    if t.v is not None:
                        dev = abs(v - t.v)
                    if t.lo is not None:
                        dev = max(dev, t.lo - v)
                    if t.hi is not None:
                        dev = max(dev, v - t.hi)
                    if dev > tol:
                        add(f"target:{kp}.{name}", "P3" if t.hard else "P5", unit, i, dev - tol)
    out = []
    for it in items.values():
        out.append({"target": it["target"], "priority": it["priority"], "residual": round(it["residual"], 6),
                    "unit": it["unit"], "frame_ranges": runs(it["mask"]), "gate": "solver",
                    "check": it["target"].split(":", 1)[0], "blocking": it["priority"] != "P5"})
    order = {f"P{k}": k for k in range(6)}
    out.sort(key=lambda it: (order[it["priority"]], it["target"]))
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
                          symmetric=problem.symmetric, bar_path=bp, targets=targets)
