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

import mujoco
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
    first = p.timing.keypose_order()[0]
    targets = p.keyposes.get(first, {})
    if p.posture == "prone_plank":
        t = targets.get("body_incl")
        return _plank_seed(solver, t.v if t is not None and t.v is not None else 15.0)
    if p.posture in ("supine", "supine_bench"):
        return _supine_seed(solver, targets)
    if solver.bar and not solver.bearing and not _rack(targets) and _value(targets, "trunk_incl", 0.0) < 15.0:
        # a barbell hanging from straight arms in front of an upright body
        j.update(SEED_JOINTS["grip_barbell"])
        return model.qpos(model.anth.landmarks["midh"], np.array([1.0, 0.0, 0.0, 0.0]), j)
    if not solver.bar and not solver.dumbbells:
        return model.qpos(model.anth.landmarks["midh"], np.array([1.0, 0.0, 0.0, 0.0]), j)
    return _standing_seed(solver, targets)


def _value(targets: dict, name: str, default: float) -> float:
    """A first-keypose target's value for a seed: its v, else the middle of its bounds."""
    t = targets.get(name)
    if t is None:
        return default
    if t.v is not None:
        return float(t.v)
    lo, hi = t.lo, t.hi
    if lo is not None and hi is not None:
        return 0.5 * (lo + hi)
    return float(lo if lo is not None else hi)


def _rack(targets: dict) -> bool:
    """The first keypose holds the load at the shoulders (elbows bent 60 deg or more)."""
    return _value(targets, "elbow_flex", 0.0) >= 60.0


def _standing_seed(solver: Solver, targets: dict) -> np.ndarray:
    """Standing with a held load: the lower body set from the first keypose's targets (knees,
    trunk incline by the hips, the shins halfway), feet flat where they stand at rest, then the
    arms fitted by least squares so that the palms hold the load where it starts: a bar on the
    upper back (back rack), a bar or dumbbells at the shoulders (front rack, when the first
    keypose bends the elbows 60 deg or more), else hanging below the shoulders."""
    model = solver.model
    knee = _value(targets, "knee_flex", 0.0)
    trunk = _value(targets, "trunk_incl", 0.0)
    ankle = 0.5 * knee
    j = {**compose.zero_joints(), **both(knee_flex=knee, ankle_dorsi=ankle, hip_flex=trunk + knee - ankle)}
    pos, quat = compose.feet_anchor(model, j)
    q = model.qpos(pos, quat, j)
    d = model.forward(q)
    lm = {s: d.site_xpos[model.sites[f"palm_center.{s}"]].copy() for s in SIDES}
    sh = {s: d.xpos[model.segments[f"humerus.{s}"]].copy() for s in SIDES}
    arm = float(np.linalg.norm(lm["L"] - sh["L"]))
    H = solver.H
    hw = solver.p.grip_half_width_m
    up = np.array([0.0, 0.0, 1.0])
    if solver.bearing:
        c = solver.bearing[0]
        b = solver.kin.batch(q, perturb=False)
        pts = np.stack([b.points(body, local)[0] for body, local in model.patch(c.site, bearing=True)])
        top = pts[solver._upper_edge(c)].mean(axis=0)
        R = d.xmat[model.segments["thorax"]].reshape(3, 3)
        r = model.props[solver.bar].data["geoms"][0][3]
        lean = np.radians(0.5 * settings.BEARING_TILT_DEG)                   # on top, a little behind
        centre = top + (r + settings.BEARING_CLEARANCE_M) * (np.cos(lean) * R[:, 2] + np.sin(lean) * R[:, 1])
        palms = {s: centre + sg * (hw or 1.8 * abs(sh["L"][0])) * np.array([1.0, 0.0, 0.0])
                 for s, sg in (("L", 1.0), ("R", -1.0))}
        base = both(gh_plane_of_elevation=20.0, gh_elevation=60.0, scap_upward_rot=20.0, gh_axial_rot=-110.0,
                    elbow_flex=110.0, forearm_pro=70.0)
    elif _rack(targets):
        mid = 0.5 * (sh["L"] + sh["R"])
        fwd = -d.xmat[model.segments["thorax"]].reshape(3, 3)[:, 1]            # anterior
        if solver.bar:
            centre = mid + 0.06 * H * fwd + 0.01 * H * up
            palms = {s: centre + sg * (hw or 1.5 * abs(sh["L"][0])) * np.array([1.0, 0.0, 0.0])
                     for s, sg in (("L", 1.0), ("R", -1.0))}
        else:
            palms = {s: sh[s] + sg * 0.04 * H * np.array([1.0, 0.0, 0.0]) + 0.03 * H * fwd + 0.03 * H * up
                     for s, sg in (("L", 1.0), ("R", -1.0))}
        base = both(gh_plane_of_elevation=60.0, gh_elevation=50.0, scap_upward_rot=20.0, gh_axial_rot=-40.0,
                    elbow_flex=120.0, forearm_pro=70.0)
    else:
        palms = {s: sh[s] - 0.97 * arm * up for s in SIDES}
        if hw is not None:
            for s, sg in (("L", 1.0), ("R", -1.0)):
                palms[s][0] = sg * hw
        base = {k: v for k, v in SEED_JOINTS["grip_barbell"].items()} if solver.bar else {}
    j.update(base)
    j.update(_fit_arms(solver, j, pos, quat, palms["L"]))
    return _lean_over_midfoot(solver, j)


def _lean_over_midfoot(solver: Solver, j: dict) -> np.ndarray:
    """The standing seed leaned at the ankles (whole degrees, -10 to 20) so that what the spec
    keeps over the midfoot starts there: the bar centre (bar path vertical over the midfoot),
    else the centre of mass of the body and the held load (balance over the midfoot); feet
    flat where they stand at rest."""
    model = solver.model
    bp = solver.p.bar_path or {}
    over_bar = bool(solver.bar) and bp.get("kind") == "vertical" and bp.get("over") == "midfoot"
    over_com = (solver.p.balance or {}).get("com_over") == "midfoot"
    if not (over_bar or over_com):
        pos, quat = compose.feet_anchor(model, j)
        return model.qpos(pos, quat, j)
    base = {k: j[k] for k in both(ankle_dorsi=0.0)}

    def pose(lean):
        jj = {**j, **{k: v + lean for k, v in base.items()}}
        pos, quat = compose.feet_anchor(model, jj)
        return model.qpos(pos, quat, jj)

    def off(lean):
        b = solver.kin.batch(pose(lean), perturb=False)
        mid = 0.5 * sum(b.site_xpos[0, model.sites[f"midfoot.{s}"]] for s in SIDES)
        y = solver.grip_frame(b)[0][0, 1] if over_bar else solver.system_com(b)[0, 1]
        return abs(float(y - mid[1]))

    return pose(float(min(range(-10, 21), key=off)))


ARM_DOFS = ("scap_abduction", "scap_elevation", "gh_plane_of_elevation", "gh_elevation", "gh_axial_rot",
            "elbow_flex", "forearm_pro", "wrist_flex", "wrist_dev")
# fixed starting arm postures of the seed fit (ARM_DOFS order): forward and up, overhead, a
# retracted shoulder with the hand behind it (a bar on the upper back), a front rack
ARM_STARTS = ((0.0, 0.0, 90.0, 45.0, -90.0, 100.0, 75.0, 0.0, 0.0),
              (0.0, 0.0, 45.0, 60.0, -60.0, 100.0, 75.0, 0.0, 0.0),
              (-20.0, 0.0, -30.0, 50.0, -30.0, 120.0, 70.0, -40.0, 0.0),
              (-25.0, -5.0, -45.0, 45.0, -10.0, 140.0, 0.0, -60.0, 0.0),
              (0.0, 0.0, 0.0, 60.0, -60.0, 110.0, 60.0, -30.0, 0.0),
              (0.0, 0.0, 60.0, 50.0, -40.0, 120.0, 70.0, -40.0, 0.0))


def _fit_arms(solver: Solver, joints: dict, pos, quat, palm_target) -> dict:
    """Both arms (mirrored) by least squares: the left palm centre at ``palm_target`` and its grip
    axis (the knuckle line) across the body, along X, as a barbell or a pronated dumbbell grip
    needs; shoulder girdle, shoulder, elbow, forearm and wrist, with a 2:1 scapulohumeral share
    of upward rotation; every anatomical limit of the arm and the girdle kept (a degree beyond
    one weighs like 5 cm off the target). Started from the given joints and from fixed arm
    postures (ARM_STARTS); the best fit wins, ties to the earliest start, so the seed is
    deterministic."""
    from scipy.optimize import least_squares

    model = solver.model
    lo = np.array([model.range_deg[f"{k}.L"][0] for k in ARM_DOFS]) + 1.0
    hi = np.array([model.range_deg[f"{k}.L"][1] for k in ARM_DOFS]) - 1.0
    x0 = np.clip(np.array([joints.get(f"{k}.L", 0.0) for k in ARM_DOFS], float), lo, hi)
    target = np.asarray(palm_target, float)
    arm_measures = [(nm, a, b_) for nm, a, b_ in solver.limits
                    if nm.endswith(".L") and nm.split(".")[0] in (
                        "shoulder_rot", "shoulder_plane", "shoulder_flex", "shoulder_abd", "elbow_flex", "forearm_pro",
                        "wrist_flex", "wrist_ext", "wrist_ulnar_dev", "scap_retract", "scap_elev")]

    def arm(x):
        out = both(**dict(zip(ARM_DOFS, (float(v) for v in x))))
        out.update(both(scap_upward_rot=0.5 * float(x[3])))
        return out

    # the couplings the solver keeps as style (P4) under a loaded grip: the grip type's pronation
    # window and a near-neutral wrist; in the seed they weigh less than the limits (a degree
    # outside like 5 mm off the target), so a closed loop of arms starts near them
    cpl = tables.load("couplings")["couplings"]
    windows = [(k, w["min"], w["max"]) for k, w in ((m_, cpl["neutral_wrist_under_load"][m_])
                                                     for m_ in ("wrist_flex", "wrist_ulnar_dev"))]
    gt = (solver.p.params.get("grip") or {}).get("type")
    g_win = cpl["pronation_by_grip"]["grips"].get(gt)
    if g_win is not None and "min" not in g_win:
        g_win = cpl["pronation_by_grip"]["grips"][g_win["L"]]
    if g_win is not None and not solver.bearing:       # see Solver._style_rows: a bar on the back
        windows.append(("forearm_pro", g_win["min"], g_win["max"]))

    def residual(x):
        q = model.qpos(pos, quat, {**joints, **arm(x)})
        b = solver.kin.batch(q, perturb=False)
        meas = solver.measures(b)
        pc = b.site_xpos[0, model.sites["palm_center.L"]]
        g = b.site_xmat[0, model.sites["grip_axis.L"]][[2, 5, 8]]
        lim = []
        for nm, a, b_ in arm_measures:
            v = float(meas[nm][0])
            lim.append(0.0 if np.isnan(v) else 0.05 * (max(0.0, v - b_ + 1.0) + max(0.0, a + 1.0 - v)))
        for nm, a, b_ in windows:
            v = float(meas[f"{nm}.L"][0])
            lim.append(0.0 if np.isnan(v) else 0.005 * (max(0.0, v - b_) + max(0.0, a - v)))
        return np.concatenate([pc - target, 0.3 * np.cross(g, [1.0, 0.0, 0.0]), lim, 1e-4 * (x - x0)])

    best = None
    for x_start in [x0] + [np.clip(np.array(st), lo, hi) for st in ARM_STARTS]:
        fit = least_squares(residual, x_start, bounds=(lo, hi), max_nfev=200)
        if best is None or fit.cost < best.cost - 1e-12:
            best = fit
    return arm(np.round(best.x, 6))


def _supine_seed(solver: Solver, targets: dict) -> np.ndarray:
    """Lying on the back, head toward +Y: on a bench (posture supine_bench: hips nearly level
    with the pad, knees bent about 85 deg so the feet reach the floor, the sacrum at its place
    near the pad's foot end, arms raised to hold the bar over the shoulders) or on the floor or
    a mat (posture supine: hips and knees from the first keypose's targets, arms by the sides,
    palms down, the body centred on the pad). The lying patches rest on the surface."""
    p, model = solver.p, solver.model
    bench = p.posture == "supine_bench"
    hip = _value(targets, "hip_flex", 10.0 if bench else 45.0)
    knee = _value(targets, "knee_flex", 85.0 if bench else 100.0)
    j = {**compose.zero_joints(), **both(hip_flex=hip, knee_flex=knee)}
    if not bench:
        j.update(both(forearm_pro=80.0))
    quat = compose.axis_angle_quat((1.0, 0.0, 0.0), -90.0)

    def spread(ankle):
        d = model.forward(model.qpos(np.zeros(3), quat, {**j, **both(ankle_dorsi=ankle)}))
        z = [model.world(d, bd, x)[2] for bd, x in model.patch("sole.L")]
        return max(z) - min(z)

    # feet flat: the ankle angle (whole degrees) that levels the sole patch
    j.update(both(ankle_dorsi=float(min(range(-40, 26), key=spread))))
    if bench and solver.bar:
        q = model.qpos(np.zeros(3), quat, j)
        d = model.forward(q)
        sh = {s: d.xpos[model.segments[f"humerus.{s}"]].copy() for s in SIDES}
        arm = float(np.linalg.norm(d.site_xpos[model.sites["palm_center.L"]] - sh["L"]))
        hw = p.grip_half_width_m or 1.6 * abs(sh["L"][0])
        palm = sh["L"] + 0.95 * arm * np.array([0.0, 0.0, 1.0])
        palm[0] = hw
        j.update(both(gh_plane_of_elevation=90.0, gh_elevation=60.0, scap_upward_rot=30.0, gh_axial_rot=-90.0,
                      forearm_pro=75.0))
        j.update(_fit_arms(solver, j, np.zeros(3), quat, palm))
    q = model.qpos(np.zeros(3), quat, j)
    d = model.forward(q)
    lying = [c for c in solver.supports if c.site.split(".")[0] in ("upper_back", "sacrum")]
    pts = np.array([model.world(d, bd, x) for c in lying for bd, x in model.patch(c.site)])
    surf = max([solver.surface_z(c) for c in lying] + [0.0])
    shift = np.array([0.0, 0.0, surf - (pts[:, 2].min() if len(pts) else 0.0)])
    if "sacrum" in p.placement and "y" in p.placement["sacrum"]:
        shift[1] = p.placement["sacrum"]["y"] - d.site_xpos[model.sites["sacrum"]][1]
    else:
        head = d.xpos[model.segments["head"]][1] + 0.12 * solver.H
        heel = min(d.site_xpos[model.sites[f"heel_med.{s}"]][1] for s in SIDES)
        shift[1] = -0.5 * (head + heel)
    q[0:3] += shift
    return q


def _measured(solver: Solver, q, names) -> dict:
    b = solver.kin.batch(q, perturb=False)
    meas = solver.measures(b)
    out = {}
    for name in names:
        for row, v in solver.target_values(b, meas, name):
            out[row] = float(v[0])
    return out


def keypose_active(problem: Problem, kp: str) -> frozenset:
    return frozenset(c.key for c in problem.contacts if c.active_in(kp))


def frame_active(problem: Problem, i: int) -> frozenset:
    return frozenset(c.key for c in problem.contacts if problem.contact_active(c, i))


def solve(problem: Problem) -> Solution:
    solver = Solver(problem)
    tm = problem.timing
    order = tm.keypose_order()
    Q, measured = {}, {}
    q = seed(solver)
    for k, kp in enumerate(order):
        solver.set_active(keypose_active(problem, kp))
        targets = problem.keyposes.get(kp, {})
        mode = {"kp": kp, "targets": [(n, t, t.v, t.hard) for n, t in targets.items()], "prior": q.copy(),
                "prior_weight": settings.SEED_PRIOR_WEIGHT if k == 0 else settings.PRIOR_WEIGHT}
        q = solver.solve_pose(q, mode, settings.KEYPOSE_ITERS)
        # the contacts this keypose places (all of them on the first; a contact active only in
        # later keyposes on the first of those) are anchored here, and the keypose settles on them
        if solver.fix_anchors(q, kp):
            q = solver.solve_pose(q, mode, settings.FRAME_ITERS)
        # polish with the frames' gains, so the keypose meets its equalities as exactly as the
        # transition frames will: a keypose left a few mm off its bar path or contact made the
        # last transition frame snap onto it (a knee 0.4 deg jump in one frame of a loaded squat,
        # a residual moment over the Hicks limit there)
        q = solver.solve_pose(q, {**mode, "polish": True}, settings.FRAME_ITERS)
        Q[kp] = q.copy()
    for kp in order:
        solver.set_active(keypose_active(problem, kp))
        names = set(problem.keyposes.get(kp, {}))
        for other in order:
            names |= set(problem.keyposes.get(other, {}))
        measured[kp] = _measured(solver, Q[kp], sorted(names))

    frames, frame_targets, frame_priors = solve_frames(solver, Q, measured)
    sol = Solution(frames=frames, keyposes=Q, anchors=dict(solver.anchors), measured=measured, items=[],
                   diagnostics={"unused_params": problem.unused_params, "frame_targets": frame_targets,
                                "anchored_at": dict(solver.anchored_at), "frame_priors": frame_priors})
    sol.items = audit(solver, sol)
    return sol


def frame_modes(solver: Solver, Q: dict, measured: dict) -> dict:
    """The mode of every transition frame (i -> mode): its interpolated targets (hard where either
    keypose has the target hard) and the eased blend of its keyposes as the prior."""
    problem = solver.p
    tm = problem.timing
    out = {}
    com = {}
    for kp, q in Q.items():
        solver.set_active(keypose_active(problem, kp))
        com[kp] = solver.system_com(solver.kin.batch(q, perturb=False))[0]
    for i in range(tm.n):
        a, bkp, alpha, span = tm.frame(i)
        if alpha >= 1.0 or alpha <= 0.0:
            continue
        rows = []
        ta, tb = problem.keyposes.get(a, {}), problem.keyposes.get(bkp, {})
        for row in sorted(set(measured[a]) & set(measured[bkp])):
            base = _target_of(row, ta, tb)
            if base is None:
                continue
            if np.isnan(measured[a][row]) or np.isnan(measured[bkp][row]):
                # undefined in a keypose (a plane of elevation with the arm down): no path
                continue
            v = (1.0 - alpha) * measured[a][row] + alpha * measured[bkp][row]
            values = [t for t in base if t.v is not None]
            if any(t.hard for t in values):
                # a hard value in either keypose: the frame follows the eased interpolation
                rows.append((row, Target(row, base[0].unit, v=v), v, True))
            elif values:
                # weighted values only: the interpolation is a weighted target of the frame
                rows.append((row, Target(row, base[0].unit, v=v, w=max(float(t.w) for t in values)), v, False))
            elif len(base) == 2:
                # bounds only, in both keyposes: the frame keeps their envelope (a bound is a limit
                # of its keypose, not a path; interpolating the measured values as hard rows tied
                # geometrically coupled measures, like a knee's flexion and its valgus, to straight
                # lines between the keyposes that no posture can follow)
                los = [t.lo for t in base if t.lo is not None]
                his = [t.hi for t in base if t.hi is not None]
                lo = min(los) if len(los) == 2 else None
                hi = max(his) if len(his) == 2 else None
                if lo is not None or hi is not None:
                    rows.append((row, Target(row, base[0].unit, lo=lo, hi=hi), None, True))
        out[i] = {"targets": rows, "prior": (1.0 - alpha) * Q[a] + alpha * Q[bkp], "bounds": True,
                  "prior_weight": settings.FRAME_PRIOR_WEIGHT, "alpha": alpha, "span": span,
                  "com": (1.0 - alpha) * com[a] + alpha * com[bkp]}
    return out


def _pass(solver: Solver, Q: dict, modes: dict, priors: dict | None = None):
    """One pass over the frames: holds and the last frame of each transition are the keyposes;
    each other frame is re-solved from the previous one with its mode (``priors`` replace the
    blended keyposes as the frame's prior)."""
    problem = solver.p
    tm = problem.timing
    frames = []
    prev = prev2 = None
    for i in range(tm.n):
        a, bkp, alpha, span = tm.frame(i)
        if alpha >= 1.0:
            q = Q[bkp].copy()
        elif alpha <= 0.0:
            q = Q[a].copy()
        else:
            mode = dict(modes[i], prev=prev, prev2=prev2)
            if priors is not None:
                mode["prior"] = priors[i]
            solver.set_active(frame_active(problem, i))
            q = solver.solve_pose(prev.copy(), mode, settings.FRAME_ITERS)
        frames.append(q)
        prev2, prev = prev, q
    return frames


def look_ahead_priors(solver: Solver, frames: list, modes: dict) -> dict:
    """The prior of every transition frame for the second pass: the eased blend of its keyposes
    plus a smooth fit of how far the first pass had to leave that blend over the whole phase.

    Per-frame IK sees only the frames before it: where a hard inequality (non-penetration,
    balance, a joint limit, a closed loop of arms) starts binding mid-transition, the first pass
    leaves the blend abruptly and the motion jerks (a held load accelerating at tens of m/s^2
    for a few frames). The departures of the whole phase are fitted, per tangent direction, by
    least squares on s^2 (1 - s)^2 (1, s, s^2, s^3) of the phase time s: zero with zero slope at
    both ends (the keyposes), so the second pass starts leaving the blend before the
    inequality binds and returns to it smoothly."""
    m = solver.model.mj
    out = {}
    by_span = {}
    for i, md in modes.items():
        by_span.setdefault(id(md["span"]), (md["span"], []))[1].append(i)
    for span, idx in by_span.values():
        idx = sorted(idx)
        s = np.array([(i - span.origin) / (span.end - span.origin) for i in idx])
        D = np.zeros((len(idx), m.nv))
        for k, i in enumerate(idx):
            mujoco.mj_differentiatePos(m, D[k], 1.0, modes[i]["prior"], frames[i])
        B = (s ** 2 * (1.0 - s) ** 2)[:, None] * np.stack([s ** j for j in range(LOOK_AHEAD_BASIS)], axis=1)
        coef, *_ = np.linalg.lstsq(B, D, rcond=None)
        fit = B @ coef
        for k, i in enumerate(idx):
            q = modes[i]["prior"].copy()
            mujoco.mj_integratePos(m, q, fit[k], 1.0)
            out[i] = q
    return out


LOOK_AHEAD_BASIS = 4


def zmp_shifts(solver: Solver, frames: list, modes: dict) -> dict:
    """How far the centre of mass of each transition frame of a pass should move so that the
    dynamic centre of pressure (zero-moment point of the body and its held loads, centre of
    mass minus its height over g times its horizontal acceleration, central differences) stays
    inside the support polygon by the balance margin plus the solver's buffer. A load
    accelerated by the arms pushes it toward the toes even when the centre of mass is well
    inside: a lifter leans against it, which the next pass does through the centre-of-mass
    path. (x, y) per frame, zero where nothing is needed."""
    p = solver.p
    fps = p.timing.fps
    com = []
    for i, q in enumerate(frames):
        solver.set_active(frame_active(p, i))
        com.append(solver.system_com(solver.kin.batch(q, perturb=False))[0])
    com = np.array(com)
    margin = th("balance", "com_margin_m") + settings.BALANCE_BUFFER_M
    out = {}
    for i in modes:
        if not 0 < i < len(frames) - 1:
            out[i] = np.zeros(2)
            continue
        a = (com[i + 1] - 2.0 * com[i] + com[i - 1]) * fps ** 2
        zmp = com[i, :2] - com[i, 2] * a[:2] / (9.81 + a[2])
        solver.set_active(frame_active(p, i))
        pts = solver.support_points(solver.kin.batch(frames[i], perturb=False))
        if len(pts) < 3:
            out[i] = np.zeros(2)
            continue
        poly = geometry.hull(pts[:, :2])
        d = signed_distance(zmp, poly)
        if d >= margin:
            out[i] = np.zeros(2)
            continue
        e = 1e-4
        n = np.array([signed_distance(zmp + [e, 0.0], poly) - signed_distance(zmp - [e, 0.0], poly),
                      signed_distance(zmp + [0.0, e], poly) - signed_distance(zmp - [0.0, e], poly)])
        out[i] = (margin - d) * n / max(float(np.linalg.norm(n)), 1e-12)
    return out, {i: float(com[i, 2]) for i in modes}


def com_shift(solver: Solver, modes: dict, need: dict, height: dict) -> dict:
    """The smooth shift S of the centre-of-mass path, per transition span, whose effect on the
    centre of pressure, S - (z / g) S'' (a shift is an acceleration too), gives each frame the
    move ``need`` asks for: least squares on the look-ahead basis s^2 (1 - s)^2 (1, s, s^2, s^3),
    zero with zero slope at both keyposes; frames that need nothing weigh a tenth, toward no
    shift."""
    fps = solver.p.timing.fps
    out = {}
    by_span = {}
    for i, md in modes.items():
        by_span.setdefault(id(md["span"]), (md["span"], []))[1].append(i)
    for span, idx in by_span.values():
        idx = sorted(idx)
        L = span.end - span.origin
        s = np.array([(i - span.origin) / L for i in idx])
        js = range(LOOK_AHEAD_BASIS)
        B = np.stack([s ** (2 + j) * (1.0 - s) ** 2 for j in js], axis=1)
        B2 = np.stack([(2 + j) * (1 + j) * s ** j - 2.0 * (3 + j) * (2 + j) * s ** (1 + j)
                       + (4 + j) * (3 + j) * s ** (2 + j) for j in js], axis=1) * (fps / L) ** 2
        z = np.array([height[i] for i in idx])[:, None]
        M = B - z / 9.81 * B2
        V = np.array([need[i] for i in idx])
        w = np.where(np.linalg.norm(V, axis=1) > 0.0, 1.0, 0.1)[:, None]
        if not np.any(V):
            for i in idx:
                out[i] = np.zeros(2)
            continue
        coef, *_ = np.linalg.lstsq(np.vstack([w * M, 1e-3 * np.eye(len(js))]),
                                   np.vstack([w * V, np.zeros((len(js), 2))]), rcond=None)
        for k, i in enumerate(idx):
            out[i] = (B @ coef)[k]
    return out


def solve_frames(solver: Solver, Q: dict, measured: dict):
    """Every transition frame, in two passes: the first re-solves each frame from the previous
    one toward the eased blend of its keyposes; the second does it again toward the blend plus
    the smooth look-ahead of the first pass's departures (look_ahead_priors). Holds and the last
    frame of each transition are the keyposes."""
    modes = frame_modes(solver, Q, measured)
    frame_targets = {i: [(row, t.unit, v, t.lo, t.hi) for row, t, v, hard in md["targets"] if hard]
                     for i, md in modes.items()}
    first = _pass(solver, Q, modes)
    priors = look_ahead_priors(solver, first, modes)
    # balance looked ahead over the phase: the centre-of-mass path of the second pass leans
    # against the dynamic centre of pressure the first pass would have put outside the feet
    shift = com_shift(solver, modes, *zmp_shifts(solver, first, modes))
    for i, md in modes.items():
        md["com"] = md["com"].copy()
        md["com"][:2] += shift[i]
    frames = _pass(solver, Q, modes, priors)
    return frames, frame_targets, {i: {"prior": p, "com": modes[i]["com"]} for i, p in priors.items()}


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
    "contact:yaw": "contact:<site>@<on>:yaw: a foot not turned out by params.toe_out on the keypose that placed it",
    "contact:on_pad": "contact:<site>@<on>:on_pad: a patch point beyond the pad's edge",
    "contact:on_top": "contact:<site>@prop.<bar>.shaft:on_top: a bar placed beside its bearing patch, not on it",
    "contact:axis": "contact:palm_center.<s>@prop.<bar>.shaft: the grip axis off the bar",
    "contact:grip:width": "contact:grip@prop.<bar>: the hands off the declared grip width",
    "contact:grip:centre": "contact:grip@prop.<bar>:centre: the bar off centre on the first keypose",
    "collision:props": "collision:prop.<p>.<part>|<segment>: a held prop into a body proxy",
    "collision:prop_floor": "collision:prop.<bar>|floor: the plates into the floor",
    "collision:floor": "collision:<floor|prop.<mat>>|<segment>: a proxy without a contact into the surface",
    "collision:bench": "collision:prop.<bench>|<segment>: a proxy without a contact on the bench into its pad",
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
    "loop:arms": "loop:arms.<dof>: on a transition frame, an arm of a closed loop (bar on the back) "
                 "off the blend of its keyposes by more than the targets gate's angle tolerance",
    "target": "target:<kp>.<name>: a hard keypose target on the frames of its keypose",
    "target:transition": "target:transition.<row>: a transition frame off the eased interpolation of a hard "
                         "value, or outside the envelope of bounds both keyposes declare",
    "prop.path": "prop.<bar>.path: the bar off its declared path",
}
# Families below P3, and what becomes of them: never a blocking item.
NOT_BLOCKING = {
    "technique": "P4 style: technique windows warn (design 7); the ROM gate judges them on every frame",
    "couplings": "P4 style: couplings shape what the contacts leave free; not a gate yet",
    "comfort": "P4 style: hinges kept out of the outer 10 % of their range when nothing needs them there",
    "target:weighted": "objective: a weighted P3 target; unmet, it is a weighted item that does not block",
    "prior": "objective: the posture prior is the solver's, not a requirement of the spec",
    "balance:com_path": "objective: on a transition frame the centre of mass follows its look-ahead path; the "
                        "support polygon (P2) and the dynamics gate judge the balance",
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
    anchored_at = sol.diagnostics.get("anchored_at", {})
    loop_modes = sol.diagnostics.get("frame_priors", {}) if len(solver.loop_dofs) else {}

    first_active = {}
    for kp in p.timing.keypose_order():
        for c in p.contacts:
            if c.active_in(kp):
                first_active.setdefault(c.site, kp)
        if solver.bar:
            first_active.setdefault(f"grip@prop.{solver.bar}", kp)

    def placing(key, i) -> bool:
        """Frame i is a frame of the keypose that placed (anchored) this contact: the one the
        solve recorded, else the first keypose the contact is active in."""
        return anchored_at.get(key, first_active.get(key)) in kf.get(i, ())

    bands = (tables.load("postures")["postures"].get(p.posture) or {}).get("bands", {})
    bal = p.balance or {}
    mat = next((pn for pn in p.static_poses if model.props[pn].kind == "mat"), None)
    bench = next((pn for pn in p.static_poses if model.props[pn].kind == "bench"), None)
    hi_band = th("contact", "support_height_max_m")
    frame_targets = sol.diagnostics.get("frame_targets", {})
    root_turn = geometry.turns(frames[:-1, 3:7], frames[1:, 3:7]) if n > 1 else np.zeros((0, 3))
    for i, q in enumerate(sol.frames):
        solver.set_active(frame_active(p, i))
        b = solver.kin.batch(q, perturb=False)
        meas = solver.measures(b)
        midfoot = bal.get("com_over") == "midfoot" and "tol_H" in bal and \
            {"sole.L", "sole.R"} <= {c.site for c in solver.active_supports()}
        floor_allowed = set(solver.allowed["floor"]) | (set(solver.allowed["mat"]) if mat else set())
        # P0 contacts: anchors, height band, flatness, the pad, and on the keypose that placed
        # them the params' placement and the patch direction (active contacts only)
        for c in solver.active_supports():
            key = f"contact:{c.site}@{c.on}"
            s = solver.surface_z(c)
            pts = np.stack([b.points(body, local)[0] for body, local in model.patch(c.site)])
            site = b.site_xpos[0, model.sites[c.site]]
            h = pts[:, 2] - s
            if c.lock == "none":
                if h.min() > hi_band:
                    add(key, "P0", "m", i, h.min() - hi_band)          # touching only: it must touch
            else:
                a = sol.anchors[c.site]
                dev = float(np.max(np.linalg.norm(pts - a, axis=-1))) if c.lock == "full" else \
                    float(np.linalg.norm(site - a))
                if dev > slip:
                    add(key, "P0", "m", i, dev - slip)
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
            if placing(c.site, i):
                pl = p.placement.get(c.site, {})
                off = max([abs(float(site[ax]) - pl[k]) for k, ax in (("x", 0), ("y", 1)) if k in pl] or [0.0])
                if off > slip:
                    add(key + ":placement", "P0", "m", i, off - slip)
                d = solver._direction(c.site, pts[None]) if c.lock == "full" else None
                if d is not None and "yaw" in pl:
                    turned = float(np.degrees(np.arcsin(np.clip(d[0, 0], -1.0, 1.0))))
                    if abs(turned - pl["yaw"]) > ang_tol:
                        add(key + ":yaw", "P0", "deg", i, abs(turned - pl["yaw"]) - ang_tol)
                if d is not None:
                    ang = _orient_angle(d[0])
                    if ang > settings.ORIENT_TOLERANCE_DEG + ORIENT_AUDIT_TOLERANCE_DEG:
                        add(key + ":orient", "P0", "deg", i, ang - settings.ORIENT_TOLERANCE_DEG)
        for c in solver.active_bearing():
            # bar on the upper back: the closest patch point within the band of the shaft's
            # surface, every patch point within the slip of its anchor in the bar's frame, and on
            # the keypose that placed it, the bar on top of the patch
            key = f"contact:{c.site}@{c.on}"
            pts_b, dist, loc = solver._bearing_points(b, c)
            if placing(c.site, i):
                top = solver._upper_edge(c)
                seg = model.patch(c.site, bearing=True)[0][0]
                up = b.xmat[0, seg].reshape(3, 3)[:, 2]
                lift = float((solver.grip_frame(b)[0][0] - pts_b[0, top].mean(axis=0)) @ up)
                r = model.props[solver.bar].data["geoms"][0][3] + settings.BEARING_CLEARANCE_M
                need = np.cos(np.radians(settings.BEARING_TILT_DEG + ORIENT_AUDIT_TOLERANCE_DEG)) * r
                if lift < need:
                    add(key + ":on_top", "P0", "m", i, need - lift)
            dmin = float(dist[0].min())
            if dmin < lo_band or dmin > hi_band:
                add(key, "P0", "m", i, lo_band - dmin if dmin < lo_band else dmin - hi_band)
            dev = float(np.max(np.linalg.norm(loc[0] - sol.anchors[c.site], axis=-1)))
            if dev > slip:
                add(key, "P0", "m", i, dev - slip)
        if solver.bar and any(c.prop == solver.bar for c in solver.active_grips()):
            c, ax, wdt = solver.grip_frame(b)
            if p.grip_half_width_m is not None and abs(wdt[0] - 2 * p.grip_half_width_m) > 2 * slip:
                add(f"contact:grip@prop.{solver.bar}", "P0", "m", i, abs(wdt[0] - 2 * p.grip_half_width_m) - 2 * slip)
            if placing(f"grip@prop.{solver.bar}", i) and abs(float(c[0, 0])) > slip:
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
        if bench:
            depth = solver.bench_depths(P1, P2)[0]
            for k, (_, seg) in enumerate(solver.geoms):
                if seg not in solver.allowed["bench"] and depth[k] - overlap > 0:
                    add(f"collision:prop.{bench}|{seg}", "P0", "m", i, float(depth[k] - overlap))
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
        mode_i = loop_modes.get(i)
        if mode_i is not None:
            for k, qa in zip(solver.loop_q, solver.loop_q):
                dv = abs(float(np.degrees(q[qa] - mode_i["prior"][qa])))
                if dv > ang_tol:
                    nm = next(n for n in names if model.qadr[n] == qa)
                    add(f"loop:arms.{nm}", "P3", "deg", i, dv - ang_tol)
        for dof, bd in sorted(bands.items()):
            for nm in ([f"{dof}.{s}" for s in SIDES] if f"{dof}.L" in model.dadr else [dof]):
                v = float(np.degrees(q[model.qadr[nm]]))
                ex = max(bd["min"] - v, v - bd["max"])
                if ex > ang_tol:
                    add(f"posture:{p.posture}.{nm}", "P3", "deg", i, ex - ang_tol)
        for row, unit, val, lo, hi in frame_targets.get(i, ()):
            v = float(solver.target_values(b, meas, row)[0][1][0])
            tol = solver.target_tolerance(row, Target(row, unit, v=val))
            dev = abs(v - val) if val is not None else max(0.0 if lo is None else lo - v, 0.0 if hi is None else v - hi)
            if dev > tol:
                add(f"target:transition.{row}", "P3", unit, i, dev - tol)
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
    contacts = [Contact(c.site, c.on, c.lock, problem.active_frames(c)) for c in problem.contacts]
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
