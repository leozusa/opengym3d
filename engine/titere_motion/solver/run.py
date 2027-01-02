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

from titere_motion import grip as grip_mod
from titere_motion import measures as measures_mod
from titere_motion import skeleton, tables
from titere_motion.gates.balance import signed_distance
from titere_motion.gates import free_limbs
from titere_motion.gates import targets as targets_gate
from titere_motion.gates.common import runs, th
from titere_motion.model import bar_places, supports
from titere_motion.motion import compose
from titere_motion.motion.format import CompiledMotion, Contact, Phase
from titere_motion.solver import (arm_rest_seeds, bar_body_seeds, bar_head_path, bar_seeds, equipment_seeds, geometry, hqp,
                                  mixed_grip, poses, settings, sides, support_seeds, weight_transfer)
from titere_motion.solver.equipment_rows import turned_on_purpose
from titere_motion.solver.problem import ARM_MEASURES as ARM_PREFIXES, Problem, Target
from titere_motion.solver.timing import ease as timing_ease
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


# an arm hanging with the bar in an underhand grip, from SEED_JOINTS grip_barbell: the hand half a turn about the
# arm, most of it by the forearm and the rest by the shoulder
UNDERHAND = {"gh_axial_rot": -110.0, "forearm_pro": -70.0}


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
    """The posture's seed, its arms on the bar where the posture has none that reach it (bar_seeds)."""
    targets = solver.p.keyposes.get(solver.p.timing.keypose_order()[0], {})
    q = _posture_seed(solver)
    if solver.p.posture in (None, "standing") and bar_seeds.place(solver) is not None:
        return q                         # _standing_seed fitted them before it leaned the body over its feet
    fitted = bar_seeds.with_arms(solver, targets, q, centre=bar_head_path.centre(solver, solver.p.timing.keypose_order()[0], targets, q))
    if fitted is not q and solver.p.posture in (None, "standing"):
        # the arms moved the bar: the body leaned over its feet again
        return _lean_over_midfoot(solver, {n: float(np.degrees(fitted[solver.model.qadr[n]])) for n in solver.model.dof_names})
    return fitted


def _posture_seed(solver: Solver) -> np.ndarray:
    p, model = solver.p, solver.model
    j = compose.zero_joints()
    first = p.timing.keypose_order()[0]
    targets = p.keyposes.get(first, {})
    own = arm_rest_seeds.seed(solver, first, targets)
    if own is not None:
        return own
    if p.posture == "prone_plank":
        t = targets.get("body_incl")
        return _plank_seed(solver, t.v if t is not None and t.v is not None else 15.0)
    if p.posture in ("supine", "supine_bench"):
        return equipment_seeds.with_arms(solver, targets, support_seeds.tilted(solver, _supine_seed(solver, targets)))
    if p.posture == "seated":
        return equipment_seeds.with_arms(solver, targets, _seated_seed(solver, targets))
    own = equipment_seeds.seed(solver, targets)
    if own is not None:
        return own
    if solver.bar and not solver.bearing and not _rack(targets) and _value(targets, "trunk_incl", 0.0) < 15.0:
        # a barbell hanging from straight arms in front of an upright body
        j.update(SEED_JOINTS["grip_barbell"])
        pos, quat = model.anth.landmarks["midh"], np.array([1.0, 0.0, 0.0, 0.0])
        # the preset holds the bar overhand; an underhand arm is turned about the same place of it. Left to the
        # solver, it stayed on the overhand side: the bar's axis lies across the palm either way
        for s, kind in grip_mod.types(p.params).items():
            if kind == "supinated":
                j.update({f"{k}.{s}": v for k, v in UNDERHAND.items()})
        return model.qpos(model.anth.landmarks["midh"], np.array([1.0, 0.0, 0.0, 0.0]), j)
    if not solver.bar and not solver.dumbbells:
        return model.qpos(model.anth.landmarks["midh"], np.array([1.0, 0.0, 0.0, 0.0]), j)
    return equipment_seeds.on_the_rail(solver, _standing_seed(solver, targets))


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
    if bar_seeds.place(solver) is not None:
        j.update(bar_seeds.arms_of(solver, bar_seeds.with_arms(solver, targets, q)))
        return _lean_over_midfoot(solver, j)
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
        dp = solver.p.dumbbell_path or {}
        first = solver.p.timing.keypose_order()[0]
        if dp and first == dp["rack"]:
            # dumbbells where the press path starts (each from its own shoulder joint, world axes)
            palms = {s: sh[s] + np.array([sg * dp.get("rack_lateral_of_shoulder_m", 0.04 * H),
                                          -dp.get("rack_forward_m", 0.03 * H), dp.get("rack_above_shoulder_m", 0.03 * H)])
                     for s, sg in (("L", 1.0), ("R", -1.0))}
        elif solver.bar:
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
    j.update(_fit_arms(solver, j, pos, quat, palms["L"], targets))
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
        y = solver.grip_frame(b)[0][0, 1] if over_bar else solver.balance_com(b)[0, 1]
        return abs(float(y - mid[1] + (solver.bar_ahead() if over_bar else 0.0)))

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


# arm measures a seed's arm fit keeps within their limits, and the first keypose's hard targets on
ARM_MEASURES = ("shoulder_rot", "shoulder_plane", "shoulder_flex", "shoulder_abd", "elbow_flex", "forearm_pro",
                "wrist_flex", "wrist_ext", "wrist_ulnar_dev", "scap_retract", "scap_elev", "forearm_incl")


def _fit_arms(solver: Solver, joints: dict, pos, quat, palm_target, targets: dict | None = None) -> dict:
    """The arms of ``_fit_arm``. With ``solver.held_arms`` (the arms of the keypose before, kept for an
    underhand grip) near those and from nowhere else: an arm has two ways to lay its palm across the bar and
    must not change from one to the other in mid lift."""
    kind = grip_mod.types(solver.p.params)["L"]
    before = getattr(solver, "held_arms", None)
    if before is not None:
        joints = {**joints, **{f"{k}.{s}": before[f"{k}.{s}"] for k in ARM_DOFS for s in SIDES}}
    return _fit_arm(solver, joints, pos, quat, palm_target, targets, kind, near=before is not None)


def _fit_arm(solver: Solver, joints: dict, pos, quat, palm_target, targets: dict | None, kind: str | None,
             near: bool = False) -> dict:
    """Both arms (mirrored) by least squares: the left palm centre at ``palm_target`` and its grip
    axis (the knuckle line) across the body, along X, as a barbell or a pronated dumbbell grip
    needs; shoulder girdle, shoulder, elbow, forearm and wrist, with a 2:1 scapulohumeral share
    of upward rotation; every anatomical limit of the arm and the girdle kept (a degree beyond
    one weighs like 5 cm off the target). Started from the given joints and from fixed arm
    postures (ARM_STARTS); the best fit wins, ties to the earliest start, so the seed is
    deterministic. With ``targets`` (the first keypose's, a standing seed) its hard targets on the
    left arm's measures (bounds, values without a weight below 1) weigh like the limits: a seed
    that only holds the load where it starts left a forearm 25 deg from the vertical its keypose
    bounds, and the keypose leaned the trunk back 9 deg to keep the arms near their seed."""
    from scipy.optimize import least_squares

    model = solver.model
    lo = np.array([model.range_deg[f"{k}.L"][0] for k in ARM_DOFS]) + 1.0
    hi = np.array([model.range_deg[f"{k}.L"][1] for k in ARM_DOFS]) - 1.0
    x0 = np.clip(np.array([joints.get(f"{k}.L", 0.0) for k in ARM_DOFS], float), lo, hi)
    target = np.asarray(palm_target, float)
    arm_measures = [(nm, a, b_) for nm, a, b_ in solver.limits
                    if nm.endswith(".L") and nm.split(".")[0] in ARM_MEASURES]
    hard = []
    for name, t in sorted((targets or {}).items()):
        base = skeleton.measure_of(name)
        if base not in ARM_MEASURES or not t.hard or name.endswith(".R"):
            continue
        t_lo = t.v if t.v is not None else t.lo
        t_hi = t.v if t.v is not None else t.hi
        hard.append((f"{base}.L", -np.inf if t_lo is None else t_lo, np.inf if t_hi is None else t_hi))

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
    g_win = cpl["pronation_by_grip"]["grips"].get(kind)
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
            v, a = float(meas[nm][0]), float(np.squeeze(solver.limit_low(nm, a, meas)))
            lim.append(0.0 if np.isnan(v) else 0.05 * (max(0.0, v - b_ + 1.0) + max(0.0, a + 1.0 - v)))
        for nm, a, b_ in hard:
            v = float(meas[nm][0])
            lim.append(0.0 if np.isnan(v) else 0.05 * (max(0.0, v - b_) + max(0.0, a - v)))
        for nm, a, b_ in windows:
            v = float(meas[f"{nm}.L"][0])
            lim.append(0.0 if np.isnan(v) else 0.005 * (max(0.0, v - b_) + max(0.0, a - v)))
        return np.concatenate([pc - target, 0.3 * np.cross(g, [1.0, 0.0, 0.0]), lim, 1e-4 * (x - x0)])

    best = None
    for x_start in [x0] + ([] if near else [np.clip(np.array(st), lo, hi) for st in ARM_STARTS]):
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
    lying = [c for c in solver.supports if c.site.split(".")[0] in ("upper_back", "mid_back", "sacrum")]
    pts = np.array([model.world(d, bd, x) for c in lying for bd, x in model.patch(c.site)])
    surf = max([solver.surface_z(c) for c in lying] + [0.0])
    shift = np.array([0.0, 0.0, surf - (pts[:, 2].min() if len(pts) else 0.0)])
    if "sacrum" in p.placement and "y" in p.placement["sacrum"]:
        shift[1] = p.placement["sacrum"]["y"] - d.site_xpos[model.sites["sacrum"]][1]
    elif "mid_back" in p.placement and "y" in p.placement["mid_back"]:
        shift[1] = p.placement["mid_back"]["y"] - d.site_xpos[model.sites["mid_back"]][1]
    else:
        head = d.xpos[model.segments["head"]][1] + 0.12 * solver.H
        heel = min(d.site_xpos[model.sites[f"heel_med.{s}"]][1] for s in SIDES)
        shift[1] = -0.5 * (head + heel)
    q[0:3] += shift
    return q


# where a seated seed holds dumbbells at the shoulders (the first keypose bends the elbows 60 deg or
# more): the upper arm abducted SEAT_RACK_ABD_DEG in a plane SEAT_RACK_PLANE_DEG forward of the
# frontal plane (the plane of the scapula), the forearm vertical above the elbow
SEAT_RACK_ABD_DEG = 80.0
SEAT_RACK_PLANE_DEG = 20.0


def _seated_seed(solver: Solver, targets: dict) -> np.ndarray:
    """Sitting (posture seated): the sitting bones (ischia) on a static pad (an adjustable bench's
    seat), the upper back flat on another (its backrest) when the spec puts it there, feet flat on
    the floor in front. A least-squares fit of the root's fore-aft place, height and pitch, the
    lumbar and thoracic spine (sharing the trunk's recline equally, the pelvis kept level where the
    rest allows), the hips and the ankles, with the knees at the first keypose's value (90 deg
    without one); then, with dumbbells at the shoulders (the first keypose bends the elbows 60 deg or
    more), the arms fitted (_fit_arms, with the first keypose's hard arm targets) to hold the
    dumbbells beside the head over vertical forearms (or where a press path's rack offsets put
    them). Deterministic: one fit from a fixed start."""
    from scipy.optimize import least_squares

    p, model = solver.p, solver.model
    seat = next((c for c in solver.supports if c.site == "ischia" and c.on != "floor"), None)
    back = next((c for c in solver.supports if c.site == "upper_back" and c.on != "floor"), None)
    if seat is None:
        raise ValueError("posture seated: the solver seats the body by its sitting bones (contact ischia on a "
                         "support pad); none is declared")
    knee = _value(targets, "knee_flex", 90.0)
    trunk = _value(targets, "trunk_incl", 0.0)
    soles = [c for c in solver.supports if c.site.startswith("sole.") and c.on == "floor"]

    def joints(x):
        _, _, _, lum, tho, hip, ank = (float(v) for v in x)
        return {**compose.zero_joints(), **both(hip_flex=hip, knee_flex=knee, ankle_dorsi=ank),
                "lumbar_flex": lum, "thoracic_flex": tho}

    def pose(x):
        return model.qpos(np.array([0.0, float(x[0]), float(x[1])]),
                          compose.axis_angle_quat((1.0, 0.0, 0.0), float(x[2])), joints(x))

    def heights(c, d):
        pts = np.array([model.world(d, bd, lp) for bd, lp in model.patch(c.site)])
        return solver.support_heights(c, pts)

    def residual(x):
        d = model.forward(pose(x))
        out = [heights(seat, d)]
        if back is not None:
            out.append(heights(back, d))
        else:
            thor = d.xmat[model.segments["thorax"]].reshape(3, 3)[:, 2]
            out.append([0.3 * (np.degrees(np.arctan2(-thor[1], thor[2])) - trunk) * np.pi / 180.0])
        for c in soles[:1]:
            out.append(heights(c, d))
        out.append([0.05 * np.radians(x[3] - x[4]), 0.02 * np.radians(x[2])])
        return np.concatenate([np.atleast_1d(np.asarray(o, float)) for o in out])

    h = solver.support_frame(seat)[1][2]
    y0 = float(solver.p.static_poses[seat.prop][0][1])           # wherever the seat stands
    lo = [y0 - 1.0, h, -30.0, -10.0, -15.0, 40.0, -30.0]
    hi = [y0 + 1.0, h + 0.3, 30.0, 20.0, 20.0, 115.0, 30.0]
    x0 = [0.0, h + 0.045 * solver.H, 0.0, 0.0, 0.0, 90.0, 0.0]
    x0[0] = float(solver.support_frame(seat)[1][1])
    x = np.round(least_squares(residual, x0, bounds=(lo, hi), max_nfev=400).x, 6)
    j = joints(x)
    pos = np.array([0.0, float(x[0]), float(x[1])])
    quat = compose.axis_angle_quat((1.0, 0.0, 0.0), float(x[2]))
    if solver.dumbbells and _rack(targets):
        d = model.forward(model.qpos(pos, quat, j))
        sh = d.xpos[model.segments["humerus.L"]].copy()
        el = d.xpos[model.segments["ulna.L"]].copy()
        upper = float(np.linalg.norm(el - sh))
        fore = float(np.linalg.norm(d.site_xpos[model.sites["palm_center.L"]] - el))
        dp = p.dumbbell_path or {}
        if dp and p.timing.keypose_order()[0] == dp["rack"] and \
                any(k.startswith("rack_") for k in dp):
            H = solver.H
            palm = sh + np.array([dp.get("rack_lateral_of_shoulder_m", 0.04 * H), -dp.get("rack_forward_m", 0.03 * H),
                                  dp.get("rack_above_shoulder_m", 0.03 * H)])
        else:
            a, pl = np.radians(SEAT_RACK_ABD_DEG), np.radians(SEAT_RACK_PLANE_DEG)
            elbow = sh + upper * np.array([np.sin(a) * np.cos(pl), -np.sin(a) * np.sin(pl), -np.cos(a)])
            palm = elbow + fore * np.array([0.0, 0.0, 1.0])
        j.update(both(gh_plane_of_elevation=60.0, gh_elevation=50.0, scap_upward_rot=20.0, gh_axial_rot=-40.0,
                      elbow_flex=100.0, forearm_pro=70.0))
        j.update(_fit_arms(solver, j, pos, quat, palm, targets))
    return model.qpos(pos, quat, j)


def _bar_height_target(solver: Solver, targets: dict):
    """The hard height (m) a keypose sets for a barbell held in the hands only, or None."""
    if not solver.bar or solver.bearing or bar_head_path.applies(solver):
        return None
    t = targets.get(f"prop.{solver.bar}.z")
    if t is None or not t.hard or t.v is None:
        return None
    return float(t.v)


# sagittal joints of the floor-pull seed fit (sided ones mirrored)
HINGE_DOFS = ("ankle_dorsi", "knee_flex", "hip_flex", "lumbar_flex", "thoracic_flex", "scap_elevation",
              "scap_abduction", "gh_elevation", "gh_plane_of_elevation")
# fixed starts of the fit (HINGE_DOFS order): from a stiff-legged hinge to a squat
HINGE_STARTS = ((6.0, 62.0, 112.0, 12.0, 0.0, -5.0, 20.0, 55.0, 70.0),
                (10.0, 75.0, 110.0, 12.0, 8.0, -5.0, 20.0, 55.0, 75.0),
                (12.0, 90.0, 108.0, 12.0, 15.0, -5.0, 15.0, 55.0, 80.0))
# the fit keeps every anatomical limit, keypose bound and posture band this far inside (deg)
HINGE_MARGIN_DEG = 1.0
# and the hips this far from their flexion end stop where the rest of the fit allows it (deg)
HINGE_HIP_RESERVE_DEG = 4.0
# the bar's shaft this far clear of every leg proxy (m), beyond the solver's penetration margin
HINGE_LEG_CLEARANCE_M = 0.0
# how strongly the fit brings the shins up to the bar (residual weight per m of gap)
HINGE_SHIN_PULL = 1.0


def _hinge_seed(solver: Solver, targets: dict, z_bar: float, clearance: float = HINGE_LEG_CLEARANCE_M) -> np.ndarray:
    """Seed of a keypose that lowers a barbell held in the hands to a declared height (a floor
    pull): a least-squares fit of the sagittal joints (ankle, knee, hip, lumbar and thoracic
    spine, shoulder girdle, shoulder) with the feet flat on their anchors, so that

      * the palms hold the bar at that height and the grip width, over the midfoot, in front of
        the shins and knees and clear of every leg proxy;
      * every anatomical limit, every bound of the keypose's targets and the posture's bands
        hold with HINGE_MARGIN_DEG to spare, the hips HINGE_HIP_RESERVE_DEG from their flexion
        end stop where the rest allows, the elbows straight;
      * the centre of mass of the body and the bar stays within the spec's tolerance of the
        midfoot (80 % of it);
      * the keypose's weighted targets pull weakly.

    then the arms refitted (_fit_arms) to the bar's place. From the standing keypose, per-keypose
    IK reached a corner of its constraints instead: a deep squat with the hips at their end stop,
    the shins and the lumbar spine past their bounds and the bar 7 cm ahead of the midfoot.
    Deterministic: fixed starts, the best fit wins, ties to the earliest."""
    from scipy.optimize import least_squares

    own = bar_body_seeds.pull(solver, targets, z_bar, clearance)
    if own is not None:                                 # a wide stance, or the bar behind the legs
        return own
    p, model = solver.p, solver.model
    hw = p.grip_half_width_m or 1.35 * abs(float(model.anth.landmarks["sjc"][0]))
    base = {**compose.zero_joints(), **SEED_JOINTS["grip_barbell"]}
    names = [f"{k}.L" if f"{k}.L" in model.range_deg else k for k in HINGE_DOFS]
    lo = np.array([model.range_deg[n][0] for n in names]) + HINGE_MARGIN_DEG
    hi = np.array([model.range_deg[n][1] for n in names]) - HINGE_MARGIN_DEG
    hip_end = model.range_deg["hip_flex.L"][1]
    bands = (tables.load("postures")["postures"].get(p.posture) or {}).get("bands", {})
    bounds = [(name, t.lo, t.hi) for name, t in targets.items()
              if not name.startswith("prop.") and (t.lo is not None or t.hi is not None)]
    weighted = [(n, t) for n, t in targets.items() if not t.hard and t.v is not None and not n.startswith("prop.")]
    leg = [k for k, (_, seg) in enumerate(solver.geoms) if seg.split(".")[0] in ("femur", "tibia")]
    r_bar = model.props[solver.bar].data["geoms"][0][3]
    bal = p.balance or {}
    tol_com = float(bal["tol_H"]) * solver.H if bal.get("com_over") == "midfoot" and "tol_H" in bal else None
    soles = [s for s in SIDES if f"sole.{s}" in solver.anchors]

    def joints(x):
        j = dict(base)
        for k, n, v in zip(HINGE_DOFS, names, x):
            j.update(both(**{k: float(v)}) if n.endswith(".L") else {k: float(v)})
        j.update(both(scap_upward_rot=float(x[HINGE_DOFS.index("gh_elevation")]) / 3.0))
        return j

    def pose(j):
        pos, quat = compose.feet_anchor(model, j)
        q = model.qpos(pos, quat, j)
        if soles:
            # the feet on their anchors (the keypose that placed them)
            b = solver.kin.batch(q, perturb=False)
            now = np.concatenate([np.stack([b.points(bd, lc)[0] for bd, lc in model.patch(f"sole.{s}")])
                                  for s in soles])
            q[0:3] += np.concatenate([solver.anchors[f"sole.{s}"] for s in soles]).mean(axis=0) - now.mean(axis=0)
        return q

    def midfoot(b):
        return 0.5 * sum(b.site_xpos[0, model.sites[f"midfoot.{s}"]] for s in SIDES)

    def residual(x):
        j = joints(x)
        b = solver.kin.batch(pose(j), perturb=False)
        meas = solver.measures(b)
        mid = midfoot(b)
        pc = b.site_xpos[0, model.sites["palm_center.L"]]
        out = [10.0 * (pc - np.array([hw, mid[1] - solver.bar_ahead(), z_bar]))]
        pen = []
        for nm, a, b_ in solver.limits:
            if nm.endswith(".R"):
                continue
            v, a = float(meas[nm][0]), float(np.squeeze(solver.limit_low(nm, a, meas)))
            # undefined at the pose (a plane of elevation with the arm down): not judged
            pen += [0.0, 0.0] if np.isnan(v) else [a + HINGE_MARGIN_DEG - v, v - b_ + HINGE_MARGIN_DEG]
        for name, a, b_ in bounds:
            for _, v in solver.target_values(b, meas, name)[:1]:
                v = float(v[0])
                if a is not None:
                    pen.append(a + HINGE_MARGIN_DEG - v)
                if b_ is not None:
                    pen.append(v - b_ + HINGE_MARGIN_DEG)
        for dof, bd in bands.items():
            v = float(j.get(dof, j.get(f"{dof}.L", 0.0)))
            pen += [bd["min"] + HINGE_MARGIN_DEG - v, v - bd["max"] + HINGE_MARGIN_DEG]
        out.append(0.05 * np.maximum(0.0, pen))
        # the shaft clear of every leg proxy and ahead of each shin's axis at its height
        P1, P2 = geometry.capsule_ends(b.geom_xpos[:, solver.geom_ids], b.geom_xmat[:, solver.geom_ids],
                                       solver.geom_half)
        a0, a1 = np.array([[-hw, pc[1], pc[2]]]), np.array([[hw, pc[1], pc[2]]])
        clear, gaps = [], []
        for k in leg:
            d = float(geometry.seg_dist(a0, a1, P1[0, k][None], P2[0, k][None])[0]) - r_bar - solver.geom_r[k]
            clear.append(settings.PENETRATION_MARGIN_M + clearance - d)
            gaps.append(d)
        for s in SIDES:
            kn, an = b.xpos[0, model.segments[f"tibia.{s}"]], b.xpos[0, model.segments[f"talus.{s}"]]
            u = (pc[2] - an[2]) / (kn[2] - an[2])
            clear.append(pc[1] - (an[1] + u * (kn[1] - an[1])))
        out.append(10.0 * np.maximum(0.0, clear))
        if tol_com is not None:
            com = solver.system_com(b)[0]
            out.append([10.0 * max(0.0, float(np.linalg.norm(com[:2] - mid[:2])) - 0.8 * tol_com)])
        # the shins brought up to the bar (a floor pull starts with the bar against the shins)
        weak = [HINGE_SHIN_PULL * (min(gaps) - settings.PENETRATION_MARGIN_M - clearance),
                0.01 * max(0.0, float(meas["hip_flex.L"][0]) - (hip_end - HINGE_HIP_RESERVE_DEG)),
                0.005 * float(meas["elbow_flex.L"][0])]
        for n, t in weighted:
            v = float(solver.target_values(b, meas, n)[0][1][0])
            weak.append(0.0 if np.isnan(v) else 0.002 * np.sqrt(float(t.w)) * (1.0 if t.unit == "deg" else 100.0) * (v - t.v))
        out.append(weak)
        return np.concatenate([np.ravel(o) for o in out])

    best = None
    for start in HINGE_STARTS:
        fit = least_squares(residual, np.clip(np.array(start), lo, hi), bounds=(lo, hi), max_nfev=300)
        if best is None or fit.cost < best.cost - 1e-12:
            best = fit
    j = joints(np.round(best.x, 6))
    q = pose(j)
    mid = midfoot(solver.kin.batch(q, perturb=False))
    j.update(_fit_arms(solver, j, q[0:3].copy(), q[3:7].copy(), np.array([hw, mid[1] - solver.bar_ahead(), z_bar])))
    return pose(j)


SQUAT_DOFS = ("ankle_dorsi", "knee_flex", "hip_flex", "hip_add", "hip_rot", "lumbar_flex", "thoracic_flex")
# fixed starts of the squat fit (SQUAT_DOFS order): parallel with an upright and with a leaning trunk
SQUAT_STARTS = ((30.0, 110.0, 95.0, -10.0, 0.0, 5.0, 0.0),
                (25.0, 105.0, 110.0, -15.0, 0.0, 5.0, 0.0))
# a keypose that bends the knees at least this much more than the one before gets a squat seed (deg)
SQUAT_KNEE_STEP_DEG = 40.0


def _squat_seed(solver: Solver, targets: dict, q0: np.ndarray) -> np.ndarray:
    """Seed of the bottom of a squat with a bar borne on the back, or with equipment held in the hands
    (then without the bar's row over the midfoot): a least-squares fit of the legs
    (mirrored) and the lumbar and thoracic spine from the keypose before it (``q0``, whose arms and
    shoulder girdle it keeps, so the bar stays on the back), with both soles on their anchors, the bar
    over the midfoot, the centre of mass within the balance tolerance, every anatomical limit, posture
    band and bound of the keypose kept with HINGE_MARGIN_DEG to spare, and the keypose's weighted
    targets pulling weakly. Solved from the standing pose alone the bottom stopped at 92 deg of knee
    flexion against a 110 deg target, the knees at their outward limit and the spine at the top of its
    band. Deterministic: fixed starts, the best fit wins, ties to the earliest."""
    from scipy.optimize import least_squares

    p, model = solver.p, solver.model
    base = {n: float(np.degrees(q0[model.qadr[n]])) for n in model.dof_names}
    names = [f"{k}.L" if f"{k}.L" in model.range_deg else k for k in SQUAT_DOFS]
    lo = np.array([model.range_deg[n][0] for n in names]) + HINGE_MARGIN_DEG
    hi = np.array([model.range_deg[n][1] for n in names]) - HINGE_MARGIN_DEG
    bands = (tables.load("postures")["postures"].get(p.posture) or {}).get("bands", {})
    bounds = [(name, t.lo, t.hi) for name, t in targets.items()
              if not name.startswith("prop.") and (t.lo is not None or t.hi is not None)]
    valued = [(n, t) for n, t in targets.items() if t.v is not None and not n.startswith("prop.")]
    bal = p.balance or {}
    tol_com = float(bal["tol_H"]) * solver.H if bal.get("com_over") == "midfoot" and "tol_H" in bal else None
    legs = {f"{k}.{s}" for k in ("hip_flex", "hip_add", "hip_rot", "knee_flex", "ankle_dorsi") for s in SIDES}
    soles = [s for s in SIDES if f"sole.{s}" in solver.anchors]

    def pose(x):
        j = dict(base)
        for k, n, v in zip(SQUAT_DOFS, names, x):
            j.update(both(**{k: float(v)}) if n.endswith(".L") else {k: float(v)})
        pos, quat = compose.feet_anchor(model, j)
        q = model.qpos(pos, quat, j)
        now, want = sole_points(solver.kin.batch(q, perturb=False))
        q[0:3] += want.mean(axis=0) - now.mean(axis=0)
        return q, j

    def sole_points(b):
        now = np.concatenate([np.stack([b.points(bd, lc)[0] for bd, lc in model.patch(f"sole.{s}")]) for s in soles])
        return now, np.concatenate([solver.anchors[f"sole.{s}"] for s in soles])

    def residual(x):
        q, j = pose(x)
        b = solver.kin.batch(q, perturb=False)
        meas = solver.measures(b)
        mid = 0.5 * sum(b.site_xpos[0, model.sites[f"midfoot.{s}"]] for s in SIDES)
        now, want = sole_points(b)
        out = [10.0 * (now - want), [10.0 * (solver.grip_frame(b)[0][0, 1] - mid[1] + solver.bar_ahead())
                                      if solver.bearing else 0.0]]
        pen = []
        for nm, a, b_ in solver.limits:
            if nm.endswith(".R"):
                continue
            v, a = float(meas[nm][0]), float(np.squeeze(solver.limit_low(nm, a, meas)))
            pen += [0.0, 0.0] if np.isnan(v) else [a + HINGE_MARGIN_DEG - v, v - b_ + HINGE_MARGIN_DEG]
        for name, a, b_ in bounds:
            for _, v in solver.target_values(b, meas, name)[:1]:
                v = float(v[0])          # undefined at the pose (knee valgus, deep): not judged
                pen.append(0.0 if a is None or np.isnan(v) else a + HINGE_MARGIN_DEG - v)
                pen.append(0.0 if b_ is None or np.isnan(v) else v - b_ + HINGE_MARGIN_DEG)
        for dof, bd in bands.items():
            if f"{dof}.L" in legs:
                continue
            v = float(j.get(dof, j.get(f"{dof}.L", 0.0)))
            pen += [bd["min"] + HINGE_MARGIN_DEG - v, v - bd["max"] + HINGE_MARGIN_DEG]
        out.append(0.05 * np.maximum(0.0, pen))
        if tol_com is not None:
            com = solver.system_com(b)[0]
            out.append([10.0 * max(0.0, float(np.linalg.norm(com[:2] - mid[:2])) - 0.8 * tol_com)])
        weak = [0.002 * j["lumbar_flex"], 0.002 * j["thoracic_flex"], 0.002 * j["hip_rot.L"]]
        for n, t in valued:
            v = float(solver.target_values(b, meas, n)[0][1][0])
            weak.append(0.0 if np.isnan(v) else 0.01 * np.sqrt(float(t.w if t.w is not None else 1.0)) * (1.0 if t.unit == "deg" else 100.0) * (v - t.v))
        out.append(weak)
        return np.concatenate([np.ravel(o) for o in out])

    best = None
    for start in SQUAT_STARTS:
        fit = least_squares(residual, np.clip(np.array(start), lo, hi), bounds=(lo, hi), max_nfev=200)
        if best is None or fit.cost < best.cost - 1e-12:
            best = fit
    return pose(np.round(best.x, 6))[0]


def _deep_squat(solver: Solver, targets: dict, q: np.ndarray) -> bool:
    """Whether a keypose is the bottom of a squat with the bar on the back (or equipment with a frame of its
    own in the hands, both feet planted), reached from pose ``q``."""
    t = targets.get("knee_flex")
    held = equipment_seeds.applies(solver) and {"sole.L", "sole.R"} <= set(solver.anchors)
    if not (solver.bearing or held or bar_body_seeds.overhead(solver, q)) or t is None or not solver.anchors:
        return False
    now = float(np.degrees(q[solver.model.qadr["knee_flex.L"]]))
    return _value(targets, "knee_flex", 0.0) - now >= SQUAT_KNEE_STEP_DEG


def _bench_bottom_seed(solver: Solver, q: np.ndarray, targets: dict | None = None) -> np.ndarray:
    """Seed of the bottom of a bench J: the pose before it with both arms refitted (_fit_arms: every
    anatomical limit kept, the grip's pronation window and a near-neutral wrist) so that the bar
    rests on the chest proxy level with the xiphoid, at the grip width. Solved from the top keypose
    alone, the bottom reached the chest only with the shoulders shrugged to their elevation limit."""
    from titere_motion import measures as measures_mod

    model = solver.model
    d = model.forward(q)
    caps = measures_mod.chest_capsules(model)
    body = caps[0][0]
    rb = model.props[solver.bar].data["geoms"][0][3]
    R = d.xmat[body].reshape(3, 3)
    # on the chest capsule's surface at the xiphoid's level (thorax z = 0), its anterior side (-y);
    # with bottom_toward_feet_of_shoulder, at that distance toward the feet of the shoulder joints
    # (lying on the bench the thorax axis is the body's long axis). With several chest capsules
    # (a calibrated model), the most anterior surface among those reaching that level.
    z = 0.0
    off = (solver.p.bar_path or {}).get("bottom_toward_feet_of_shoulder_m")
    if off is not None:
        sh = 0.5 * (d.xpos[model.segments["humerus.L"]] + d.xpos[model.segments["humerus.R"]])
        z = float((R.T @ (sh - d.xpos[body]))[2]) - off
    ys = [float(a[1]) - float(np.sqrt(max((r + rb) ** 2 - (float(a[2]) - z) ** 2, 0.0)))
          for _, a, _, r in caps if (r + rb) ** 2 >= (float(a[2]) - z) ** 2]
    y = min(ys) if ys else float(caps[0][1][1])
    centre = d.xpos[body] + R @ np.array([0.0, y, z])
    if bar_seeds.reseeds(solver):
        return bar_seeds.with_arms(solver, targets or {}, q, near=True, centre=centre)
    hw = solver.p.grip_half_width_m or 1.6 * abs(float(model.anth.landmarks["sjc"][0]))
    joints = {n: float(np.degrees(q[model.qadr[n]])) for n in model.dof_names}
    joints.update(_fit_arms(solver, joints, q[0:3].copy(), q[3:7].copy(), centre + hw * R[:, 0]))
    return model.qpos(q[0:3].copy(), q[3:7].copy(), joints)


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


def blend_points(problem: Problem) -> set:
    """Keyposes solved from the time blend of their neighbours in the phase sequence: an edit point the
    studio added (marked ``interpolate``, kept after joints are rotated there) or any keypose with no
    targets. Never the first keypose of the rep."""
    order = problem.timing.keypose_order()
    return {kp for kp in order[1:] if kp in problem.interpolate or not problem.keyposes.get(kp)}


def blend_neighbours(timing, blend: set) -> dict:
    """kp -> (prev, nxt, alpha) for every keypose of ``blend`` reached by a 'to' phase: prev is the
    keypose the rep leaves before that phase, nxt the one it reaches after it (other blended points
    skipped, around the loop). alpha is where the point lies between them in time: the time fraction
    between the frame the rep leaves prev and the frame it reaches nxt, through the phases' ease when
    every phase between them has the same one (a phase the studio split keeps its ease on both sides,
    so the point sits where the unsplit phase was at that time). The first keypose is never blended."""
    spans = timing.spans
    if not spans:
        return {}
    blend = set(blend) - {spans[0].keypose}
    m, period = len(spans), timing.n - 1
    out = {}
    for j, sp in enumerate(spans):
        if sp.name != "to" or sp.keypose not in blend or sp.keypose in out:
            continue
        chain = [sp]
        k, shift = j - 1, 0
        while True:
            if k < 0:
                k, shift = k + m, shift - period
            if spans[k].keypose not in blend:
                prev, t_prev = spans[k].keypose, spans[k].end + shift
                break
            chain.append(spans[k])
            k -= 1
        k, shift = j + 1, 0
        while True:
            if k >= m:
                k, shift = k - m, shift + period
            s = spans[k]
            chain.append(s)
            if s.keypose not in blend:
                nxt, t_nxt = s.keypose, (s.start if s.name == "hold" else s.end) + shift
                break
            k += 1
        frac = (sp.end - t_prev) / max(t_nxt - t_prev, 1)
        eases = {(c.name, c.ease) for c in chain}
        out[sp.keypose] = (prev, nxt, timing_ease(chain[0].ease, frac) if len(eases) == 1 and chain[0].name == "to"
                           else frac)
    return out


def solve_keyposes(solver: Solver) -> dict:
    """Every keypose (kp -> qpos), in order of first appearance: the first from the posture seed,
    the next ones from the keypose before them (a floor pull from its own seed, _hinge_seed). The
    blended points (blend_points) are solved last, each from the time blend of its neighbours in the
    phase sequence with its own targets (hard) and, on a bench J, the bar on the J (on a dumbbell press
    path, each dumbbell on its path)."""
    problem = solver.p
    order = problem.timing.keypose_order()
    neighbours = blend_neighbours(problem.timing, blend_points(problem))
    Q = {}
    fitted = poses.fitted(problem)            # a posture with a start of its own: poses.py
    q = None if fitted else seed(solver)
    loaded = []                               # keyposes balanced over contacts the next phase still leaves loaded
    moved = False                             # the arms of a keypose were solved again from its own targets
    for k, kp in enumerate(order):
        if kp in neighbours:
            continue
        solver.set_active(keypose_active(problem, kp), problem.transition_supports(kp))
        targets = problem.keyposes.get(kp, {})
        if fitted:
            rows = [(n, t, t.v, t.hard) for n, t in targets.items()]
            q = poses.start(solver, kp, targets, rows, q)
        prior_weight = settings.SEED_PRIOR_WEIGHT if k == 0 or fitted else settings.PRIOR_WEIGHT
        z_bar = _bar_height_target(solver, targets) if k > 0 and not fitted else None
        if z_bar is not None:
            # a floor pull: the keypose starts from its own seed and stays near it
            q, prior_weight = _hinge_seed(solver, targets, z_bar), settings.SEED_PRIOR_WEIGHT
        elif k > 0 and not fitted and equipment_seeds.reseeds(solver):
            # hanging from a bar or on dip bars: from its own fit
            q, prior_weight = equipment_seeds.seed(solver, targets), settings.SEED_PRIOR_WEIGHT
        elif k > 0 and not fitted and arm_rest_seeds.resting(solver):
            # the arms lie where they lay; what moves past them starts where the keypose wants it
            q, prior_weight = arm_rest_seeds.next_pose(solver, targets, q), settings.SEED_PRIOR_WEIGHT
        elif k > 0 and not fitted and _deep_squat(solver, targets, q):
            # the bottom of a squat: from its own seed, not from standing
            under = not solver.bearing and bar_body_seeds.overhead(solver, q)
            q = bar_body_seeds.squat_under(solver, targets, q) if under else _squat_seed(solver, targets, q)
            prior_weight = settings.SEED_PRIOR_WEIGHT
        elif k > 0 and kp == "bottom" and (problem.bar_path or {}).get("kind") == "j_curve":
            # the bottom of a bench J: the arms refitted to hold the bar on the lower sternum
            q, prior_weight = _bench_bottom_seed(solver, q, targets), settings.SEED_PRIOR_WEIGHT
        elif k > 0 and not fitted and bar_seeds.reseeds(solver) and bar_seeds.sets_arms(targets):
            q = bar_seeds.with_arms(solver, targets, q, near=True, centre=bar_head_path.centre(solver, kp, targets, q))
            prior_weight = settings.SEED_PRIOR_WEIGHT
        mode = {"kp": kp, "targets": [(n, t, t.v, t.hard) for n, t in targets.items()], "prior": q.copy(),
                "prior_weight": prior_weight}
        q0 = q
        q = solver.solve_pose(q0, mode, settings.KEYPOSE_ITERS)
        q, mode, moved = _arms_in(solver, mode, targets, q, moved)
        if fitted and solver.next_supports:
            solver.set_active(keypose_active(problem, kp))
            own = solver.solve_pose(q0, mode, settings.KEYPOSE_ITERS)
            keep = not weight_transfer.worth_it(solver, q, own, targets)
            solver.set_active(keypose_active(problem, kp), problem.transition_supports(kp))
            if not keep:
                # from the pose that meets the targets the balance over the contacts that stay may be near
                near = weight_transfer.rounded(solver, own)
                again = solver.solve_pose(near, {**mode, "prior": near.copy()}, settings.KEYPOSE_ITERS)
                if weight_transfer.worth_it(solver, again, own, targets):
                    solver.set_active(keypose_active(problem, kp))
                    q = own
                    loaded.append(kp)
                else:
                    q = again
        before = Q.get(order[k - 1]) if fitted and k else None
        if before is not None and keypose_active(problem, kp) == keypose_active(problem, order[k - 1]) and \
                sides.crossing(solver, before, q) > settings.CROSS_DEPTH_M:
            # an arm on the other side of a leg than in the keypose before: found again from there
            walked = sides.same_side(solver, before, mode)
            if sides.crossing(solver, before, walked) <= settings.CROSS_DEPTH_M and \
                    weight_transfer.worst_miss(solver, walked, targets) < \
                    weight_transfer.worst_miss(solver, q, targets) + settings.CARRY_MISS_DEG:
                q = walked
        # the contacts this keypose places (all of them on the first; a contact active only in
        # later keyposes on the first of those) are anchored here, and the keypose settles on them
        if solver.fix_anchors(q, kp):
            q = solver.solve_pose(q, mode, settings.FRAME_ITERS)
            while solver.machines and solver.reset_machines(q):
                # with the frames' gains: the keypose's own swing a limb nothing else holds from side to side
                q = solver.solve_pose(q, {**mode, "polish": True}, settings.FRAME_ITERS)
        # polish with the frames' gains, so the keypose meets its equalities as exactly as the
        # transition frames will: a keypose left a few mm off its bar path or contact made the
        # last transition frame snap onto it (a knee 0.4 deg jump in one frame of a loaded squat,
        # a residual moment over the Hicks limit there)
        q = solver.solve_pose(q, {**mode, "polish": True}, settings.FRAME_ITERS)
        if Q and solver.machines and solver.nearest_arms(q, Q[next(reversed(Q))]):
            q = solver.solve_pose(q, {**mode, "prior": q.copy(), "polish": True}, settings.FRAME_ITERS)
        Q[kp] = q.copy()
        if k == 0:
            solver.close_hands(q)
        if "supinated" in grip_mod.types(problem.params).values():
            solver.held_arms = {n: float(np.degrees(q[solver.model.qadr[n]])) for n in solver.model.dof_names}
    for kp in order:
        if kp not in neighbours:
            continue
        prev, nxt, alpha = neighbours[kp]
        q = (1.0 - alpha) * Q[prev] + alpha * Q[nxt]
        q[3:7] /= np.linalg.norm(q[3:7])
        targets = problem.keyposes.get(kp, {})
        rows = [(n, t, t.v, t.hard) for n, t in targets.items()] + _blend_bar_rows(solver, Q, kp) + \
            _blend_press_rows(solver, Q, kp)
        solver.set_active(keypose_active(problem, kp))
        mode = {"kp": kp, "targets": rows, "prior": q.copy(), "prior_weight": settings.PRIOR_WEIGHT}
        q = solver.solve_pose(q, mode, settings.KEYPOSE_ITERS)
        if solver.fix_anchors(q, kp):
            q = solver.solve_pose(q, mode, settings.FRAME_ITERS)
        Q[kp] = solver.solve_pose(q, {**mode, "polish": True}, settings.FRAME_ITERS).copy()
    problem.carry = weight_transfer.schedule(solver, Q, loaded) if loaded else {}
    return {kp: Q[kp] for kp in order}


def _bar_ends(solver: Solver, Q: dict):
    """Bar centre at the top and the bottom of a bench J, or None."""
    if not (solver.bar and (solver.p.bar_path or {}).get("kind") == "j_curve") or not {"top", "bottom"} <= set(Q):
        return None
    out = {}
    for kp in ("top", "bottom"):
        solver.set_active(keypose_active(solver.p, kp))
        out[kp] = solver.grip_frame(solver.kin.batch(Q[kp], perturb=False))[0][0]
    return out


def _arms_in(solver: Solver, mode: dict, targets: dict, q: np.ndarray, moved: bool) -> tuple:
    """A keypose whose arms stayed where the keypose before had them is solved again from its own shoulder targets,
    and near them: one it gives a flexion alone and that came out far to the side (the bottom of a fly had it
    there), or one that misses a shoulder target by more than settings.ARM_MISS_DEG. Once one is (``moved``), so are the
    ones after it: taken from there, an open arm went back with the shoulder blade and not with the arm. The pose, its
    mode and ``moved``; they stay as they were when that leaves the arms no nearer."""
    if not any(p.kind in (*supports.KINDS, "plate") for p in solver.model.props.values()):
        return q, mode, moved                        # everywhere else the arms of a cable row turned over from one keypose to the next
    shoulder = {n: t for n, t in targets.items() if n.startswith("shoulder_")}

    def off(x):
        out = solver.arms_out(solver.kin.batch(x, perturb=False), mode).values()
        far = max((abs(float(v[0])) for v in out), default=0.0) / np.sin(np.radians(settings.ARM_OUT_DEG))
        return max(far, weight_transfer.worst_miss(solver, x, shoulder) / settings.ARM_MISS_DEG)

    miss = off(q) if shoulder else 0.0
    if not shoulder or miss <= 0.95 and not moved:
        return q, mode, moved
    j = {n: float(np.degrees(q[solver.model.qadr[n]])) for n in solver.model.dof_names}
    start = solver.model.qpos(q[:3], q[3:7], poses.with_targets(solver.model, j, shoulder, solver.sagittal))
    near = {**mode, "prior": start}
    again = solver.solve_pose(start, near, settings.KEYPOSE_ITERS)
    return (again, near, True) if off(again) < max(0.5 * miss, 0.5 if moved else 0.0) else (q, mode, moved)


def _own_bar_target(solver: Solver, kp: str) -> bool:
    return any(n.startswith(f"prop.{solver.bar}.") for n in solver.p.keyposes.get(kp, {}))


def _bar_depth(solver: Solver, keys) -> dict:
    """Progress of the bar along the J (top 0, bottom 1) at every keypose of the bench J among ``keys``:
    a blended point between the two (blend_neighbours) sits between them by time, unless it sets the
    bar itself. Empty when the path is not a bench J."""
    problem = solver.p
    keys = set(keys)
    if not {"top", "bottom"} <= keys:
        return {}
    out = {"top": 0.0, "bottom": 1.0}
    for kp, (prev, nxt, a) in blend_neighbours(problem.timing, blend_points(problem)).items():
        if kp in keys and kp not in out and {prev, nxt} == {"top", "bottom"} and not _own_bar_target(solver, kp):
            out[kp] = (1.0 - a) * out[prev] + a * out[nxt]
    return out


def _blend_bar_rows(solver: Solver, Q: dict, kp: str) -> list:
    """Hard bar-path rows for a blended point between the top and bottom of a bench J (and no bar target
    of its own), so it lies on the line the frames around it follow."""
    ends = _bar_ends(solver, Q)
    depth = _bar_depth(solver, {*Q, kp}) if ends else {}
    if kp not in depth or kp in ("top", "bottom"):
        return []
    ex = (solver.p.bar_path or {}).get("horizontal_exponent")
    rows = []
    for k, axis in ((1, "y"), (2, "z")):
        d = depth[kp] ** ex if (ex is not None and k == 1) else depth[kp]
        v = float(ends["top"][k] + d * (ends["bottom"][k] - ends["top"][k]))
        row = f"prop.{solver.bar}.{axis}"
        rows.append((row, Target(row, "m", v=v), v, True))
    return rows


def _press_progress(solver: Solver, keys) -> dict:
    """Progress along a dumbbell press path (rack 0, lockout 1) at every keypose among ``keys`` that lies
    on it: a blended point between the two (blend_neighbours) sits between them by time, unless it
    places a dumbbell itself. Empty without a dumbbell path."""
    problem = solver.p
    dp = problem.dumbbell_path
    keys = set(keys)
    if not dp or not {dp["rack"], dp["lockout"]} <= keys:
        return {}
    out = {dp["rack"]: 0.0, dp["lockout"]: 1.0}
    own = tuple(f"prop.{dn}." for dn in dp["sides"].values())
    for kp, (prev, nxt, a) in blend_neighbours(problem.timing, blend_points(problem)).items():
        if kp in keys and kp not in out and {prev, nxt} == {dp["rack"], dp["lockout"]} and \
                not any(n.startswith(own) for n in problem.keyposes.get(kp, {})):
            out[kp] = (1.0 - a) * out[prev] + a * out[nxt]
    return out


def _press_ends(solver: Solver, Q: dict) -> dict:
    """Centre of each dumbbell at the two ends of its press path: keypose -> prop -> (3,) m."""
    dp = solver.p.dumbbell_path
    out = {}
    for kp in (dp["rack"], dp["lockout"]):
        solver.set_active(keypose_active(solver.p, kp))
        b = solver.kin.batch(Q[kp], perturb=False)
        out[kp] = {dn: np.array([float(solver.prop_value(b, f"prop.{dn}.{ax}")[0]) for ax in "xyz"])
                   for dn in dp["sides"].values()}
    return out


def _press_rows(dp: dict, ends: dict, h: float, have=()) -> list:
    """Hard rows that place each dumbbell on its press path at progress h in height, except the rows in
    ``have`` and an axis the path leaves to the arms."""
    r0, r1 = ends[dp["rack"]], ends[dp["lockout"]]
    rows = []
    for dn in sorted(dp["sides"].values()):
        for k, axis in enumerate("xyz"):
            row = f"prop.{dn}.{axis}"
            p_ax = measures_mod.dumbbell_path_progress(dp, axis, h)
            if row in have or p_ax is None:
                continue
            v = float(r0[dn][k] + p_ax * (r1[dn][k] - r0[dn][k]))
            rows.append((row, Target(row, "m", v=v), v, True))
    return rows


def _blend_press_rows(solver: Solver, Q: dict, kp: str) -> list:
    """Hard path rows for a blended point between the rack and the lockout of a dumbbell press, so it lies
    on the path the frames around it follow (and the balance gate judges)."""
    at = _press_progress(solver, {*Q, kp})
    dp = solver.p.dumbbell_path
    if kp not in at or kp in (dp["rack"], dp["lockout"]):
        return []
    return _press_rows(dp, _press_ends(solver, Q), at[kp])


def solve(problem: Problem) -> Solution:
    if mixed_grip.applies(problem):
        return mixed_grip.solve(problem, solve, audit, _measured)
    if problem.dynamics is not None:
        from titere_motion.solver import dynamic_run
        return dynamic_run.solve(problem)
    solver = Solver(problem)
    order = problem.timing.keypose_order()
    measured = {}
    Q = solve_keyposes(solver)
    for kp in order:
        solver.set_active(keypose_active(problem, kp))
        names = set(problem.keyposes.get(kp, {}))
        for other in order:
            names |= set(problem.keyposes.get(other, {}))
        measured[kp] = _measured(solver, Q[kp], sorted(names))
    solver.vias = {**floor_pull_vias(solver, Q, measured),
                   **bar_head_path.vias(solver, Q, lambda q: _measured_rows(solver, q, sorted(set().union(*measured.values()))),
                                        lambda kp: solver.set_active(keypose_active(problem, kp)))}
    solver.carried = equipment_seeds.carry_paths(solver, Q, lambda kp: keypose_active(problem, kp))

    frames, frame_targets, frame_priors = solve_frames(solver, Q, measured)
    sol = Solution(frames=frames, keyposes=Q, anchors=dict(solver.anchors), measured=measured, items=[],
                   diagnostics={"unused_params": problem.unused_params,
                                "descriptive_params": problem.descriptive_params, "frame_targets": frame_targets,
                                "anchored_at": dict(solver.anchored_at), "frame_priors": frame_priors,
                                "vias": {f"{a}>{b}": (al, qs) for (a, b), (al, qs, _) in solver.vias.items()}})
    sol.items = audit(solver, sol)
    sol.diagnostics["props"] = {k: solver.placed_config(k, v) for k, v in solver.model.props_config.items()} if solver.special else {}
    sol.diagnostics["machines"] = solver.machine_track(frames)
    sol.diagnostics["closer"] = solver.closer_differs
    return sol


# a floor pull's via poses: the bar at these fractions of the way from the floor keypose's height to
# the knees' (the last at the knees); a via pose outside VIA_ALPHA_MIN of either end of a transition
# (as a fraction of the bar's travel) is left out, so the transition keeps frames on both sides of it
VIA_FRACTIONS = (0.5, 1.0)
VIA_ALPHA_MIN = 0.05
# weight of the via pose's preference for the straight line between its keyposes (a weighted target)
VIA_PULL_WEIGHT = 0.5
# the bar passes the knees this far clear of the leg proxies (m, beyond the penetration margin), so the
# non-penetration rows do not start binding at the knee pass
VIA_LEG_CLEARANCE_M = 0.015


def floor_pull_vias(solver: Solver, Q: dict, measured: dict) -> dict:
    """Via poses of the transitions into and out of a floor pull:
    (a, b) -> ([alpha, ...], [qpos, ...], [measured, ...]), by increasing alpha.

    The bar of a floor pull passes the shins and the knees: over the midfoot it fits in front of
    them only with the shins near vertical at the knees, while at the floor the knees are forward
    over the bar. A blend of the two keyposes in joint space brings the knees forward while the bar
    is still above them, and the frames, kept off the legs and over the midfoot, were dragged into
    a deep squat with the hips at their end stop and then snapped onto the floor keypose (the root
    at about 190 m/s^2); with one via pose at the knees the bar still met the shins halfway (a knee
    kink, the pelvis at 6 m/s^2). Each such transition passes via poses instead, the bar at
    VIA_FRACTIONS of the way from the floor keypose's height to the height of the knee joints, over
    the midfoot, as clear of the shins as at the floor and VIA_LEG_CLEARANCE_M clear of the knees (the floor-pull fit with the floor
    keypose's bounds, then the keypose rows), each at the fraction of the bar's travel where it is
    that high; the frames follow the keyposes' and the via poses' values through them (a cubic
    spline) instead of a straight blend."""
    p, model = solver.p, solver.model
    out = {}
    if not solver.bar or solver.bearing:
        return out
    row = f"prop.{solver.bar}.z"
    cache = {}
    for sp in p.timing.spans:
        if sp.name != "to":
            continue
        a, b = sp.source, sp.keypose
        if (a, b) in out:
            continue
        low = [kp for kp in (a, b) if _bar_height_target(solver, p.keyposes.get(kp, {})) is not None]
        if len(low) != 1 or row not in measured[a] or row not in measured[b]:
            continue
        low = low[0]
        if low not in cache:
            solver.set_active(keypose_active(p, low))
            bq = solver.kin.batch(Q[low], perturb=False)
            ankle = 0.5 * sum(bq.xpos[0, model.segments[f"talus.{s}"]] for s in SIDES)
            shank = float(np.linalg.norm(model.anth.landmarks["kjc"] - model.anth.landmarks["ajc"]))
            z_knee = float(ankle[2]) + shank                     # the knee joints' height, shins vertical
            z_low = measured[low][row]
            bounds = {n: t for n, t in p.keyposes.get(low, {}).items() if t.v is None}
            names = sorted(set(measured[a]) | set(measured[b]))
            poses = []
            high = b if low == a else a
            for f in VIA_FRACTIONS:
                z_via = z_low + f * (z_knee - z_low)
                # the keyposes' other measured values, straight between them at the bar's fraction of
                # its travel, are weak preferences of the via pose (it leaves that line only as far
                # as the bar's place and the legs need): fitted on their own, the hips stayed back at
                # the knee pass and travelled 22 of their 25 cm after it
                g = (z_via - z_low) / (measured[high][row] - z_low)
                pull = {}
                for r in sorted(set(measured[low]) & set(measured[high])):
                    base = _target_of(r, p.keyposes.get(low, {}), p.keyposes.get(high, {}))
                    if r.startswith("prop.") or base is None or base[0].unit != "deg":
                        continue
                    v = (1.0 - g) * measured[low][r] + g * measured[high][r]
                    if not np.isnan(v):
                        pull[r] = Target(r, "deg", v=v, w=VIA_PULL_WEIGHT)
                # the bar against the shins below the knees (as at the floor), clearer at the knees
                q = _hinge_seed(solver, {**bounds, **pull}, z_via,
                                VIA_LEG_CLEARANCE_M if f >= 1.0 else HINGE_LEG_CLEARANCE_M)
                t = Target(row, "m", v=z_via)
                mode = {"kp": f"{low}:via", "targets": [(n, tt, tt.v, True) for n, tt in bounds.items()]
                        + [(n, tt, tt.v, False) for n, tt in pull.items()]
                        + [(row, t, z_via, True)], "prior": q.copy(), "prior_weight": settings.SEED_PRIOR_WEIGHT}
                q = solver.solve_pose(q, mode, settings.KEYPOSE_ITERS)
                q = solver.solve_pose(q, {**mode, "polish": True}, settings.FRAME_ITERS)
                poses.append((z_via, q, _measured_rows(solver, q, names)))
            cache[low] = poses
        za, zb = measured[a][row], measured[b][row]
        vias = [(float((za - z) / (za - zb)), q, mv) for z, q, mv in cache[low] if min(za, zb) < z < max(za, zb)]
        vias = sorted((al, q, mv) for al, q, mv in vias if VIA_ALPHA_MIN <= al <= 1.0 - VIA_ALPHA_MIN)
        if vias:
            out[(a, b)] = ([v[0] for v in vias], [v[1] for v in vias], [v[2] for v in vias])
    return out


def _measured_rows(solver: Solver, q, rows) -> dict:
    """The measured value of each target row (a sided row like 'knee_flex.L' or a whole target)."""
    b = solver.kin.batch(q, perturb=False)
    meas = solver.measures(b)
    out = {}
    for row in rows:
        for r, v in solver.target_values(b, meas, row):
            out[r] = float(v[0])
    return out


def _through(v0, vs, v1, alphas, alpha):
    """Cubic spline (natural, C2) through (0, v0), (alphas[k], vs[k]) and (1, v1) at alpha; values
    may be arrays (interpolated per coordinate). Not a monotone (PCHIP) one: the via poses are
    fitted one by one, a value may level off between two of them, and a monotone interpolant then
    stops at the via pose (zero slope) and starts again, a jerk on every DOF that does."""
    from scipy.interpolate import CubicSpline
    return CubicSpline([0.0, *alphas, 1.0], np.stack([v0, *vs, v1]), axis=0, bc_type="natural")(alpha)


def _blend(qa, qs, qb, alphas, alpha):
    """qpos through the via poses: each coordinate by _through, the root quaternion renormalized."""
    q = _through(np.asarray(qa), [np.asarray(v) for v in qs], np.asarray(qb), alphas, alpha)
    q[3:7] /= np.linalg.norm(q[3:7])
    return q


def frame_modes(solver: Solver, Q: dict, measured: dict) -> dict:
    """The mode of every transition frame (i -> mode): its interpolated targets (hard where either
    keypose has the target hard) and the eased blend of its keyposes as the prior."""
    problem = solver.p
    tm = problem.timing
    out = {}
    com = {}
    for kp, q in Q.items():
        solver.set_active(keypose_active(problem, kp))
        com[kp] = solver.balance_com(solver.kin.batch(q, perturb=False))[0]
    vias = getattr(solver, "vias", {})
    swings = poses.swing_paths(solver, Q)
    fitted = poses.fitted(problem)
    j_curve = solver.bar and (problem.bar_path or {}).get("kind") == "j_curve"
    bar_at = {}
    if j_curve:
        for kp, q in Q.items():
            solver.set_active(keypose_active(problem, kp))
            bar_at[kp] = solver.grip_frame(solver.kin.batch(q, perturb=False))[0][0]
    dp = problem.dumbbell_path
    press = _press_progress(solver, Q)
    db_at = _press_ends(solver, Q) if press else {}
    depth = _bar_depth(solver, Q) if j_curve else {}
    handover = weight_transfer.handover(solver, Q) if problem.carry else {}
    com_via = {}
    for key, (_, qs, _) in vias.items():
        solver.set_active(keypose_active(problem, key[1]))
        com_via[key] = [solver.balance_com(solver.kin.batch(qv, perturb=False))[0] for qv in qs]
    for i in range(tm.n):
        a, bkp, alpha, span = tm.frame(i)
        if alpha >= 1.0 or alpha <= 0.0:
            continue
        via = vias.get((a, bkp))
        rows = []
        ta, tb = problem.keyposes.get(a, {}), problem.keyposes.get(bkp, {})
        for row in sorted(set(measured[a]) & set(measured[bkp])):
            base = _target_of(row, ta, tb)
            if base is None:
                continue
            if np.isnan(measured[a][row]) or np.isnan(measured[bkp][row]):
                # undefined in a keypose (a plane of elevation with the arm down): no path
                continue
            if via is not None and all(row in mv and not np.isnan(mv[row]) for mv in via[2]):
                v = float(_through(measured[a][row], [mv[row] for mv in via[2]], measured[bkp][row], via[0], alpha))
            else:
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
                if via is not None and bar_head_path.applies(solver):
                    lo, hi = bar_head_path.widened(lo, hi, [mv.get(row) for mv in via[2]])
                if lo is not None or hi is not None:
                    rows.append((row, Target(row, base[0].unit, lo=lo, hi=hi), None, True))
        if j_curve and a != bkp and a in depth and bkp in depth:
            # between the ends of a bench J the bar's centre follows the eased straight line from one
            # end to the other in the sagittal plane (hard): a blend of the arms' joints moved it at a
            # very uneven speed (the plane of elevation turns about 110 deg). With a horizontal
            # exponent the line bends into a slight arc: the progress along the body (y) is the
            # progress in height (the depth, 0 at the top, 1 at the bottom) to that power, the same
            # path down and up
            have = {r[0] for r in rows}
            ex = problem.bar_path.get("horizontal_exponent")
            for k, axis in ((1, "y"), (2, "z")):
                row = f"prop.{solver.bar}.{axis}"
                if row not in have:
                    if ex is None or k == 2:
                        d = (1.0 - alpha) * depth[a] + alpha * depth[bkp]
                        v = float(bar_at["top"][k] + d * (bar_at["bottom"][k] - bar_at["top"][k]))
                    else:
                        d = (1.0 - alpha) * depth[a] + alpha * depth[bkp]
                        v = float(bar_at["top"][k] + d ** ex * (bar_at["bottom"][k] - bar_at["top"][k]))
                    rows.append((row, Target(row, "m", v=v), v, True))
        if a != bkp and a in press and bkp in press:
            # between the ends of a dumbbell press path each dumbbell's centre follows its path
            # (hard, the same path up and down): the height by the eased progress h, the horizontal
            # place in step with h to the horizontal exponent (lateral and fore-aft alike: a straight
            # line in the horizontal plane, the arm's plane kept) or, with a lateral exponent, the
            # lateral place with h to that power and the fore-aft place with h; with neither, the
            # fore-aft place with h and the lateral place left to the arms. A blend of the arms'
            # joints alone pulled arms raised near the frontal plane forward at shoulder height (a
            # forward loop of the dumbbells)
            h = (1.0 - alpha) * press[a] + alpha * press[bkp]
            rows += _press_rows(dp, db_at, h, {r[0] for r in rows})
        carried = getattr(solver, "carried", {}).get((a, bkp))
        if carried is not None:
            # a body raised or lowered on its hands: its own path and the weighted targets' values on it
            prior = carried(alpha)
            solver.set_active(frame_active(problem, i))
            path = solver.balance_com(solver.kin.batch(prior, perturb=False))[0]
            on_path = _measured_rows(solver, prior, [r[0] for r in rows])
            rows = [(r, Target(r, tt.unit, v=on_path[r], w=tt.w), on_path[r], False) if v is not None and not hard
                    and not np.isnan(on_path[r]) else (r, tt, v, hard) for r, tt, v, hard in rows]
        elif via is None:
            prior = (1.0 - alpha) * Q[a] + alpha * Q[bkp]
            path = (1.0 - alpha) * com[a] + alpha * com[bkp]
        else:
            prior = _blend(Q[a], via[1], Q[bkp], via[0], alpha)
            path = _through(com[a], com_via[(a, bkp)], com[bkp], via[0], alpha)
        if problem.posture == "seated" or problem.posture_entry().get("com_path") is False:
            # sitting with the trunk held by the seat and the backrest the body does not balance its
            # centre of mass over the feet: no centre-of-mass path (it is what a standing body leans
            # with). Kept, the head was the cheapest DOF left to follow it: a seated press swung the
            # neck from 25 deg of flexion to 20 of extension while the arms rose
            path = None
        out[i] = {"targets": rows, "prior": prior, "bounds": True,
                  "prior_weight": settings.FRAME_PRIOR_WEIGHT, "alpha": alpha, "span": span, "com": path,
                  "named": [*ta.items(), *tb.items()]}
        if fitted:
            out[i]["clear"] = poses.clearance(problem, frame=i)
        if i in handover:
            out[i]["handover"] = handover[i]
        if (a, bkp) in swings:
            out[i]["swing"] = swings[(a, bkp)](alpha)
            out[i]["swing_dofs"] = poses.swing_dofs(problem, a, bkp)
            # a preference for a joint of that limb belongs to its keyposes: between them, on the
            # straight line, it held the leg too straight to clear the floor
            out[i]["targets"] = [r for r in rows if r[3] or not poses.of_limb(r[0], out[i]["swing_dofs"])]
        if skeleton.sets_blades(ta) and skeleton.sets_blades(tb):
            # both keyposes set the shoulder blades: between them each scapulothoracic DOF stays
            # within its two keyposes' values (Solver._target_rows, rows "scapula:set")
            out[i]["scap_set"] = (np.minimum(Q[a], Q[bkp]), np.maximum(Q[a], Q[bkp]))
    return out


def _pass(solver: Solver, Q: dict, modes: dict, priors: dict | None = None, keep: list | None = None,
          only=None):
    """One pass over the frames: holds and the last frame of each transition are the keyposes;
    each other frame is re-solved from the previous one with its mode (``priors`` replace the
    blended keyposes as the frame's prior). With ``keep`` (frames of an earlier pass) only the
    frames in ``only`` are solved again, the others are kept."""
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
        elif keep is not None and i not in only:
            q = keep[i].copy()
        else:
            mode = dict(modes[i], prev=prev, prev2=prev2)
            if priors is not None:
                mode["prior"] = priors[i]
            solver.set_active(frame_active(problem, i))
            # a frame that retraces another (retrace_priors) starts from it, else from the frame before
            start = modes[i].get("start", prev)
            iters = settings.FRAME_ITERS
            if poses.fitted(problem) or mode.get("from_blend"):
                # from its own place on the (looked-ahead) blend, not from the frame before: a frame a
                # constraint stopped held every frame after it, until the last one jumped to the keypose
                start, iters = mode["prior"], settings.FIT_FRAME_ITERS
            q = solver.solve_pose(start.copy(), mode, iters)
            if solver.machines and prev is not None and start is not prev:
                q = _on_the_track(solver, q, prev, mode, iters)
        frames.append(q)
        prev2, prev = prev, q
    return frames


def _on_the_track(solver: Solver, q: np.ndarray, prev: np.ndarray, mode: dict, iters: int) -> np.ndarray:
    """A frame on a machine that ended off it is solved again from the frame before. Halfway between two good poses
    the joints' blend can be far from where the handle goes (an upright one turns with its arm, and the hand with
    it): found from there, the arm folded under the handle and the grip was 13 cm off it."""
    def off(x):
        solver._sel = {}
        return max((float(np.abs(r.r).max() if r.kind == "eq" else np.max(r.r)) for r in solver.rows(x, mode)
                    if r.level == "P0" and np.size(r.r)), default=0.0)

    miss = off(q)
    if miss <= th("contact", "slip_max_m"):
        return q
    again = solver.solve_pose(prev.copy(), mode, iters)
    return again if off(again) < miss else q


# a hanging body whose last frame before a keypose misses it by this much more than its own step (deg, any joint) was
# stopped on its way: 1.5 and 0.9 deg of the spine in a pull-up behind the neck, under 0.3 in every public example
STOPPED_SHORT_DEG = 0.6


def stopped_short(solver: Solver, Q: dict, frames: list, modes: dict) -> set:
    """The frames of the transitions of a body that hangs from or stands on fixed bars whose last one jumps to its keypose.
    Solved each from the one before, a frame that a limit stopped (one that bends, with the keypose
    on its other side) held every frame after it; solved again each from its own place on the blend they end
    where the keypose is."""
    if not solver.holds or poses.fitted(solver.p):
        return set()
    spans: dict = {}
    for i, md in modes.items():
        spans.setdefault(id(md["span"]), []).append(i)
    cols = [solver.model.qadr[n] for n in solver.model.dof_names]
    out = set()
    for idx in spans.values():
        e = max(idx)
        if len(idx) < 3 or e + 1 >= len(frames):
            continue
        a, b, c = (np.degrees(frames[j][cols]) for j in (e - 1, e, e + 1))
        if np.abs(c - 2.0 * b + a).max() > STOPPED_SHORT_DEG:
            out |= set(idx)
    return out if out and solver.takes_newer() else set()


def retrace_priors(solver: Solver, frames: list, modes: dict) -> dict:
    """Priors (frame -> qpos) of the frames that lower a held barbell into a floor pull: the frames
    of the rise out of it, at the mirrored progress (1 - alpha, interpolated between the rise's
    frames in the configuration space). Lowered from the standing keypose, each frame re-solved
    from the one before brought the knees forward over the bar's path long before the bar had
    passed them (the cheapest joints for a centre of mass held at the edge of its band), and the
    frames ended in a deep squat that snapped onto the floor keypose; rising from the floor the
    knees extend first and the bar passes them over the midfoot. A lowering retraces its rise
    (the same path, its own timing)."""
    p = solver.p
    m = solver.model.mj
    vias = getattr(solver, "vias", {})
    by_span = {}
    for i, md in modes.items():
        by_span.setdefault(id(md["span"]), (md["span"], []))[1].append(i)
    rises = {}
    for span, idx in by_span.values():
        rises.setdefault((span.source, span.keypose), sorted(idx))
    out = {}
    for span, idx in by_span.values():
        a, b = span.source, span.keypose
        if (b, a) not in rises:
            continue
        lowers = (a, b) in vias and _bar_height_target(solver, p.keyposes.get(b, {})) is not None
        # arms started from their own targets go back the way they came (bar_seeds): solved again from the other
        # end, they reached the keypose with the elbows on the other side of it
        if not lowers and not (bar_seeds.reseeds(solver) and idx[0] > rises[(b, a)][0]):
            continue
        r = rises[(b, a)]
        # the rise from b (progress 0) to a (progress 1), its frames in between
        al = np.array([0.0] + [modes[k]["alpha"] for k in r] + [1.0])
        qs = [frames[r[0] - 1]] + [frames[k] for k in r] + [frames[r[-1] + 1]]
        for i in idx:
            t = 1.0 - modes[i]["alpha"]
            k = int(np.clip(np.searchsorted(al, t, side="right") - 1, 0, len(al) - 2))
            f = 0.0 if al[k + 1] <= al[k] else (t - al[k]) / (al[k + 1] - al[k])
            v = np.zeros(m.nv)
            mujoco.mj_differentiatePos(m, v, 1.0, qs[k], qs[k + 1])
            q = qs[k].copy()
            mujoco.mj_integratePos(m, q, v * f, 1.0)
            out[i] = q
    return out


def look_ahead_priors(solver: Solver, frames: list, modes: dict) -> dict:
    """The prior of every transition frame for the second pass: the eased blend of its keyposes
    plus a smooth fit of how far the first pass had to leave that blend over the whole phase.

    Per-frame IK sees only the frames before it: where a hard inequality (non-penetration,
    balance, a joint limit, a closed loop of arms) starts binding mid-transition, the first pass
    leaves the blend abruptly and the motion jerks (a held load accelerating at tens of m/s^2
    for a few frames). The departures of the whole phase are fitted, per tangent direction, by
    least squares on s^2 (1 - s)^2 (1, s, ..., s^7) of the phase time s: zero with zero slope at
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
        coef = hqp.lstsq(B, D)
        fit = B @ coef
        for k, i in enumerate(idx):
            q = modes[i]["prior"].copy()
            mujoco.mj_integratePos(m, q, fit[k], 1.0)
            out[i] = q
    return out


# functions of the look-ahead fit, s^2 (1 - s)^2 s^j for j < LOOK_AHEAD_BASIS: with 4 the fit was too
# smooth to anticipate a constraint binding over a few frames (a bar meeting the calf proxy)
LOOK_AHEAD_BASIS = 8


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
    solver.set_active(frame_active(p, 0))
    if solver.active_holds() and not solver.active_supports():
        return equipment_seeds.hang_shifts(solver, frames, modes, lambda i: frame_active(p, i))
    zmp_of, height = zmp_points(solver, frames, fps)
    margin = th("balance", "com_margin_m") + settings.BALANCE_BUFFER_M
    out = {}
    for i in modes:
        if not 0 < i < len(frames) - 1:
            out[i] = np.zeros(2)
            continue
        zmp = zmp_of[i]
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
    return out, {i: float(height[i]) for i in modes}


def zmp_points(solver: Solver, frames: list, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """(dynamic centre of pressure (n, 2), height (n,) of the centre of mass over the supports) of the
    frames of a pass: the static centre of pressure (balance_com, which a cable or a band moves) less what
    the acceleration of the CENTRE OF MASS takes. The static point moves with the pull too, and
    differentiating it counted a changing pull as an inertia the body does not have."""
    com, point, share, level = [], [], [], []
    for i, q in enumerate(frames):
        solver.set_active(frame_active(solver.p, i))
        b = solver.kin.batch(q, perturb=False)
        com.append(solver.system_com(b)[0])
        point.append(solver.balance_com(b)[0] if solver.pulled else com[-1])
        share.append(solver.floor_share(b) if solver.pulled else 1.0)
        level.append(solver.support_level(b, com[-1][None], solver.held_mass(), solver.outside_forces(b))[0]
                     if solver.pulled else 0.0)
    com, point = np.array(com), np.array(point)
    zmp = point[:, :2].copy()
    height = com[:, 2] - np.array(level)
    for i in range(1, len(frames) - 1):
        a = (com[i + 1] - 2.0 * com[i] + com[i - 1]) * fps ** 2
        zmp[i] = point[i, :2] - height[i] * a[:2] / (9.81 * share[i] + a[2])
    return zmp, height


def com_shift(solver: Solver, modes: dict, need: dict, height: dict) -> dict:
    """The smooth shift S of the centre-of-mass path, per transition span, whose effect on the
    centre of pressure, S - (z / g) S'' (a shift is an acceleration too), gives each frame the
    move ``need`` asks for: least squares on the look-ahead basis s^2 (1 - s)^2 (1, s, ..., s^7),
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
        coef = hqp.lstsq(np.vstack([w * M, 1e-3 * np.eye(len(js))]), np.vstack([w * V, np.zeros((len(js), 2))]))
        for k, i in enumerate(idx):
            out[i] = (B @ coef)[k]
    return out


def solve_frames(solver: Solver, Q: dict, measured: dict):
    """Every transition frame, in passes: the first re-solves each frame from the previous one
    toward the eased blend of its keyposes (a floor pull's lowering then again from its rise,
    retrace_priors); the second does it again toward the blend plus the smooth look-ahead of the
    first pass's departures (look_ahead_priors) with the centre of mass leaning against the
    first pass's dynamic centre of pressure; each further pass (settings.LOOK_AHEAD_EXTRA_PASSES)
    looks ahead from the pass before (one look-ahead pass left the designed heavy curl's
    dumbbells at 27 m/s^2 and a deadlift's pelvis at 6 m/s^2 where a constraint started binding
    mid-transition; two, 18 and under 3). Holds and the last frame of each transition are the
    keyposes."""
    modes = frame_modes(solver, Q, measured)
    frame_targets = {i: [(row, t.unit, v, t.lo, t.hi) for row, t, v, hard in md["targets"] if hard]
                     for i, md in modes.items()}
    first = _pass(solver, Q, modes)
    retraced = retrace_priors(solver, first, modes)
    if retraced:
        # a floor pull's lowering follows its rise (retrace_priors), its centre-of-mass path too
        for i, q in retraced.items():
            solver.set_active(frame_active(solver.p, i))
            modes[i]["prior"] = modes[i]["start"] = q
            if modes[i]["com"] is not None:
                modes[i]["com"] = solver.balance_com(solver.kin.batch(q, perturb=False))[0]
        first = _pass(solver, Q, modes, keep=first, only=set(retraced))
    stopped = stopped_short(solver, Q, first, modes)
    if stopped:
        for i in stopped:
            modes[i]["from_blend"] = True
        first = _pass(solver, Q, modes, keep=first, only=stopped)
    priors = look_ahead_priors(solver, first, modes)
    # balance looked ahead over the phase: the centre-of-mass path of the second pass leans
    # against the dynamic centre of pressure the first pass would have put outside the feet
    fitted = poses.fitted(solver.p)
    margin = th("balance", "com_margin_m") + settings.BALANCE_BUFFER_M
    shift = {i: np.zeros(2) for i in modes} if solver.special or solver.machine_carries() else \
        poses.balance_shifts(solver, first, modes, margin) if fitted else \
        com_shift(solver, modes, *zmp_shifts(solver, first, modes))
    for i, md in modes.items():
        if md["com"] is None or (md["span"].source, md["span"].keypose) in getattr(solver, "carried", {}):
            continue                    # a body on its hands: its path already leans as its motion needs
        md["com"] = md["com"].copy()
        md["com"][:2] += shift[i]
    frames = _pass(solver, Q, modes, priors)
    for _ in range(settings.LOOK_AHEAD_EXTRA_PASSES):
        # look further ahead: the departures of the pass before, fitted again
        priors = look_ahead_priors(solver, frames, modes)
        if fitted and not solver.special and not solver.machine_carries():
            # on small supports the centre of pressure is corrected again, from this pass's motion
            more = poses.balance_shifts(solver, frames, modes, margin)
            for i, md in modes.items():
                if md["com"] is not None:
                    md["com"][:2] += more[i]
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
    "contact:along": "contact:<site>@body.<part>: a forearm leaning too steeply off what it lies along",
    "contact:upper_side": "contact:<site>@body.<part>:upper_side: a forearm or a hand not on top of what it rests on",
    "contact:inner_side": "contact:<site>@body.<part>:inner_side: an upper arm not against the inner face of the thigh",
    "contact:x": "contact:<site>@<on>:placement: off the params' offsets on the first keypose",
    "contact:y": "contact:<site>@<on>:placement: off the params' offsets on the first keypose",
    "contact:orient": "contact:<site>@<on>:orient: fingers or toes turned beyond 30 deg on the first keypose",
    "contact:yaw": "contact:<site>@<on>:yaw: a foot not turned out by params.toe_out on the keypose that placed it",
    "contact:on_pad": "contact:<site>@<on>:on_pad: a patch point beyond the pad's edge",
    "contact:on_top": "contact:<site>@prop.<bar>.shaft:on_top: a bar placed beside its bearing patch, not on it",
    "contact:axis": "contact:palm_center.<s>@prop.<bar>.shaft: the grip axis off the bar (off its own grip line on "
                    "an angled bar or a goblet hold, off a static bar)",
    "contact:on_bar": "contact:palm_center.<s>@prop.<bar>:on_bar: a hand beyond the end of its static bar",
    "contact:roll": "contact:palm_center.<s>@prop.<bar>:roll: a hand sliding on or rolling about its static bar; "
                    "contact:palm_center.<s>@prop.<p>:roll: one turning on a load both hands hold",
    "contact:grip:reach": "contact:grip@prop.<rope>:reach: the hands farther apart than a rope's strands reach",
    "contact:guide": "contact:guide@prop.<bar>: a guided bar off its rail",
    "contact:level": "contact:guide@prop.<bar>:level: an end of a guided bar off its rails, or above the other",
    "contact:side": "contact:guide@prop.<bar>:side: a guided bar beside the middle of its machine",
    "contact:centred": "contact:<site>@prop.<bar>.shaft:centred: a bar whose middle is not on the middle of the back",
    "bar:level": "bar:level.<bar>, bar:turn.<bar>: a barbell held by a lifter on uneven feet not level, or not across "
                 "the way the body faces (balance gate bar_tilt, bar_turn)",
    "contact:even": "contact:<site>@<on>: legs uneven where a roller was to be laid across both, so one is inside it or off it",
    "contact:across": "contact:<site>@prop.<straps>.handles:across: a hand turned on the handle of its strap",
    "collision:strap": "collision:prop.<straps>.strap.<side>|<segment>: a strap through the body",
    "collision:roller": "collision:prop.<p>.<part>|<segment>: a body proxy into a roller",
    "contact:slide": "contact:<site>@prop.<lever>.roller:slide: a roller that travels too far along the limb",
    "contact:axial": "contact:<site>@prop.<lever>.roller:axial: a limb that slides along its roller toward the end",
    "contact:turned": "contact:<site>@prop.<lever>.roller:turned: a limb turned on its roller, off the side it pushes",
    "collision:machine": "collision:prop.<machine>|<segment>: a body proxy into the moving part of a machine",
    "collision:static_bar": "collision:prop.<bar>|<segment>: a body proxy into a static bar",
    "balance:com_under_bar": "balance:com_under_bar: a hanging body's centre of mass away from under its bar",
    "contact:grip:facing": "contact:grip@prop.<p>:facing: a palm turned away from the dumbbell's head it carries",
    "contact:grip:width": "contact:grip@prop.<bar>: the hands off the declared grip width",
    "contact:grip:centre": "contact:grip@prop.<bar>:centre: the bar off centre on the first keypose",
    "collision:props": "collision:prop.<p>.<part>|<segment>: a held prop into a body proxy",
    "collision:prop_floor": "collision:prop.<bar>|floor: the plates into the floor",
    "collision:prop_pair": "collision:prop.<p>.<part>|prop.<q>.<part>: two held props into each other",
    "collision:floor": "collision:<floor|prop.<mat>>|<segment>: a proxy without a contact into the surface",
    "collision:bench": "collision:prop.<bench>|<segment>: a proxy without a contact on the bench into its pad",
    "collision:self": "collision:<segment>|<segment>: a proxy pair deeper than the collision gate allows",
    "clear": "clear:<limb>.<side>: a foot, hand or knee without a contact under the floor or a pad "
             "(dragging along it: the contact gate's free.<limb>.<side>)",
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
    "symmetry:arms": "symmetry:arms.<dof>: the two arms on one barbell apart by more than the geometry gate allows a "
                     "symmetric spec, in a spec whose feet are uneven",
    "symmetry:spine": "symmetry:<dof>: lateral bend or axial rotation of a symmetric spec",
    "symmetry:pelvis": "symmetry:pelvis: the pelvis tilted or turned out of the sagittal plane",
    "symmetry:midline": "symmetry:midline: the pelvis off the midline",
    "posture": "posture:<posture>.<dof>: outside the posture's band",
    "loop:arms": "loop:arms.<dof>: on a transition frame, an arm of a closed loop (bar on the back) "
                 "off the blend of its keyposes by more than the targets gate's angle tolerance",
    "scapula:set": "scapula:set.<dof>: on a transition frame between two keyposes that bound the shoulder-blade "
                   "set, a scapulothoracic DOF outside its keyposes' values by more than the targets gate's angle "
                   "tolerance",
    "target": "target:<kp>.<name>: a hard keypose target on the frames of its keypose",
    "target:transition": "target:transition.<row>: a transition frame off the eased interpolation of a hard "
                         "value, or outside the envelope of bounds both keyposes declare",
    "prop.path": "prop.<bar>.path: the bar off its declared path",
}
# Families below P3, and what becomes of them: never a blocking item.
NOT_BLOCKING = {
    "technique": "P4 style: technique windows warn (design 7); the ROM gate judges them on every frame",
    "couplings": "P4 style: couplings shape what the contacts leave free; not a gate yet",
    "style": "P4 style: the posture's own look (postures style, square) where the spec does not say otherwise; a "
             "pelvis turned or tipped beyond square is listed (posture:<posture>.square.turned | tipped), not blocking",
    "style:rest_along": "P4 style: the whole forearm drawn to the thigh it lies along; the bound is contact:along (P0)",
    "style:rest_twist": "P4 style: the trunk not folded to one side to lay an arm on the thigh; the spec's own targets say otherwise",
    "style:elbow_hinge": "P4 style: elbows laid down for a curl of one bar hinge across the body",
    "style:arm_out": "P4 style: an arm given a flexion alone kept near the sagittal plane; the geometry gate judges it",
    "comfort": "P4 style: hinges kept out of the outer 10 % of their range when nothing needs them there",
    "target:weighted": "objective: a weighted P3 target; unmet, it is a weighted item that does not block, up to "
                       "the miss the targets gate no longer takes for a preference (weighted_miss)",
    "prior": "objective: the posture prior is the solver's, not a requirement of the spec",
    "balance:middle": "objective: on a keypose with a narrow support, the centre of mass toward its middle",
    "swing": "objective: a foot or hand in the air follows its swing; where it lands is a contact (P0)",
    "balance:com_path": "objective: on a transition frame the centre of mass follows its look-ahead path; the "
                        "support polygon (P2) and the dynamics gate judge the balance",
}


def row_family(name: str, level: str | None = None) -> str:
    """Family of a solver row name: what ROW_AUDIT and NOT_BLOCKING are keyed by."""
    if name.startswith("contact:"):
        body = name[len("contact:"):]
        if body.startswith("guide@"):
            return "contact:guide"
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
    if name.startswith(("swing:", "style:", "clear:")):
        return name.split(":", 1)[0]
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
    with its residual and weighted true, never dropped and never blocking; and a pelvis out of
    square in a posture that faces one way, listed the same way."""
    p, model = solver.p, solver.model
    n = len(sol.frames)
    items = {}

    def add(target, prio, unit, i, excess, weighted=False):
        it = items.setdefault(target, {"target": target, "priority": prio, "unit": unit, "mask": np.zeros(n, bool),
                                       "residual": 0.0, "weighted": weighted})
        it["weighted"] = it["weighted"] and weighted          # blocking on any frame: blocking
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
    # transition frames between two keyposes that set the shoulder blades: frame -> (lo, hi) qpos
    # envelope of the keyposes' frames (the frame the phase leaves and its last frame)
    scap_env = {}
    for sp in p.timing.spans:
        if sp.name != "to" or not (skeleton.sets_blades(p.keyposes.get(sp.source, {}))
                                   and skeleton.sets_blades(p.keyposes.get(sp.keypose, {}))):
            continue
        qa, qb = frames[sp.origin], frames[sp.end]
        for i in range(sp.start, sp.end):
            scap_env[i] = (np.minimum(qa, qb), np.maximum(qa, qb))
    loop_modes = sol.diagnostics.get("frame_priors", {}) if len(solver.loop_dofs) else {}

    first_active = {}
    for kp in p.timing.keypose_order():
        for c in p.contacts:
            if c.active_in(kp):
                first_active.setdefault(c.anchor, kp)
        if solver.bar:
            first_active.setdefault(f"grip@prop.{solver.bar}", kp)

    def placing(key, i) -> bool:
        """Frame i is a frame of the keypose that placed (anchored) this contact: the one the
        solve recorded, else the first keypose the contact is active in."""
        return anchored_at.get(key, first_active.get(key)) in kf.get(i, ())

    bal = p.balance or {}
    mat = next((pn for pn in p.static_poses if model.props[pn].kind == "mat"), None)
    hi_band = th("contact", "support_height_max_m")
    frame_targets = sol.diagnostics.get("frame_targets", {})
    root_turn = geometry.turns(frames[:-1, 3:7], frames[1:, 3:7]) if n > 1 else np.zeros((0, 3))
    centres = []
    for i, q in enumerate(sol.frames):
        solver.set_active(frame_active(p, i))
        centres.append({k: v[0] for k, v in solver.prop_centres(solver.kin.batch(q, perturb=False)).items()})
    pamax = th("geometry", "prop_acceleration_max_m_s2")
    for i, q in enumerate(sol.frames):
        solver.set_active(frame_active(p, i))
        b = solver.kin.batch(q, perturb=False)
        meas = solver.measures(b)
        if 0 < i < n - 1:
            for name in sorted(centres[i]):
                if name in centres[i - 1] and name in centres[i + 1]:
                    pa = float(np.linalg.norm(centres[i + 1][name] - 2.0 * centres[i][name] + centres[i - 1][name])) \
                        * fps ** 2
                    if pa > pamax:
                        add(f"trajectory:prop_acceleration.{name}", "P1", "m/s^2", i, pa - pamax)
        midfoot = bal.get("com_over") == "midfoot" and "tol_H" in bal and \
            {"sole.L", "sole.R"} <= {c.site for c in solver.active_supports()}
        floor_allowed = set(solver.allowed["floor"]) | (set(solver.allowed["mat"]) if mat else set())
        # P0 contacts: anchors, height band, flatness, the pad, and on the keypose that placed
        # them the params' placement and the patch direction (active contacts only)
        for c in solver.active_supports():
            key = f"contact:{c.site}@{c.on}"
            pts = np.stack([b.points(body, local)[0] for body, local in model.patch(c.site)])
            site = b.site_xpos[0, model.sites[c.site]]
            h = solver.support_heights(c, pts)
            if solver.rounded(c) is not None:
                h = np.append(h, solver.support_heights(c, site))
            if c.lock == "none":
                if h.min() > hi_band:
                    add(key, "P0", "m", i, h.min() - hi_band)          # touching only: it must touch
            else:
                a = sol.anchors[c.anchor]
                dev = float(np.max(np.linalg.norm(pts - a, axis=-1))) if c.lock == "full" else \
                    float(np.linalg.norm(site - a))
                if dev > slip:
                    add(key, "P0", "m", i, dev - slip)
            if h.min() < lo_band:
                add(key, "P0", "m", i, lo_band - h.min())
            if c.lock == "full" and np.ptp(h) > flat:
                add(key, "P0", "m", i, float(np.ptp(h)) - flat)       # a full lock keeps the patch flat
            if c.prop is not None:
                out = float(np.max(solver.pad_excess(c, pts)))
                if out > pad_tol:
                    add(key + ":on_pad", "P0", "m", i, out - pad_tol)
            if placing(c.anchor, i):
                pl = p.placement.get(c.anchor, {})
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
        if poses.fitted(p):
            for limb, s in poses.clearance(p, frame=i):
                low = min(float((x - o) @ nrm) for x in (b.points(bd, lc)[0] for bd, lc in free_limbs.patch(model, limb, s))
                          for o, nrm in [free_limbs.surface_under(solver.static_pads(), x)])
                if low < -th("contact", "free_limb_depth_max_m"):
                    add(f"clear:{limb}.{s}", "P0", "m", i, -low - th("contact", "free_limb_depth_max_m"))
        for c in solver.active_bearing():
            # bar on the upper back: the closest patch point within the band of the shaft's
            # surface, every patch point within the slip of its anchor in the bar's frame, and on
            # the keypose that placed it, the bar on top of the patch
            key = f"contact:{c.site}@{c.on}"
            pts_b, dist, loc = solver._bearing_points(b, c)
            if placing(c.site, i):
                top = solver._upper_edge(c)
                up = solver.bearing_up(b, c)[0]
                off = solver.grip_frame(b)[0][0] - pts_b[0, top].mean(axis=0)
                lift = float(off @ up)
                r = model.props[solver.bar].data["geoms"][0][3] + settings.BEARING_CLEARANCE_M
                if c.site != bar_places.UPPER_BACK:
                    ax = solver.grip_frame(b)[1][0]
                    off, up = off - (off @ ax) * ax, up - (up @ ax) * ax
                    lift, r = float(off @ up), float(np.linalg.norm(off) * np.linalg.norm(up))
                need = np.cos(np.radians(solver.bearing_tilt(c) + ORIENT_AUDIT_TOLERANCE_DEG)) * r
                if lift < need:
                    add(key + ":on_top", "P0", "m", i, need - lift)
            dmin = float(dist[0].min())
            lo_b, hi_b = bar_places.gap_band(c.site, lo_band, hi_band)
            if dmin < lo_b or dmin > hi_b:
                add(key, "P0", "m", i, lo_b - dmin if dmin < lo_b else dmin - hi_b)
            dev = float(np.max(np.linalg.norm(loc[0] - sol.anchors[c.site], axis=-1)))
            if dev > slip:
                add(key, "P0", "m", i, dev - slip)
            # a place on the midline has the bar's middle on it; an elbow has its own half of the bar
            if c.site[-2:] not in (".L", ".R") and placing(c.site, i) and abs(float(loc[0, :, 0].mean())) > slip:
                add(key + ":centred", "P0", "m", i, abs(float(loc[0, :, 0].mean())) - slip)
        if solver.bar_held():
            c, ax, wdt = solver.grip_frame(b)
            palms = any(c_.prop == solver.bar for c_ in solver.active_grips())
            if palms and p.grip_half_width_m is not None and abs(wdt[0] - 2 * p.grip_half_width_m) > 2 * slip:
                add(f"contact:grip@prop.{solver.bar}", "P0", "m", i, abs(wdt[0] - 2 * p.grip_half_width_m) - 2 * slip)
            if solver.centred_bar and placing(f"grip@prop.{solver.bar}", i) and abs(float(c[0, 0])) > slip:
                add(f"contact:grip@prop.{solver.bar}:centre", "P0", "m", i, abs(float(c[0, 0])) - slip)
            for s in SIDES if palms and "hands" not in model.props[solver.bar].data else ():
                g = b.site_xmat[0, model.sites[f"grip_axis.{s}"]][[2, 5, 8]]
                ang = np.degrees(np.arccos(min(1.0, abs(float(g @ ax[0])))))
                if ang > th("contact", "grip_axis_angle_max_deg"):
                    add(f"contact:palm_center.{s}@prop.{solver.bar}.shaft", "P0", "deg", i,
                        ang - th("contact", "grip_axis_angle_max_deg"))
            if model.props[solver.bar].kind == "barbell" and not p.symmetric:
                for name, x, most in (("level", ax[0, 2], "bar_tilt_max_deg"), ("turn", ax[0, 1], "bar_turn_max_deg")):
                    off = float(np.degrees(np.arcsin(min(1.0, abs(float(x))))))
                    if off > th("balance", most) and not (name == "turn" and turned_on_purpose(p.keyposes)):
                        add(f"bar:{name}.{solver.bar}", "P3", "deg", i, off - th("balance", most))
            pr = model.props[solver.bar].data.get("plate_radius_m")
            if pr and pr - float(c[0, 2]) > overlap:
                add(f"collision:prop.{solver.bar}|floor", "P0", "m", i, pr - float(c[0, 2]) - overlap)
            bp = p.bar_path or {}
            for kp in sorted(kf.get(i, ())) if bp.get("kind") == "j_curve" else ():
                if kp not in ("top", "bottom"):
                    continue
                # the ends of a bench J: the bar's place along the body within the bar path's
                # tolerance, its gap to the chest within the contact band
                off = solver.j_curve_offsets(b, kp)[0]
                tol = th("balance", "bar_path_tolerance_H") * solver.H
                dev = abs(float(off[0])) - tol
                if kp == "bottom":
                    dev = max(dev, lo_band - float(off[1]), float(off[1]) - hi_band)
                if dev > 0:
                    add(f"prop.{solver.bar}.path", "P3", "m", i, dev)
            if bp.get("kind") == "vertical" and bp.get("over") == "midfoot":
                mid = 0.5 * (b.site_xpos[0, model.sites["midfoot.L"]] + b.site_xpos[0, model.sites["midfoot.R"]])
                dev = float(np.linalg.norm((c[0] - mid)[:2] + np.array([0.0, solver.bar_ahead()])))
                tol = th("balance", "bar_path_tolerance_H") * solver.H
                if dev > tol:
                    add(f"prop.{solver.bar}.path", "P3", "m", i, dev - tol)
        for kp in sorted(kf.get(i, ())):
            if bar_head_path.side_of(solver, kp):
                dev = float(bar_head_path.offsets(solver, b, kp).max())
                if dev > th("balance", "bar_beside_head_tolerance_m"):
                    add(f"prop.{solver.bar}.path", "P3", "m", i, dev - th("balance", "bar_beside_head_tolerance_m"))
        dp = p.dumbbell_path or {}
        for kp in sorted(kf.get(i, ())) if dp else ():
            if kp not in (dp["rack"], dp["lockout"]):
                continue
            # the ends of a dumbbell press path: each declared offset within the bar path's tolerance
            for dn in sorted(dp["sides"].values()):
                off = solver.dumbbell_path_offsets(b, kp, dn)
                if off is None or not off.shape[1]:
                    continue
                dev = float(np.max(np.abs(off[0]))) - th("balance", "bar_path_tolerance_H") * solver.H
                if dev > 0:
                    add(f"prop.{dn}.path", "P3", "m", i, dev)
        # P0 non-penetration: held props, the floor (or the mat), proxy pairs
        P1, P2 = geometry.capsule_ends(b.geom_xpos[:, solver.geom_ids], b.geom_xmat[:, solver.geom_ids],
                                       solver.geom_half)
        parts = solver.held_parts(b)
        if parts:
            lim = solver.prop_limits(parts)
            dist = solver.held_distances(parts, P1, P2)[0]
            for k, (name, *_) in enumerate(parts):
                d = dist[k]
                over = -d - lim[k]
                j = int(np.argmax(over))
                if over[j] > 0:
                    add(f"collision:{name}|{solver.geoms[j][1]}", "P0", "m", i, over[j])
            pairs = solver.prop_pairs(parts)
            if pairs:
                dd = solver.prop_pair_distances(parts, pairs)[0]
                pp = th("collision", "prop_pair_overlap_max_m")
                for k, (a, c) in enumerate(pairs):
                    if -dd[k] > pp:
                        add(f"collision:{parts[a][0]}|{parts[c][0]}", "P0", "m", i, float(-dd[k] - pp))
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
        solver.audit_equipment(b, i, add, placing, P1, P2)
        solver.audit_machines(b, i, add, P1, P2)
        solver.audit_rests(b, i, add)
        solver.audit_supports(b, i, add, P1, P2)
        for box in solver.pad_boxes:
            # bench-like pads: a flat bench's, an adjustable bench's seat and backrest
            allow = solver.pad_allowance(model.props[box[0]].kind)
            depth = solver.pad_depths(P1, P2, box)[0]
            for k, (_, seg) in enumerate(solver.geoms):
                if depth[k] - allow[k] > 0:
                    add(f"collision:prop.{box[0]}|{seg}", "P0", "m", i, float(depth[k] - allow[k]))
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
        for nm, lo, hi in solver.limits + solver.foot_limits:
            v = float(meas[nm][0])
            if np.isnan(v):
                continue
            ex = max(float(np.squeeze(solver.limit_low(nm, lo, meas))) - v, v - hi)
            if ex > tol_rom:
                add(f"rom:{nm}", "P1", "deg", i, ex - tol_rom)
        # P2 torque (every frame, though the rows are keypose rows) and balance
        tq = solver.torque.values(solver.torque.active(q))
        for (label, _, _, _, _), v, line in zip(solver.torque.entries, tq, solver.torque.fail_lines(q)):
            if v > line:
                add(label, "P2", "N m", i, v - line)
        com = solver.balance_com(b)[0, :2]
        sp = solver.support_points(b)
        if solver.special:                           # a machine beside them or not (gates.supports)
            dist = solver.held_still(b)
            if dist < margin:
                add("balance:com_over_support", "P2", "m", i, margin - dist)
        elif len(sp) >= 3 and not solver.hangs() and not solver.machine_carries():
            dist = signed_distance(solver.guided(b, com[None], sp[:, :2].mean(axis=0))[0], geometry.hull(sp[:, :2]))
            if dist < margin:
                add("balance:com_over_support", "P2", "m", i, margin - dist)
        if midfoot:
            mid = 0.5 * (b.site_xpos[0, model.sites["midfoot.L"]] + b.site_xpos[0, model.sites["midfoot.R"]])[:2]
            dev = float(np.linalg.norm(solver.guided(b, com[None], mid)[0] - mid))
            tol = float(bal["tol_H"]) * solver.H
            if dev > tol:
                add("balance:com_over_midfoot", "P2", "m", i, dev - tol)
        # P3: symmetry and the posture's bands (P3a), the hard targets on their keyposes and the
        # eased interpolation on transition frames; weighted targets as weighted P3 items
        if p.symmetric:
            for k, nm in enumerate(names):
                if p.arms_differ and nm[:-2] in grip_mod.ARM_DOFS:
                    continue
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
        if p.arms_differ and (p.symmetric or p.mirrored_arms):
            # the hands' types are a preference of the solver (P4), but two hands that were meant to face
            # opposite ways and do not are another exercise
            windows = tables.load("couplings")["couplings"]["pronation_by_grip"]["grips"]
            for c in solver.active_grips():
                w = windows[grip_mod.types(p.params)[c.site[-1]]]
                v = joints[i, names.index(f"forearm_pro.{c.site[-1]}")]
                over = max(w["min"] - v, v - w["max"])
                if over > ang_tol:
                    add(f"grip:type.{c.site[-1]}", "P3", "deg", i, over - ang_tol)
        if p.mirrored_arms:
            for k, nm in enumerate(names):
                if nm.endswith(".L") and nm.startswith(ARM_PREFIXES) and not (
                        p.arms_differ and nm[:-2] in grip_mod.ARM_DOFS):
                    dv = abs(joints[i, k] - float(np.degrees(q[model.qadr[nm[:-2] + ".R"]])))
                    if dv > sym_max:
                        add(f"symmetry:arms.{nm[:-2]}", "P3", "deg", i, dv - sym_max)
        mode_i = loop_modes.get(i)
        if mode_i is not None:
            for k, qa in zip(solver.loop_q, solver.loop_q):
                dv = abs(float(np.degrees(q[qa] - mode_i["prior"][qa])))
                if dv > ang_tol:
                    nm = next(n for n in names if model.qadr[n] == qa)
                    add(f"loop:arms.{nm}", "P3", "deg", i, dv - ang_tol)
        if i in scap_env:
            lo, hi = scap_env[i]
            for nm in solver.scap_names:
                k = model.qadr[nm]
                ex = float(np.degrees(max(lo[k] - q[k], q[k] - hi[k])))
                if ex > ang_tol:
                    add(f"scapula:set.{nm}", "P3", "deg", i, ex - ang_tol)
        sp_i = next(s for s in p.timing.spans if s.start <= i <= s.end)
        kps = {sp_i.keypose} if i in kf else {sp_i.source, sp_i.keypose}
        bands = p.posture_bands([nt for kp in sorted(kps) for nt in p.keyposes.get(kp, {}).items()])
        for dof, bd in sorted(bands.items()):
            for nm in ([f"{dof}.{s}" for s in SIDES] if f"{dof}.L" in model.dadr else [dof]):
                v = float(np.degrees(q[model.qadr[nm]]))
                ex = max(bd["min"] - v, v - bd["max"])
                if ex > ang_tol:
                    add(f"posture:{p.posture}.{nm}", "P3", "deg", i, ex - ang_tol)
        square = p.posture_entry().get("square")
        if square and not p.symmetric:
            ml = b.xmat[0, model.segments["pelvis"]].reshape(3, 3)[:, 0]
            for name, x in (("turned", ml[1]), ("tipped", ml[2])):
                off = float(np.degrees(np.arcsin(min(1.0, abs(float(x))))))
                if off > square + ang_tol:
                    # a preference the spec may override (P4 row): listed, never blocking
                    add(f"posture:{p.posture}.square.{name}", "P3", "deg", i, off - square - ang_tol, weighted=True)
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
                    over = max(t.lo - v if t.lo is not None else -np.inf, v - t.hi if t.hi is not None else -np.inf)
                    dev = max(dev, over)
                    if dev > tol:
                        # a bound passed blocks, also next to a weighted value, and so does a weighted
                        # value missed by more than a preference explains (targets gate)
                        add(f"target:{kp}.{name}", "P3", unit, i, dev - tol, weighted=not t.hard and over <= tol and
                            dev <= targets_gate.far(t.w, unit, solver.H))
    out = param_items(p)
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

def param_items(problem: Problem) -> list:
    """One blocking P3 item per param of the spec the solver does not use (problem.unused_params):
    a path, a depth, a placement or a field it has no rule for. Design 5.3 leaves no room for a
    silent unmet objective, and a motion that ignores part of its spec is not the motion the spec
    describes, so it cannot be qa_green (design 7.1) whatever the gates say about the rest. No
    frames, no residual: the param is not measured, it is not applied."""
    return [{"target": f"param:{name}", "priority": "P3", "residual": None, "unit": "param", "frame_ranges": [],
             "gate": "solver", "check": "param", "blocking": True} for name in problem.unused_params]


# ------------------------------------------------------------------ emission

def emit(problem: Problem, sol: Solution) -> CompiledMotion:
    model = problem.model
    n = len(sol.frames)
    root_pos = np.array([q[0:3] for q in sol.frames])
    root_quat = np.array([q[3:7] / np.linalg.norm(q[3:7]) for q in sol.frames])
    joints = {name: np.array([np.degrees(q[model.qadr[name]]) for q in sol.frames]) for name in model.dof_names}
    prop_poses = {}
    tracks = sol.diagnostics.get("machines", {})              # name -> (config, positions, quaternions)
    for name, cfg in problem.props.items():
        if name in problem.static_poses:
            pos, quat = problem.static_poses[name]
            prop_poses[name] = (np.repeat(pos[None], n, 0), np.repeat(quat[None], n, 0))
        elif name in tracks:
            prop_poses[name] = tracks[name][1:]
        elif "hands" in model.props[name].data:
            poses = [compose.held_prop(model, q, name) for q in sol.frames]
            prop_poses[name] = (np.array([p for p, _ in poses]), np.array([r for _, r in poses]))
        elif cfg["kind"] == "barbell":
            poses = [compose.bar_on_body(model, q, name, problem.contacts) for q in sol.frames]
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
    dp = {k: v for k, v in problem.dumbbell_path.items()} if problem.dumbbell_path else None
    return CompiledMotion(fps=float(problem.timing.fps), root_pos=root_pos, root_quat=root_quat, joints=joints,
                          prop_poses=prop_poses, props={k: dict(tracks[k][0] if k in tracks else sol.diagnostics.get("props", {}).get(k, v))
                                                        for k, v in model.props_config.items()},
                          contacts=contacts, phases=phases, motion_key=problem.motion_key, slug=problem.slug,
                          profile=problem.profile, families=list(problem.families), posture=problem.posture,
                          symmetric=problem.symmetric, bar_path=bp, targets=targets, wrist_moves=sorted(problem.wrist_moves),
                          balance=_balance_of(problem), dumbbell_path=dp, calibration=model.calibration,
                          grip=grip_mod.carried(problem.params), declared=bar_places.declared(problem.params, problem.unused_params),
                          dynamics=problem.dynamics.carried() if problem.dynamics else None)


def _balance_of(problem: Problem):
    """The spec's balance block as the compiled motion carries it (the balance gate judges it)."""
    bal = problem.balance or {}
    if bal.get("com_over") not in ("midfoot", "base_of_support"):
        return None
    return {k: bal[k] for k in ("com_over", "tol_H") if k in bal}
