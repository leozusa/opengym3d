"""Starting poses of the postures the postures table gives a ``start`` (version 4 on: on one foot or
two anywhere, kneeling, on hands and knees, planks, prone, supine with free limbs, on the side,
sitting on the floor, hands behind the body), and the swing of a limb between two contacts.

One rule for all of them instead of a hand-made seed each. The base pose is the posture's own start
with the joints the keypose names at their target values and the body put down on its contacts; then
``fit`` pulls it onto everything the solver asks of that keypose (contacts, limits, balance, targets,
style) at once: the solver's own rows (Solver.rows) as one damped, weighted least-squares problem,
Gauss-Newton with a fixed number of short steps. The strict-priority solve (Solver.solve_pose) starts
from the result. From a rough pose the strict solve alone gets stuck: its first levels move the
cheapest joints to touch the contacts, and the levels below cannot leave the corner that ends in.

Every keypose is fitted, the later ones from the keypose before them: a keypose may put a foot half a
metre from where it was. No random start; the same input gives the same pose.
"""

from __future__ import annotations

import numpy as np

from titere_motion import skeleton, tables
from titere_motion.motion import compose
from titere_motion.solver import settings, support_seeds

SIDES = ("L", "R")
# measure -> (model DOF, sign), for the measures that are one hinge of the model
HINGE_OF = {
    "lumbar_flex": ("lumbar_flex", 1), "cervical_flex": ("cervical_flex", 1), "thoracic_flex": ("thoracic_flex", 1),
    **{m: (m, 1) for m in skeleton.SPINE_TURNS},
    "scap_retract": ("scap_abduction", -1), "scap_elev": ("scap_elevation", 1),
    "elbow_flex": ("elbow_flex", 1), "forearm_pro": ("forearm_pro", 1), "wrist_flex": ("wrist_flex", 1),
    "wrist_ext": ("wrist_flex", -1), "wrist_ulnar_dev": ("wrist_dev", 1),
    "hip_flex": ("hip_flex", 1), "hip_ext": ("hip_flex", -1), "hip_abd": ("hip_add", -1), "hip_rot": ("hip_rot", 1),
    "knee_flex": ("knee_flex", 1), "ankle_dorsi": ("ankle_dorsi", 1), "subtalar_inv": ("subtalar_inv", 1),
    "mtp_ext": ("mtp_ext", 1),
}
# the ends of each limb: the segments whose contacts put it down, the sites that follow its swing
LIMBS = {"foot": (("calcaneus", "toes"), ("midfoot",)), "hand": (("hand", "ulna"), ("palm_center",))}
RISE_M = 0.05                   # a swing that climbs or drops more than this goes up and over, not straight


def fitted(problem) -> bool:
    """Whether the keyposes of this posture start from its table entry and ``fit``."""
    return "start" in problem.posture_entry()


def value(t) -> float:
    """A target's value for a starting pose: its v, else the middle of its bounds or its one bound."""
    if t.v is not None:
        return float(t.v)
    if t.lo is not None and t.hi is not None:
        return 0.5 * (t.lo + t.hi)
    return float(t.lo if t.lo is not None else t.hi)


def sagittal_arms(problem) -> frozenset:
    """The sides ("L", "R") whose shoulder flexion targets go from in front of the body to behind it. Such an
    arm keeps to the sagittal plane, its elevation negative behind the body (model_geometry
    sagittal_extension); one that works behind it all the time (a dip) has its plane there."""
    if not fitted(problem):
        return frozenset()
    out = set()
    for s in SIDES:
        v = []
        own = {skeleton.measure_of(n) for kp in problem.keyposes.values() for n in kp if n[-2:] not in (".L", ".R")
               or n[-1] == s}
        if own & {"shoulder_abd", "shoulder_plane"}:
            continue                                  # the spec says which plane it moves in
        for targets in problem.keyposes.values():
            for name, t in targets.items():
                m = skeleton.measure_of(name)
                if m in ("shoulder_flex", "shoulder_ext") and (name == m or name[-1] == s):
                    v.append(value(t) if m == "shoulder_flex" else -value(t))
        if v and min(v) < 0.0 < max(v):
            out.add(s)
    return frozenset(out)


def with_targets(model, joints: dict, targets: dict, sagittal=frozenset(), turned: dict | None = None) -> dict:
    """The joints with every target that is one hinge at its value (a bound only moves a joint outside
    it), and the arm raised to its shoulder targets with a 2:1 scapulohumeral share (behind the body the
    shoulder blade adds nothing). ``sagittal``: the sides whose arm stays in the sagittal plane (sagittal_arms);
    ``turned``: side -> the shoulder's rotation (deg) of an arm whose targets do not name it, 0 without one."""
    out = dict(joints)
    arm: dict = {}
    for name, t in sorted(targets.items()):
        base = skeleton.measure_of(name)
        if base is None or t.unit != "deg":
            continue
        sides = [name[-1]] if name != base else list(SIDES)
        if base in ("shoulder_flex", "shoulder_ext", "shoulder_abd", "shoulder_plane", "shoulder_rot"):
            for s in sides:
                arm.setdefault(s, {})[base] = value(t)
            continue
        if base not in HINGE_OF:
            continue
        dof, sign = HINGE_OF[base]
        for nm in [f"{dof}.{s}" for s in sides] if f"{dof}.L" in model.dadr else [dof]:
            v = out[nm]
            if t.v is not None:
                v = sign * float(t.v)
            else:
                lo, hi = (t.lo, t.hi) if sign > 0 else (None if t.hi is None else -t.hi, None if t.lo is None else -t.lo)
                v = min(max(v, -np.inf if lo is None else lo), np.inf if hi is None else hi)
            out[nm] = float(np.clip(v, *model.range_deg[nm]))
    for s, a in arm.items():
        flex = a.get("shoulder_flex", -a["shoulder_ext"] if "shoulder_ext" in a else None)
        if flex is None and "shoulder_abd" not in a and "shoulder_rot" not in a:
            continue
        plane = a.get("shoulder_plane", 90.0 if flex is not None else 0.0)
        elev = a.get("shoulder_abd", abs(flex) if flex is not None else
                     1.5 * out[f"gh_elevation.{s}"])
        if flex is not None and flex < 0.0:
            plane, elev = (plane, 1.5 * flex) if s in sagittal else (-90.0, elev)
        out[f"gh_plane_of_elevation.{s}"] = float(np.clip(plane, *model.range_deg[f"gh_plane_of_elevation.{s}"]))
        lo, hi = model.range_deg[f"gh_elevation.{s}"]
        out[f"gh_elevation.{s}"] = float(np.clip(elev / 1.5, lo if s not in sagittal else
                                                 float(model.low_stop(f"gh_elevation.{s}", elev / 1.5, plane)), hi))
        out[f"scap_upward_rot.{s}"] = max(elev, 0.0) / 3.0 if plane > -45.0 else 0.0
        out[f"gh_axial_rot.{s}"] = float(np.clip(-a.get("shoulder_rot", (turned or {}).get(s, 0.0)) - out[f"gh_plane_of_elevation.{s}"],
                                                 *model.range_deg[f"gh_axial_rot.{s}"]))
    return out


def lying_side(problem) -> str:
    """The side a body on its side lies on: the one whose own contacts bear weight."""
    n = {s: sum(1 for c in problem.contacts if c.site.endswith(f".{s}")
                and c.site.split(".")[0] in ("forearm", "elbow", "palm_center", "hip_side", "thigh_side", "knee_side",
                                             "foot_side", "upper_arm")) for s in SIDES}
    return "R" if n["R"] > n["L"] else "L"


def base_pose(solver, targets: dict) -> np.ndarray:
    """The posture's start with the keypose's joint targets, put down on the active contacts."""
    p, model = solver.p, solver.model
    start = p.posture_entry()["start"]
    j = compose.zero_joints()
    if p.posture == "stance" and solver.bar:
        # a barbell: the arms (and a bar's place on the back) of the standing seed
        from titere_motion.solver import run
        q = run._standing_seed(solver, targets)
        j = {n: float(np.degrees(q[model.qadr[n]])) for n in model.dof_names}
    for k, v in start["joints"].items():
        for nm in [f"{k}.{s}" for s in SIDES] if f"{k}.L" in model.dadr else [k]:
            j[nm] = float(v)
    sites = {c.site for c in solver.active_supports() if solver.rounded(c) is None or solver.rounded(c)[0]["kind"] == "sphere"}
    if solver.dumbbells or solver.handle_contacts():
        # a dumbbell in the hand: the forearm turned as the grip type says
        grips = tables.load("couplings")["couplings"]["pronation_by_grip"]["grips"]
        kind = (p.params.get("grip") or {}).get("type")
        for s in SIDES if kind in grips else ():
            g = grips[kind] if "min" in grips[kind] else grips[grips[kind][s]]
            j[f"forearm_pro.{s}"] = 0.5 * (g["min"] + g["max"])
    for s in SIDES:
        if f"forearm.{s}" in sites:
            j.update({f"elbow_flex.{s}": 90.0, f"wrist_flex.{s}": 0.0, f"forearm_pro.{s}": 30.0})
            if p.posture != "side_plank":
                j[f"gh_axial_rot.{s}"] = -90.0
        if f"instep.{s}" in sites:                  # the foot pointed, on its top
            j.update({f"ankle_dorsi.{s}": -48.0, f"mtp_ext.{s}": -15.0})
    if p.posture == "kneeling":
        for s in SIDES:
            if f"sole.{s}" in sites:                # half kneeling: the front leg
                j.update({f"hip_flex.{s}": 90.0, f"knee_flex.{s}": 90.0, f"ankle_dorsi.{s}": 0.0, f"mtp_ext.{s}": 0.0})
    pitch = start["pitch"]
    if p.posture == "prone":
        # facing a pad: turned to lie along it (a raised backrest)
        n = [solver.support_frame(c)[2][:, 2] for c in solver.active_supports()
             if c.on != "floor" and c.site in ("chest", "abdomen", "pelvis_front")]
        if n:
            pitch = float(np.degrees(np.arctan2(n[0][2], n[0][1]))) if abs(n[0][1]) > 1e-9 else 90.0
    if p.posture == "supine_free" and support_seeds.back_pad(solver) is not None:
        pitch = support_seeds.pitch_on(support_seeds.back_pad(solver)[2])
    if p.posture in ("machine_seated", "machine_standing"):
        pitch = solver.back_pitch()
    roll = start["roll"]
    if roll:
        down = lying_side(p)
        roll = roll if down == "L" else -roll
        if p.posture == "side_plank":
            j.update({f"gh_elevation.{down}": 60.0, f"scap_upward_rot.{down}": 30.0})
            if f"palm_center.{down}" in sites:
                j[f"wrist_flex.{down}"] = -80.0
    for s in SIDES:
        # an arm hanging now that some keypose raises forward hangs as a flexed arm at 0 deg (the plane
        # and axial angles of a hanging arm are free, their sum is not): blended from the frontal plane
        # it swung out sideways on its way
        named = {skeleton.measure_of(n) for kp in p.keyposes.values() for n in kp if n[-2:] not in (".L", ".R")
                 or n.endswith("." + s)}
        if named & {"shoulder_flex", "shoulder_ext"} and not named & {"shoulder_abd", "shoulder_plane"} \
                and not j[f"gh_elevation.{s}"]:
            j.update({f"gh_plane_of_elevation.{s}": 90.0, f"gh_axial_rot.{s}": -90.0})
    j = lean(solver, with_targets(model, j, targets, solver.sagittal), targets)
    quat = compose.axis_angle_quat((0.0, 1.0, 0.0), roll) if roll else \
        compose.axis_angle_quat((1.0, 0.0, 0.0), pitch)
    q = model.qpos(model.anth.landmarks["midh"], quat, j)
    return put_down(solver, support_seeds.levelled(solver, q))


def lean(solver, j: dict, targets: dict) -> dict:
    """A body on its feet leaning by its trunk target: on a leg whose foot bears weight and whose hip
    and ankle no target names, the ankle takes half the knee's bend and the hip the rest and the lean. Arms
    a barbell hangs from stay vertical while the trunk leans: left along it, the bar started inside the
    thighs and the fit took it out behind them."""
    if solver.p.posture != "stance" or "trunk_incl" not in targets:
        return j
    j = dict(j)
    for s in SIDES:
        named = {n for n in targets if not n.endswith("." + ("R" if s == "L" else "L"))}
        named = {skeleton.measure_of(n) for n in named}
        if f"sole.{s}" not in {c.site for c in solver.active_supports()} or named & {"hip_flex", "hip_ext"}:
            continue
        if "ankle_dorsi" not in named:
            j[f"ankle_dorsi.{s}"] = min(0.4 * j[f"knee_flex.{s}"], 30.0)
        hip = value(targets["trunk_incl"]) + j[f"knee_flex.{s}"] - j[f"ankle_dorsi.{s}"] - j["lumbar_flex"]
        j[f"hip_flex.{s}"] = float(np.clip(hip, *solver.model.range_deg[f"hip_flex.{s}"]))
    names = {skeleton.measure_of(n) for n in targets}
    if solver.bar and solver.p.mirrored_arms and not solver.active_bearing() and \
            not any((n or "").startswith("shoulder") for n in names) and j["elbow_flex.L"] < 45.0:
        up = max(value(targets["trunk_incl"]), 0.0)
        for s in SIDES:
            j.update({f"gh_plane_of_elevation.{s}": 90.0, f"gh_elevation.{s}": max(up / 1.5, 6.0),
                      f"scap_upward_rot.{s}": up / 3.0})
    return j


def next_pose(solver, targets: dict, q: np.ndarray) -> np.ndarray:
    """The keypose before this one with this one's joint targets, turned and moved so that the
    contacts already anchored stay where they are (a rigid fit of their patches), or put down."""
    model = solver.model
    j = {n: float(np.degrees(q[model.qadr[n]])) for n in model.dof_names}
    turned, moved = None, targets
    if solver.grip_rolls_held():
        # two hands on one load keep the turn they closed on it with, and the whole arm while it is near enough to what
        # this keypose asks of it: reset, they came back on the other side of the load
        from titere_motion.solver import weight_transfer
        turned = {s: -j[f"gh_plane_of_elevation.{s}"] - j[f"gh_axial_rot.{s}"] for s in SIDES}
        arm = {n: t for n, t in targets.items() if n.startswith(("shoulder_", "elbow_"))}
        if weight_transfer.worst_miss(solver, q, arm) < settings.CARRY_MISS_DEG:
            moved = {n: t for n, t in targets.items() if n not in arm}
    j = lean(solver, with_targets(model, j, moved, solver.sagittal, turned), targets)
    out = model.qpos(q[0:3], q[3:7], j)
    slid = solver.slid(out, targets)
    if slid is not None:                           # a body or its feet on a carriage
        return slid
    b = solver.kin.batch(out, perturb=False)
    now, want = [], []
    for c in solver.active_supports():
        a = solver.anchors.get(c.anchor)
        if a is not None:
            pts = [b.points(bd, lc)[0] for bd, lc in model.patch(c.site)] if c.lock == "full" else \
                [b.site_xpos[0, model.sites[c.site]]]
            now += list(pts)
            want += list(np.reshape(a, (-1, 3)))
    for c, a in support_seeds.hands_at(solver, anchored=True):
        now.append(b.site_xpos[0, model.sites[c.site]])
        want.append(a)
    if not now:
        return put_down(solver, out)
    now, want = np.array(now), np.array(want)
    R = np.eye(3)
    if len(now) >= 3:
        U, S, Vt = np.linalg.svd((now - now.mean(axis=0)).T @ (want - want.mean(axis=0)))
        if S[1] > 1e-6:                            # points on one line leave the turn about it open
            R = Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    out[0:3] = want.mean(axis=0) + R @ (out[0:3] - now.mean(axis=0))
    out[3:7] = compose.mat2quat(R @ compose.quat2mat(out[3:7]))
    return out


def put_down(solver, q: np.ndarray) -> np.ndarray:
    """The pose moved (not turned) onto its active contacts: their patches' lowest points on their
    surfaces on average, and their sites where ``placement`` puts them (over the pad's centre for a
    contact on a prop that no placement places)."""
    b = solver.kin.batch(q, perturb=False)
    dz, dxy = [], {0: [], 1: []}
    for c in solver.active_supports():
        if solver.unset(c):
            continue
        pts = np.stack([b.points(bd, lc)[0] for bd, lc in solver.model.patch(c.site)])
        dz.append(-float(solver.support_heights(c, pts).min()) if not support_seeds.on_ball(solver, c) else
                  float(solver.support_frame(c)[1][2] - b.site_xpos[0, solver.model.sites[c.site], 2]))     # onto its top
        site = b.site_xpos[0, solver.model.sites[c.site]]
        pl = solver.p.placement.get(c.anchor, {})
        f = solver.support_frame(c)
        for ax, k in ((0, "x"), (1, "y")):
            if k in pl:
                dxy[ax].append(pl[k] - float(site[ax]))
            elif f is not None and "x" not in pl and "y" not in pl:
                dxy[ax].append(float(f[1][ax] - site[ax]))
    for c, want in support_seeds.hands_at(solver):
        # a bar or a strap in the hands: under it
        d = want - b.site_xpos[0, solver.model.sites[c.site]]
        dz.append(float(d[2]))
        dxy[1].append(float(d[1]))
    q = q.copy()
    q[2] += float(np.mean(dz)) if dz else 0.0
    for ax in (0, 1):
        if dxy[ax]:
            q[ax] += float(np.mean(dxy[ax]))
    return q


def fit(solver, q: np.ndarray, mode: dict, iters: int = settings.FIT_ITERS) -> np.ndarray:
    """The pose pulled onto all the rows of ``mode`` at once (module docstring): each step minimizes
    the weighted squares of every equality's residual and every violated inequality's excess
    (Levenberg-Marquardt: the damping falls after a step that helped and grows after one that did not)."""
    from titere_motion.solver.solve import LEVEL
    mode = {**mode, "fit": True}
    base = np.sqrt(solver.damping_weights)
    damp, best, best_q, system = settings.FIT_DAMPING, np.inf, q, None
    for _ in range(iters):
        solver._sel = {}
        A, b = [], []
        for r in solver.rows(q, mode):
            w = settings.FIT_LEVEL_WEIGHTS[LEVEL[r.level]] * np.sqrt(r.w)
            if r.kind == "le":
                bad = r.r > 0.0
                if not bad.any():
                    continue
                A.append(w * r.J[bad])
                b.append(-w * r.r[bad])
            else:
                A.append(w * r.J)
                b.append(-w * r.r)
        A, b = np.vstack(A), np.concatenate(b)
        cost = float(b @ b)
        if cost < best:
            best, best_q, system = cost, q, (A, b)
            damp = max(damp / 3.0, 1e-3)
        else:
            damp = min(damp * 4.0, 1e3)         # a step that made things worse: again, shorter
        A, b = system
        dq = np.linalg.lstsq(np.vstack([A, np.diag(damp * base)]), np.concatenate([b, np.zeros(solver.nv)]),
                             rcond=None)[0]
        n = float(np.linalg.norm(dq))
        if n > settings.FIT_MAX_STEP:
            dq *= settings.FIT_MAX_STEP / n
        if n < 1e-6:
            break
        q = solver.kin.integrate(best_q, dq)
    return best_q


def start(solver, kp: str, targets: dict, rows: list, q: np.ndarray | None) -> np.ndarray:
    """The pose the strict solve of a keypose starts from: the base pose (the first keypose) or the
    keypose before it, fitted to this keypose."""
    q = base_pose(solver, targets) if q is None else next_pose(solver, targets, q)
    return fit(solver, q, {"kp": kp, "targets": rows, "prior": q.copy(), "prior_weight": settings.FIT_PRIOR_WEIGHT})


# ------------------------------------------------------------------ centre of pressure


def outside_forces(solver, b) -> list:
    """[(point (B, 3), force (B, 3))] in N, world axes: what acts on the body and its held loads besides
    their weight and the supports (a cable, a band anchored off the body). The one place this module takes
    them from: a solver with such equipment says them in its own ``outside_forces(b)``; none without it."""
    feed = getattr(solver, "outside_forces", None)
    return [] if feed is None else feed(b)


def pressure_points(solver, frames: list) -> np.ndarray:
    """(n, 2) where the ground reaction must act on each frame of a pass for the body and its held
    loads to move as they do: from the root wrench of the inverse dynamics (gravity, inertia and the
    turning of every segment; a point mass at the centre of mass misses the moment of a trunk that
    swings, which on one foot is most of the foot's width) less what outside forces give of it
    (outside_forces) and, with a guided bar, after its rail has held the body fore and aft as far as the
    balance gate lets it (Solver.guided). At the height of the supports."""
    import mujoco

    from titere_motion.physics import contacts
    from titere_motion.physics.dynamics import finite_differences
    p, m = solver.p, solver.model.mj
    d = mujoco.MjData(m)
    q = np.array(frames)
    v, a = finite_differences(m, q, 1.0 / p.timing.fps)
    centres = []
    for i in range(len(frames)):
        solver.set_active([c.key for c in p.contacts if p.contact_active(c, i)])
        b = solver.kin.batch(q[i], perturb=False)
        heights = [solver.support_frame(c)[1][2] if c.on != "floor" else 0.0 for c in solver.active_supports()]
        centres.append(({k: x[0] for k, x in solver.prop_centres(b).items()}, float(np.mean(heights)) if heights else 0.0,
                        [(x[0], f[0]) for x, f in outside_forces(solver, b)], b if solver.bar and solver.guide() else None))
    out = np.zeros((len(frames), 2))
    for i in range(len(frames)):
        f = contacts.inverse_dynamics(m, d, q[i], v[i], a[i])[solver.model.root_dofs]
        R = compose.quat2mat(q[i, 3:7])
        F, M, r = f[:3].copy(), R @ f[3:], q[i, :3]
        held, z, pulls, rail = centres[i]
        for name, c in held.items():
            acc = np.zeros(3)
            if 0 < i < len(frames) - 1 and name in centres[i - 1][0] and name in centres[i + 1][0]:
                acc = (centres[i + 1][0][name] - 2.0 * c + centres[i - 1][0][name]) * p.timing.fps ** 2
            fp = solver.model.props[name].mass_kg * (acc + np.array([0.0, 0.0, 9.81]))
            F += fp
            M += np.cross(c - r, fp)
        for x, fp in pulls:
            F -= fp
            M -= np.cross(x - r, fp)
        dz = z - r[2]
        out[i] = r[0] + (dz * F[0] - M[1]) / F[2], r[1] + (M[0] + dz * F[1]) / F[2]
        if rail is not None:
            solver.set_active([c.key for c in p.contacts if p.contact_active(c, i)])
            pts = solver.support_points(rail)
            if len(pts):
                out[i] = solver.guided(rail, out[i][None], pts[:, :2].mean(axis=0))[0]
    return out


def narrow(poly: np.ndarray, margin: float) -> bool:
    """Whether a support polygon leaves the centre of mass less than settings.NARROW_ROOM_M of room."""
    from titere_motion.gates.balance import signed_distance
    return signed_distance(poly.mean(axis=0), poly) < margin + settings.NARROW_ROOM_M


def support_margin(poly: np.ndarray, margin: float, stepping: bool = False) -> float:
    """How far inside a support polygon the solver keeps the centre of mass: ``margin`` (the gate's plus
    a buffer), less in a polygon so narrow (one foot, the balls of the feet) that it would pin the
    centre of mass to one line: there it leaves settings.NARROW_ROOM_M either side of the middle, never
    under the gate's own margin plus 2 mm. ``stepping``: the polygon that carries the body while a foot
    moves, on the keypose before or after: near its middle, so the transition has room on every side."""
    from titere_motion.gates.balance import signed_distance
    from titere_motion.gates.common import th
    room = signed_distance(poly.mean(axis=0), poly) - (settings.STEP_ROOM_M if stepping else
                                                                        settings.NARROW_ROOM_M)
    return min(margin, max(room, th("balance", "com_margin_m") + 0.002))


def balance_shifts(solver, frames: list, modes: dict, margin: float) -> dict:
    """How far the centre of mass of each transition frame should move, along each phase a smooth
    function of time that is zero with zero slope at both keyposes, for the centre of pressure
    (pressure_points) to stay inside the support polygon by its margin on every frame: a shift S moves
    it by S - (z / g) S'', z the height of the centre of mass. s^2 (1 - s)^2 s^j, fitted by projection:
    each round asks every frame for the nearest place inside its polygon from where the last round's
    shift puts it, the keyposes at the ends (which feel half the jump of S'') included."""
    from titere_motion.solver import geometry
    zmp = pressure_points(solver, frames)
    # a one-frame spike is a jolt to smooth (the look-ahead's work), not something to lean against
    zmp[2:-2] = np.median(np.stack([zmp[k:len(zmp) - 4 + k] for k in range(5)]), axis=0)
    fps, last = solver.p.timing.fps, len(frames) - 1
    polys, height = {}, {}
    spans = {id(md["span"]): md["span"] for md in modes.values()}
    for i in {k for sp in spans.values() for k in range(sp.origin, sp.end + 1)}:
        solver.set_active([c.key for c in solver.p.contacts if solver.p.contact_active(c, i)])
        b = solver.kin.batch(frames[i], perturb=False)
        pts = solver.support_points(b)
        polys[i] = geometry.hull(pts[:, :2]) if len(pts) >= 3 else np.zeros((0, 2))
        height[i] = float(solver.system_com(b)[0, 2])
    out = {i: np.zeros(2) for i in modes}
    poly1 = np.polynomial.Polynomial
    basis = [poly1([0.0, 0.0, 1.0]) * poly1([1.0, -1.0]) ** 2 * poly1([0.0] * j + [1.0]) for j in range(SHIFT_BASIS)]
    for sp in spans.values():
        idx = np.arange(sp.origin, sp.end + 1)
        s = (idx - sp.origin) / (sp.end - sp.origin)
        B = np.stack([f(s) for f in basis], axis=1)
        D = np.stack([f.deriv(2)(s) for f in basis], axis=1) * (fps / (sp.end - sp.origin)) ** 2
        D[[0, -1]] *= 0.5
        M = B - np.array([height[i] for i in idx])[:, None] / 9.81 * D
        # the keyposes stay at rest: what the shift's acceleration does to them is kept small even where
        # their polygon has room for it, or the whole body starts with a jolt
        quiet = settings.SHIFT_QUIET * M[[0, -1]]
        z = zmp[idx]
        coef = np.zeros((SHIFT_BASIS, 2))
        if all(np.allclose(inside(z[k], polys[i], margin), z[k]) for k, i in enumerate(idx) if 0 < i < last):
            continue
        for _ in range(SHIFT_ROUNDS):
            now = z + M @ coef
            want = np.array([inside(now[k], polys[i], margin) for k, i in enumerate(idx)]) - z
            coef = np.linalg.lstsq(np.vstack([M, quiet, 1e-3 * np.eye(SHIFT_BASIS)]),
                                   np.vstack([want, np.zeros((SHIFT_BASIS + 2, 2))]), rcond=None)[0]
        for i, v in zip(idx, B @ coef):
            if i in out:
                out[i] = v
    return out


SHIFT_BASIS = 10
SHIFT_ROUNDS = 60


def inside(z: np.ndarray, poly: np.ndarray, margin: float) -> np.ndarray:
    """The point nearest ``z``, on the way to the polygon's middle, that is inside it by
    ``support_margin`` (z itself when it is, or without a polygon)."""
    from titere_motion.gates.balance import signed_distance
    if len(poly) < 3:
        return z
    room = support_margin(poly, margin)
    if signed_distance(z, poly) >= room:
        return z
    mid = poly.mean(axis=0)
    lo, hi = 0.0, 1.0
    for _ in range(20):
        t = 0.5 * (lo + hi)
        lo, hi = (lo, t) if signed_distance(z + t * (mid - z), poly) >= room else (t, hi)
    return z + hi * (mid - z)


# ------------------------------------------------------------------ limbs in the air


def clearance(problem, kp: str | None = None, frame: int | None = None) -> dict:
    """(limb, side) -> the height (m) over the floor and the pads that a foot, hand or knee without an
    active contact keeps, on a keypose or on a transition frame: settings.FREE_CLEAR_M, over the first
    settings.FREE_CLEAR_FRAMES frames from its release and before its touch-down in proportion."""
    from titere_motion.gates import free_limbs
    out = {}
    for limb in free_limbs.LIMBS:
        for s in SIDES:
            own = [c for c in problem.contacts if free_limbs.in_contact(problem.model, [c], limb, s)]

            def down(i):
                return any(problem.contact_active(c, i) for c in own)

            if any(c.active_in(kp) for c in own) if kp is not None else down(frame):
                continue
            room = settings.FREE_CLEAR_M if own or limb != "knee" else settings.FREE_REST_M
            if kp is None and own:
                k = settings.FREE_CLEAR_FRAMES
                away = min([abs(j - frame) for j in range(max(0, frame - k), min(problem.timing.n, frame + k + 1))
                            if down(j)] or [k])
                room *= min(away, k) / k
            out[(limb, s)] = room
    return out



def swings(problem) -> dict:
    """(from keypose, to keypose) -> [(limb, side)] of the limbs in the air on that transition: on a
    contact in both keyposes, on none in between."""
    out = {}
    seg = problem.model.site_segment
    supports = [c for c in problem.contacts if c.prop is None or not problem.model.props[c.prop].movable]
    for sp in problem.timing.spans:
        if sp.name != "to" or (sp.source, sp.keypose) in out:
            continue
        a, b = sp.source, sp.keypose
        for limb, (bases, _) in LIMBS.items():
            for s in SIDES:
                own = [c for c in supports if seg(c.site) in {f"{x}.{s}" for x in bases}]
                if any(c.active_in(a) for c in own) and any(c.active_in(b) for c in own) and \
                        not any(c.active_in(a) and c.active_in(b) for c in own):
                    out.setdefault((a, b), []).append((limb, s))
    return out


def swing_dofs(problem, a: str, b: str) -> frozenset:
    """The joints that carry the limbs in the air on a transition: the leg's or the arm's own."""
    legs = ("hip_flex", "hip_add", "hip_rot", "knee_flex", "ankle_dorsi", "subtalar_inv")
    arms = ("gh_plane_of_elevation", "gh_elevation", "gh_axial_rot", "elbow_flex", "wrist_flex", "wrist_dev")
    return frozenset(f"{d}.{s}" for limb, s in swings(problem).get((a, b), ()) for d in (legs if limb == "foot" else arms))


def of_limb(row: str, dofs) -> bool:
    """Whether a target row ('knee_flex.R') is one hinge among ``dofs``."""
    base, _, side = row.partition(".")
    return base in HINGE_OF and f"{HINGE_OF[base][0]}.{side}" in dofs


def swing_point(pa, pb, h: float, arch: float) -> np.ndarray:
    """Where a limb's end is at eased progress h of its swing from pa to pb: on the straight line
    raised by an arch (highest midway, and steep at its ends: the limb leaves the surface before it
    travels), or, climbing or dropping more than RISE_M, up first and then over the edge (over it first
    and then down)."""
    pa, pb = np.asarray(pa, float), np.asarray(pb, float)
    dz = float(pb[2] - pa[2])
    up = over = h
    if dz > RISE_M:
        up, over = 1.0 - (1.0 - h) ** 3, h ** 1.5
    elif dz < -RISE_M:
        up, over = h ** 3, 1.0 - (1.0 - h) ** 1.5
    out = pa + over * (pb - pa)
    out[2] = pa[2] + up * dz + arch * np.sqrt(max(4.0 * h * (1.0 - h), 0.0))
    return out


def swing_paths(solver, Q: dict) -> dict:
    """(from, to) -> f(h): {site: world point} of the limbs in the air on each transition."""
    model = solver.model
    out = {}
    for (a, b), limbs in swings(solver.p).items():
        ends = {}
        for kp in (a, b):
            d = model.forward(Q[kp])
            ends[kp] = {f"{site}.{s}": d.site_xpos[model.sites[f"{site}.{s}"]].copy()
                        for limb, s in limbs for site in LIMBS[limb][1]}
        arch = solver.p.step_height_m if solver.p.step_height_m is not None else settings.SWING_HEIGHT_H * solver.H
        out[(a, b)] = lambda h, e=ends, a=a, b=b, arch=arch: {k: swing_point(e[a][k], e[b][k], h, arch) for k in e[a]}
    return out
