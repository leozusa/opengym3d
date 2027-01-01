"""Posture seeds of the equipment in titere_motion.model.equipment (run.seed and run.solve_keyposes).

    held props with their own frame    standing: the lower body and the trunk incline as run's standing
                                       seed, the arms by a least-squares fit of the first keypose's own
                                       arm targets with the hands where the prop puts them
                                       (seated or lying, the same arm fit on that posture's body)
    posture hanging, arm_support       the hands on a static bar: the same arm fit, the trunk's pitch
                                       with it, the hips and knees at the keypose's targets, the body
                                       placed so that the hands are on the bar and its centre of mass is
                                       under it (between the bars). Every keypose starts from its own
                                       fit: the arms carry the body from one to the next, and solved
                                       from the pose before the top of a pull-up stopped half way

Deterministic: fixed starts, the best fit wins, ties to the earliest.
"""

from __future__ import annotations

import numpy as np

from titere_motion import grip, skeleton, tables
from titere_motion.model import equipment
from titere_motion.motion import compose
from titere_motion.solver import geometry, settings

SIDES = ("L", "R")
HOLD_POSTURES = ("hanging", "arm_support")
HOLD_ROOM_DEG = 6.0          # how far a seed on a static bar stays inside the shoulder's limits
ARM_DOFS = ("scap_abduction", "scap_elevation", "gh_plane_of_elevation", "gh_elevation", "gh_axial_rot",
            "elbow_flex", "forearm_pro", "wrist_flex", "wrist_dev")
# starting arms (ARM_DOFS order): hanging, elbows bent in front, raised in front, at the chest, out to
# the side, overhead, a retracted shoulder, overhead and bent
STARTS = ((0.0, 0.0, 80.0, 8.0, -80.0, 10.0, 0.0, 0.0, 0.0),
          (0.0, 0.0, 80.0, 10.0, -80.0, 95.0, 40.0, 0.0, 0.0),
          (5.0, 0.0, 80.0, 55.0, -80.0, 15.0, 40.0, 0.0, 0.0),
          (0.0, 0.0, 60.0, 30.0, -50.0, 125.0, 0.0, 0.0, 0.0),
          (0.0, 0.0, 15.0, 55.0, -15.0, 15.0, 40.0, 0.0, 0.0),
          (0.0, 15.0, 60.0, 112.0, -70.0, 10.0, 60.0, 0.0, 0.0),
          (-15.0, 0.0, -50.0, 35.0, 40.0, 90.0, 0.0, 0.0, 0.0),
          (-10.0, 0.0, 30.0, 50.0, -60.0, 120.0, 60.0, 0.0, 0.0))
# and for a dumbbell held by its end in both hands: behind the head, and overhead
END_HOLD_STARTS = ((0.0, 12.0, 65.0, 105.0, -140.0, 105.0, 30.0, -20.0, 0.0),
                   (0.0, 12.0, 65.0, 108.0, -140.0, 10.0, 60.0, -45.0, 0.0))
ARM_MEASURES = ("shoulder_rot", "shoulder_plane", "shoulder_flex", "shoulder_ext", "shoulder_abd", "elbow_flex",
                "forearm_pro", "wrist_flex", "wrist_ext", "wrist_ulnar_dev", "scap_retract", "scap_elev", "forearm_incl")


def both(**dofs) -> dict:
    return {f"{k}.{s}": v for k, v in dofs.items() for s in SIDES}


def applies(solver) -> bool:
    return bool(solver.holds) or any("hands" in solver.model.props[n].data for n in solver.model.props)


def reseeds(solver) -> bool:
    """Whether every keypose starts from a fit of its own."""
    return bool(solver.holds) and solver.p.posture in HOLD_POSTURES


def _mid(targets: dict, name: str, default: float) -> float:
    t = targets.get(name) or targets.get(f"{name}.L") or targets.get(f"{name}.R")
    if t is None:
        return default
    if t.v is not None:
        return float(t.v)
    return float(np.mean([x for x in (t.lo, t.hi) if x is not None]))


def seed(solver, targets: dict) -> np.ndarray | None:
    """Seed of a keypose, or None when the spec uses none of this equipment (or lies or sits: those
    seeds place the body and ``with_arms`` its arms)."""
    if not applies(solver):
        return None
    if solver.p.posture in HOLD_POSTURES:
        return _on_bars(solver, targets)
    if solver.p.posture not in (None, "standing"):
        return None
    model = solver.model
    knee, trunk = _mid(targets, "knee_flex", 0.0), _mid(targets, "trunk_incl", 0.0)
    knee = max(knee, 0.0)
    ankle = min(0.5 * knee, 30.0)
    hip = _mid(targets, "hip_flex", trunk + knee - ankle)
    j = {**compose.zero_joints(), **both(knee_flex=knee, ankle_dorsi=ankle, hip_flex=hip)}

    def place(jj, _x):
        pos, quat = compose.feet_anchor(model, jj)
        return model.qpos(pos, quat, jj)

    from titere_motion.solver.run import _lean_over_midfoot

    best = _fit(solver, targets, j, place)
    return _lean_over_midfoot(solver, {**j, **best[0]})


def with_arms(solver, targets: dict, q: np.ndarray) -> np.ndarray:
    """A seated or lying seed with its arms fitted to a held prop that has its own frame (what a cable or a
    band pulls, a kettlebell), the rest of the body as it is; any other seed comes back unchanged."""
    if not solver.held_general():
        return q
    model = solver.model
    j = {n: float(np.degrees(q[model.qadr[n]])) for n in model.dof_names}

    def place(jj, _x):
        return model.qpos(q[:3], q[3:7], jj)

    arms, _ = _fit(solver, targets, j, place)
    return place({**j, **arms}, None)


def on_the_rail(solver, q: np.ndarray) -> np.ndarray:
    """A standing seed with a guided bar brought to its rail: the legs lean at the ankles (tenths of a
    degree, 25 at most) and the hips turn as much the other way, so the trunk, the arms and the bar on them
    keep their attitude. Started over its feet with the rail 13 cm behind them, the body reached it by
    leaning the trunk back 12 deg. Any other seed comes back as it is."""
    guide = solver.model.props[solver.bar].data.get("guide") if solver.bar else None
    if guide is None:
        return q
    model = solver.model
    j = {n: float(np.degrees(q[model.qadr[n]])) for n in model.dof_names}

    def pose(lean):
        jj = {**j, **{f"ankle_dorsi.{s}": j[f"ankle_dorsi.{s}"] - lean for s in SIDES},
              **{f"hip_flex.{s}": j[f"hip_flex.{s}"] + lean for s in SIDES}}
        return model.qpos(*compose.feet_anchor(model, jj), jj)

    def off(lean):
        centre = solver.grip_frame(solver.kin.batch(pose(lean), perturb=False))[0][0]
        return float((centre - guide[0]) @ guide[1])

    a, b = -25.0, 25.0
    fa = off(a)
    if fa * off(b) > 0:
        return pose(a if abs(fa) < abs(off(b)) else b)
    while b - a > 0.1:
        m = 0.5 * (a + b)
        a, b = (m, b) if off(m) * fa > 0 else (a, m)
    return pose(round(0.5 * (a + b), 1))


def _on_bars(solver, targets: dict) -> np.ndarray:
    model = solver.model
    c = next(iter(solver.active_holds()), solver.holds[0])
    centre = solver.p.static_poses[c.prop][0]
    knee, hip = _mid(targets, "knee_flex", 0.0), _mid(targets, "hip_flex", 0.0)
    j = {**compose.zero_joints(), **both(knee_flex=knee, hip_flex=hip, ankle_dorsi=-20.0)}
    lumbar = _mid(targets, "lumbar_flex", 0.0)
    j["lumbar_flex"] = lumbar

    def place(jj, x):
        q = model.qpos(np.zeros(3), compose.axis_angle_quat((1.0, 0.0, 0.0), float(x[0])), jj)
        d = model.forward(q)
        palms = [d.site_xpos[model.sites[f"palm_center.{s}"]].copy() for s in SIDES]
        q[0:3] += centre - 0.5 * (palms[0] + palms[1])
        return q

    # the pull-up bar crosses above the body, dip bars lie beside it: start near the right shoulders
    single = model.props[c.prop].data["layout"] == "single" or solver.p.posture == "hanging"
    starts = [STARTS[k] for k in ((5, 7, 3) if single else (0, 6, 1))]
    arms, x = _fit(solver, targets, j, place, starts=starts, pitch=True)
    return place({**j, **arms}, x)


def _fit(solver, targets: dict, joints: dict, place, starts=STARTS, pitch: bool = False):
    """(arm joints, extra variables) of the least-squares arm fit. ``place(joints, extra)`` gives the
    pose; with ``pitch`` the trunk's pitch (deg) is fitted too and the body balances on its hands."""
    from scipy.optimize import least_squares

    model = solver.model
    active = [n for n in solver.held_general()]
    one = next((model.props[n].data["hands"] for n in active if len(model.props[n].data["hands"]) == 1), None)
    held = {s for n in active for s in model.props[n].data["hands"]} | {c.site.split(".")[1] for c in solver.holds}
    side = "L" if "L" in held or not held else (one or "L")
    lo = np.array([model.range_deg[f"{k}.{side}"][0] for k in ARM_DOFS]) + 1.0
    hi = np.array([model.range_deg[f"{k}.{side}"][1] for k in ARM_DOFS]) - 1.0
    k_x = 1 if pitch else 0
    lo, hi = np.concatenate([lo, [-60.0] * k_x]), np.concatenate([hi, [60.0] * k_x])
    # hanging, the arms lie near the ends of the shoulder's range (and its flexion wraps at 180 deg): a seed on
    # an end leaves the frames no way to swing past it, and they snapped onto the next keypose
    room = {"shoulder": HOLD_ROOM_DEG, "scap": HOLD_ROOM_DEG} if pitch else {}
    limits = [(nm, a + room.get(nm.split("_")[0], 1.0), b_ - room.get(nm.split("_")[0], 1.0))
              for nm, a, b_ in solver.limits if nm.endswith(f".{side}") and nm.split(".")[0] in ARM_MEASURES]
    wanted = [(name if name[-2:] in (".L", ".R") else f"{name}.{side}", t) for name, t in sorted(targets.items())
              if skeleton.measure_of(name) in ARM_MEASURES and not name.endswith(".R" if side == "L" else ".L")]
    central = [(name, t) for name, t in sorted(targets.items()) if name in ("trunk_incl", "pelvis_tilt")] if pitch else []
    cpl = tables.load("couplings")["couplings"]
    wrist = solver.wrist_windows(side)
    windows = [(m, wrist[m]["min"], wrist[m]["max"]) for m in wrist]
    by_grip = equipment.table()["fixed_bar"]["forearm_pro_by_grip"] if solver.holds else cpl["pronation_by_grip"]["grips"]
    g_win = by_grip.get(grip.types(solver.p.params)[side])
    facing = solver.holds and solver.palm_facing(solver.kin.batch(solver.model.rest_qpos(), perturb=False),
                                                 solver.holds[0]) is not None
    if g_win is not None:
        windows.append(("forearm_pro", g_win["min"], g_win["max"]))
    two = bool(solver.bar) or len(solver.holds) == 2
    hw = solver.p.grip_half_width_m if two else None
    # one hand's place is free: unless the spec says how far out the arm goes, the nearest to the side
    abd_declared = any(skeleton.measure_of(name) == "shoulder_abd" for name, _ in wanted)
    parallel = [model.props[c.prop].data for c in solver.holds if model.props[c.prop].data["layout"] == "parallel"]
    if parallel:
        hw = 0.5 * parallel[0]["spacing_m"]
    sg = 1.0 if side == "L" else -1.0

    def arm(x):
        out = both(**dict(zip(ARM_DOFS, (float(v) for v in x))))
        out.update(both(scap_upward_rot=0.5 * max(float(x[3]), 0.0)))
        return out

    def off(t, v, w):
        out = []
        if t.v is not None:
            out.append(w * (v - t.v))
        if t.lo is not None or t.hi is not None:
            out.append(0.05 * (max(0.0, v - t.hi if t.hi is not None else 0.0) + max(0.0, t.lo - v if t.lo is not None else 0.0)))
        return out

    def residual(x, x0):
        q = place({**joints, **arm(x)}, x[len(ARM_DOFS):])
        b = solver.kin.batch(q, perturb=False)
        meas = solver.measures(b)
        out = []
        for nm, a, b_ in limits:
            v = float(meas[nm][0])
            out.append(0.0 if np.isnan(v) else 0.05 * (max(0.0, v - b_) + max(0.0, a - v)))
        for nm, t in wanted + central:
            v = float(meas[nm][0])
            n_out = (t.v is not None) + (t.lo is not None or t.hi is not None)
            out += [0.0] * n_out if np.isnan(v) else off(t, v, 0.02 if t.hard else 0.01 * np.sqrt(float(t.w)))
        for nm, a, b_ in windows:
            v = float(meas[f"{nm}.{side}"][0])
            out.append(0.005 * (max(0.0, v - b_) + max(0.0, a - v)))
        pc = b.site_xpos[0, model.sites[f"palm_center.{side}"]]
        g = b.site_xmat[0, model.sites[f"grip_axis.{side}"]][[2, 5, 8]]
        if hw is not None:
            out.append(2.0 * (sg * pc[0] - hw))
        elif not abd_declared:
            v = float(meas[f"shoulder_abd.{side}"][0])
            out.append(0.0 if np.isnan(v) else 1e-3 * v)
        for n in active:
            data = model.props[n].data
            if data["hands"] == "LR" and not data.get("flexible"):
                R = solver.prop_frame(b, n)[1][0]
                across = np.cross(g, R @ equipment.grip_line(data, side)[1])
                out += list(0.3 * across) if "palms_face" not in data else \
                    [0.3 * max(float(np.linalg.norm(across)) - 0.4, 0.0), 0.0, 0.0]
            turned = solver.palms_off(b, n)
            if turned is not None:
                out.append(0.02 * max(float(turned.max()) - data["palms_face"], 0.0))
        for c in solver.holds[:1]:
            out += list(0.3 * np.cross(g, solver.hold_line(c)[1]))
            if facing:
                out.append(0.3 * min(float(solver.palm_facing(b, c)[0]) - 0.5, 0.0))
        P1, P2 = geometry.capsule_ends(b.geom_xpos[:, solver.geom_ids], b.geom_xmat[:, solver.geom_ids], solver.geom_half)
        parts = solver.held_parts(b)
        if parts:
            over = -solver.held_distances(parts, P1, P2)[0] - solver.prop_limits(parts) + 2.0 * settings.PENETRATION_MARGIN_M
            out += list(3.0 * np.maximum(over, 0.0).max(axis=1))
        for _, depth in solver.static_bar_depths(P1, P2):
            out.append(3.0 * max(float(depth[0].max()), 0.0))
        if pitch:
            com = solver.system_com(b)[0]
            pts = solver.hold_points(b)
            out.append(5.0 * float(com[1] - np.concatenate(pts)[:, 1].mean()))
            out.append(2e-3 * float(x[-1]))
        return np.concatenate([out, 2e-4 * (x - x0)])

    if any("palms_face" in model.props[n].data for n in active):
        starts = tuple(starts) + END_HOLD_STARTS
    best = None
    for st in starts:
        x0 = np.clip(np.array(list(st) + [0.0] * k_x), lo, hi)
        fit = least_squares(residual, x0, bounds=(lo, hi), args=(x0,), max_nfev=80)
        if best is None or fit.cost < best.cost - 1e-12:
            best = fit
    x = np.round(best.x, 6)
    arms = arm(x)
    for s in SIDES:
        if held and s not in held:
            # a hand that holds nothing hangs by the side, its elevation plane sagittal: the same pose as
            # with every angle 0, but the arm swings forward from it and not out to the side
            arms.update({f"{k}.{s}": 0.0 for k in ARM_DOFS + ("scap_upward_rot",)})
            arms.update({f"gh_plane_of_elevation.{s}": 80.0, f"gh_axial_rot.{s}": -80.0})
    return arms, x[len(ARM_DOFS):]


def hang_shifts(solver, frames: list, modes: dict, active) -> tuple[dict, dict]:
    """zmp_shifts of a body carried by its hands alone, on a bar it hangs from or on dip bars: how far each
    transition frame of a pass should move across the line through its hands, about which they pass next
    to no moment, so that they explain the motion. The moment about that line the frame needs comes from
    its inverse dynamics (gravity, linear and angular inertia, by central differences) and a shift s of
    the body changes it by s times the bar's vertical force. Heights are the centre of mass's from the
    hands (negative in a hang)."""
    import mujoco

    from titere_motion.physics import contacts, dynamics

    model, m = solver.model, solver.model.mj
    d = mujoco.MjData(m)
    qvel, qacc = dynamics.finite_differences(m, np.array(frames), 1.0 / solver.p.timing.fps)
    need, height = {}, {}
    for i in modes:
        solver.set_active(active(i))
        b = solver.kin.batch(frames[i], perturb=False)
        held = [b.site_xpos[0, model.sites[c.site]] for c in solver.active_holds()]
        pc = np.mean(held, axis=0)
        ax = solver.hold_line(solver.active_holds()[0])[1] if len(held) == 1 else held[0] - held[1]
        ax = np.array([ax[0], ax[1], 0.0]) / np.hypot(ax[0], ax[1])
        height[i] = float(solver.system_com(b)[0, 2] - pc[2])
        f = contacts.inverse_dynamics(m, d, frames[i], qvel[i], qacc[i])[model.root_dofs]
        R = d.xmat[model.segments["pelvis"]].reshape(3, 3)
        M = R @ f[3:6] + np.cross(frames[i][0:3] - pc, f[0:3])          # about the bar, world axes
        across = np.array([-ax[1], ax[0]])
        # r x F about the bar's axis: a shift s along ``across`` adds s F_z about it
        need[i] = -(M @ ax) / f[2] * across
    return need, height


def shoulder_height(solver, q) -> float:
    b = solver.kin.batch(q, perturb=False)
    return 0.5 * float(sum(b.xpos[0, solver.model.segments[f"humerus.{s}"], 2] for s in SIDES))


# a transition is paced by the height of the body when the shoulders travel at least this far (fraction of H)
CARRY_MIN_H = 0.03
CARRY_DOFS = ARM_DOFS + ("scap_upward_rot",)
CARRY_FIT = (0.12, 0.25, 0.4, 0.55, 0.7, 0.85)       # where along the path the fit looks
CARRY_LIMIT_ROOM_DEG = 1.5
CARRY_LIMIT_WEIGHT = 0.15                             # per deg into that room
CARRY_TORQUE_SHARE = 0.8                              # of the dynamics gate's fail line, held still
CARRY_BUMPS = 3
CARRY_LEAN_M = 0.015                                  # how far the moving body may lean from its hands on dip
                                                      # bars; hanging, as far as the solver's own rows allow
CARRY_MOMENT_WEIGHT = 0.02                            # per N m of moment about the line through the hands


def _bumps(s: float) -> np.ndarray:
    """The smooth departures a joint may take from the straight blend, 0 at both keyposes."""
    u = 1.0 - 2.0 * s
    return s * (1.0 - s) * np.array([4.0, 10.4 * u, 10.0 * (5.0 * u * u - 1.0)])


class CarryPath:
    """The way of a body carried by its hands alone (a pull-up, a dip, a leg raise in a hang) between
    keyposes ``qa`` and ``qb``.

    Such a body must keep its centre of mass at its hands all the way. A blend of the keyposes' joints
    swings it 11 cm (a pull-up) to 19 cm (a dip) away half way and raises it in very unequal steps:
    the frames spent the phase fighting their own reference and jerked onto the keypose; intermediate
    poses solved one by one did not agree with each other. The path is that blend plus CARRY_BUMPS smooth
    bumps per arm joint and of the trunk's pitch and the hips, fitted by least squares at CARRY_FIT so
    that all along it the hands stay on the bar at their width and along it, the body balances on them,
    the limits hold, no body part enters the bar and the joint torques stay within capacity; smooth by
    construction. A second
    fit adds the motion: on the phase's own frames (``alphas``, its eased progress) the body's inertia,
    linear and angular, needs no more moment about the line through the hands than their friction on
    the bar can pass. The
    frames follow it by the height of the shoulders and the joints' progress in equal parts: ``pose(h)`` is
    the pose ``h`` of the way."""

    def __init__(self, solver, qa, qb, alphas):
        from scipy.optimize import least_squares

        self.solver, self.qa, self.qb = solver, np.asarray(qa), np.asarray(qb)
        self.holds = solver.active_holds()
        self.hands = np.mean([solver.anchors[c.site] for c in self.holds], axis=0)
        m = solver.model
        self.cols = np.array([[m.qadr[f"{k}.{s}"] for s in SIDES] for k in CARRY_DOFS])
        self.hips = np.array([m.qadr[f"hip_flex.{s}"] for s in SIDES])
        self.alphas = np.asarray(alphas, float)
        # what the hands can pass by friction about the bar without any help: about 1 cm of the weight
        self.passes = 0.01 * solver.model.body_mass * equipment.G
        self.lean = solver.hang_tolerance() - 0.005 if solver.hangs() else CARRY_LEAN_M
        shape = (CARRY_BUMPS, len(CARRY_DOFS) + 2)
        x = np.zeros(shape).ravel()
        for motion in (False, True):
            self.near = x.reshape(shape)
            fit = least_squares(lambda v: self._residual(v.reshape(shape), motion), x, max_nfev=30, x_scale=10.0)
            x = np.round(fit.x, 6)
            self.c = x.reshape(shape)
            self._pace()

    def _pace(self) -> None:
        """The pose's place on the path (joint progress ``s``) at each progress of the phase ``h``."""
        solver = self.solver
        self.s = np.linspace(0.0, 1.0, 81)
        z = np.array([shoulder_height(solver, self._blend(t, self.c)) for t in self.s])
        if abs(z[-1] - z[0]) < CARRY_MIN_H * solver.H:
            self.h = self.s                                   # the body stays where it is (a leg raise)
            return
        steps = np.maximum(np.diff((z - z[0]) / (z[-1] - z[0])), 1e-6)
        # half by height, half by the joints: near straight arms equal steps of height need the elbows to start
        # at speed, equal steps of the joints hardly raise the body
        self.h = 0.5 * self.s + 0.5 * np.concatenate([[0.0], np.cumsum(steps)]) / steps.sum()

    def _blend(self, s: float, c) -> np.ndarray:
        d = _bumps(s) @ c
        q = (1.0 - s) * self.qa + s * self.qb
        q[3:7] = compose.quat_mul(compose.axis_angle_quat((1.0, 0.0, 0.0), float(d[-1])), q[3:7] / np.linalg.norm(q[3:7]))
        q[self.cols] += np.radians(d[:-2])[:, None]
        q[self.hips] += np.radians(d[-2])
        b = self.solver.kin.batch(q, perturb=False)
        q[0:3] += self.hands - np.mean([b.site_xpos[0, self.solver.model.sites[c_.site]] for c_ in self.holds], axis=0)
        return q

    def _moments(self, c) -> np.ndarray:
        """Moment (N m) about the line through the hands that the body's motion along the path needs on the
        frames of the phase (central differences, as the dynamics gate)."""
        from titere_motion.physics import contacts, dynamics

        sv = self.solver
        m = sv.model.mj
        q = np.array([self._blend(float(np.interp(a, self.h, self.s)), c) for a in self.alphas])
        qvel, qacc = dynamics.finite_differences(m, q, 1.0 / sv.p.timing.fps)
        out = []
        for i in range(1, len(q) - 1):
            f = contacts.inverse_dynamics(m, sv.torque.d, q[i], qvel[i], qacc[i])[sv.model.root_dofs]
            Rp = sv.torque.d.xmat[sv.model.segments["pelvis"]].reshape(3, 3)
            out.append(float((Rp @ f[3:6] + np.cross(q[i][0:3] - self.hands, f[0:3]))[0]))
        return np.array(out)

    def _residual(self, c, motion: bool) -> np.ndarray:
        sv = self.solver
        out = [1.5e-3 * c.ravel(), 4e-3 * c[:, -2]]
        if motion:
            out.append(8e-3 * (c - self.near).ravel())          # a small change of the path that balances
            m = self._moments(c)
            out.append(CARRY_MOMENT_WEIGHT * (0.1 * m + 0.9 * np.sign(m) * np.maximum(np.abs(m) - self.passes, 0.0)))
        for s in CARRY_FIT:
            q = self._blend(s, c)
            b = sv.kin.batch(q, perturb=False)
            meas = sv.measures(b)
            hold = self.holds[0]
            side = hold.site.split(".")[1]
            g = b.site_xmat[0, sv.model.sites[f"grip_axis.{side}"]][[2, 5, 8]]
            out.append(10.0 * (b.site_xpos[0, sv.model.sites[hold.site]] - sv.anchors[hold.site]))
            out.append(np.cross(g, sv.hold_line(hold)[1]))
            off = float(sv.system_com(b)[0, 1] - self.hands[1])
            out.append([5.0 * (off if not motion else max(abs(off) - self.lean, 0.0))])
            if hold.lock == "full":
                most = 0.8 * sv.hold_roll_max(hold)
                out.append([2.0 * max(abs(float(sv.hold_roll(b, hold)[0])) - most, 0.0)])
            r = CARRY_LIMIT_ROOM_DEG
            lim = [0.0 if np.isnan(meas[nm][0]) else max(0.0, float(meas[nm][0]) - hi + r) + max(0.0, lo + r - float(meas[nm][0]))
                   for nm, lo, hi in sv.limits if nm.endswith(f".{side}") and nm.split(".")[0] in ARM_MEASURES]
            qh = np.degrees(q[sv.hinge_q])
            stops = np.maximum(qh - sv.end_hi + r, 0.0) + np.maximum(sv.end_lo + r - qh, 0.0)
            out += [CARRY_LIMIT_WEIGHT * np.array(lim), [CARRY_LIMIT_WEIGHT * float(stops.sum())]]
            P1, P2 = geometry.capsule_ends(b.geom_xpos[:, sv.geom_ids], b.geom_xmat[:, sv.geom_ids], sv.geom_half)
            out.append([5.0 * max(float(d[0].max()), 0.0) for _, d in sv.static_bar_depths(P1, P2)])
            tq = sv.torque.values(sv.torque.active(q)) - CARRY_TORQUE_SHARE * sv.torque.fail_lines(q)
            out.append(0.01 * np.maximum(tq, 0.0))
        return np.concatenate([np.ravel(o) for o in out])

    def pose(self, h: float) -> np.ndarray:
        return self._blend(float(np.interp(h, self.h, self.s)), self.c)


def carry_paths(solver, Q: dict, active) -> dict:
    """(a, b) -> function of the progress (0 at a, 1 at b) giving the pose, for every transition of a body
    carried by its hands alone (not one whose knees are on a machine's carriage)."""
    out = {}
    if not solver.holds or not solver.p.symmetric or solver.machines:
        return out
    for sp in solver.p.timing.spans:
        a, b = sp.source, sp.keypose
        if sp.name != "to" or a == b or (a, b) in out:
            continue
        solver.set_active(active(a) & active(b))
        if not solver.active_holds() or solver.active_supports():
            continue
        tm = solver.p.timing
        alphas = [0.0, *(tm.frame(i)[2] for i in range(sp.start, sp.end + 1)), 1.0]
        out[(a, b)] = CarryPath(solver, Q[a], Q[b], [0.0, *alphas]).pose
    return out
