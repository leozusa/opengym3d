"""The frames of a dynamic spec (params.dynamics), all solved at once.

A quasi-static rep is solved one frame at a time: each pose is balanced on its own, and how fast the body passes
through it is judged afterwards. A jump, a swing or a step is not made of balanced poses. What has to hold is a
relation between each frame and its two neighbours: the force and the moment that move the body the way the three of them
say must be ones the ground can give. So the unknowns here are the poses of every frame of the rep together, and
one sparse least-squares problem is solved for them (Gauss-Newton on a block-banded system), the last
frame tied to the first (moved by ``dynamics.advance``), so the loop closes in speed and force as well.

Per frame, the solver's own rows (Solver.rows: contacts on their anchors, non-penetration, free limbs clear, limits,
symmetry, posture bands, the targets on the keyposes' frames), without the quasi-static ones (balance of the
centre of mass, torque of a pose held still). Across frames, from the inverse dynamics of the whole body and its
held loads, by the same differences the dynamics gate takes:

    in the air      the root wrench is zero: the centre of mass follows gravity's parabola and the angular
                    momentum is constant. The frames at the flight's ends, on the floor, lie on the same parabola
                    (the differences of the first and the last frame in the air reach them), so the speed the
                    push gives and the one the landing takes are the flight's
    on the floor    the centre of pressure inside the support polygon by a margin, a vertical force that pushes, the
                    horizontal one inside the friction pyramid, and no more twist about the vertical than friction
                    under the feet can hold
    everywhere      the joints' speeds and accelerations under the caps of the ``dynamics`` table, and their torques
                    under the capacity the gate judges them by (solver.joint_effort)

The objective, far below all that, is a smooth motion: small joint accelerations and an even ground force,
near a curve through the solved keyposes, and the weighted targets. No random start: the same spec gives the same frames."""

from __future__ import annotations

import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.linalg import solveh_banded

from titere_motion import tables
from titere_motion.gates.common import th
from titere_motion.motion import compose
from titere_motion.solver import dynamic_spec, geometry, joint_effort, poses, settings

G = dynamic_spec.G
SIDES = ("L", "R")
ANG = settings.ANGLE_SCALE_M_PER_RAD

# the numbers of this solver; part of every motion key (identity)
# how much a force (share of the weight) or a moment (share of the weight x 1 m) out of place weighs, and the most
# iterations with it: a change of pose weighs by the square of the frame rate in them, so they come in little by little
STAGES = ((1.0, 8), (5.0, 8), (25.0, 10), (100.0, 10), (300.0, 20))
# a stage goes on, this many more iterations at most, while its cost is over SETTLED: the contacts or the forces of some
# frame are still broken, and the next stage would make its heavier forces out of that
SETTLED, MORE = 10.0, 40
INNER = 6                       # rounds of the active set of the inequalities, per iteration
DAMPING = 1.0e-1
MAX_STEP = 0.35                 # largest change of one coordinate in one iteration (rad, m)
DAMPING_MIN, DAMPING_MAX = 1.0e-6, 1.0e4
STOP_GAIN = 1.0e-4              # the last steps lower the cost by less than this share of it
LEVEL_WEIGHT = {"P0": 300.0, "P1": 100.0, "P2": 0.0, "P3a": 100.0, "P3": 60.0, "P4": 1.0, "objective": 3.0}
SWING_WEIGHT = 0.1              # of the objective's: where a foot in the air passes
AGREE_SHARE = 0.15              # in the air, of that weight: the force the joints' speeds and accelerations ask for
CAP_WEIGHT = 100.0
CAP_FRACTION = 0.92             # of every speed and acceleration cap
SMOOTH_WEIGHT = 0.5             # second difference of a joint over the frames
FORCE_WEIGHT = 0.15             # the ground force away from the weight (share of the weight)
TRACK_WEIGHT = 0.05             # the curve through the keyposes
PRESSURE_WEIGHT = 0.5           # the centre of pressure away from the middle of the support (m, at the weight)
# how much closer to that curve the joints stay that turn a limb out of the plane it works in: free, a body shortened its
# legs for a landing by spreading them instead of bending the knees
TRACK_STIFF = {"hip_add": 8.0, "hip_rot": 8.0, "subtalar_inv": 2.0, "gh_plane_of_elevation": 6.0, "gh_axial_rot": 6.0}
FORCE_MIN = 0.05                # a foot on the floor pushes at least this share of the weight
FRICTION_SHARE = 0.85           # of the friction pyramid
BALANCE_BUFFER_M = 0.01         # the centre of pressure this much farther in than the gate asks
SKIPPED = ("balance:", "torque", "prior", "trajectory:")


def identity() -> dict:
    return {k: v for k, v in sorted(globals().items()) if k.isupper() and k not in ("SIDES",)}


def threshold(group: str, key: str) -> float:
    return float(tables.load("dynamics")[group][key]["value"])


def skew(v) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


class Trajectory:
    def __init__(self, solver, Q: dict):
        from titere_motion.solver import run
        self.s, self.p, self.Q = solver, solver.p, Q
        self.model = solver.model
        self.mj = self.model.mj
        self.nv = solver.nv
        self.n = self.p.timing.n
        self.m = self.n - 1                                     # frame n - 1 is frame 0 of the next rep
        self.fps = float(self.p.timing.fps)
        self.dyn = self.p.dynamics
        self.shift = np.array(self.dyn.shift)
        self.d = mujoco.MjData(self.mj)
        self.hinge = np.asarray(solver.hinge_dof)
        held = [n for n in ([solver.bar] if solver.bar else []) + solver.dumbbells]
        self.mass = float(solver.kin.total_mass + sum(self.model.props[n].mass_kg for n in held))
        self.weight = self.mass * G
        self.active = [run.frame_active(self.p, i) for i in range(self.n)]
        self.same_anchors()
        self.ref = self.reference()
        self.modes = [self.mode(i) for i in range(self.m)]
        self.stiff = np.asarray(solver.damping_weights, float).copy()
        for name in self.model.dof_names:
            self.stiff[self.model.dadr[name]] *= TRACK_STIFF.get(name.split(".")[0], 1.0)
        self.effort = joint_effort.JointEffort(self)
        self.iterations = 0

    # ------------------------------------------------------------ frames

    def at(self, q: np.ndarray, i: int) -> np.ndarray:
        """Pose of any frame, before the first and past the last one too (the rep before and the next)."""
        lap, k = divmod(i, self.m)
        if not lap:
            return q[k]
        out = q[k].copy()
        out[:3] += lap * self.shift
        return out

    def frames(self, q: np.ndarray) -> list:
        return [self.at(q, i).copy() for i in range(self.n)]

    def same_anchors(self) -> None:
        """A rep that advances ends on the contacts it began on, moved by the advance: one anchor of the two is the
        other's, the one of the contact that stands beside a sole (its place is that foot's) or the first frame's. A
        place of its own that says otherwise is refused."""
        from titere_motion.solver.dynamic_run import partner
        from titere_motion.solver.problem import ProblemError
        if not np.any(self.shift):
            return
        first = {c.site: c for c in self.s.supports if c.key in self.active[0]}
        anchors = self.s.anchors
        for c in self.s.supports:
            o = first.get(c.site)
            if c.key not in self.active[self.n - 1] or o is None or o is c or not {c.anchor, o.anchor} <= set(anchors):
                continue
            off = float(np.max(np.linalg.norm((anchors[c.anchor] - anchors[o.anchor] - self.shift).reshape(-1, 3)[:, :2], axis=1)))
            if off > 0.03:
                raise ProblemError(f"contact {c.site}: the rep ends {off:.3f} m from where it began plus dynamics.advance; "
                                   "give its last place as the first one moved by the advance, or leave it out")
            if partner(self.p, c) is not None and partner(self.p, o) is None:
                anchors[o.anchor] = anchors[c.anchor] - self.shift
            else:
                anchors[c.anchor] = anchors[o.anchor] + self.shift

    def reference(self) -> np.ndarray:
        """A smooth curve through the solved keyposes (monotone cubics in time, per coordinate), the
        flights raised by their parabola."""
        knots, base = [], None
        for k, sp in enumerate(self.p.timing.spans):
            for f in ([0 if k == 0 else sp.start, sp.end] if sp.name == "hold" else [sp.end]):
                if not knots or f > knots[-1][0]:
                    knots.append((f, self.Q[sp.keypose]))
        if knots[0][0] > 0:
            q0 = knots[-1][1].copy()
            q0[:3] -= self.shift
            knots.insert(0, (0, q0))
        base = knots[0][1]
        rows = np.zeros((len(knots), self.nv))
        for k, (_, q) in enumerate(knots):
            mujoco.mj_differentiatePos(self.mj, rows[k], 1.0, base, q)
        t = np.array([f for f, _ in knots], float)
        move = np.zeros(self.nv)
        move[:3] = self.shift
        rows[-1] = rows[0] + move                                # the same pose, moved
        k = len(t) - 1
        pad = min(2, k)
        t = np.concatenate([t[k - pad:k] - self.m, t, t[1:1 + pad] + self.m])
        rows = np.concatenate([rows[k - pad:k] - move, rows, rows[1:1 + pad] + move])
        curve = PchipInterpolator(t, rows, axis=0)(np.arange(self.m, dtype=float))
        for a, b in self.dyn.flights:
            i = np.arange(a, b + 1)
            curve[i % self.m, 2] += 0.5 * G * (i - a) * (b - i) / self.fps ** 2
        out = np.repeat(base[None], self.m, axis=0)
        for i in range(self.m):
            mujoco.mj_integratePos(self.mj, out[i], curve[i], 1.0)
        return out

    def mode(self, i: int) -> dict:
        """What Solver.rows needs to know of a frame: its keypose's targets where it is one's, else the bounds
        both keyposes around it share, and the limbs it keeps clear."""
        from titere_motion.solver.problem import Target
        p = self.p
        a, b, _, sp = p.timing.frame(i)
        if i == 0 and sp.name == "to":
            a, b, sp = None, p.timing.spans[-1].keypose, None     # the rep's last keypose, a rep earlier
        kp = b if sp is None or sp.name == "hold" or i == sp.end else None
        out = {"prior": self.ref[i], "fit": True, "clear": poses.clearance(p, frame=i)}
        if kp is not None:
            targets = p.keyposes.get(kp, {})
            return {**out, "kp": kp, "targets": [(n, t, t.v, t.hard) for n, t in targets.items()]}
        ta, tb = p.keyposes.get(a, {}), p.keyposes.get(b, {})
        rows = []
        for name in sorted(set(ta) & set(tb)):
            los, his = [], []
            for t in (ta[name], tb[name]):
                own = t.v if t.hard else None
                los.append(t.lo if t.lo is not None else own)
                his.append(t.hi if t.hi is not None else own)
            lo = None if None in los else min(los)
            hi = None if None in his else max(his)
            if lo is not None or hi is not None:
                rows.append((name, Target(name, ta[name].unit, lo=lo, hi=hi), None, True))
        out.update(kp=None, targets=rows, named=[*ta.items(), *tb.items()])
        swing = self.swings().get((a, b))
        if swing is not None and not self.dyn.in_flight(i):
            s = (i - sp.origin) / (sp.end - sp.origin)
            out["swing"] = swing(s * s * s * (10.0 - 15.0 * s + 6.0 * s * s))
        return out

    def swings(self) -> dict:
        if not hasattr(self, "_swings"):
            self._swings = poses.swing_paths(self.s, self.Q)
        return self._swings

    # ------------------------------------------------------------ dynamics

    def wrenches(self, q: np.ndarray, grad: bool = True):
        """Per frame: (force (3,) and moment about the world's origin (3,)) the surroundings must give the body and its
        loads for it to move as its frame and the two beside it say, with the derivative (6, 3, nv) in the
        three poses (before, its own, after)."""
        dt, m, nv = 1.0 / self.fps, self.m, self.nv
        step = np.zeros((m, nv))
        for i in range(m):
            mujoco.mj_differentiatePos(self.mj, step[i], dt, q[i], self.at(q, i + 1))
        centres, jacs, masses = [], [], {}
        for i in range(m):
            self.s.set_active(self.active[i])
            held = self.s.bar is not None or self.s.dumbbells
            b = self.s.kin.batch(q[i], perturb=grad) if held else None
            c = {}
            for name, x in (self.s.prop_centres(b) if held else {}).items():
                c[name] = self.s.prop_mass_centre(b, name, x)
                masses[name] = self.model.props[name].mass_kg
            centres.append({k: v[0] for k, v in c.items()})
            jacs.append({k: b.jac(v)[1] for k, v in c.items()} if grad else {})
        W, J = np.zeros((m, 6)), np.zeros((m, 6, 3, nv))
        judged = self.effort.dofs
        self.moves = []                       # per frame, for the joints' rows: velocity, acceleration, loads and derivatives
        saved = self.mj.opt.disableflags
        self.mj.opt.disableflags = saved | mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
        Dq, Dv, Da = (np.zeros((nv, nv)) for _ in range(3))
        try:
            for i in range(m):
                d = self.d
                d.qpos[:], d.qvel[:] = q[i], 0.5 * (step[i - 1] + step[i])
                d.qacc[:] = (step[i] - step[i - 1]) / dt
                mujoco.mj_inverse(self.mj, d)
                f = d.qfrc_inverse[:6].copy()
                r, R = q[i, :3], compose.quat2mat(q[i, 3:7])
                F, M = f[:3], R @ f[3:]
                W[i, :3], W[i, 3:] = F, np.cross(r, F) + M
                if grad:
                    mujoco.mjd_inverseFD(self.mj, d, 1e-6, False, Dq, Dv, Da, None, None, None, None)
                    own = Dq[:, :6].T - 2.0 / dt ** 2 * Da[:, :6].T
                    for k, D in ((0, Da[:, :6].T / dt ** 2 - Dv[:, :6].T / (2 * dt)), (1, own),
                                 (2, Da[:, :6].T / dt ** 2 + Dv[:, :6].T / (2 * dt))):
                        J[i, :3, k] = D[:3]
                        J[i, 3:, k] = skew(r) @ D[:3] + R @ D[3:]
                    about = np.stack([D[:, judged].T for D in (Da / dt ** 2 - Dv / (2 * dt), Dq - 2.0 / dt ** 2 * Da,
                                                              Da / dt ** 2 + Dv / (2 * dt))], axis=1)
                    self.moves.append((d.qvel.copy(), d.qacc.copy(), {}, about, {}))
                    J[i, 3:, 1, :3] -= skew(F)
                    J[i, 3:, 1, 3:6] -= R @ skew(f[3:])
                for name, c in centres[i].items():
                    (ca, sa), (cb, sb) = (self.beside(centres, i, k, name) for k in (-1, 1))
                    mass = masses[name]
                    fp = mass * ((cb - 2.0 * c + ca) / dt ** 2 + np.array([0.0, 0.0, G]))
                    W[i, :3] += fp
                    W[i, 3:] += np.cross(c, fp)
                    if grad:
                        self.moves[i][2][name] = fp / mass - np.array([0.0, 0.0, G])
                        push = self.moves[i][4].setdefault(name, np.zeros((3, 3, nv)))
                        for k, (Jc, g) in enumerate(((jacs[(i - 1) % m].get(name), sa), (jacs[i][name], -2.0),
                                                     (jacs[(i + 1) % m].get(name), sb))):
                            if Jc is None or not g:
                                continue
                            D = mass * g / dt ** 2 * Jc
                            push[:, k] += D
                            J[i, :3, k] += D
                            J[i, 3:, k] += skew(c) @ D
                        J[i, 3:, 1] -= skew(fp) @ jacs[i][name]
        finally:
            self.mj.opt.disableflags = saved
        return W, J

    def beside(self, centres, i: int, k: int, name: str):
        """(centre of a held prop on the frame beside, 1), or (its own centre, 0) where it is not held."""
        lap, j = divmod(i + k, self.m)
        c = centres[j].get(name)
        return (centres[i][name], 0.0) if c is None else (c + lap * self.shift, 1.0)

    def support(self, q: np.ndarray, i: int):
        """(hull (k, 2), height) of what holds the body on a frame; None in the air."""
        self.s.set_active(self.active[i])
        if not self.s.active_supports():
            return None
        pts = self.s.support_points(self.s.kin.batch(q[i], perturb=False))
        if not len(pts):
            pts = np.concatenate([np.reshape(self.s.anchors[c.anchor], (-1, 3)) for c in self.s.active_supports()
                                  if c.anchor in self.s.anchors])
        return geometry.hull(pts[:, :2]), float(pts[:, 2].mean()), pts

    def ground_rows(self, q: np.ndarray, i: int, W) -> tuple:
        """Of a frame on the floor, rows that are linear in its wrench: L (k, 6) with L W <= 0 (pressure inside the
        support, friction), the share of the force that pushes up, and the two that are zero with the centre of
        pressure in the middle of the support."""
        poly, z, pts = self.support(q, i)
        Lx = np.array([0.0, 0.0, 0.0, 0.0, -1.0, 0.0])
        Lx[0] = z                                              # force x centre of pressure, at the support's height
        Ly = np.array([0.0, z, 0.0, 1.0, 0.0, 0.0])
        Fz = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        rows = []
        if len(poly) >= 3:
            from titere_motion.gates.balance import signed_distance
            mid = poly.mean(axis=0)
            margin = threshold("balance", "pressure_margin_m") + BALANCE_BUFFER_M
            margin = min(margin, max(0.0, signed_distance(mid, poly) - 0.005))
            for k in range(len(poly)):
                a, b = poly[k], poly[(k + 1) % len(poly)]
                e = b - a
                nrm = np.array([-e[1], e[0]]) / np.linalg.norm(e)
                rows.append(-(nrm[0] * Lx + nrm[1] * Ly) + (nrm @ a + margin) * Fz)
        else:
            mid = pts[:, :2].mean(axis=0)
            for e in (Lx - mid[0] * Fz, Ly - mid[1] * Fz):
                rows += [e - 0.005 * Fz, -e - 0.005 * Fz]
        mu = FRICTION_SHARE * th("dynamics", "friction_mu")
        for sx in (1.0, -1.0):
            for sy in (1.0, -1.0):
                rows.append(0.3 * np.array([sx, sy, -mu, 0.0, 0.0, 0.0]))
        # twist about the vertical through the centre of pressure, against friction under the feet
        cop = np.array([Lx @ W, Ly @ W]) / max(W[2], 0.05 * self.weight)
        cop = poly.mean(axis=0) + np.clip(cop - poly.mean(axis=0), -0.5, 0.5)
        arm = 0.5 * mu * float(np.sqrt(np.mean(np.sum((pts[:, :2] - pts[:, :2].mean(axis=0)) ** 2, axis=1))))
        Mz = np.array([cop[1], -cop[0], 0.0, 0.0, 0.0, 1.0])
        rows += [Mz - arm * Fz, -Mz - arm * Fz]
        return np.array(rows), -0.3 * Fz, np.stack([Lx - mid[0] * Fz, Ly - mid[1] * Fz])

    # ------------------------------------------------------------ the system

    def pose_terms(self, q: np.ndarray) -> list:
        """Per frame [(J (k, nv), r (k,), equality?)] weighted, from the solver's rows."""
        out = []
        for i in range(self.m):
            s = self.s
            s._sel = {}
            s.set_active(self.active[i])
            eq, le = [], []
            for r in s.rows(q[i], self.modes[i]):
                if r.name.startswith(SKIPPED):
                    continue
                w = LEVEL_WEIGHT[r.level] * (SWING_WEIGHT if r.name.startswith("swing:") else np.sqrt(r.w))
                (eq if r.kind == "eq" else le).append((w * r.J, w * r.r))
            out.append([tuple(np.concatenate(x) for x in zip(*rows)) if rows else (np.zeros((0, self.nv)), np.zeros(0))
                        for rows in (eq, le)])
        return out

    def solve(self) -> np.ndarray:
        """Levenberg-Marquardt, in stages: a step is kept when it lowers the whole cost (every weighted equality, every
        inequality broken, the objective); one that does not is tried again, shorter. The first stage decides which
        motion it will be: where it has not settled in its own iterations it is begun again with the other way of
        shortening a step (``stage``), and the better of the two goes on."""
        q = self.ref.copy()
        self.trace, self.iterations = [], 0
        for k, (self.force, most) in enumerate(STAGES):
            start = q
            q, trace = self.stage(start, most)
            if k == 0 and not trace[min(most, len(trace) - 1)] < SETTLED:
                other, again = self.stage(start, most, damped=True)
                if again[-1] < trace[-1]:
                    q, trace = other, again
            self.trace.append(trace)
        self.cost = self.trace[-1][-1]
        return q

    def stage(self, q: np.ndarray, most: int, damped: bool = False) -> tuple:
        """(the poses, the cost after each iteration) of one stage. A step longer than MAX_STEP is cut to it; ``damped``, it is asked
        again with more damping until it fits. Cut, it keeps its direction, which reaches the better motion where the way is
        long; but where a few joints hardly count (the arms that hang with a load) they ask for whole turns, and the
        rest moves by a hundredth of what it should."""
        sys_, cost = self.linearize(q)
        trace, damp = [cost], DAMPING
        for k in range(most + MORE):
            if k >= most and cost < SETTLED:
                break
            self.iterations += 1
            dq = self.step(sys_, damp)
            big = float(np.abs(dq).max())
            while damped and big > MAX_STEP and damp < DAMPING_MAX:
                damp *= 8.0
                dq = self.step(sys_, damp)
                big = float(np.abs(dq).max())
            if big > MAX_STEP:
                dq = dq * (MAX_STEP / big)
            new = np.array([self.s.kin.integrate(q[i], dq[i]) for i in range(self.m)])
            sys_new, cost_new = self.linearize(new)
            if cost_new < cost:
                done = cost - cost_new < STOP_GAIN * cost
                q, sys_, cost, damp = new, sys_new, cost_new, max(damp / 4.0, DAMPING_MIN)
                trace.append(cost)
                if done:
                    break
            else:
                trace.append(cost)
                damp *= 8.0
                if damp > DAMPING_MAX:
                    break
        return q, trace

    def linearize(self, q: np.ndarray) -> tuple:
        """(the weighted system at ``q``, its cost)."""
        m, nv = self.m, self.nv
        terms = self.pose_terms(q)
        W, JW = self.wrenches(q)
        self.com = {}
        # weighted equalities and inequalities over (before, own, after): (frame, J (k, 3, nv), r (k,))
        eq3, le3 = [], []
        for i in range(m):
            w, D = W[i] / self.weight, JW[i] / self.weight
            if self.dyn.in_flight(i):
                # the centre of mass by the differences of its own places: the joints' speeds and accelerations say the
                # same only as far as the frames sample them, and it is the place that is seen. The moment about it
                c, Jc = self.fall(q, i)
                about = np.hstack([-skew(self.com[i][0]), np.eye(3)])
                eq3.append((i, self.force * Jc, self.force * c))
                eq3.append((i, self.force * np.einsum("ab,bcd->acd", about, D), self.force * (about @ w)))
                eq3.append((i, AGREE_SHARE * self.force * D[:3], AGREE_SHARE * self.force * w[:3]))
                continue
            L, up, mid = self.ground_rows(q, i, W[i])
            le3.append((i, self.force * np.einsum("ab,bcd->acd", L, D), self.force * (L @ w)))
            le3.append((i, self.force * np.einsum("b,bcd->cd", up, D)[None], self.force * np.array([up @ w + 0.3 * FORCE_MIN])))
            eq3.append((i, FORCE_WEIGHT * D[:3], FORCE_WEIGHT * (w[:3] - np.array([0.0, 0.0, 1.0]))))
            eq3.append((i, PRESSURE_WEIGHT * np.einsum("ab,bcd->acd", mid, D), PRESSURE_WEIGHT * (mid @ w)))
        scale = min(1.0, self.force / 100.0)
        for i, (v, a, acc, about, push) in enumerate(self.moves):
            self.s.set_active(self.active[i])
            for J, r, eq in self.effort.rows(i, q[i], v, a, acc, about, JW[i], push):
                (eq3 if eq else le3).append((i, scale * J, scale * r))
        H, g = np.zeros((m, 3, nv, nv)), np.zeros((m, nv))       # blocks (i, i), (i, i + 1), (i, i + 2)
        cost = 0.0
        for i, (e, le) in enumerate(terms):
            H[i, 0] += e[0].T @ e[0]
            g[i] += e[0].T @ e[1]
            cost += float(e[1] @ e[1]) + float(np.sum(np.maximum(le[1], 0.0) ** 2))
        for i, J, r in eq3:
            self.add3(H, g, i, J, r)
            cost += float(r @ r)
        cost += sum(float(np.sum(np.maximum(r, 0.0) ** 2)) for _, _, r in le3)
        cost += self.smooth(H, g, q)
        caps = self.caps(q)
        cost += self.caps_cost(caps)
        return (terms, le3, H, g, caps), cost

    def step(self, system: tuple, damp: float) -> np.ndarray:
        """The step of the system with this damping, its inequalities active where the step itself would break them."""
        m, nv = self.m, self.nv
        terms, le3, H0, g0, caps = system
        H0 = H0.copy()
        H0[:, 0] += damp * np.diag(self.s.damping_weights)
        dq, before = np.zeros((m, nv)), None
        for _ in range(INNER):
            H, g = H0.copy(), g0.copy()
            sig = []
            for i, (_, (J, r)) in enumerate(terms):
                on = r + J @ dq[i] > 0.0
                sig.append(on)
                if on.any():
                    H[i, 0] += J[on].T @ J[on]
                    g[i] += J[on].T @ r[on]
            for i, J, r in le3:
                x = np.stack([dq[(i - 1) % m], dq[i], dq[(i + 1) % m]])
                on = r + np.einsum("abc,bc->a", J, x) > 0.0
                sig.append(on)
                if on.any():
                    self.add3(H, g, i, J[on], r[on])
            sig += self.add_caps(H, g, caps, dq)
            sig = np.concatenate([np.ravel(x) for x in sig])
            if before is not None and np.array_equal(sig, before):
                break
            before = sig
            dq = self.banded(H, -g)
        return dq

    def fall(self, q, i: int) -> tuple:
        """(r (3,), J (3, 3, nv)) of a frame in the air: the acceleration of the centre of mass of the body and its loads
        less gravity's, in g."""
        r, J = np.array([0.0, 0.0, 1.0]), np.zeros((3, 3, self.nv))
        for k, c in ((0, 1.0), (1, -2.0), (2, 1.0)):
            lap, j = divmod(i + k - 1, self.m)
            if j not in self.com:
                self.s.set_active(self.active[j])
                b = self.s.kin.batch(q[j])
                self.com[j] = b.jac(self.s.system_com(b))
            at, D = self.com[j]
            r = r + c * self.fps ** 2 / G * (at + lap * self.shift)
            J[:, k] = c * self.fps ** 2 / G * D
        return r, J

    def add3(self, H, g, i: int, J, r) -> None:
        m = self.m
        k = [(i - 1) % m, i, (i + 1) % m]
        for a in range(3):
            g[k[a]] += J[:, a].T @ r
            for b in range(a, 3):
                H[k[a], b - a] += J[:, a].T @ J[:, b]

    def smooth(self, H, g, q) -> float:
        """Small second differences of every coordinate, and a pull toward the curve through the keyposes."""
        m, nv = self.m, self.nv
        step, off = np.zeros((m, nv)), np.zeros((m, nv))
        for i in range(m):
            mujoco.mj_differentiatePos(self.mj, step[i], 1.0, q[i], self.at(q, i + 1))
            mujoco.mj_differentiatePos(self.mj, off[i], 1.0, self.ref[i], q[i])
        w = np.full(nv, SMOOTH_WEIGHT * ANG) * np.sqrt(self.s.damping_weights)
        w[:3] = 0.0                                              # the root's place: the wrench says how it moves
        w2 = w ** 2
        t2 = np.full(nv, (TRACK_WEIGHT * ANG) ** 2) * self.stiff ** 2
        t2[:3] = (0.1 * TRACK_WEIGHT) ** 2
        c, cost = (1.0, -2.0, 1.0), 0.0
        for i in range(m):
            r = step[i] - step[i - 1]
            cost += float(w2 @ r ** 2 + t2 @ off[i] ** 2)
            k = [(i - 1) % m, i, (i + 1) % m]
            for a in range(3):
                g[k[a]] += c[a] * w2 * r
                for b in range(a, 3):
                    H[k[a], b - a][np.diag_indices(nv)] += c[a] * c[b] * w2
            g[i] += t2 * off[i]
            H[i, 0][np.diag_indices(nv)] += t2
        return cost

    def caps(self, q) -> tuple:
        step = np.zeros((self.m, self.nv))
        for i in range(self.m):
            mujoco.mj_differentiatePos(self.mj, step[i], 1.0, q[i], self.at(q, i + 1))
        h = self.hinge
        v = np.radians(CAP_FRACTION * threshold("caps", "joint_speed_max_deg_s")) / self.fps
        a = np.radians(CAP_FRACTION * threshold("caps", "joint_acceleration_max_deg_s2")) / self.fps ** 2
        return step[:, h], v, a

    def caps_cost(self, caps) -> float:
        step, vmax, amax = caps
        over = np.maximum(np.abs(step) - vmax, 0.0), np.maximum(np.abs(step - np.roll(step, 1, axis=0)) - amax, 0.0)
        return (CAP_WEIGHT * ANG) ** 2 * float(sum(np.sum(x ** 2) for x in over))

    def add_caps(self, H, g, caps, dq) -> list:
        step, vmax, amax = caps
        h, m, w2 = self.hinge, self.m, (CAP_WEIGHT * ANG) ** 2
        now = step + np.roll(dq, -1, axis=0)[:, h] - dq[:, h]
        on_v = np.abs(now) > vmax
        for i, j in zip(*np.nonzero(on_v)):
            r, k, n = step[i, j] - np.sign(now[i, j]) * vmax, h[j], (i + 1) % m
            g[i][k] -= w2 * r
            g[n][k] += w2 * r
            H[i, 0][k, k] += w2
            H[n, 0][k, k] += w2
            H[i, 1][k, k] -= w2
        acc, acc_now = step - np.roll(step, 1, axis=0), now - np.roll(now, 1, axis=0)
        on_a = np.abs(acc_now) > amax
        c = (1.0, -2.0, 1.0)
        for i, j in zip(*np.nonzero(on_a)):
            r, kk = acc[i, j] - np.sign(acc_now[i, j]) * amax, h[j]
            f = [(i - 1) % m, i, (i + 1) % m]
            for a in range(3):
                g[f[a]][kk] += c[a] * w2 * r
                for b in range(a, 3):
                    H[f[a], b - a][kk, kk] += c[a] * c[b] * w2
        return [on_v, on_a]

    def banded(self, H, rhs) -> np.ndarray:
        """The step that solves the block system. The frames go round a loop, each tied to the two after it:
        folded in half (0, last, 1, last but one, ...) the loop is a band four blocks wide."""
        m, nv = self.m, self.nv
        pos = np.empty(m, int)
        half = (m + 1) // 2
        pos[:half] = 2 * np.arange(half)
        pos[half:] = 2 * (m - 1 - np.arange(half, m)) + 1
        width = 5 * nv
        ab = np.zeros((width, m * nv))
        u, v = np.meshgrid(np.arange(nv), np.arange(nv), indexing="ij")
        for i in range(m):
            for k in range(3):
                j = (i + k) % m
                a, b = pos[i], pos[j]
                B = H[i, k]
                if a < b:
                    a, b, B = b, a, B.T
                rr, cc = a * nv + u, b * nv + v
                low = rr >= cc
                ab[(rr - cc)[low], cc[low]] += B[low]
        x = np.empty((m, nv))
        y = np.empty(m * nv)
        for i in range(m):
            y[pos[i] * nv:(pos[i] + 1) * nv] = rhs[i]
        y = solveh_banded(ab, y, lower=True, overwrite_ab=True, overwrite_b=True, check_finite=False)
        for i in range(m):
            x[i] = y[pos[i] * nv:(pos[i] + 1) * nv]
        return x


def solve(solver, Q: dict) -> tuple:
    """(frames, diagnostics) of a dynamic spec from its solved keyposes."""
    t = Trajectory(solver, Q)
    q = t.solve()
    return t.frames(q), {"iterations": t.iterations, "cost": t.cost, "trace": t.trace}
