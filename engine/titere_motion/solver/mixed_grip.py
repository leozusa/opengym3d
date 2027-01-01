"""A mixed grip on a straight bar: one palm facing the lifter, the other facing away.

The lift itself is the one of an ordinary grip: it is solved with both hands alike (the overhand one when there
is one), which leaves the legs, the pelvis, the spine and the shoulder blades mirror images and the bar level.
Then the other arm is turned: on every frame the joints from its shoulder to its wrist are fitted so that its
palm stays where it was on the bar and faces the other way, the forearm in its grip type's window, the wrist
near neutral, every anatomical limit kept. Nothing else of the body moves, so what a mixed grip makes
asymmetric is exactly what that arm needs.

Solved as one problem instead, two nearly straight arms of different shape under one level bar left the
solver's levels no room (the bar tilted, or the trunk leaned over to give an arm its reach).

The result is audited and judged as any other, the bar's equilibrium between two unlike hands included.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from titere_motion import grip, tables
from titere_motion.gates.common import th
from titere_motion.model import bar_places
from titere_motion.solver import geometry

SIDES = ("L", "R")
DOFS = grip.ARM_DOFS
# where the turned arm starts from on the first frame: the way its palm faces shared between the forearm and the
# shoulder, from more of one to more of the other (gh_axial_rot, forearm_pro; the rest from the other arm)
STARTS = {"supinated": ((-110.0, -70.0), (-140.0, -55.0), (-85.0, -78.0)), "pronated": ((-75.0, 70.0), (-50.0, 60.0)),
          "neutral": ((-90.0, 0.0),)}
LIMIT_ROOM_DEG = 1.0
WINDOW_ROOM_DEG = 2.0
# how far (share of the contact gate's slip) the turned hand may roll about the bar against the other one
ROLL_SHARE = 0.6
KEEP_FOREARM = 0.03


def applies(problem) -> bool:
    """Both hands on one straight barbell, gripped differently."""
    if not problem.arms_differ or not (problem.symmetric or problem.mirrored_arms):
        return False
    held = {c.site: c.prop for c in problem.contacts if c.site.startswith("palm_center.")}
    bar = held.get("palm_center.L")
    return bar is not None and bar == held.get("palm_center.R") and problem.props[bar]["kind"] == "barbell" and \
        "hands" not in problem.model.props[bar].data and all(c.keyposes is None for c in problem.contacts if c.prop == bar)


def solve(problem, solve_alike, audit, measure):
    from titere_motion.solver.solve import Solver

    kinds = grip.types(problem.params)
    alike = "pronated" if "pronated" in kinds.values() else kinds["L"]
    turned = next(s for s in SIDES if kinds[s] != alike)
    sol = solve_alike(dataclasses.replace(problem, params={**problem.params, "grip": {**problem.params["grip"], "type": alike}}))
    solver = Solver(problem)
    solver.anchors, solver.anchored_at = dict(sol.anchors), dict(sol.diagnostics["anchored_at"])
    solver.vias, solver.carried = {}, {}
    sol.frames = turn_arm(solver, sol.frames, turned, kinds[turned])
    frames = {}
    for sp in problem.timing.spans:
        frames.setdefault(sp.keypose, sp.end)
    for kp, i in frames.items():
        sol.keyposes[kp] = sol.frames[i].copy()
        solver.set_active(frozenset(c.key for c in problem.contacts if c.active_in(kp)))
        sol.measured[kp] = measure(solver, sol.keyposes[kp], sorted({r if not r[-2:] in (".L", ".R") else r[:-2]
                                                                    for r in sol.measured[kp]}))
    sol.items = audit(solver, sol)
    return sol


def turn_arm(solver, frames: list, side: str, kind: str) -> list:
    """The frames with the arm of ``side`` turned to grip ``kind``. Each frame is fitted from the one before;
    frames that were equal stay equal, so a hold holds and the rep closes."""
    fit = _Fit(solver, side, kind)
    out, seen = [], {}
    x = None
    for q in frames:
        key = q.tobytes()
        if key not in seen:
            x = fit.first(q) if x is None else fit.near(q, x)
            seen[key] = fit.pose(q, x)
        out.append(seen[key].copy())
    return out


class _Fit:
    def __init__(self, solver, side: str, kind: str):
        self.s, self.side, self.kind = solver, side, kind
        self.other = "R" if side == "L" else "L"
        m = solver.model
        self.q = np.array([m.qadr[f"{d}.{side}"] for d in DOFS])
        self.q_other = np.array([m.qadr[f"{d}.{self.other}"] for d in DOFS])
        rng = np.array([m.range_deg[f"{d}.{side}"] for d in DOFS], float)
        self.lo, self.hi = rng[:, 0] + LIMIT_ROOM_DEG, rng[:, 1] - LIMIT_ROOM_DEG
        self.lo[DOFS.index("elbow_flex")] = 0.5                                     # never past straight
        arm = ("shoulder", "elbow", "forearm", "wrist")
        self.limits = [(nm, a, b) for nm, a, b in solver.limits if nm.endswith(f".{side}") and nm.startswith(arm)]
        cpl = tables.load("couplings")["couplings"]
        w = cpl["pronation_by_grip"]["grips"][kind]
        self.windows = [(f"forearm_pro.{side}", w["min"], w["max"]),
                        *((f"{k}.{side}", cpl["neutral_wrist_under_load"][k]["min"], cpl["neutral_wrist_under_load"][k]["max"])
                          for k in ("wrist_flex", "wrist_ulnar_dev"))]
        # the hardest the elbow may bend in any keypose that bounds it
        tops = [t.hi for ts in solver.p.keyposes.values() for n, t in ts.items()
                if n in ("elbow_flex", f"elbow_flex.{side}") and t.hi is not None]
        self.elbow_max = min(tops) if tops else None
        self.roll0 = None
        # between open knees the arm hangs so straight and so far from the trunk that the shoulder and the forearm can
        # share the turn in any way: the forearm keeps the share of the first frame, or it jumps between two
        self.keep_pro, self.pro0 = bar_places.sumo(solver.p.params), None
        self.roll_max = np.degrees(ROLL_SHARE * th("contact", "slip_max_m") / m.props[solver.bar].data["geoms"][0][3])
        own = {k for k, (_, seg) in enumerate(solver.geoms) if seg in (f"humerus.{side}", f"ulna.{side}", f"hand.{side}")}
        self.pairs = [(a, b, lim) for a, b, lim in solver.self_pairs if (a in own) != (b in own)]
        self.ia, self.ib = (np.array([p[k] for p in self.pairs], int) for k in (0, 1))
        self.lim = np.array([p[2] for p in self.pairs])

    def pose(self, q, x) -> np.ndarray:
        out = q.copy()
        out[self.q] = np.radians(x)
        return out

    def _palm(self, b, s: str):
        """(centre, grip axis, the way the palm faces, the hand's long axis) of a hand."""
        m = self.s.model
        R = b.xmat[0, m.segments[f"hand.{s}"]].reshape(3, 3)
        return (b.site_xpos[0, m.sites[f"palm_center.{s}"]], b.site_xmat[0, m.sites[f"grip_axis.{s}"]][[2, 5, 8]],
                R[:, 0] * (-1.0 if s == "L" else 1.0), R[:, 2])

    def _roll(self, b, bar) -> float:
        """Angle (deg) about the bar from the other hand's long axis to this one's."""
        u, v = (w - (w @ bar) * bar for w in (self._palm(b, self.other)[3], self._palm(b, self.side)[3]))
        return float(np.degrees(np.arctan2(np.cross(u, v) @ bar, u @ v)))

    def _fit(self, q, x0):
        from scipy.optimize import least_squares

        s = self.s
        b0 = s.kin.batch(q, perturb=False)
        centre = self._palm(b0, self.side)[0].copy()
        bar = self._palm(b0, "L")[0] - self._palm(b0, "R")[0]
        bar /= np.linalg.norm(bar)
        faces = self._palm(b0, self.side)[2].copy()                                 # before it is turned
        like = np.degrees(q[self.q_other])

        def outside(v, a, b):
            return 0.0 if np.isnan(v) else max(0.0, a - v) + max(0.0, v - b)

        def residual(x):
            b = s.kin.batch(self.pose(q, x), perturb=False)
            meas = s.measures(b)
            pc, g, n, _ = self._palm(b, self.side)
            out = [300.0 * (pc - centre), 30.0 * np.cross(g, bar)]
            r = LIMIT_ROOM_DEG
            out.append([0.3 * outside(float(meas[nm][0]), a + r, c - r) for nm, a, c in self.limits])
            r = WINDOW_ROOM_DEG
            out.append([0.2 * outside(float(meas[nm][0]), a + r, c - r) for nm, a, c in self.windows])
            if self.elbow_max is not None:
                out.append([0.3 * max(0.0, x[DOFS.index("elbow_flex")] - self.elbow_max + LIMIT_ROOM_DEG)])
            # the way it faces: across from where it did, when the grip is the opposite one
            if self.kind != "neutral":
                out.append([5.0 * max(0.0, float(n @ faces) + 0.5)])
            roll = self._roll(b, bar)
            if self.roll0 is not None:
                d = (roll - self.roll0 + 180.0) % 360.0 - 180.0
                out.append([0.2 * max(0.0, abs(d) - self.roll_max), 0.01 * d])
            P1, P2 = geometry.capsule_ends(b.geom_xpos[:, s.geom_ids], b.geom_xmat[:, s.geom_ids], s.geom_half)
            gap = geometry.seg_dist(P1[0, self.ia], P2[0, self.ia], P1[0, self.ib], P2[0, self.ib]) \
                - s.geom_r[self.ia] - s.geom_r[self.ib]
            out.append([60.0 * float(np.maximum(-gap - self.lim + 0.002, 0.0).max())])
            if self.keep_pro and self.pro0 is not None:
                out.append([KEEP_FOREARM * (x[DOFS.index("forearm_pro")] - self.pro0)])
            # near neutral at the wrist and, where the bar leaves it free, raised in the plane of the other arm
            i = [DOFS.index(k) for k in ("wrist_flex", "wrist_dev", "gh_plane_of_elevation")]
            out.append([0.01 * x[i[0]], 0.01 * x[i[1]], 0.01 * (x[i[2]] - like[i[2]])])
            return np.concatenate([np.ravel(o) for o in out])

        return least_squares(residual, np.clip(x0, self.lo, self.hi), bounds=(self.lo, self.hi), x_scale=10.0,
                             xtol=1e-10, ftol=1e-10, gtol=1e-10, max_nfev=200)

    def first(self, q) -> np.ndarray:
        best = None
        for axial, pro in STARTS[self.kind]:
            x = np.degrees(q[self.q_other]).copy()
            x[DOFS.index("gh_axial_rot")], x[DOFS.index("forearm_pro")] = axial, pro
            fit = self._fit(q, x)
            if best is None or fit.cost < best.cost - 1e-9:
                best = fit
        b = self.s.kin.batch(self.pose(q, best.x), perturb=False)
        bar = self._palm(b, "L")[0] - self._palm(b, "R")[0]
        self.roll0 = self._roll(b, bar / np.linalg.norm(bar))
        self.pro0 = float(best.x[DOFS.index("forearm_pro")])
        return best.x

    def near(self, q, x) -> np.ndarray:
        return self._fit(q, x).x
