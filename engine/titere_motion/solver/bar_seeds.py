"""Starting arms for a barbell the posture's own seed does not reach (run.seed, run.solve_keyposes).

    where the bar is             a bar borne on the front or the back of the shoulders, on the hips or in the crooks
                                 of the elbows (model.bar_places), or on the upper back sitting down: the arms that hold it there, or, without a
                                 hand on it, the arms the keypose asks for
    arms from their targets      sitting up with a bar, lying or reclined with an underhand one, with
                                 the arms behind the trunk, or with params.arm_start "targets": the arms by a
                                 least-squares fit of the keypose's own arm targets with both palms on one
                                 level bar at the grip width. Each later keypose that sets the arms starts from
                                 such a fit too, near the one before

The body stays as the posture's seed put it. Deterministic: fixed starts, the best fit wins, ties to the
earliest."""

from __future__ import annotations

import numpy as np

from titere_motion import grip, skeleton, tables
from titere_motion.model import arm_supports, bar_places
from titere_motion.solver import geometry, settings

SIDES = ("L", "R")
ARM_DOFS = ("scap_abduction", "scap_elevation", "gh_plane_of_elevation", "gh_elevation", "gh_axial_rot",
            "elbow_flex", "forearm_pro", "wrist_flex", "wrist_dev")
ARM_MEASURES = ("shoulder_rot", "shoulder_plane", "shoulder_flex", "shoulder_ext", "shoulder_abd", "elbow_flex",
                "forearm_pro", "wrist_flex", "wrist_ext", "wrist_ulnar_dev", "scap_retract", "scap_elev", "forearm_incl")
# starting arms (ARM_DOFS order), overhand first where a pair differs only by the way the palm faces
FRONT_RACK = ((5.0, 5.0, 75.0, 60.0, -95.0, 140.0, 40.0, -60.0, 0.0), (0.0, 0.0, 45.0, 55.0, -60.0, 140.0, 60.0, -60.0, 0.0),
              (0.0, 0.0, 60.0, 45.0, -40.0, 120.0, 70.0, -30.0, 0.0))
BEHIND_NECK = ((-20.0, 0.0, -30.0, 50.0, -30.0, 120.0, 70.0, -40.0, 0.0), (-25.0, -5.0, -45.0, 45.0, -10.0, 140.0, 0.0, -60.0, 0.0),
               (-20.0, 0.0, 0.0, 65.0, -70.0, 115.0, 40.0, -10.0, 0.0), (-20.0, 0.0, -40.0, 50.0, -40.0, 130.0, 20.0, -20.0, 0.0),
               (-20.0, -5.0, -44.0, 40.0, -45.0, 140.0, 0.0, 10.0, 0.0))
BESIDE_HIPS = ((0.0, 0.0, 45.0, 20.0, -60.0, 60.0, 70.0, 0.0, 0.0), (0.0, 0.0, -20.0, 25.0, 0.0, 80.0, 70.0, 0.0, 0.0),
               (0.0, 0.0, 80.0, 10.0, -80.0, 20.0, 75.0, 0.0, 0.0))
CROOKS = ((0.0, 0.0, 80.0, 15.0, -80.0, 110.0, 0.0, 0.0, 0.0), (5.0, 0.0, 60.0, 25.0, -40.0, 105.0, -30.0, 0.0, 0.0),
          (0.0, 0.0, 85.0, 30.0, -100.0, 100.0, 0.0, 0.0, 0.0))
OPEN = ((0.0, 0.0, 85.0, 8.0, -75.0, 8.0, 75.0, 0.0, 0.0), (0.0, 0.0, 85.0, 60.0, -80.0, 10.0, 40.0, 0.0, 0.0),
        (0.0, 0.0, 60.0, 50.0, -40.0, 110.0, 70.0, -20.0, 0.0), (0.0, 10.0, 60.0, 112.0, -110.0, 10.0, 40.0, 0.0, 0.0),
        (0.0, 5.0, 85.0, 105.0, -130.0, 100.0, 40.0, 0.0, 0.0), (0.0, 0.0, 20.0, 55.0, -30.0, 100.0, 60.0, -20.0, 0.0))
UNDER = ((0.0, 0.0, 85.0, 8.0, -110.0, 8.0, -70.0, 0.0, 0.0), (0.0, 0.0, 85.0, 60.0, -150.0, 10.0, -60.0, 0.0, 0.0),
         (0.0, 0.0, 70.0, 20.0, -90.0, 125.0, -70.0, 0.0, 0.0), (0.0, 5.0, 85.0, 105.0, -160.0, 90.0, -60.0, 0.0, 0.0),
         (0.0, 0.0, -20.0, 30.0, -20.0, 100.0, -74.0, 0.0, 0.0))
BEHIND = ((-5.0, 0.0, -82.0, 12.0, 80.0, 6.0, 60.0, 0.0, 0.0), (-10.0, 0.0, -60.0, 22.0, 60.0, 8.0, 60.0, 0.0, 0.0))
DRAWN_BACK = ((-15.0, 0.0, -80.0, 30.0, 60.0, 110.0, -70.0, 0.0, 0.0), (-15.0, 0.0, -65.0, 35.0, 40.0, 90.0, -70.0, 0.0, 0.0))
PLACE_STARTS = {"upper_back": BEHIND_NECK, "front_shoulders": FRONT_RACK, "rear_shoulders": BEHIND_NECK, "hip_crease": BESIDE_HIPS}
# a backrest at least this steep (deg from the horizontal) is a seat to sit up in, not an incline to lie back on
UPRIGHT_BACK_DEG = 60.0
SCREEN_NFEV, FINAL_NFEV, KEPT = 14, 120, 3


def both(**dofs) -> dict:
    return {f"{k}.{s}": v for k, v in dofs.items() for s in SIDES}


def place(solver):
    """The contact that bears a bar whose arms are fitted here, or None: every place but the upper back of a
    standing body, whose arms run._standing_seed fits."""
    return next((c for c in solver.bearing if c.site != bar_places.UPPER_BACK or solver.p.posture == "seated"), None)


def _straight(solver) -> bool:
    return bool(solver.bar) and solver.model.props[solver.bar].kind == "barbell" and \
        "hands" not in solver.model.props[solver.bar].data


def in_both_hands(solver) -> bool:
    return _straight(solver) and {c.site for c in solver.grips if c.prop == solver.bar} == {"palm_center.L", "palm_center.R"}


def reseeds(solver) -> bool:
    """Whether the arms start from their own targets (module docstring)."""
    if not in_both_hands(solver) or solver.bearing or grip.differ(solver.p.params):
        return False
    if any(arm_supports.rests(c, solver.p.contacts) for c in solver.p.contacts):
        return False                                     # arms at rest lie where their support is (arm_rest_seeds)
    params = solver.p.params
    if params.get("arm_start") == "targets" or bar_places.arms_behind(params) or \
            (solver.p.bar_path or {}).get("kind") == "around_head":
        return True
    if solver.p.posture == "seated":
        back = next((c for c in solver.supports if c.site == "upper_back" and c.on != "floor"), None)
        angle = None if back is None else solver.model.props[back.prop].data.get("back_angle_deg")
        if angle is None or angle >= UPRIGHT_BACK_DEG:
            return True
    return solver.p.posture in ("seated", "supine", "supine_bench") and grip.types(params)["L"] == "supinated"


def own_start(solver) -> bool:
    """The spec uses something of this module or of bar_body_seeds: a bar place its arms are fitted to, or a
    start of its own."""
    return bool(solver.bar) and (place(solver) is not None or reseeds(solver) or bar_places.sumo(solver.p.params))


def sets_arms(targets: dict) -> bool:
    return any(skeleton.measure_of(n) in ARM_MEASURES for n in targets)


def with_arms(solver, targets: dict, q: np.ndarray, near: bool = False, centre=None,
              force: bool = False) -> np.ndarray:
    """A seed with its arms fitted; unchanged when nothing here applies. ``near``: from the arms of ``q`` when
    they already fit, else from every start. ``centre``: where the bar's centre goes, when the caller knows. ``force``: fit them whatever the
    spec says."""
    c = place(solver)
    if c is None and not reseeds(solver) and not force:
        return q
    model = solver.model
    j = {n: float(np.degrees(q[model.qadr[n]])) for n in model.dof_names}
    if c is not None and not c.site.startswith("elbow_crook."):
        b = solver.kin.batch(q, perturb=False)
        pts = np.stack([b.points(body, local)[0] for body, local in model.patch(c.site, bearing=True)])
        r = model.props[solver.bar].data["geoms"][0][3]
        centre = pts.mean(axis=0) + (r + settings.BEARING_CLEARANCE_M) * solver.bearing_up(b, c)[0]
    j.update(_Fit(solver, targets, j, q, centre).solve(near))
    return model.qpos(q[:3].copy(), q[3:7].copy(), j)


def arms_of(solver, q) -> dict:
    m = solver.model
    return {f"{k}.{s}": float(np.degrees(q[m.qadr[f"{k}.{s}"]])) for k in ARM_DOFS + ("scap_upward_rot",) for s in SIDES}


class _Fit:
    """The least-squares fit of both arms (mirrored) with the rest of the body still."""

    def __init__(self, solver, targets, joints, q, centre):
        self.s, self.joints, self.q, self.centre = solver, joints, q, centre
        self.c = place(solver)
        self.palms = in_both_hands(solver)
        self.crooks = self.c is not None and self.c.site.startswith("elbow_crook.")
        m = solver.model
        self.lo = np.array([m.range_deg[f"{k}.L"][0] for k in ARM_DOFS]) + 1.0
        self.hi = np.array([m.range_deg[f"{k}.L"][1] for k in ARM_DOFS]) - 1.0
        self.limits = [(nm, a + 1.0, b - 1.0) for nm, a, b in solver.limits
                       if nm.endswith(".L") and nm.split(".")[0] in ARM_MEASURES]
        self.low_arm_free = bar_places.arms_behind(solver.p.params)
        self.wanted = [(f"{skeleton.measure_of(n)}.L", t) for n, t in sorted(targets.items())
                       if skeleton.measure_of(n) in ARM_MEASURES and not n.endswith(".R")]
        self.at = [(n.rsplit(".", 1)[1], t) for n, t in sorted(targets.items())
                   if solver.bar and n.startswith(f"prop.{solver.bar}.") and n.rsplit(".", 1)[1] in "xyz"]
        cpl = tables.load("couplings")["couplings"]
        self.windows = [(k, w["min"], w["max"]) for k, w in ((k, cpl["neutral_wrist_under_load"][k])
                                                             for k in ("wrist_flex", "wrist_ulnar_dev"))]
        self.kind = grip.types(solver.p.params)["L"]
        g = cpl["pronation_by_grip"]["grips"].get(self.kind)
        if self.palms and g is not None and self.c is None:
            self.windows.append(("forearm_pro", g["min"], g["max"]))
        self.hw = solver.p.grip_half_width_m or (1.6 * abs(float(m.anth.landmarks["sjc"][0])) if self.palms else None)
        arm = {f"{k}.L" for k in ("humerus", "ulna", "hand")}
        pairs = [(a, b, lim) for a, b, lim in solver.self_pairs
                 if (solver.geoms[a][1] in arm) or (solver.geoms[b][1] in arm)]
        self.ia, self.ib = (np.array([p[k] for p in pairs], int) for k in (0, 1))
        self.pair_lim = np.array([p[2] for p in pairs])

    def starts(self) -> list:
        behind = self.s.p.params.get("bar_position") == "behind_body"
        if self.crooks:
            return list(CROOKS)
        if self.c is not None and self.palms:
            return list(PLACE_STARTS[self.c.site])
        if behind:
            return list(BEHIND)
        out = list(UNDER if self.kind == "supinated" else OPEN)
        return (list(DRAWN_BACK) if bar_places.arms_behind(self.s.p.params) else []) + out

    def arm(self, x) -> dict:
        out = both(**dict(zip(ARM_DOFS, (float(v) for v in x))))
        out.update(both(scap_upward_rot=0.5 * max(float(x[3]), 0.0)))
        return out

    def residual(self, x, x0):
        s, m = self.s, self.s.model
        b = s.kin.batch(m.qpos(self.q[:3], self.q[3:7], {**self.joints, **self.arm(x)}), perturb=False)
        meas = s.measures(b)

        def val(nm):
            v = float(meas[nm][0])
            return None if np.isnan(v) else v

        out = []
        for nm, a, c in self.limits:
            v = val(nm)
            if self.low_arm_free and nm == "shoulder_plane.L":
                a = float(s.limit_low(nm, a, meas)[0]) + 1.0          # an arm drawn back while it is low
            out.append(0.0 if v is None else 0.05 * (max(0.0, v - c) + max(0.0, a - v)))
        for nm, t in self.wanted:
            v = val(nm)
            k = 0.02 if t.hard else 0.004 * np.sqrt(float(t.w))
            out.append(0.0 if v is None or t.v is None else k * (v - t.v))
            out.append(0.0 if v is None else 0.05 * (max(0.0, v - t.hi if t.hi is not None else 0.0)
                                                     + max(0.0, t.lo - v if t.lo is not None else 0.0)))
        for nm, a, c in self.windows if self.palms else ():
            v = val(f"{nm}.L")
            out.append(0.0 if v is None else 0.005 * (max(0.0, v - c) + max(0.0, a - v)))
        cen = s.grip_frame(b)[0][0] if s.bar else None
        if self.palms:
            pc = b.site_xpos[0, m.sites["palm_center.L"]]
            g = b.site_xmat[0, m.sites["grip_axis.L"]][[2, 5, 8]]
            off = np.cross(g, [1.0, 0.0, 0.0])
            slant = np.sin(np.radians(max(s.p.grip_oblique_deg - 1.0, 0.0)))
            n = float(np.linalg.norm(off))
            out += list(off if not slant else off * (0.05 + max(0.0, n - slant) / max(n, 1e-9)))
            if self.centre is not None:
                out += list(3.0 * (pc - self.centre - np.array([self.hw, 0.0, 0.0])))
            else:
                out.append(3.0 * (pc[0] - self.hw))
                for axis, t in self.at:
                    if t.v is not None and axis != "x":
                        out.append(2.0 * (pc["xyz".index(axis)] - t.v))
            if s.p.params.get("bar_position") == "behind_body":
                thigh = max(float(b.xpos[0, m.segments["femur.L"], 1]), float(b.xpos[0, m.segments["tibia.L"], 1]))
                out.append(3.0 * max(0.0, thigh + 0.04 * s.H - float(cen[1])))
        if self.crooks:
            # the bar against the trunk, the forearms square to it
            fore = b.xmat[0, m.segments["ulna.L"]].reshape(3, 3)[:, 2]
            out += [0.1 * float(fore[0])]
        P1, P2 = geometry.capsule_ends(b.geom_xpos[:, s.geom_ids], b.geom_xmat[:, s.geom_ids], s.geom_half)
        parts = s.held_parts(b)
        if parts:
            over = -s.held_distances(parts, P1, P2)[0] - s.prop_limits(parts) + 2.0 * settings.PENETRATION_MARGIN_M
            out += list(3.0 * np.maximum(over, 0.0).max(axis=1))
            if self.crooks:
                trunk = [k for k, (_, seg) in enumerate(s.geoms) if seg in ("thorax", "lumbar", "pelvis")]
                gap = -float(over[0, trunk].max()) if len(trunk) else 0.0
                out.append(0.5 * max(gap, 0.0))
        d = geometry.seg_dist(P1[0, self.ia], P2[0, self.ia], P1[0, self.ib], P2[0, self.ib]) \
            - s.geom_r[self.ia] - s.geom_r[self.ib]
        out.append(3.0 * float(np.maximum(-d - self.pair_lim + settings.PENETRATION_MARGIN_M, 0.0).max()))
        surf = max([s.surface_z(c) for c in s.supports] + [0.0]) if s.p.posture == "supine" else 0.0
        arm = [k for k, (_, seg) in enumerate(s.geoms) if seg in ("humerus.L", "ulna.L", "hand.L")]
        low = np.minimum(P1[0, arm, 2], P2[0, arm, 2]) - s.geom_r[arm]
        out.append(3.0 * max(0.0, surf - float(low.min())))
        for box in s.pad_boxes:                                       # beside a bench, not through it
            room = s.pad_allowance(m.props[box[0]].kind)[arm] - 2.0 * settings.PENETRATION_MARGIN_M
            out.append(3.0 * max(0.0, float((s.pad_depths(P1, P2, box)[0, arm] - room).max())))
        return np.concatenate([out, 2e-4 * (x - x0)])

    def _run(self, x0, nfev):
        from scipy.optimize import least_squares
        x0 = np.clip(np.asarray(x0, float), self.lo, self.hi)
        return least_squares(self.residual, x0, bounds=(self.lo, self.hi), args=(x0,), max_nfev=nfev)

    def solve(self, near: bool = False) -> dict:
        here = [self.joints[f"{k}.L"] for k in ARM_DOFS]
        first = self._run(here, FINAL_NFEV) if near else None
        if first is not None and first.cost < 5e-3:
            return self.arm(np.round(first.x, 6))
        tried = [self._run(st, SCREEN_NFEV) for st in ([here] if not near else []) + self.starts()]
        order = sorted(range(len(tried)), key=lambda k: (round(tried[k].cost, 9), k))[:KEPT]
        fits = [self._run(tried[k].x, FINAL_NFEV) for k in order] + ([first] if first is not None else [])
        best = min(fits, key=lambda f: round(f.cost, 9))
        return self.arm(np.round(best.x, 6))
