"""Quasi-static active joint torque of a pose, for the solver's P2 torque rows.

The dynamics gate (physics.dynamics) judges the active torque of every frame with the
full inverse dynamics: velocities and accelerations by finite differences, gravity, the
declared loads of the held props, support forces in friction pyramids, end stops. The
solver cannot see velocities while it solves one pose, so its rows use the same
computation with the pose held still (qvel = qacc = 0):

  1. ``mj_inverse`` with constraints disabled: gravity's generalized force;
  2. each held movable prop needs (0, 0, m g) from the body, shared over its grips by
     physics.contacts.distribute_prop (bilateral force and moment per palm), applied to
     the body with the opposite sign;
  3. the support patches (every point of each support contact, on the floor or a static
     pad, normal along the surface) supply the root rows by physics.contacts.distribute;
  4. a DOF within the end-stop band hands the torque pushing it further into the stop to
     the stop; the rest is the active torque.

The inertial part the gate adds is not bounded here (up to 27 N m at the shoulders in
the concentric phase of example_pushup, male); settings.TORQUE_BOUND_FRACTION keeps
the static part 5 % below the gate's line, and the gate judges the rest.
"""

from __future__ import annotations

import mujoco
import numpy as np

from titere_motion import tables
from titere_motion.gates.common import th
from titere_motion.gates.dynamics import capacity
from titere_motion.model import arm_supports, bar_places, equipment
from titere_motion.physics import arm_rest, contacts, supports
from titere_motion.physics import machines as machine_physics

SIDES = ("L", "R")


class _At:
    """World points of one pose (MjData) in the shape a batch of the kinematics gives them."""

    def __init__(self, d: mujoco.MjData):
        self.d = d

    def points(self, body: int, local) -> np.ndarray:
        return (self.d.xpos[body] + self.d.xmat[body].reshape(3, 3) @ np.asarray(local, float))[None]


class QuasiStatic:
    def __init__(self, solver):
        self.s = solver
        self.model = solver.model
        self.m = self.model.mj
        self.d = mujoco.MjData(self.m)
        self.mu = th("dynamics", "friction_mu")
        self.band_deg = th("dynamics", "end_stop_band_deg")
        self.stop_cap = th("dynamics", "end_stop_capacity_Nm")
        self.fail_sd = th("dynamics", "torque_fail_sd")
        self.sex = self.model.profile.sex
        self.root = self.model.root_dofs
        names = self.model.dof_names
        self.dofs = np.array([self.model.dadr[n] for n in names], int)
        self.qadr = np.array([self.model.qadr[n] for n in names], int)
        rng = np.array([self.model.range_deg[n] for n in names], float)
        self.lo, self.hi = rng[:, 0], rng[:, 1]
        # (label, dof address, direction, capacity entry, posture-dependent)
        self.entries = []
        for key, e in sorted(tables.load("joint_torque_capacity")["entries"].items()):
            dof, sgn = e["dof"], int(e["direction"])
            for nm in ([f"{dof}.{s}" for s in SIDES] if f"{dof}.L" in self.model.dadr else [dof]):
                self.entries.append((f"torque:{nm}:{e['action']}", self.model.dadr[nm], sgn, e, "at" in e[self.sex]))
        # support patches and their surface normals (floor: +Z; a static pad: its own Z)
        self.patches = {}
        for c in solver.supports:
            if c.on == "floor":
                normal = np.array([0.0, 0.0, 1.0])
            else:
                normal = solver.support_frame(c)[2][:, 2].copy()        # the pad's own normal
            self.patches[c.key] = (self.model.patch(c.site), normal)
        self.pad_forces = []             # of the last pose judged: [(point, force)] of the pads the arms rest on
        self.band = (th("contact", "support_height_min_m"), th("contact", "support_height_max_m"))

    def active(self, q: np.ndarray, moving: tuple | None = None) -> np.ndarray:
        """(nv,) active joint torque of pose q held still (root rows 0), with the solver's active
        contacts: each held prop's weight shared over its load-bearing contacts first (the bar on
        the upper back: the patch points within the contact band of the shaft, pushing in their
        friction pyramids toward its axis), then its grips; the support patches carry the rest.
        ``moving``: (qvel, qacc, {prop: acceleration of its centre of mass}) of a pose that is not held still
        (solver.joint_effort); ``applied`` and ``load_points`` keep the forces on the body of that last pose."""
        m, d = self.m, self.d
        s = self.s
        v, a, acc = moving or (np.zeros(m.nv), np.zeros(m.nv), {})
        qfrc = contacts.inverse_dynamics(m, d, q, v, a)                              # kinematics in d
        loads, turns = [], []
        ext = np.zeros(m.nv)
        rail = []
        grips_all, bearing_all = s.active_grips(), s.active_bearing()
        for pname, cfg in sorted(s.p.props.items()):
            prop = self.model.props[pname]
            if not prop.movable:
                continue
            grips = [(c.site, int(self.m.site_bodyid[self.model.sites[c.site]])) for c in grips_all if c.prop == pname]
            bearing = [c for c in bearing_all if c.prop == pname]
            if not grips and not bearing:
                continue
            pts = [d.site_xpos[self.model.sites[site]].copy() for site, _ in grips]
            barbell = cfg["kind"] == "barbell"             # the others' centre: _own_frame
            if pts:
                centre = 0.5 * (pts[0] + pts[1]) if barbell and len(pts) == 2 else pts[0]
            else:                                          # a bar the body bears without the hands
                centre, R = bar_places.pose(self.model, d, s.bar_holder)
            bear = []
            if bearing:
                axis = pts[0] - pts[1] if pts else R[:, 0]
                axis /= np.linalg.norm(axis)
                r = prop.data["geoms"][0][3]
                for c in bearing:
                    for body, local in self.model.patch(c.site, bearing=True):
                        w = d.xpos[body] + d.xmat[body].reshape(3, 3) @ local
                        rel = w - centre
                        radial = rel - (rel @ axis) * axis
                        dist = float(np.linalg.norm(radial)) - r
                        if self.band[0] <= dist <= self.band[1]:
                            bear.append((c.site, body, w, -radial / np.linalg.norm(radial)))
            wrench = np.array([0.0, 0.0, prop.mass_kg * 9.81, 0.0, 0.0, 0.0])
            if pname in acc:
                wrench[:3] += prop.mass_kg * np.asarray(acc[pname])
            if "hands" in prop.data:
                own = wrench[:3].copy()
                centre, wrench, held, pulls = self._own_frame(pname, prop.data, wrench)
                for body, point, f in held:
                    ext += contacts.generalized_force(m, d, body, point, f)
            hands = [(site, body, p) for (site, body), p in zip(grips, pts)]
            if "strand_m" in prop.data:
                sol = contacts.distribute_rope(hands, pulls[0].attach, pulls[0].force, own)
            elif equipment.own_strand(prop.data):
                sol = contacts.distribute_strands(hands, [q.force for q in pulls], own)
            else:
                sol = contacts.distribute_prop(centre, hands, bear, self.mu, wrench)
            for _, body, point, f in sol["forces"]:
                ext += contacts.generalized_force(m, d, body, point, -f)
                loads.append((body, point, -f, pname))
            for _, body, tau in sol["moments"]:
                ext += contacts.generalized_moment(m, d, body, -tau)
                turns.append((body, -tau))
            if "guide" in prop.data:
                rail.append(contacts.guide_column(m, d, prop.data["guide"][1], [(b_, w) for _, b_, w, _ in bear] or
                                                  [(body, p) for (_, body), p in zip(grips, pts)]))
        points = []
        resting = s.rest_bearing(d)
        for c in s.active_supports():
            # the load-bearing patch points: within the contact band of their surface (as the
            # dynamics gate), so a lifted heel or shoulder carries nothing
            patch, normal = self.patches[c.key]
            for body, local in patch:
                w = d.xpos[body] + d.xmat[body].reshape(3, 3) @ local
                if self.band[0] <= float(s.support_heights(c, w)) <= self.band[1]:
                    if arm_supports.rests(c, s.p.contacts):
                        resting.append((c.site, body, w, normal, None))
                        continue
                    points.append((body, w, normal, *(machine_physics.grounded(c, self.mu) if s.machines else (contacts.support_cost(c),))))
            roll = s.roll_points(_At(d), c, s.act)
            if roll is not None and roll[1][0] and points:
                points += [(patch[0][0], w, normal, contacts.support_cost(c)) for w in roll[0][0]]
        hands = [(c.site, int(m.site_bodyid[self.model.sites[c.site]]), d.site_xpos[self.model.sites[c.site]].copy())
                 for c in s.active_holds()] if s.machines else []
        for c in s.active_holds() if not hands else ():
            data, sid = self.model.props[c.prop].data, self.model.sites[c.site]
            points += [(int(m.site_bodyid[sid]), w, n) for w, n in equipment.grip_contacts(
                d.site_xpos[sid], s.hold_line(c)[1], data["radius_m"], data["grip_half_m"])]
        b = qfrc - ext
        if resting:
            rest = arm_rest.relax(self.model, d, resting, self.mu, b)
            b, self.pad_forces = b - rest["generalized"], rest["outside"]
        if s.special:
            points = s.support_set(lambda body, local: _At(d).points(body, local)[0])
            sol = supports.distribute(m, d, points, self.mu, b, rail, s.balls(), s.machine_loads(q), hands)
        else:
            sol = machine_physics.distribute(m, d, points, self.mu, b, rail, s.machine_loads(q), hands)
        tau = b - sol["generalized"]
        self.load_points = loads
        self.applied = ([x[:3] for x in loads], turns, [(p[0], p[1], f) for p, f in zip(points, sol["forces"])])
        ang = np.degrees(q[self.qadr])
        lo = self.lo
        if s.sagittal:
            low = self.model.low_stops(lambda n: np.degrees(q[self.model.qadr[n]]))
            lo = np.array([float(low[n]) for n in self.model.dof_names])
        t = tau[self.dofs]
        stop = np.where((ang >= self.hi - self.band_deg) & (t < 0), np.maximum(t, -self.stop_cap),
                        np.where((ang <= lo + self.band_deg) & (t > 0), np.minimum(t, self.stop_cap), 0.0))
        act = tau.copy()
        act[self.dofs] = t - stop
        act[self.root] = 0.0
        return act

    def _own_frame(self, name: str, data: dict, wrench):
        """(centre of mass, wrench the body must supply, [(body, point, force on the body)], its
        equipment.pulls) of a held prop with its own frame (model.equipment) at the pose in ``d``: a
        cable's or a band's pull is taken off what the body supplies, and a band under the feet pulls
        them the other way."""
        d, model = self.d, self.model

        def site(n):
            return d.site_xpos[model.sites[n]].copy()

        palms = {x: site(f"palm_center.{x}") for x in SIDES}
        anchor = equipment.anchor_point(data, site) if "anchor" in data else None
        c, R = equipment.held_pose(data, palms, {x: model.grip_axis_world(d, x) for x in SIDES},
                                   {x: d.xmat[model.segments[f"hand.{x}"]].reshape(3, 3)[:, 2].copy() for x in SIDES},
                                   anchor)
        centre = equipment.com(data, c, R)
        if "pull" not in data:
            return centre, wrench, [], []
        pulls = equipment.pulls(data, c, R, palms, site)
        for q in pulls:
            wrench = wrench - np.concatenate([q.force, contacts.cross(q.attach - centre, q.force)])
        held = [(int(self.m.site_bodyid[model.sites[n]]), site(n), -w * q.force) for q in pulls for n, w in q.holds]
        return centre, wrench, held, pulls

    def fail_lines(self, q: np.ndarray) -> np.ndarray:
        """The dynamics gate's FAIL line (mean + 2 SD, N m) of every entry at pose q."""
        spine = float(np.degrees(q[self.model.qadr["lumbar_flex"]] + q[self.model.qadr["thoracic_flex"]]))
        out = []
        for _, _, _, e, posture in self.entries:
            mean, sd = capacity(e, self.sex, spine if posture else None)
            out.append(mean + self.fail_sd * sd)
        return np.array(out)

    def values(self, act: np.ndarray) -> np.ndarray:
        """Signed torque of every entry (positive in the entry's direction), N m."""
        return np.array([sgn * act[dof] for _, dof, sgn, _, _ in self.entries])
