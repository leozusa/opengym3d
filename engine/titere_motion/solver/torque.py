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
from titere_motion.physics import contacts

SIDES = ("L", "R")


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
                quat = solver.p.static_poses[c.prop][1]
                R = np.zeros(9)
                mujoco.mju_quat2Mat(R, np.asarray(quat, float))
                normal = R.reshape(3, 3)[:, 2].copy()
            self.patches[c.key] = (self.model.patch(c.site), normal)
        self.band = (th("contact", "support_height_min_m"), th("contact", "support_height_max_m"))

    def active(self, q: np.ndarray) -> np.ndarray:
        """(nv,) active joint torque of pose q held still (root rows 0), with the solver's active
        contacts: each held prop's weight shared over its load-bearing contacts first (the bar on
        the upper back: the patch points within the contact band of the shaft, pushing in their
        friction pyramids toward its axis), then its grips; the support patches carry the rest."""
        m, d = self.m, self.d
        s = self.s
        qfrc = contacts.inverse_dynamics(m, d, q, np.zeros(m.nv), np.zeros(m.nv))     # kinematics in d
        ext = np.zeros(m.nv)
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
            barbell = cfg["kind"] == "barbell"
            centre = 0.5 * (pts[0] + pts[1]) if barbell and len(pts) == 2 else pts[0]
            bear = []
            if bearing:
                axis = pts[0] - pts[1]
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
            sol = contacts.distribute_prop(centre, [(site, body, p) for (site, body), p in zip(grips, pts)], bear,
                                           self.mu, wrench)
            for _, body, point, f in sol["forces"]:
                ext += contacts.generalized_force(m, d, body, point, -f)
            for _, body, tau in sol["moments"]:
                ext += contacts.generalized_moment(m, d, body, -tau)
        points = []
        for c in s.active_supports():
            # the load-bearing patch points: within the contact band of their surface (as the
            # dynamics gate), so a lifted heel or shoulder carries nothing
            patch, normal = self.patches[c.key]
            surf = s.surface_z(c)
            for body, local in patch:
                w = d.xpos[body] + d.xmat[body].reshape(3, 3) @ local
                if self.band[0] <= w[2] - surf <= self.band[1]:
                    points.append((body, w, normal))
        b = qfrc - ext
        tau = b - contacts.distribute(m, d, points, self.mu, b)["generalized"]
        ang = np.degrees(q[self.qadr])
        t = tau[self.dofs]
        stop = np.where((ang >= self.hi - self.band_deg) & (t < 0), np.maximum(t, -self.stop_cap),
                        np.where((ang <= self.lo + self.band_deg) & (t > 0), np.minimum(t, self.stop_cap), 0.0))
        act = tau.copy()
        act[self.dofs] = t - stop
        act[self.root] = 0.0
        return act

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
