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

The inertial part the gate adds is not bounded here (it can be tens of N m: about 30 N m
at the shoulders in a push-up's concentric phase); settings.TORQUE_BOUND_FRACTION keeps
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
        self.band = th("dynamics", "end_stop_band_deg")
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
        self.patches = []
        for c in solver.supports:
            if c.on == "floor":
                normal = np.array([0.0, 0.0, 1.0])
            else:
                quat = solver.p.static_poses[c.prop][1]
                R = np.zeros(9)
                mujoco.mju_quat2Mat(R, np.asarray(quat, float))
                normal = R.reshape(3, 3)[:, 2].copy()
            self.patches.append((self.model.patch(c.site), normal))
        # held movable props: (mass, [(site, body)] of its grips, barbell?)
        self.held = []
        for pname, cfg in sorted(solver.p.props.items()):
            prop = self.model.props[pname]
            if not prop.movable:
                continue
            grips = [(c.site, int(self.m.site_bodyid[self.model.sites[c.site]])) for c in solver.grips
                     if c.prop == pname]
            if grips:
                self.held.append((prop.mass_kg, grips, cfg["kind"] == "barbell"))

    def active(self, q: np.ndarray) -> np.ndarray:
        """(nv,) active joint torque of pose q held still (root rows 0)."""
        m, d = self.m, self.d
        qfrc = contacts.inverse_dynamics(m, d, q, np.zeros(m.nv), np.zeros(m.nv))     # kinematics in d
        ext = np.zeros(m.nv)
        for mass, grips, barbell in self.held:
            pts = [d.site_xpos[self.model.sites[site]].copy() for site, _ in grips]
            centre = 0.5 * (pts[0] + pts[1]) if barbell and len(pts) == 2 else pts[0]
            wrench = np.array([0.0, 0.0, mass * 9.81, 0.0, 0.0, 0.0])
            sol = contacts.distribute_prop(centre, [(site, body, p) for (site, body), p in zip(grips, pts)], [],
                                           self.mu, wrench)
            for _, body, point, f in sol["forces"]:
                ext += contacts.generalized_force(m, d, body, point, -f)
            for _, body, tau in sol["moments"]:
                ext += contacts.generalized_moment(m, d, body, -tau)
        points = []
        for patch, normal in self.patches:
            for body, local in patch:
                points.append((body, d.xpos[body] + d.xmat[body].reshape(3, 3) @ local, normal))
        b = qfrc - ext
        tau = b - contacts.distribute(m, d, points, self.mu, b)["generalized"]
        ang = np.degrees(q[self.qadr])
        t = tau[self.dofs]
        stop = np.where((ang >= self.hi - self.band) & (t < 0), np.maximum(t, -self.stop_cap),
                        np.where((ang <= self.lo + self.band) & (t > 0), np.minimum(t, self.stop_cap), 0.0))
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
