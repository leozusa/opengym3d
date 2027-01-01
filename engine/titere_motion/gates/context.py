"""Kinematics of a compiled motion on its model, computed once and shared by the gates.

Measures (titere_motion.skeleton.MEASURES) are measured from the frames of the
model, never read from a solver's targets. Joint-angle measures equal the model's
DOFs because its joints are built on the anatomical axes; segment orientations and
the humerothoracic shoulder angles are computed geometrically.
"""

from __future__ import annotations

import mujoco
import numpy as np

from titere_motion import measures, skeleton
from titere_motion.model import equipment, pads, rolling, supports
from titere_motion.model.build import Model, build_model
from titere_motion.motion.format import CompiledMotion

SIDES = ("L", "R")
SUPPORT_KINDS = ("bench", "mat", "adjustable_bench", "box", "preacher_bench", "decline_bench", "pad")
GRIP_KINDS = ("barbell", "dumbbell", "lever") + equipment.HELD_KINDS
VALGUS_MIN_PROJECTION = 0.6
SDF_STEP = 1.0e-6


def check_calibration(motion: CompiledMotion, model: Model) -> None:
    """A motion is judged only on the skeleton it was compiled on (T4): its calibration set and
    the model's must be the same (None: the default tables). Raises CalibrationMismatch."""
    from titere_motion.calibration.switch import ENV
    from titere_motion.errors import CalibrationMismatch
    want, have = motion.calibration, getattr(model, "calibration", None)
    if want == have:
        return
    name = motion.slug or "the motion"

    def label(c):
        return f"calibration set {c!r}" if c is not None else "the default tables (no calibration)"

    fix = f"{ENV}={want}" if want is not None else f"{ENV} unset"
    raise CalibrationMismatch(f"{name} [{motion.profile}] was compiled with {label(want)} but the model is built "
                              f"with {label(have)}; judge it with {fix}, or recompile it")


def _plane_min():
    from titere_motion.gates.common import th
    return th("rom", "shoulder_plane_min_elevation_deg")


def _th(group, key):
    from titere_motion.gates.common import th
    return th(group, key)


def part_distance(kind: str, geom, size, p) -> float:
    """Signed distance (negative inside) from a point to a prop part, all in the prop frame.
    ``kind``/``geom``/``size`` as in mjcf.prop_geometry: capsule and cylinder (end points,
    radius), sphere (centre, radius), box (centre, half sizes)."""
    p = np.asarray(p, float)
    if kind == "sphere":
        return float(np.linalg.norm(p - np.asarray(geom, float)) - size)
    if kind == "box":
        q = np.abs(p - np.asarray(geom, float)) - np.asarray(size, float)
        return float(np.linalg.norm(np.maximum(q, 0.0)) + min(float(q.max()), 0.0))
    a, b = (np.asarray(x, float) for x in geom)
    ab = b - a
    if kind == "capsule":
        t = float(np.clip((p - a) @ ab / (ab @ ab), 0.0, 1.0))
        return float(np.linalg.norm(p - (a + t * ab)) - size)
    if kind == "cylinder":
        h = 0.5 * float(np.linalg.norm(ab))
        u = ab / (2.0 * h)
        q = p - 0.5 * (a + b)
        x = float(q @ u)
        dd = np.array([np.linalg.norm(q - x * u) - size, abs(x) - h])
        return float(min(dd.max(), 0.0) + np.linalg.norm(np.maximum(dd, 0.0)))
    raise ValueError(f"unknown prop part kind {kind!r}")


class Context:
    def __init__(self, motion: CompiledMotion, model: Model | None = None):
        self.motion = motion
        self.model = build_model(motion.profile, motion.props) if model is None else model
        check_calibration(motion, self.model)
        m = self.model.mj
        n = motion.n
        self.H = self.model.profile.stature_m
        self.qpos = np.array([self.model.qpos(motion.root_pos[i], motion.root_quat[i], motion.frame_joints(i))
                              for i in range(n)])
        self.xpos = np.zeros((n, m.nbody, 3))
        self.xmat = np.zeros((n, m.nbody, 9))
        self.site_xpos = np.zeros((n, m.nsite, 3))
        self.site_xmat = np.zeros((n, m.nsite, 9))
        self.com = np.zeros((n, 3))
        d = mujoco.MjData(m)
        self._d = d
        for i in range(n):
            self.model.forward(self.qpos[i], motion.prop_pose(i), d=d)
            self.xpos[i] = d.xpos
            self.xmat[i] = d.xmat
            self.site_xpos[i] = d.site_xpos
            self.site_xmat[i] = d.site_xmat
            self.com[i] = d.subtree_com[self.model.segments["pelvis"]]
        self._measures = None

    # ------------------------------------------------------------ lookups

    def data(self, i: int) -> mujoco.MjData:
        """Scratch MjData with frame i's kinematics (valid until the next call)."""
        return self.model.forward(self.qpos[i], self.motion.prop_pose(i), d=self._d)

    def body_pos(self, segment: str) -> np.ndarray:
        return self.xpos[:, self.model.segments[segment]]

    def body_R(self, segment: str, i: int) -> np.ndarray:
        return self.xmat[i, self.model.segments[segment]].reshape(3, 3)

    def site(self, name: str) -> np.ndarray:
        return self.site_xpos[:, self.model.sites[name]]

    def joint_deg(self, dof: str) -> np.ndarray:
        return np.asarray(self.motion.joints[dof], float)

    def is_support(self, contact) -> bool:
        """A support contact: the floor or a static prop's pad."""
        return contact.on == "floor" or (contact.prop in self.model.props
                                         and not self.model.props[contact.prop].movable)

    def is_grip(self, contact) -> bool:
        """A palm gripping a movable prop's grip section (barbell shaft, dumbbell handle)."""
        p = self.model.props.get(contact.prop)
        return (p is not None and p.movable and p.kind in GRIP_KINDS
                and contact.site.startswith("palm_center."))

    def is_static_grip(self, contact) -> bool:
        """A palm gripping a static bar (a pull-up bar, dip bars) that carries the body."""
        p = self.model.props.get(contact.prop)
        return p is not None and "holds" in p.data and contact.site.startswith("palm_center.")

    def hold_line(self, contact, i: int):
        """(point, unit axis, half length) in the world of the static bar a palm grips on frame i."""
        p = self.model.props[contact.prop]
        o, ax, half = p.data["holds"][contact.site.split(".")[1]]
        R = self.xmat[i, p.body].reshape(3, 3)
        return self.xpos[i, p.body] + R @ o, R @ ax, half

    def hold_contacts(self, contact, i: int) -> list:
        """[(body, point, normal)] where a static bar bears on a palm that grips it on frame i; empty
        when the bar does not lie in the hand."""
        if not self.support_points(contact, i):
            return []
        _, ax, _ = self.hold_line(contact, i)
        p = self.model.props[contact.prop].data
        sid = self.model.sites[contact.site]
        body = int(self.model.mj.site_bodyid[sid])
        return [(body, w, n) for w, n in equipment.grip_contacts(self.site_xpos[i, sid], ax, p["radius_m"], p["grip_half_m"])]

    def held_pull(self, name: str, i: int) -> dict:
        """What pulls a cable or band prop on frame i: ``pulls`` (equipment.Pull, world), the total
        ``force`` on the prop and the ``tension`` of each (N), ``lines`` [(name, end, end)] and
        ``reactions`` [(site, body, point, force on the body)] of an anchor under the feet."""
        p = self.model.props[name]
        c, R = self.xpos[i, p.body], self.xmat[i, p.body].reshape(3, 3)

        def site(n):
            return self.site_xpos[i, self.model.sites[n]]

        palms = {s: site(f"palm_center.{s}") for s in SIDES}
        pulls = equipment.pulls(p.data, c, R, palms, site)
        return {"pulls": pulls, "force": sum(q.force for q in pulls),
                "tension": [float(np.linalg.norm(q.force)) for q in pulls],
                "lines": equipment.line_segments(p.data, palms, pulls),
                "reactions": [(n, int(self.model.mj.site_bodyid[self.model.sites[n]]), site(n).copy(), -w * q.force)
                              for q in pulls for n, w in q.holds]}

    def prop_com(self, name: str) -> np.ndarray:
        """(n, 3) centre of mass of a movable prop."""
        p = self.model.props[name]
        c = self.xpos[:, p.body]
        return c if "com" not in p.data else \
            equipment.com(p.data, c, self.xmat[:, p.body].reshape(-1, 3, 3))

    def pad_frame(self, contact, i: int):
        """(pad, world origin, world axes) of the static pad a support contact names on frame i
        (model.pads: a flat bench's pad, a mat, an adjustable bench's seat or backrest)."""
        p = self.model.props[contact.prop]
        _, pad = pads.pad_of(p.data, contact.part)
        o, R = pads.frame(pad, self.xpos[i, p.body], self.xmat[i, p.body])
        return pad, o, R

    def round_shape(self, contact, i: int):
        """(shape, world centre) of the round support (model.supports) a contact is on, on frame i; None otherwise."""
        p = self.model.props.get(contact.prop)
        s = None if p is None else supports.shape_of(p.data, contact.part)
        return None if s is None else (s, self.xpos[i, p.body] + self.xmat[i, p.body].reshape(3, 3) @ s["centre"])

    def tether(self, contact, i: int):
        """(where it is tied (world), its length (m) or None) of the strap a contact holds, on frame i; None otherwise."""
        p = self.model.props.get(contact.prop)
        if p is None or "tethers" not in p.data:
            return None
        s = contact.site[-1]
        return self.xpos[i, p.body] + self.xmat[i, p.body].reshape(3, 3) @ p.data["tethers"][s], p.data["lengths"][s]

    def support_normal(self, contact, i: int):
        """Surface normal of a support contact (floor or a static prop's pad) on frame i; None
        for a contact with a movable prop."""
        if contact.on == "floor":
            return np.array([0.0, 0.0, 1.0])
        p = self.model.props.get(contact.prop)
        if p is None or p.movable:
            return None
        if self.is_static_grip(contact):
            return np.array([0.0, 0.0, 1.0])            # the bar carries the hand from below
        on = self.round_shape(contact, i)
        if on is not None:
            return supports.normal(*on, self.site_xpos[i, self.model.sites[contact.site]])
        tied = self.tether(contact, i)
        if tied is not None:                            # the way a strap pulls: along itself
            v = tied[0] - self.site_xpos[i, self.model.sites[contact.site]]
            return v / np.linalg.norm(v)
        return self.pad_frame(contact, i)[2][:, 2].copy()

    def surface_height(self, contact, i: int, point) -> float:
        """Signed height of a world point above the contact's support surface (along its normal)."""
        if contact.on == "floor":
            return float(point[2])
        on = self.round_shape(contact, i)
        if on is not None:
            return float(supports.height(*on, point))
        _, o, R = self.pad_frame(contact, i)
        return float((np.asarray(point) - o) @ R[:, 2])

    def pad_overhang(self, contact, i: int, point) -> float:
        """How far a world point's projection on a static prop's pad lies outside the pad's
        rectangle (its width x length in the pad's frame); 0 on the pad or the floor."""
        if contact.on == "floor":
            return 0.0
        on = self.round_shape(contact, i)
        if on is not None:
            return float(max(supports.overhang(*on, point), 0.0))
        pad, o, R = self.pad_frame(contact, i)
        loc = R.T @ (np.asarray(point, float) - o)
        dx = max(abs(loc[0]) - 0.5 * pad["width_m"], 0.0)
        dy = max(abs(loc[1]) - 0.5 * pad["length_m"], 0.0)
        return float(np.hypot(dx, dy))

    def support_points(self, contact, i: int) -> list:
        """Patch points of a support contact that can bear load on frame i: within the height
        band of the surface and over the pad (within the edge tolerance). [(body, local, world)].
        A palm gripping a static bar bears on two points of its grip line (Model.grip_patch) while the
        bar lies in the hand, within the grip's distance of its axis."""
        if self.is_static_grip(contact):
            pc = self.site_xpos[i, self.model.sites[contact.site]]
            o, ax, half = self.hold_line(contact, i)
            t = float((pc - o) @ ax)
            if np.linalg.norm(pc - o - t * ax) > _th("contact", "grip_axis_distance_max_m") or abs(t) > half:
                return []
            return [(body, local, self.xpos[i, body] + self.xmat[i, body].reshape(3, 3) @ local)
                    for body, local in self.model.grip_patch(contact.site)]
        tied = self.tether(contact, i)
        if tied is not None:                            # its end, while the strap is taut
            sid = self.model.sites[contact.site]
            w = self.site_xpos[i, sid]
            taut = tied[1] is not None and abs(np.linalg.norm(w - tied[0]) - tied[1]) <= _th("contact", "slip_max_m")
            return [(int(self.model.mj.site_bodyid[sid]), self.model.mj.site_pos[sid].copy(), w.copy())] if taut else []
        lo, hi = _th("contact", "support_height_min_m"), _th("contact", "support_height_max_m")
        edge = _th("contact", "support_pad_edge_tolerance_m")
        out = []
        for body, local in supports.touching(self.model, contact.site, self.round_shape(contact, i) is not None):
            w = self.xpos[i, body] + self.xmat[i, body].reshape(3, 3) @ local
            if lo <= self.surface_height(contact, i, w) <= hi and self.pad_overhang(contact, i, w) <= edge:
                out.append((body, local, w))
        return out + self._roll_points(contact, i) if out else out

    def _roll_points(self, contact, i: int) -> list:
        """Where the round of the back beside a support contact's patch touches its surface on frame i
        (model.rolling), as support_points gives them."""
        entry = rolling.entry_of(contact.site, contact.on, {(c.site, c.on) for c in self.motion.active_contacts(i)})
        if entry is None:
            return []

        def at(body, local):
            return (self.xpos[i, body] + self.xmat[i, body].reshape(3, 3) @ local)[None]

        pts, rolls, _ = rolling.points(self.model, entry, at, lambda p: np.array(
            [[self.surface_height(contact, i, x) for x in p[0]]]), self.support_normal(contact, i))
        body = self.model.patch(contact.site)[0][0]
        return [(body, self.xmat[i, body].reshape(3, 3).T @ (w - self.xpos[i, body]), w) for w in pts[0]
                if rolls[0] and self.pad_overhang(contact, i, w) <= _th("contact", "support_pad_edge_tolerance_m")]

    def prop_distance(self, contact, i: int, point) -> tuple[float, np.ndarray]:
        """Signed distance (m, negative inside) from a world point to the surface of the prop
        part a contact names, and the unit direction (world) in which the body pushes the prop
        at that point (minus the distance gradient)."""
        p = self.model.props[contact.prop]
        R = self.xmat[i, p.body].reshape(3, 3)
        loc = R.T @ (np.asarray(point, float) - self.xpos[i, p.body])
        parts = [g for g in p.data["geoms"] if g[0] == contact.part] or list(p.data["geoms"])

        def sdf(x):
            return min(part_distance(kind, geom, size, x) for _, kind, geom, size in parts)

        dist = sdf(loc)
        grad = np.array([sdf(loc + SDF_STEP * e) - sdf(loc - SDF_STEP * e) for e in np.eye(3)])
        nrm = float(np.linalg.norm(grad))
        push = -(R @ grad) / nrm if nrm > 0 else np.zeros(3)
        return dist, push

    def prop_contact_points(self, contact, i: int) -> list:
        """Patch points of a non-grip contact with a movable prop on frame i, with their signed
        distance to the prop part and push direction: [(body, local, world, distance, push)]."""
        out = []
        for body, local in self.model.patch(contact.site, bearing=True):
            w = self.xpos[i, body] + self.xmat[i, body].reshape(3, 3) @ local
            dist, push = self.prop_distance(contact, i, w)
            out.append((body, local, w, dist, push))
        return out

    def prop_bearing_points(self, contact, i: int) -> list:
        """The prop_contact_points within the contact height band: they can carry the prop."""
        lo, hi = _th("contact", "support_height_min_m"), _th("contact", "support_height_max_m")
        return [pt for pt in self.prop_contact_points(contact, i) if lo <= pt[3] <= hi]

    def prop_floor_points(self, prop_name: str, i: int) -> list:
        """World points of a movable prop that can rest on the floor on frame i: the lowest
        points of each part (the bottom of each end sphere of a capsule, the lowest rim point
        of each end face of a cylinder, four rim points of a face lying flat, the corners of a
        box) whose height is within the contact band [support_height_min_m,
        support_height_max_m] of the floor."""
        lo, hi = _th("contact", "support_height_min_m"), _th("contact", "support_height_max_m")
        p = self.model.props[prop_name]
        R = self.xmat[i, p.body].reshape(3, 3)
        o = self.xpos[i, p.body]
        up = np.array([0.0, 0.0, 1.0])
        cands = []
        for _, kind, geom, size in p.data["geoms"]:
            if kind == "sphere":
                cands.append(o + R @ np.asarray(geom, float) - size * up)
                continue
            if kind == "box":
                c, h = np.asarray(geom, float), np.asarray(size, float)
                cands += [o + R @ (c + h * np.array(s)) for s in
                          ((sx, sy, sz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1))]
                continue
            ends = [o + R @ np.asarray(e, float) for e in geom]
            if kind == "capsule":
                cands += [e - size * up for e in ends]
                continue
            u = ends[1] - ends[0]
            u /= np.linalg.norm(u)
            down = (up @ u) * u - up                  # toward the lowest rim point of an end face
            if np.linalg.norm(down) < 1e-6:           # axis vertical: the face lies flat
                e1 = np.cross(u, [1.0, 0.0, 0.0])
                e1 /= np.linalg.norm(e1)
                e2 = np.cross(u, e1)
                cands += [e + size * s for e in ends for s in (e1, -e1, e2, -e2)]
            else:
                cands += [e + size * down / np.linalg.norm(down) for e in ends]
        return [w for w in cands if lo <= w[2] <= hi]

    def patch_points(self, site: str, i: int) -> np.ndarray:
        out = []
        for body, local in self.model.patch(site):
            out.append(self.xpos[i, body] + self.xmat[i, body].reshape(3, 3) @ local)
        return np.array(out)

    def palm_support(self, side: str, i: int) -> bool:
        for c in self.motion.active_contacts(i):
            if c.site == f"palm_center.{side}" and (c.on == "floor" or (
                    c.prop in self.model.props and self.model.props[c.prop].kind in SUPPORT_KINDS + ("ball",))):
                return True
        return False

    def foot_support(self, side: str, i: int) -> bool:
        """Whether a foot stands on its sole or its forefoot on frame i."""
        return any(c.site in (f"sole.{side}", f"forefoot.{side}") and self.is_support(c)
                   for c in self.motion.active_contacts(i))

    # ------------------------------------------------------------ measures

    def measures(self) -> dict:
        """measure name (with .L/.R for sided ones) -> (n,) values, degrees or H."""
        if self._measures is None:
            self._measures = self._compute_measures()
        return self._measures

    def support_surface_z(self) -> np.ndarray:
        """Height of the support surface under the body on each frame: the top of a static
        prop (mat, bench pad) carrying an active contact, else the floor (0)."""
        out = np.zeros(self.motion.n)
        for i in range(self.motion.n):
            for c in self.motion.active_contacts(i):
                p = self.model.props.get(c.prop)
                if p is not None and p.kind in SUPPORT_KINDS:
                    out[i] = max(out[i], float(self.xpos[i, p.body][2]))
        return out

    def _compute_measures(self) -> dict:
        joints = {k: self.joint_deg(k) for k in self.motion.joints}
        return measures.compute(self.model, self.xpos, self.xmat, joints, self.support_surface_z(),
                                plane_min_elevation_deg=_plane_min(),
                                extra=skeleton.targeted_opt_in(self.motion.targets))


def measure_base(name: str) -> str:
    return skeleton.measure_of(name) or name
