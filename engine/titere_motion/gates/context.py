"""Kinematics of a compiled motion on its model, computed once and shared by the gates.

Measures (titere_motion.skeleton.MEASURES) are measured from the frames of the
model, never read from a solver's targets. Joint-angle measures equal the model's
DOFs because its joints are built on the anatomical axes; segment orientations and
the humerothoracic shoulder angles are computed geometrically.
"""

from __future__ import annotations

import mujoco
import numpy as np

from titere_motion import skeleton
from titere_motion.model.build import Model, build_model
from titere_motion.motion.format import CompiledMotion

SIDES = ("L", "R")
SUPPORT_KINDS = ("bench",)
VALGUS_MIN_PROJECTION = 0.5


def _plane_min():
    from titere_motion.gates.common import th
    return th("rom", "shoulder_plane_min_elevation_deg")


class Context:
    def __init__(self, motion: CompiledMotion, model: Model | None = None):
        self.motion = motion
        self.model = build_model(motion.profile, motion.props) if model is None else model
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

    def support_normal(self, contact, d=None):
        """Surface normal of a support contact (floor or a static prop's pad); None for a
        contact with a movable prop."""
        if contact.on == "floor":
            return np.array([0.0, 0.0, 1.0])
        p = self.model.props.get(contact.prop)
        if p is None or p.movable:
            return None
        if d is None:
            raise ValueError("pass the frame's MjData for a prop surface")
        return d.xmat[p.body].reshape(3, 3)[:, 2].copy()

    def surface_height(self, contact, i: int, point) -> float:
        """Signed height of a world point above the contact's support surface."""
        if contact.on == "floor":
            return float(point[2])
        p = self.model.props[contact.prop]
        R = self.xmat[i, p.body].reshape(3, 3)
        o = self.xpos[i, p.body]
        return float((np.asarray(point) - o) @ R[:, 2])

    def patch_points(self, site: str, i: int) -> np.ndarray:
        out = []
        for body, local in self.model.patch(site):
            out.append(self.xpos[i, body] + self.xmat[i, body].reshape(3, 3) @ local)
        return np.array(out)

    def palm_support(self, side: str, i: int) -> bool:
        for c in self.motion.active_contacts(i):
            if c.site == f"palm_center.{side}" and (c.on == "floor" or (
                    c.prop in self.model.props and self.model.props[c.prop].kind in SUPPORT_KINDS)):
                return True
        return False

    # ------------------------------------------------------------ measures

    def measures(self) -> dict:
        """measure name (with .L/.R for sided ones) -> (n,) values, degrees or H."""
        if self._measures is None:
            self._measures = self._compute_measures()
        return self._measures

    def _compute_measures(self) -> dict:
        mo, n = self.motion, self.motion.n
        out = {}
        J = self.joint_deg
        PLANE_MIN_ELEVATION_DEG = _plane_min()

        def sag_incl(v):          # angle from vertical in the sagittal plane, + forward (-Y)
            return np.degrees(np.arctan2(-v[:, 1], v[:, 2]))

        thorax = self.body_pos("head") - self.body_pos("thorax")
        out["trunk_incl"] = sag_incl(thorax)
        up = np.array([self.xmat[i, self.model.segments["pelvis"]].reshape(3, 3)[:, 2] for i in range(n)])
        out["pelvis_tilt"] = sag_incl(up)
        out["lumbar_flex"] = J("lumbar_flex")
        out["cervical_flex"] = J("cervical_flex")
        ankle_mid = 0.5 * (self.body_pos("talus.L") + self.body_pos("talus.R"))
        sh_mid = 0.5 * (self.body_pos("humerus.L") + self.body_pos("humerus.R"))
        v = sh_mid - ankle_mid
        out["body_incl"] = np.degrees(np.arctan2(v[:, 2], np.linalg.norm(v[:, :2], axis=1)))
        out["hip_height"] = 0.5 * (self.body_pos("femur.L")[:, 2] + self.body_pos("femur.R")[:, 2]) / self.H
        for s in SIDES:
            lat = 1.0 if s == "L" else -1.0
            out[f"hip_flex.{s}"] = J(f"hip_flex.{s}")
            out[f"hip_ext.{s}"] = -J(f"hip_flex.{s}")
            out[f"hip_abd.{s}"] = -J(f"hip_add.{s}")
            out[f"knee_flex.{s}"] = J(f"knee_flex.{s}")
            out[f"ankle_dorsi.{s}"] = J(f"ankle_dorsi.{s}")
            out[f"mtp_ext.{s}"] = J(f"mtp_ext.{s}")
            out[f"elbow_flex.{s}"] = J(f"elbow_flex.{s}")
            out[f"forearm_pro.{s}"] = J(f"forearm_pro.{s}")
            out[f"wrist_flex.{s}"] = J(f"wrist_flex.{s}")
            out[f"wrist_ext.{s}"] = -J(f"wrist_flex.{s}")
            out[f"wrist_ulnar_dev.{s}"] = J(f"wrist_dev.{s}")
            out[f"scap_elev.{s}"] = J(f"scap_elevation.{s}")
            out[f"scap_retract.{s}"] = -J(f"scap_abduction.{s}")
            # clinical humeral rotation (external +): the plane-of-elevation and axial Euler
            # angles both turn the arm about its long axis, so neutral is axial = -plane
            out[f"shoulder_rot.{s}"] = -(J(f"gh_plane_of_elevation.{s}") + J(f"gh_axial_rot.{s}"))
            out[f"shin_incl.{s}"] = sag_incl(self.body_pos(f"tibia.{s}") - self.body_pos(f"talus.{s}"))
            # knee valgus: frontal-plane projection angle (hip-knee-ankle) in the frontal plane
            # of the pelvis (its medio-lateral axis and the vertical). Undefined (NaN, not
            # judged) when the thigh or shank projection is shorter than VALGUS_MIN_PROJECTION
            # of its length or the thigh does not point down: a 2-D projection angle has no
            # meaning when the thigh points at the viewer (deep hip flexion).
            hip, knee, ank = self.body_pos(f"femur.{s}"), self.body_pos(f"tibia.{s}"), self.body_pos(f"talus.{s}")
            val = np.full(n, np.nan)
            for i in range(n):
                ml = self.xmat[i, self.model.segments["pelvis"]].reshape(3, 3)[:, 0].copy()
                ml[2] = 0.0
                if np.linalg.norm(ml) < 1e-6:
                    continue
                ml /= np.linalg.norm(ml)
                P = lambda p: np.array([p @ ml, p[2]])  # noqa: E731
                t3, s3 = knee[i] - hip[i], ank[i] - knee[i]
                th, sh = P(t3), P(s3)
                if (np.linalg.norm(th) < VALGUS_MIN_PROJECTION * np.linalg.norm(t3)
                        or np.linalg.norm(sh) < VALGUS_MIN_PROJECTION * np.linalg.norm(s3) or th[1] >= 0):
                    continue
                ang = np.degrees(np.arctan2(th[0] * sh[1] - th[1] * sh[0], th @ sh))
                # thigh then shank turning toward lateral = knee medial = valgus
                val[i] = ang * lat
            out[f"knee_valgus.{s}"] = val
            # humerothoracic angles, humerus = elbow - glenohumeral centre in the thorax frame
            gh, el = self.body_pos(f"humerus.{s}"), self.body_pos(f"ulna.{s}")
            fl, ab, pl = np.zeros(n), np.zeros(n), np.full(n, np.nan)
            for i in range(n):
                R = self.xmat[i, self.model.segments["thorax"]].reshape(3, 3)
                h = R.T @ (el[i] - gh[i])
                h /= np.linalg.norm(h)
                fl[i] = np.degrees(np.arctan2(-h[1], -h[2]))
                ab[i] = np.degrees(np.arccos(np.clip(-h[2], -1.0, 1.0)))
                if ab[i] >= PLANE_MIN_ELEVATION_DEG:
                    pl[i] = np.degrees(np.arctan2(-h[1], lat * h[0]))
            out[f"shoulder_flex.{s}"] = fl
            out[f"shoulder_ext.{s}"] = -fl
            out[f"shoulder_abd.{s}"] = ab
            out[f"shoulder_plane.{s}"] = pl
        return out


def measure_base(name: str) -> str:
    return skeleton.measure_of(name) or name
