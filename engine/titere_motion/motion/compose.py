"""Build compiled motions by hand from joint angles: test motions, fixtures, examples.

Not a solver: it places the root so that a chosen body keeps a given world pose
(e.g. the left foot flat where it stands) and puts props where the hands are.
Everything is deterministic numpy + MuJoCo forward kinematics.
"""

from __future__ import annotations

import mujoco
import numpy as np

from titere_motion.model import bar_places, equipment
from titere_motion.model.build import Model, hinge_dofs
from titere_motion.motion.format import CompiledMotion, Contact, Phase

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def mat2quat(R) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    if q[0] < 0:
        q = -q
    return q


def quat2mat(q) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


def axis_angle_quat(axis, deg) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    h = np.radians(deg) / 2.0
    return np.concatenate([[np.cos(h)], np.sin(h) * a])


def quat_mul(a, b) -> np.ndarray:
    """Product of two quaternions (w, x, y, z): the rotation b, then a."""
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
    return out


def zero_joints() -> dict:
    return {n: 0.0 for n in hinge_dofs()}


def anchor_root(model: Model, joints: dict, body: str, target_pos, target_R) -> tuple[np.ndarray, np.ndarray]:
    """Root (pos, quat) that puts ``body`` at the world pose (target_pos, target_R)."""
    q = model.qpos(np.zeros(3), IDENTITY, joints)
    d = model.forward(q, d=mujoco.MjData(model.mj))
    b = model.segments[body]
    p_c, R_c = d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()
    root = model.segments["pelvis"]
    p_r, R_r = d.xpos[root].copy(), d.xmat[root].reshape(3, 3).copy()
    D = np.asarray(target_R) @ R_c.T
    return np.asarray(target_pos) + D @ (p_r - p_c), mat2quat(D @ R_r)


def rest_pose_of(model: Model, body: str) -> tuple[np.ndarray, np.ndarray]:
    d = model.forward(model.rest_qpos(), d=mujoco.MjData(model.mj))
    b = model.segments[body]
    return d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()


def feet_anchor(model: Model, joints: dict, body: str = "calcaneus.L", shift=(0.0, 0.0, 0.0)):
    """Root pose keeping ``body`` where it stands at rest (plus ``shift``)."""
    p, R = rest_pose_of(model, body)
    return anchor_root(model, joints, body, p + np.asarray(shift, float), R)


def _hand_up(model: Model, d, side: str) -> np.ndarray:
    """The hand's long axis (its local z, up at rest) in the world."""
    return d.xmat[model.segments[f"hand.{side}"]].reshape(3, 3)[:, 2].copy()


def _roll_reference(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Unit vector of ``ref`` normal to the unit axis ``x`` (world up if ``ref`` is along it)."""
    z = ref - (ref @ x) * x
    if np.linalg.norm(z) < 1e-6:
        up = np.array([0.0, 0.0, 1.0]) if abs(x[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        z = up - (up @ x) * x
    return z / np.linalg.norm(z)


def bar_between_palms(model: Model, qpos, offset=(0.0, 0.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
    """Barbell pose with its axis through both palm centres (centre midway), plus an offset.
    Its roll about the axis follows the hands (local z along their mean long axis), so a bar
    in a locked grip turns with the palms instead of slipping in them."""
    d = model.forward(qpos, d=mujoco.MjData(model.mj))
    pl = d.site_xpos[model.sites["palm_center.L"]].copy()
    pr = d.site_xpos[model.sites["palm_center.R"]].copy()
    x = pl - pr
    x /= np.linalg.norm(x)
    z = _roll_reference(x, _hand_up(model, d, "L") + _hand_up(model, d, "R"))
    y = np.cross(z, x)
    return 0.5 * (pl + pr) + np.asarray(offset, float), mat2quat(np.column_stack([x, y, z]))


def bar_on_body(model: Model, qpos, name: str, contacts) -> tuple[np.ndarray, np.ndarray]:
    """Pose of a barbell where its contacts put it: between the palms that hold it, else in the crooks of the
    elbows or on the place that bears it (model.bar_places)."""
    h = bar_places.holder(model, bar_places.bar_sites(contacts, name), model.props[name].data["geoms"][0][3])
    if h.palms:
        return bar_between_palms(model, qpos)
    c, R = bar_places.pose(model, model.forward(qpos, d=mujoco.MjData(model.mj)), h)
    return c, mat2quat(R)


def dumbbell_in_palm(model: Model, qpos, side: str, offset=(0.0, 0.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
    """Dumbbell pose with its handle along the hand's grip axis, centred on the palm centre,
    turning with the hand about the handle (local z along the hand's long axis)."""
    d = model.forward(qpos, d=mujoco.MjData(model.mj))
    p = d.site_xpos[model.sites[f"palm_center.{side}"]].copy()
    x = model.grip_axis_world(d, side)
    z = _roll_reference(x, _hand_up(model, d, side))
    y = np.cross(z, x)
    return p + np.asarray(offset, float), mat2quat(np.column_stack([x, y, z]))


def held_prop(model: Model, qpos, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Pose of a held prop whose frame model.equipment defines (a kettlebell, an angled bar, a cable's
    or a band's attachment) in the hand or hands that hold it."""
    data = model.props[name].data
    d = model.forward(qpos, d=mujoco.MjData(model.mj))

    def site(n):
        return d.site_xpos[model.sites[n]].copy()

    sides = data["hands"]
    anchor = equipment.anchor_point(data, site) if "anchor" in data else None
    c, R = equipment.held_pose(data, {s: site(f"palm_center.{s}") for s in sides},
                               {s: model.grip_axis_world(d, s) for s in sides},
                               {s: _hand_up(model, d, s) for s in sides}, anchor)
    return c, mat2quat(R)


class Builder:
    """Accumulate frames, then emit a CompiledMotion."""

    def __init__(self, model: Model, fps: float = 30.0):
        self.model = model
        self.fps = fps
        self.root_pos, self.root_quat, self.joints, self.props = [], [], [], {}

    def add(self, joints: dict, root=None, props: dict | None = None):
        """One frame. ``joints`` overrides the zero pose; ``root`` is (pos, quat), else the left
        foot is anchored where it stands at rest. ``props``: name -> (pos, quat) or a callable
        f(model, qpos) -> (pos, quat)."""
        j = zero_joints()
        j.update(joints)
        pos, quat = feet_anchor(self.model, j) if root is None else root
        q = self.model.qpos(pos, quat, j)
        self.root_pos.append(np.asarray(pos, float))
        self.root_quat.append(np.asarray(quat, float) / np.linalg.norm(quat))
        self.joints.append(j)
        for name, v in (props or {}).items():
            pose = v(self.model, q) if callable(v) else v
            self.props.setdefault(name, []).append((np.asarray(pose[0], float), np.asarray(pose[1], float)))
        return q

    def motion(self, contacts=(), phases=(), **kw) -> CompiledMotion:
        n = len(self.joints)
        kw.setdefault("calibration", self.model.calibration)
        for name, poses in self.props.items():
            if len(poses) != n:
                raise ValueError(f"prop {name} has {len(poses)} poses for {n} frames")
        return CompiledMotion(
            fps=self.fps,
            root_pos=np.array(self.root_pos), root_quat=np.array(self.root_quat),
            joints={k: np.array([f[k] for f in self.joints]) for k in hinge_dofs()},
            prop_poses={k: (np.array([p for p, _ in v]), np.array([q for _, q in v])) for k, v in self.props.items()},
            props={k: dict(v) for k, v in self.model.props_config.items()},
            contacts=[c if isinstance(c, Contact) else Contact(**c) for c in contacts],
            phases=[p if isinstance(p, Phase) else Phase(**p) for p in phases],
            profile=self.model.profile.name, **kw)


def feet_contacts(n: int, lock: str = "full") -> list:
    return [Contact(f"sole.{s}", "floor", lock, [(0, n - 1)]) for s in ("L", "R")]


def cosine(a: float, b: float, n: int) -> np.ndarray:
    """n samples from a to b and back to a (a smooth rep)."""
    t = np.linspace(0.0, 1.0, n)
    return a + (b - a) * 0.5 * (1.0 - np.cos(2.0 * np.pi * t))
