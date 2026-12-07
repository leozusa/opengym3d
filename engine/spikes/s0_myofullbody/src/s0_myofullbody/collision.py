"""Collision proxies: a barbell capsule against the body's collision geoms.

MyoFullBody carries capsule/ellipsoid collision geoms (contype 1) on most
segments. ``mj_geomDistance`` gives the signed distance between two geoms
(negative = penetration depth), independent of contype/conaffinity filters.
"""

from __future__ import annotations

import dataclasses

import mujoco
import numpy as np

from . import model as fb

BAR_RADIUS = 0.014  # m, a standard 28 mm shaft
BAR_HALF_LENGTH = 1.1  # m, 2.2 m bar
LEG_BODIES = ("femur_r", "tibia_r", "femur_l", "tibia_l")


def add_bar(spec: mujoco.MjSpec, radius: float = BAR_RADIUS, half_length: float = BAR_HALF_LENGTH) -> None:
    """A mocap body ``bar`` with a capsule along world X (the figure's left-right)."""
    b = spec.worldbody.add_body(name="bar", mocap=True, pos=[0, -1, 0.5])
    s = np.sqrt(0.5)
    b.add_geom(name="bar_shaft", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[radius, half_length, 0],
               quat=[s, 0, s, 0], contype=0, conaffinity=0, group=5, mass=0.0)


def is_collision_geom(m: mujoco.MjModel, g: int) -> bool:
    return bool(m.geom_contype[g] or m.geom_conaffinity[g]) and m.geom_bodyid[g] != 0


def inventory(m: mujoco.MjModel) -> dict[str, list[str]]:
    """Collision geoms per body: '<name>:<type>'."""
    out: dict[str, list[str]] = {}
    for g in range(m.ngeom):
        if not is_collision_geom(m, g):
            continue
        b = m.body(m.geom_bodyid[g]).name
        t = mujoco.mjtGeom(m.geom_type[g]).name.replace("mjGEOM_", "").lower()
        out.setdefault(b, []).append(f"{m.geom(g).name or '#' + str(g)}:{t}")
    return out


def _capsule_axis(d: mujoco.MjData, m: mujoco.MjModel, g: int) -> tuple[np.ndarray, np.ndarray]:
    c = d.geom_xpos[g]
    ax = d.geom_xmat[g].reshape(3, 3)[:, 2]
    h = m.geom_size[g][1]
    return c - h * ax, c + h * ax


@dataclasses.dataclass
class BarScene:
    body: fb.Body
    bar_geom: int
    bar_radius: float

    @classmethod
    def load(cls, radius: float = BAR_RADIUS) -> "BarScene":
        body = fb.load(edit=lambda spec: add_bar(spec, radius))
        return cls(body, body.model.geom("bar_shaft").id, radius)

    def leg_geoms(self) -> list[int]:
        m = self.body.model
        ids = {m.body(n).id for n in LEG_BODIES}
        return [g for g in range(m.ngeom) if is_collision_geom(m, g) and m.geom_bodyid[g] in ids]

    def shin_geom(self, side: str = "r") -> int:
        """The distal (mid-shaft) tibia capsule."""
        return self.body.model.geom(f"tibia2_col_{side}").id

    def shin_axis_point(self, qpos: np.ndarray, height: float, side: str = "r") -> np.ndarray:
        d = self.body.kinematics(qpos)
        a, b = _capsule_axis(d, self.body.model, self.shin_geom(side))
        t = (height - a[2]) / (b[2] - a[2])
        if not 0.0 <= t <= 1.0:
            raise ValueError("height outside the shin capsule")
        p = a + t * (b - a)
        p[0] = 0.0 if side == "both" else p[0]
        return p

    def in_front_of_shin(self, qpos: np.ndarray, height: float, gap: float, side: str = "r") -> np.ndarray:
        """Bar centre whose surface is ``gap`` in front (-Y) of the shin capsule surface."""
        p = self.shin_axis_point(qpos, height, side)
        r = self.body.model.geom_size[self.shin_geom(side)][0]
        return p + np.array([0.0, -(r + gap + self.bar_radius), 0.0])

    def bar_clearance(self, qpos: np.ndarray, centre: np.ndarray, distmax: float = 2.0) -> dict:
        m = self.body.model
        d = self.body.data
        d.mocap_pos[m.body_mocapid[m.body("bar").id]] = centre
        self.body.kinematics(qpos)
        best = (np.inf, -1)
        fromto = np.zeros(6)
        for g in self.leg_geoms():
            dist = mujoco.mj_geomDistance(m, d, self.bar_geom, g, distmax, fromto)
            if dist < best[0]:
                best = (dist, g)
        return {"min_m": float(best[0]), "closest_geom": m.geom(best[1]).name,
                "closest_body": m.body(m.geom_bodyid[best[1]]).name}


def rep_clearance(scene: BarScene, qpos: np.ndarray, bar: np.ndarray) -> dict:
    """Smallest bar-to-leg distance over a motion (bar centre per frame); the worst frame."""
    worst = None
    for i, (q, centre) in enumerate(zip(qpos, bar)):
        c = scene.bar_clearance(q, centre)
        if worst is None or c["min_m"] < worst["min_m"]:
            worst = dict(c, frame=i, bar_z=float(centre[2]))
    n_through = sum(scene.bar_clearance(q, centre)["min_m"] < 0.0 for q, centre in zip(qpos, bar))
    return dict(worst, frames_penetrating=int(n_through), frames=len(qpos))


def rest_penetrations(body: fb.Body, qpos: np.ndarray, threshold: float = -0.01) -> list[dict]:
    """Collision-geom pairs on non-adjacent bodies that overlap more than |threshold| in ``qpos``."""
    m = body.model
    d = body.kinematics(qpos)
    geoms = [g for g in range(m.ngeom) if is_collision_geom(m, g)]
    out = []
    fromto = np.zeros(6)
    for i, g1 in enumerate(geoms):
        b1 = m.geom_bodyid[g1]
        for g2 in geoms[i + 1:]:
            b2 = m.geom_bodyid[g2]
            if b1 == b2 or m.body_parentid[b1] == b2 or m.body_parentid[b2] == b1:
                continue
            dist = mujoco.mj_geomDistance(m, d, g1, g2, 0.05, fromto)
            if dist < threshold:
                out.append({"a": m.geom(g1).name or str(g1), "b": m.geom(g2).name or str(g2),
                            "bodies": [m.body(b1).name, m.body(b2).name], "dist_m": float(dist)})
    return out
