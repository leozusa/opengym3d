"""Scene bundles (titere.scene/1): a compiled motion as the world transform of every geom per frame.

The bundle is what a viewer needs to draw the motion without MuJoCo: the geom list (shape and
size as MuJoCo has them, the segment or prop each belongs to) and, per frame, each geom's world
position (m) and quaternion (w, x, y, z). World axes are the engine's (Z up). The output is
canonical: sorted keys, compact separators, positions rounded to 5 decimals, quaternions to 6,
so the same motion gives the same bytes in any process.
"""

from __future__ import annotations

import json

import mujoco
import numpy as np

from titere_motion.gates.context import Context
from titere_motion.model.build import Model
from titere_motion.motion.format import CompiledMotion

FORMAT = "titere.scene/1"
POS_DECIMALS = 5
QUAT_DECIMALS = 6
SIZE_DECIMALS = 5

# MuJoCo geom type -> (kind, number of size values that matter)
KINDS = {
    mujoco.mjtGeom.mjGEOM_PLANE: ("plane", 3),
    mujoco.mjtGeom.mjGEOM_SPHERE: ("sphere", 1),
    mujoco.mjtGeom.mjGEOM_CAPSULE: ("capsule", 2),
    mujoco.mjtGeom.mjGEOM_CYLINDER: ("cylinder", 2),
    mujoco.mjtGeom.mjGEOM_BOX: ("box", 3),
}


def _clean(a, decimals: int) -> np.ndarray:
    """Rounded, with negative zero folded into zero (so equal values print equally)."""
    return np.round(np.asarray(a, float), decimals) + 0.0


def _geom_list(model: Model) -> list:
    m = model.mj
    out = []
    for g in range(m.ngeom):
        name = m.geom(g).name
        body = m.body(int(m.geom_bodyid[g])).name
        if g == model.floor_geom:
            role, segment = "floor", "world"
        elif ":" in name:
            role, segment = "body", name.split(":")[0]
        elif body.startswith("prop."):
            role, segment = "prop", body
        else:
            continue
        kind, n = KINDS[mujoco.mjtGeom(m.geom_type[g])]
        out.append({"id": g, "segment": segment, "kind": kind, "role": role,
                    "size": [float(v) for v in _clean(m.geom_size[g][:n], SIZE_DECIMALS)]})
    return out


def _quat(xmat) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(xmat, float))
    q /= np.linalg.norm(q)
    return -q if q[0] < 0 else q          # one of the two equal rotations: w >= 0


def export_scene(motion: CompiledMotion, qa: dict | None = None, model: Model | None = None) -> dict:
    """The scene bundle of a compiled motion (``qa`` is reserved for the QA summary a later
    revision of the bundle carries)."""
    ctx = Context(motion, model)
    geoms = _geom_list(ctx.model)
    ids = [g["id"] for g in geoms]
    pos, quat = [], []
    for i in range(motion.n):
        d = ctx.data(i)
        pos.append(_clean(d.geom_xpos[ids], POS_DECIMALS).tolist())
        quat.append([_clean(_quat(d.geom_xmat[g]), QUAT_DECIMALS).tolist() for g in ids])
    doc = motion.to_dict()
    return {
        "format": FORMAT,
        "slug": motion.slug,
        "profile": motion.profile,
        "motion_key": motion.motion_key,
        "fps": motion.fps,
        "n_frames": motion.n,
        "stature_m": round(float(ctx.H), 5),
        "geoms": geoms,
        "frames": {"pos": pos, "quat": quat},
        "phases": doc["phases"],
        "contacts": doc["contacts"],
    }


def dumps_scene(scene: dict) -> str:
    return json.dumps(scene, sort_keys=True, separators=(",", ":"), allow_nan=False)
