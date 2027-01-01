"""Supports that are not a flat pad under the body: what holds the feet down and the benches that lean the head
down (table ``supports``).

    foot_hold       a padded roller across the feet or the ankles, fixed to the ground

A ROUND SURFACE is described by a shape of its prop (``data["shapes"][part]``): a cylinder across the body (along
the prop's x axis). Heights over it are radial, and its normal is the radius at the point that touches, so a
support contact on it is judged, solved and loaded as one on a pad is, with these two functions in place of the pad's
plane (``height``, ``normal``). It pushes and never pulls: a roller over the shins holds them down because
it is over them.

SET TO THE LIFTER. Where a roller lies is not in the spec: the first keypose puts the legs where the targets say
and the roller is then set against them, as a lifter sets a bench before the first repetition
(solver.support_rows). The compiled motion's prop config carries the numbers (``<part>.y_m``, ``<part>.z_m``); a config without them has no
roller yet.
"""

from __future__ import annotations

import numpy as np

from titere_motion import tables

SIDES = ("L", "R")
KINDS = ("foot_hold",)
# kind -> the round parts a contact may name, and the sites each takes
ROUND_PARTS = {"foot_hold": ("roller",)}
# parts that hold the body down: their force is capped (holds.force_max_W)
HOLDS = {("foot_hold", "roller")}


def table() -> dict:
    return tables.load("supports")


def threshold(key: str) -> float:
    return float(table()["thresholds"][key]["value"])


def allow_entries() -> list:
    """Collision allow-list entries of these kinds."""
    return table()["allow"]


# ------------------------------------------------------------------ contact sites


def sites() -> dict:
    """The contact sites these supports need: name (no side) -> entry, as model_geometry contact_sites."""
    return table()["sites"]["sites"]


def site_points(anth) -> dict:
    """site -> (segment, rest-pose world point, [patch points], outward direction) on a subject."""
    from titere_motion.model.anthropometry import mirror
    from titere_motion.model.mjcf import contact_site_point

    out = {}
    for name, e in sites().items():
        for side in SIDES:
            way = np.asarray(e["outward"], float)
            out[f"{name}.{side}"] = (f"{e['segment']}.{side}", contact_site_point(anth, e["site"], side),
                                     [contact_site_point(anth, p, side) for p in e["points"]],
                                     mirror(way) if side == "R" else way)
    return out


# ------------------------------------------------------------------ round surfaces


def shape_of(data: dict, part: str | None) -> dict | None:
    """The round shape a contact's part names, or None for a flat pad."""
    return (data.get("shapes") or {}).get(part)


def _radial(shape: dict, centre, points):
    """Vector (..., 3) from a shape's axis to world points."""
    v = np.asarray(points, float) - centre
    return v * np.array([0.0, 1.0, 1.0])


def height(shape: dict, centre, points):
    """Height (m) of world points (..., 3) over a round surface, negative inside it."""
    return np.linalg.norm(_radial(shape, centre, points), axis=-1) - shape["radius_m"]


def normal(shape: dict, centre, points):
    """Unit normal (..., 3) of a round surface at the place nearest to each point."""
    v = _radial(shape, centre, points)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def overhang(shape: dict, centre, points):
    """How far (m) points lie past the end of a round surface (<= 0 on it)."""
    return np.abs(np.asarray(points, float)[..., 0] - centre[0]) - shape["half_m"]


def set_against(shape: dict, points, outward):
    """Centre (3,) of a roller set against the limbs at ``points`` [(3,)], each facing ``outward`` [(3,)]: square
    to them in the plane the legs bend in, its surface on the skin."""
    out = np.mean([v * np.array([0.0, 1.0, 1.0]) for v in outward], axis=0)
    c = np.mean(points, axis=0) + shape["radius_m"] * out / np.linalg.norm(out)
    return np.array([0.0, c[1], c[2]])


# ------------------------------------------------------------------ geometry


def geometry(name: str, cfg: dict) -> dict:
    """prop_geometry of the kinds in KINDS."""
    return {"foot_hold": _foot_hold}[cfg["kind"]](name, cfg)


def _positive(name: str, **values) -> None:
    for k, v in values.items():
        if not v > 0:
            raise ValueError(f"prop {name}: {k} must be positive, got {v}")


def _roller(cfg: dict, part: str, radius: float, half: float) -> dict:
    at = f"{part}.y_m" in cfg
    return {"kind": "cylinder", "radius_m": radius, "half_m": half, "placed": at, "holds": (cfg["kind"], part) in HOLDS,
            "centre": np.array([0.0, float(cfg.get(f"{part}.y_m", 0.0)), float(cfg.get(f"{part}.z_m", 0.0))])}


def _geoms(shapes: dict) -> list:
    return [(part, "cylinder", ((-s["half_m"], *s["centre"][1:]), (s["half_m"], *s["centre"][1:])), s["radius_m"])
            for part, s in sorted(shapes.items()) if s["placed"]]


def _foot_hold(name: str, cfg: dict) -> dict:
    t = table()["foot_hold"]
    r, ln = float(cfg.get("radius_m", t["radius_m"])), float(cfg.get("length_m", t["length_m"]))
    _positive(name, radius=r, length=ln)
    shapes = {"roller": _roller(cfg, "roller", r, 0.5 * ln)}
    return {"kind": "foot_hold", "mass_kg": 0.0, "movable": False, "geoms": _geoms(shapes), "shapes": shapes, "base_m": 0.0}


def stands(data: dict) -> list:
    """[(top, foot)] in the prop frame of the post that carries each roller, drawn only."""
    return [(s["centre"], np.array([0.0, s["centre"][1], -data["base_m"]])) for _, s in sorted((data.get("shapes") or {}).items())
            if s["placed"]]
