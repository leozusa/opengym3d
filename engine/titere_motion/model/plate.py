"""A weight plate held by its rim in both hands (table ``plate``).

The plate stands between the palms, one on either side of its rim: the line between the hands is its x axis, the thumbs point
along z, and its faces look along y. It is a rigid load of its own like a goblet hold (``roll`` "grip"), its centre of mass in its middle.
"""

from __future__ import annotations

import math

import numpy as np

from titere_motion import tables

KIND = "plate"
FIELDS = ("mass", "radius", "width")


def table() -> dict:
    return tables.load("plate")


def geometry(name: str, cfg: dict) -> dict:
    """prop_geometry of a plate."""
    t = table()["plate"]
    if "mass_kg" not in cfg:
        raise ValueError(f"prop {name}: a plate needs its mass")
    m, w = float(cfg["mass_kg"]), float(cfg.get("width_m", t["width_m"]))
    if not (m > 0 and w > 0):
        raise ValueError(f"prop {name}: mass and width must be positive")
    r = float(cfg.get("radius_m", math.sqrt(m / (math.pi * w * t["effective_density_kg_m3"]))))
    if cfg.get("hands") != "LR":
        raise ValueError(f"prop {name}: a plate is held by its rim in both hands")
    h, hl = r - t["rim_in_m"], t["grip_half_length_m"]
    if h <= hl:
        raise ValueError(f"prop {name}: a plate of {r:.3f} m radius is too small for two hands on its rim")
    z = np.array([0.0, 0.0, 1.0])
    grips = {s: (np.array([sg * h, 0.0, 0.0]), z.copy()) for s, sg in (("L", 1.0), ("R", -1.0))}
    geoms = [("plate", "cylinder", ((0.0, -0.5 * w, 0.0), (0.0, 0.5 * w, 0.0)), r)]
    geoms += [(f"grip.{s}", "capsule", (tuple(p - hl * z), tuple(p + hl * z)), 0.5 * w) for s, (p, _) in grips.items()]
    return {"kind": KIND, "mass_kg": m, "movable": True, "grip_part": "grip.L", "grip_half_length_m": hl, "axis": (1.0, 0.0, 0.0),
            "hands": "LR", "roll": "grip", "grip_half_width_m": h, "grips": grips, "geoms": geoms, "com": np.zeros(3)}
