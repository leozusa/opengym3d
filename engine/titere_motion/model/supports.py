"""Supports that are not a flat pad under the body: what holds the feet down, the benches that lean the head
down, the straps a body hangs from and the ball (table ``supports``).

    foot_hold       a padded roller across the feet or the ankles, fixed to the ground
    decline_bench   a pad whose head end is the low one, a roller under the knees and one over the shins
    ball            a stability ball on the floor, under any part of the body
    straps          two straps from a high point, one to each hand or foot (suspension straps, a towel over a bar)

A ROUND SURFACE is described by a shape of its prop (``data["shapes"][part]``): a cylinder across the body (along
the prop's x axis) or a sphere. Heights over it are radial, and its normal is the radius at the point that touches, so a
support contact on it is judged, solved and loaded as one on a pad is, with these two functions in place of the pad's
plane (``height``, ``normal``). It pushes and never pulls: a roller over the shins holds them down because
it is over them.

THE BALL STAYS WHERE IT IS: it does not roll away under the body, which rolls over it. That is a simplification of its
motion, not of what it can hold: a ball stands on the floor on a small patch, so the force it gives the body has to pass
through that patch, and physics.supports keeps it in equilibrium as a body of its own. A body that leans on
its side gets nothing to lean on. It gives way by ``give_m``: the body lies on a sphere that much smaller than the one drawn.

A STRAP (``data["tethers"][side]``: where it is tied) pulls what holds its end toward that point, along itself and no other
way, and only while it is taut. It has a length, and the end goes where that length lets it: a contact on it is
not a place but a distance.

SET TO THE LIFTER. Where a roller lies is not in the spec: the first keypose puts the legs where the targets say
and the roller is then set against them, as a lifter sets a bench before the first repetition
(solver.support_rows). The compiled motion's prop config carries the numbers (``<part>.y_m``, ``<part>.z_m``); a config without them has no
roller yet. The length of a strap the spec does not give is set the same way (``<side>.length_m``).
"""

from __future__ import annotations

import math

import numpy as np

from titere_motion import tables

SIDES = ("L", "R")
KINDS = ("foot_hold", "decline_bench", "straps", "ball")
# kind -> the round parts a contact may name, and the sites each takes
ROUND_PARTS = {"foot_hold": ("roller",), "decline_bench": ("knees", "feet"), "straps": (), "ball": ("shell",)}
STRAP_ENDS = ("handles", "loops")          # what a hand closes on, what a foot goes through
# sites of a trunk lying on its back and on its front
BACK = ("sacrum", "tailbone", "lower_back", "mid_back", "upper_back", "head_back", "occiput")
FRONT = ("pelvis_front", "hip_crease", "abdomen", "chest", "forehead")
LEGS = ("femur", "tibia", "talus", "calcaneus", "toes")
LEANING = ("pad", "carriage")          # the pads of model.machines, which a spec tilts either way
LEAN_DEG = 5.0             # a pad that drops this much toward the head lays the lifter head down (own)
# parts that hold the body down: their force is capped (holds.force_max_W)
HOLDS = {("foot_hold", "roller"), ("decline_bench", "feet")}


def table() -> dict:
    return tables.load("supports")


def threshold(key: str) -> float:
    return float(table()["thresholds"][key]["value"])


def allow_entries() -> list:
    """Collision allow-list entries of these kinds. The pad of a decline bench allows what a flat bench's does."""
    bench = [{**e, "prop": "decline_bench"} for e in tables.load("collision_allowlist")["prop"] if e["prop"] == "bench"]
    return bench + table()["allow"]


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
    return v if shape["kind"] == "sphere" else v * np.array([0.0, 1.0, 1.0])


def height(shape: dict, centre, points):
    """Height (m) of world points (..., 3) over a round surface, negative inside it."""
    return np.linalg.norm(_radial(shape, centre, points), axis=-1) - shape["radius_m"]


def normal(shape: dict, centre, points):
    """Unit normal (..., 3) of a round surface at the place nearest to each point."""
    v = _radial(shape, centre, points)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def overhang(shape: dict, centre, points):
    """How far (m) points lie past the end of a round surface (<= 0 on it)."""
    if shape["kind"] == "sphere":
        return np.full(np.shape(points)[:-1], -shape["radius_m"])
    return np.abs(np.asarray(points, float)[..., 0] - centre[0]) - shape["half_m"]


def touching(model, site: str, round_: bool) -> list:
    """[(body, local point)] a contact may bear on: the patch of its site, and on a round surface the site too. A patch is
    flat and a ball is not: 10 cm from the middle of the back it is 2 cm off one of 0.5 m, with the back lying on it."""
    patch = model.patch(site)
    if not round_:
        return patch
    sid = model.sites[site]
    own = (int(model.mj.site_bodyid[sid]), model.mj.site_pos[sid].copy())
    return patch if any(b == own[0] and np.allclose(p, own[1]) for b, p in patch) else [*patch, own]


def drop_deg(site: str, normal) -> float:
    """How far (deg) a surface with this world ``normal`` drops toward the head of a trunk lying on it by ``site``: on
    its back the head is at the back (+y), on its front at the front; 0 for a site that is neither, as in sitting."""
    way = 1.0 if site in BACK else -1.0 if site in FRONT else 0.0
    return float(np.degrees(np.arcsin(np.clip(way * np.asarray(normal)[1], -1.0, 1.0))))


def head_down(model, contact, stands) -> bool:
    """The trunk lies by this contact on a pad, of whatever prop, that drops toward the head by LEAN_DEG or more.
    ``stands(prop)``: the (3, 3) turn of a prop in the world: the bench of a prone row stands the other way round."""
    from titere_motion.model import pads
    prop = model.props.get(contact.prop)
    if prop is None or not prop.data.get("pads") or contact.site not in BACK + FRONT:
        return False
    part = contact.on.split(".", 2)[2] if contact.on.count(".") > 1 else None
    normal = np.asarray(stands(contact.prop)) @ np.asarray(pads.pad_of(prop.data, part)[1]["R"])[:, 2]
    return drop_deg(contact.site, normal) >= LEAN_DEG


def leans(model, contact, stands) -> bool:
    """``head_down`` on a pad of LEANING: what these supports carry as they carry a back on a decline bench. The benches
    that were there before them stay as they were, in the solver and in the balance."""
    prop = model.props.get(contact.prop)
    return prop is not None and prop.kind in LEANING and head_down(model, contact, stands)


def used(model, contacts, stands) -> bool:
    """Whether a motion is judged by what these supports can hold: it has one of KINDS, or a trunk lying head down on
    a pad of LEANING."""
    return any(p.kind in KINDS for p in model.props.values()) or any(leans(model, c, stands) for c in contacts)


def pad_friction(model, contact, mu: float, stands) -> float:
    """Friction of a contact on a pad: one that leans the head down holds the back less than the floor holds a sole, so
    that what keeps the lifter on it is what holds the legs."""
    prop = model.props.get(contact.prop)
    decline = prop is not None and prop.kind == "decline_bench" and contact.on.endswith(".pad")
    return min(mu, threshold("leaning_pad_friction_mu")) if decline or leans(model, contact, stands) else mu


def set_against(shape: dict, points, outward):
    """Centre (3,) of a roller set against the limbs at ``points`` [(3,)], each facing ``outward`` [(3,)]: square
    to them in the plane the legs bend in, its surface on the skin."""
    out = np.mean([v * np.array([0.0, 1.0, 1.0]) for v in outward], axis=0)
    c = np.mean(points, axis=0) + shape["radius_m"] * out / np.linalg.norm(out)
    return np.array([0.0, c[1], c[2]])


# ------------------------------------------------------------------ geometry


def geometry(name: str, cfg: dict) -> dict:
    """prop_geometry of the kinds in KINDS."""
    return {"foot_hold": _foot_hold, "decline_bench": _decline_bench, "straps": _straps, "ball": _ball}[cfg["kind"]](name, cfg)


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


def _decline_bench(name: str, cfg: dict) -> dict:
    from titere_motion.model.mjcf import _pad

    t = table()["decline_bench"]
    p = {k: float(cfg.get(k, t[k])) for k in ("angle_deg", "pad_height_m", "pad_length_m", "pad_width_m", "roller_radius_m")}
    _positive(name, **{k[:-2]: v for k, v in p.items() if k.endswith("_m")})
    if not 0.0 < p["angle_deg"] <= t["angle_max_deg"]:
        raise ValueError(f"prop {name}: angle is how far the head end drops, above 0 and at most {t['angle_max_deg']:g} deg, "
                         f"got {p['angle_deg']:g}")
    pads = {"pad": _pad((0.0, 0.0, 0.0), -p["angle_deg"], p["pad_width_m"], p["pad_length_m"], t["pad_thickness_m"])}
    low = p["pad_height_m"] - 0.5 * p["pad_length_m"] * math.sin(math.radians(p["angle_deg"])) - t["pad_thickness_m"]
    if low <= 0.0:
        raise ValueError(f"prop {name}: at {p['angle_deg']:g} deg the head end of the pad would be {-low:.2f} m under the "
                         "floor; raise pad_height (its middle)")
    shapes = {part: _roller(cfg, part, p["roller_radius_m"], 0.5 * t["roller_length_m"])
              for part in str(cfg.get("rollers", "")).split("+") if part}
    boxes = [(part, "box", tuple(float(v) for v in -0.5 * pd["thickness_m"] * np.asarray(pd["R"])[:, 2]),
              (0.5 * pd["width_m"], 0.5 * pd["length_m"], 0.5 * pd["thickness_m"])) for part, pd in pads.items()]
    return {"kind": "decline_bench", "mass_kg": 0.0, "movable": False, "geoms": boxes + _geoms(shapes), "pads": pads,
            "shapes": shapes, "support_part": "pad", "geom_quat": {part: pd["quat"] for part, pd in pads.items()},
            "angle_deg": p["angle_deg"], "pad_height_m": p["pad_height_m"], "pad_length_m": p["pad_length_m"],
            "pad_width_m": p["pad_width_m"], "base_m": p["pad_height_m"]}


def _ball(name: str, cfg: dict) -> dict:
    t = table()["ball"]
    d = float(cfg.get("diameter_m", t["diameter_m"]))
    lo, hi = t["diameter_range_m"]
    if not lo <= d <= hi:
        raise ValueError(f"prop {name}: a stability ball is {lo:g} to {hi:g} m across, got {d:g}")
    r = 0.5 * d
    return {"kind": "ball", "mass_kg": 0.0, "movable": False, "geoms": [("shell", "sphere", (0.0, 0.0, 0.0), r)], "base_m": r,
            "ball_kg": t["mass_kg"],
            "shapes": {"shell": {"kind": "sphere", "radius_m": r - t["give_m"], "solid_m": r, "half_m": 0.0, "placed": True,
                                   "holds": False, "centre": np.zeros(3)}}}


def _straps(name: str, cfg: dict) -> dict:
    t = table()["straps"]
    h, sp = float(cfg.get("height_m", t["height_m"])), float(cfg.get("spacing_m", t["spacing_m"]))
    _positive(name, height=h, spacing=sp, **{k[:-2].replace(".", "_"): v for k, v in cfg.items() if k.endswith("length_m")})
    lengths = {s: cfg.get(f"{s}.length_m", cfg.get("length_m")) for s in SIDES}
    return {"kind": "straps", "mass_kg": 0.0, "movable": False, "geoms": [], "base_m": h, "parts": STRAP_ENDS,
            "tethers": {s: np.array([sg * 0.5 * sp, 0.0, 0.0]) for s, sg in (("L", 1.0), ("R", -1.0))},
            "lengths": {s: None if v is None else float(v) for s, v in lengths.items()},
            "line_radius_m": t["strap_radius_m"], "grip_radius_m": t["handle_radius_m"]}


def stands(data: dict) -> list:
    """[(part, top, foot)] in the prop frame of the post that carries each roller, on the midline, drawn only."""
    if data["kind"] not in KINDS:
        return []
    return [(part, s["centre"], np.array([0.0, s["centre"][1], -data["base_m"]]))
            for part, s in sorted((data.get("shapes") or {}).items()) if s["placed"] and s["kind"] == "cylinder"]
