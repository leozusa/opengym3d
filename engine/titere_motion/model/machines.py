"""Machines with a guided moving part: geometry, the one coordinate each moves by and its load (table
``machines``).

    lever       an arm that turns about an axis fixed in the world, with a padded roller or handles at its
                end. Coordinate: its angle (rad) about the axis, 0 where the arm points forward (an arm
                that turns in the sagittal or the horizontal plane) or down (in the frontal plane)
    carriage    pads on a straight rail. Coordinate: how far (m) it is along the rail from where the
                first keypose puts it
    pad         a fixed flat pad or plate, its front edge raised by ``tilt``

A machine is set to its user, as in a gym: where a spec does not say where the axis is, how long the arm
is or where a pad lies, the first keypose decides it (solver.machine_rows) and the compiled motion's prop
config carries the numbers. ``placed`` says whether a config has them.

THE LOAD is one generalized force on that coordinate, whatever the contacts are. A stack (``load_kg``)
pulls with a constant force: on a lever, the torque that is load x g at the end of its arm, at any
angle. Plates (``plates_kg``) hang from the arm, ``plates_arm_m`` from the axis, and their torque
follows the angle; on a carriage they and the carriage's own ``sled_kg`` pull along the rail by its slope.
The axis, or the rail, carries every other component. What the contacts must give the body is then one
equation (physics.machines): the sum of force . direction of motion over the contacts.

A lever is counterbalanced: its own beam weighs nothing. Rail and axle friction are not modelled.

Props' frames: a lever's origin is on its axis, x along the arm, z along the axis; a carriage's axes are
the world's, its origin on its rail. Configs hold numbers and words only (model.build caches by them).
"""

from __future__ import annotations

import math

import numpy as np

from titere_motion import tables

G = 9.81
SIDES = ("L", "R")
KINDS = ("lever", "carriage", "pad")
MOVING = ("lever", "carriage")
X, Y, Z = np.eye(3)
# plane an arm turns in -> (its axis, where the arm points at angle 0)
PLANES = {"sagittal": (X, -Y), "frontal": (Y, -Z), "horizontal": (Z, -Y)}
# a joint a lever may be set to -> the segment whose origin is its centre
JOINTS = {"knee": "tibia", "hip": "femur", "ankle": "talus", "shoulder": "humerus", "elbow": "ulna", "lumbar": "lumbar"}
WAYS = {"forward": -Y, "back": Y, "up": Z, "down": -Z, "out": X, "in": -X}
HANDLES = {"across": X, "upright": Z, "lengthwise": Y}


def table() -> dict:
    return tables.load("machines")


def threshold(key: str) -> float:
    return float(table()["thresholds"][key]["value"])


def moving(data: dict) -> bool:
    return data["kind"] in MOVING


# ------------------------------------------------------------------ contact sites


def sites() -> dict:
    """The contact sites only machines need: name (no side) -> entry, as model_geometry contact_sites."""
    return table()["sites"]["sites"]


def site_points(anth) -> dict:
    """site -> (segment, rest-pose world point, [patch points], outward direction) on a subject."""
    from titere_motion.model.anthropometry import mirror
    from titere_motion.model.mjcf import contact_site_point

    out = {}
    for name, e in sites().items():
        for side in SIDES if e["sided"] else (None,):
            central = e["segment"] in ("pelvis", "lumbar", "thorax", "head")
            way = np.asarray(e["outward"], float)
            out[name + (f".{side}" if side else "")] = (
                e["segment"] if central or side is None else f"{e['segment']}.{side}",
                contact_site_point(anth, e["site"], side), [contact_site_point(anth, p, side) for p in e["points"]],
                mirror(way) if side == "R" else way)
    return out


# ------------------------------------------------------------------ levers


def arm_direction(data: dict, u):
    """Unit direction (..., 3) from the axis to the end of a lever at angle ``u`` (rad)."""
    k, e0 = PLANES[data["turns"]]
    u = np.asarray(u, float)[..., None]
    return np.cos(u) * e0 + np.sin(u) * np.cross(k, e0)


def angle_of(data: dict, v):
    """Angle (rad) of a lever whose arm points along ``v`` (..., 3) in its plane."""
    k, e0 = PLANES[data["turns"]]
    return np.arctan2(v @ np.cross(k, e0), v @ e0)


def in_plane(data: dict, v):
    """``v`` (..., 3) without its component along the lever's axis."""
    k = PLANES[data["turns"]][0]
    return v - (v @ k)[..., None] * k


def lever_rotation(data: dict, u) -> np.ndarray:
    """(..., 3, 3) axes of a lever's frame as columns: along the arm, across it, along the axis."""
    r = arm_direction(data, u)
    k = np.broadcast_to(PLANES[data["turns"]][0], r.shape)
    return np.stack([r, np.cross(k, r), k], axis=-1)


# ------------------------------------------------------------------ carriages


def rail_direction(tilt_deg: float) -> np.ndarray:
    """Unit direction up a rail ``tilt_deg`` from the horizontal, rising toward the front (over 90, back)."""
    a = math.radians(tilt_deg)
    return np.array([0.0, -math.cos(a), math.sin(a)])


def pad_names(cfg: dict) -> list:
    return sorted({k.split(".")[1] for k in cfg if k.startswith("pad.")})


def _pads(name: str, cfg: dict) -> dict:
    from titere_motion.model.mjcf import _pad

    out = {}
    for p in pad_names(cfg):
        w, ln = float(cfg[f"pad.{p}.width_m"]), float(cfg[f"pad.{p}.length_m"])
        if not (w > 0 and ln > 0):
            raise ValueError(f"prop {name}: pad {p}'s width and length must be positive")
        tilt = 180.0 - float(cfg["rail_tilt_deg"]) + float(cfg[f"pad.{p}.to_rail_deg"])
        origin = (0.0, float(cfg.get(f"pad.{p}.y_m", 0.0)), float(cfg.get(f"pad.{p}.z_m", 0.0)))
        out[p] = {**_pad(origin, tilt, w, ln, table()["carriage"]["pad_thickness_m"]), "tilt_deg": tilt,
                  "gap_m": float(cfg.get(f"pad.{p}.gap_m", 0.0))}
        if out[p]["gap_m"] >= w:
            raise ValueError(f"prop {name}: pad {p} is {w:g} m wide with a gap of {out[p]['gap_m']:g} m")
    return out


def solids(pads: dict) -> dict:
    """Part name -> pad box: the pads themselves, one with a gap as the two it is (<pad>.L, <pad>.R)."""
    out = {}
    for p, pd in sorted(pads.items()):
        g = pd.get("gap_m", 0.0)
        if not g:
            out[p] = pd
            continue
        w = 0.5 * (pd["width_m"] - g)
        for s, sg in (("L", 1.0), ("R", -1.0)):
            out[f"{p}.{s}"] = {**pd, "width_m": w, "origin": tuple(np.asarray(pd["origin"]) + sg * 0.5 * (g + w) * X)}
    return out


# ------------------------------------------------------------------ coordinate, load


def coordinate(data: dict, pos, R):
    """A moving part's coordinate from its pose: pos (..., 3), R (..., 3, 3)."""
    if data["kind"] == "lever":
        return angle_of(data, np.asarray(R)[..., :, 0])
    return (np.asarray(pos) - data["origin"]) @ data["rail"]


def off_track(data: dict, pos, R):
    """(..., ) how far (m) a pose takes the part from its axis or its rail: a lever's end counts."""
    pos, R = np.asarray(pos), np.asarray(R)
    u = coordinate(data, pos, R)
    if data["kind"] == "lever":
        slip = np.linalg.norm(pos - data["axis"], axis=-1)
        return slip + data["arm_m"] * np.linalg.norm(R - lever_rotation(data, u), axis=(-2, -1))
    slip = np.linalg.norm(pos - data["origin"] - u[..., None] * data["rail"], axis=-1)
    return slip + np.linalg.norm(R - np.eye(3), axis=(-2, -1))


def pose(data: dict, u):
    """(origin, rotation) of a placed part at coordinate ``u``."""
    if data["kind"] == "lever":
        R = lever_rotation(data, u)
        return np.broadcast_to(data["axis"], R.shape[:-1]).copy(), R
    u = np.asarray(u, float)
    return data["origin"] + u[..., None] * data["rail"], np.broadcast_to(np.eye(3), u.shape + (3, 3)).copy()


def motion_direction(data: dict, axis, point):
    """How a point (..., 3) of the part moves per unit of its coordinate; ``axis``: a point of a lever's axis."""
    if data["kind"] == "lever":
        return np.cross(PLANES[data["turns"]][0], np.asarray(point) - axis)
    return np.broadcast_to(data["rail"], np.shape(point))


def load_force(data: dict, u, arm: float, drive: float) -> float:
    """Generalized force of the load on the coordinate (N m on a lever, N on a carriage). ``drive``: the
    sign of the way a stack pulls it."""
    if data["kind"] == "lever":
        if data["load_kg"]:
            return drive * data["load_kg"] * G * arm
        k, _ = PLANES[data["turns"]]
        r = (data["plates_arm_m"] or arm) * arm_direction(data, u + data["plates_angle"])
        return float(-data["plates_kg"] * G * np.cross(k, r)[2])
    return float(drive * data["load_kg"] * G - (data["sled_kg"] + data["plates_kg"]) * G * data["rail"][2])


def inertia(data: dict, arm: float) -> float:
    """What the load opposes to the coordinate's acceleration (kg m2 on a lever, kg on a carriage): a
    stack rises as fast as the end of the arm moves."""
    if data["kind"] == "lever":
        return data["load_kg"] * arm ** 2 + data["plates_kg"] * (data["plates_arm_m"] or arm) ** 2
    return data["load_kg"] + data["sled_kg"] + data["plates_kg"]


# ------------------------------------------------------------------ geometry


def geometry(name: str, cfg: dict) -> dict:
    """prop_geometry of the kinds in KINDS."""
    return {"lever": _lever, "carriage": _carriage, "pad": _pad_prop}[cfg["kind"]](name, cfg)


def _positive(name: str, **values) -> None:
    for k, v in values.items():
        if not v > 0:
            raise ValueError(f"prop {name}: {k} must be positive, got {v}")


def _resistance(name: str, cfg: dict) -> dict:
    out = {k: float(cfg.get(k, 0.0)) for k in ("load_kg", "plates_kg")}
    for k, v in out.items():
        if v < 0:
            raise ValueError(f"prop {name}: {k[:-3]} is negative")
    return out


def _lever(name: str, cfg: dict) -> dict:
    t = table()["lever"]
    placed = "axis_x_m" in cfg and "arm_m" in cfg and any(k.startswith("at.") for k in cfg)
    L = float(cfg.get("arm_m", 0.3))
    end = cfg["end"]
    r = float(cfg.get("radius_m", t["roller_radius_m"])) if end == "roller" else t["handle_radius_m"]
    _positive(name, arm=L, radius=r)
    out = {"kind": "lever", "mass_kg": 0.0, "movable": True, "turns": cfg["turns"], "end": end, "sides": cfg["sides"],
           "joint": cfg.get("joint"), "placed": placed, "arm_m": L, "end_radius_m": r,
           "axis": np.array([float(cfg.get(f"axis_{a}_m", 0.0)) for a in "xyz"]),
           "plates_arm_m": float(cfg.get("plates_arm_m", 0.0)), "plates_angle": math.radians(float(cfg.get("plates_angle_deg", 0.0))),
           "drive": float(cfg.get("drive_sign", 0.0)), **_resistance(name, cfg)}
    at = {k.split(".")[1]: float(v) for k, v in cfg.items() if k.startswith("at.")} or {"C": 0.0}
    lo, hi = min(at.values()), max(at.values())
    b, gap = t["beam_radius_m"], t["beam_gap_m"]
    geoms = []
    if end == "roller":
        m = t["roller_margin_m"] if len(at) > 1 else t["trunk_half_length_m"] if cfg["sides"] == "C" else t["pad_half_length_m"]
        lo, hi = lo - m, hi + m
        geoms.append(("roller", "cylinder", ((L, 0.0, lo), (L, 0.0, hi)), r))
    else:
        h = np.array([float(cfg.get(f"handle_{a}", v)) for a, v in zip("xyz", (0.0, 0.0, 1.0))])
        half = t["handle_half_length_m"]
        # a hand closed on a handle that lies in the arm's plane is as deep as it is thick to each side
        room = half * abs(h[2]) + t["hand_half_depth_m"] * math.sqrt(max(1.0 - h[2] ** 2, 0.0))
        out.update(grip_part="handle", grip_radius_m=r, grip_half_length_m=half, roll="pull",
                   grips={s: (np.array([L, 0.0, a]), h) for s, a in at.items()})
        for s, a in sorted(at.items()):
            c = np.array([L, 0.0, a])
            geoms.append((f"handle.{s}" if len(at) > 1 else "handle", "capsule", (tuple(c - half * h), tuple(c + half * h)), r))
        lo, hi = lo - room, hi + room
    # the beams: outside the end, on both sides of a part shared by both limbs
    places = {"sagittal": [lo - gap, hi + gap] if len(at) > 1 or cfg["sides"] not in SIDES else
              [hi + gap if cfg["sides"] == "L" else lo - gap],
              "frontal": [hi + gap], "horizontal": [lo - gap - t["beam_drop_m"]]}[cfg["turns"]]
    frame = []
    for i, z in enumerate(places):
        sfx = f".{'ab'[i]}" if len(places) > 1 else ""
        edge = lo if z < lo else hi
        frame += [(f"beam{sfx}", "capsule", ((0.0, 0.0, z), (L, 0.0, z)), b), (f"stub{sfx}", "capsule", ((L, 0.0, z), (L, 0.0, edge)), 0.6 * b)]
        if end == "handle" and abs(out["grips"][min(at)][1][2]) < 0.5:
            # a handle across the axis: its two ends are joined to the beam beside the hand
            h = out["grips"][min(at)][1]
            c = np.array([L, 0.0, edge])
            frame.append((f"brace{sfx}", "capsule", (tuple(c - t["handle_half_length_m"] * h), tuple(c + t["handle_half_length_m"] * h)), 0.6 * b))
            a = at[min(at, key=lambda s: abs(at[s] - edge))]
            for e, sg in (("p", 1.0), ("q", -1.0)):
                p = np.array([L, 0.0, 0.0]) + sg * t["handle_half_length_m"] * h
                frame.append((f"tie{sfx}.{e}", "capsule", (tuple(p + [0.0, 0.0, edge]), tuple(p + [0.0, 0.0, a])), 0.6 * b))
    out["geoms"] = geoms + frame
    out["structural"] = tuple(g[0] for g in frame)
    # where its axle runs along the axis (drawn only, never a solid: the joint it is level with is often on it):
    # from beam to beam, or a hub beside the one it has, away from the end
    out["axle"] = tuple(places) if len(places) > 1 else (places[0], places[0] + (t["hub_m"] if places[0] > 0.5 * (lo + hi) else -t["hub_m"]))
    return out


def _carriage(name: str, cfg: dict) -> dict:
    tilt = float(cfg["rail_tilt_deg"])
    if not 0.0 <= tilt <= 180.0:
        raise ValueError(f"prop {name}: the rail's tilt is from 0 (level, toward the front) to 180 deg, got {tilt}")
    pads = _pads(name, cfg)
    out = {"kind": "carriage", "mass_kg": 0.0, "movable": True, "rail": rail_direction(tilt), "rail_tilt_deg": tilt,
           "sled_kg": float(cfg.get("sled_kg", 0.0)), "drive": float(cfg.get("drive_sign", 0.0)), "structural": (),
           "origin": np.array([0.0, float(cfg.get("rail_y_m", 0.0)), float(cfg.get("rail_z_m", 0.0))]),
           "placed": "rail_y_m" in cfg and all(f"pad.{p}.y_m" in cfg for p in pads), "pads": pads,
           "support_part": min(pads), **_resistance(name, cfg)}
    if out["sled_kg"] < 0:
        raise ValueError(f"prop {name}: its mass is negative")
    out["solids"] = solids(pads)
    out["geoms"] = _boxes(out["solids"])
    out["geom_quat"] = {p: pd["quat"] for p, pd in out["solids"].items()}
    return out


def _boxes(pads: dict) -> list:
    return [(p, "box", tuple(float(v) for v in np.asarray(pd["origin"]) - 0.5 * pd["thickness_m"] * np.asarray(pd["R"])[:, 2]),
             (0.5 * pd["width_m"], 0.5 * pd["length_m"], 0.5 * pd["thickness_m"])) for p, pd in sorted(pads.items())]


def _pad_prop(name: str, cfg: dict) -> dict:
    from titere_motion.model.mjcf import _pad

    p = {k: float(cfg.get(k, v)) for k, v in table()["pad"].items() if k not in ("basis", "note")}
    _positive(name, height=p["height_m"], width=p["width_m"], length=p["length_m"])
    if not -90.0 <= p["tilt_deg"] <= 180.0:
        raise ValueError(f"prop {name}: a pad's tilt is from -90 (facing the front) to 180 deg (facing down), got {p['tilt_deg']}")
    pads = {"top": _pad((0.0, 0.0, 0.0), -p["tilt_deg"], p["width_m"], p["length_m"], p["thickness_m"])}
    return {"kind": "pad", "mass_kg": 0.0, "movable": False, "geoms": _boxes(pads), "support_part": "top",
            "pad_height_m": p["height_m"], "pads": pads, "geom_quat": {"top": pads["top"]["quat"]}}


def axle_ends(data: dict) -> tuple:
    """The two ends (world) of a placed lever's drawn axle."""
    k = PLANES[data["turns"]][0]
    return tuple(data["axis"] + z * k for z in data["axle"])


def rail_ends(data: dict, positions) -> list:
    """[(lower end, upper end)] of the drawn rails of a carriage that went to ``positions`` (n, 3): either
    side of its pads, as long as its travel and a margin."""
    u = (np.asarray(positions) - data["origin"]) @ data["rail"]
    m = table()["carriage"]["rail_margin_m"]
    pads = list(data["pads"].values())
    o = data["origin"] + np.mean([np.asarray(p["origin"]) - p["thickness_m"] * np.asarray(p["R"])[:, 2] for p in pads], axis=0)
    w = 0.5 * max(p["width_m"] for p in pads) - 0.05
    return [(o + sg * w * X + (float(u.min()) - m) * data["rail"], o + sg * w * X + (float(u.max()) + m) * data["rail"])
            for sg in (-1.0, 1.0)]
