"""Arms resting on something while they lift: contact sites, the preacher bench and the lifter's own body
as a surface (table ``arm_supports``).

A contact ``on: body.thigh.L`` rests a site on the collision proxies of that thigh. Its forces are a pair
inside the body, so no root equation says how large they are; neither do the feet and the seat, which can hold
the body with or without an arm pad. ``rests`` names both kinds: the arm lets its support carry what spares its
own joints (physics.arm_rest). On the floor or a mat the same sites bear the body's weight like any support.
"""

from __future__ import annotations

import math

import numpy as np

from titere_motion import tables

SIDES = ("L", "R")
ARM_SITES = ("forearm", "upper_arm_back")
KIND = "preacher_bench"
HELD_PARTS = ("shaft", "handle", "head", "horns", "rope", "loop", "grip")       # what a hand holds of a load, as contacts name it
SEAT_FIELDS = ("seat_height", "seat_length", "seat_width")
ARM_FIELDS = ("arm_height", "arm_forward", "arm_length", "arm_width")


def table() -> dict:
    return tables.load("arm_supports")


def contact_sites() -> dict:
    """name (no side) -> entry."""
    return table()["contact_sites"]["sites"]


# ------------------------------------------------------------------ the body as a surface

def on_body(on: str) -> bool:
    return on.startswith("body.")


def surface_segment(on: str) -> str:
    """'body.thigh.L' -> 'femur.L'."""
    _, name, side = on.split(".")
    return f"{table()['body_surfaces']['surfaces'][name]['segment']}.{side}"


def surface_length(model, on: str) -> float:
    """Length (m) of the surface along its segment, down (-z of the segment's frame) from its first joint."""
    e, lm = table()["body_surfaces"]["surfaces"][on.split(".")[1]], model.anth.landmarks
    return float(np.linalg.norm(lm[e["to"]] - lm[e["from"]]))


def upright_min(site: str) -> float | None:
    """Least vertical part of the surface's normal under a site that lies on it; None for one that leans."""
    t = table()["body_surfaces"]
    return math.cos(math.radians(t["from_above_max_deg"])) if site.split(".")[0] in t["from_above"] else None


def inward_min(site: str) -> float | None:
    """Least part toward the other hip (``inward``) of the surface's normal at a site that braces against the
    inner face of a thigh; None for one that lies on it."""
    t = table()["body_surfaces"]
    return math.cos(math.radians(t["from_inside_max_deg"])) if site.split(".")[0] in t["from_inside"] else None


def inward(model, xpos, segment: str) -> np.ndarray:
    """Unit direction (..., 3) from a thigh's hip joint to the other one; ``xpos`` (..., nbody, 3)."""
    base, side = segment.split(".")
    d = xpos[..., model.segments[f"{base}.{'R' if side == 'L' else 'L'}"], :] - xpos[..., model.segments[segment], :]
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def overlap_limits(contacts) -> dict:
    """{frozenset of two segments: deepest overlap (m)} of the arms that rest on a thigh with that thigh."""
    out = {}
    for c in contacts:
        if on_body(c.on) and c.site.split(".")[0] in ARM_SITES:
            for seg in ("humerus", "ulna"):
                out[frozenset((f"{seg}.{c.site[-1]}", surface_segment(c.on)))] = float(table()["body_surfaces"]["arm_overlap_max_m"])
    return out


def contact_problem(site: str, on: str) -> str | None:
    """Why a site cannot rest on this part of the body; None when it can."""
    t = table()["body_surfaces"]
    parts = on.split(".")
    if len(parts) != 3 or parts[1] not in t["surfaces"] or parts[2] not in SIDES:
        return f"{on!r} is no surface of the body (body.<{'|'.join(sorted(t['surfaces']))}>.<L|R>)"
    if site.split(".")[0] not in t["sites"]:
        return f"{site} does not rest on the body (sites: {', '.join(t['sites'])})"
    return None


def rests(contact, contacts=()) -> bool:
    """An arm (or a hand on the body) resting on a pad or on the body: its support spares its joints. A forearm rests
    on a pad for the arms; on a mat, a bench or a box it bears the body's weight (a forearm plank) unless, among the
    motion's ``contacts``, its own hand holds a load (a wrist curl over a bench)."""
    site, _, side = contact.site.partition(".")
    if on_body(contact.on):
        return True
    if contact.prop is None or site not in ARM_SITES:
        return False
    return site == "upper_arm_back" or contact.on.split(".")[-1] == "arms" or any(
        c.site == f"palm_center.{side}" and c.prop not in (None, contact.prop) and c.on.split(".")[-1] in HELD_PARTS for c in contacts)


def body_points(model, site: str) -> tuple[list, float | None]:
    """([(body id, local point)], how far (m) off the surface those that do not touch may be) of a site
    resting on the body: its nearest point touches."""
    return model.body_rest[site]


def capsules(model, segment: str) -> list:
    """[(geom id, half length, radius)] of a segment's proxies."""
    m = model.mj
    return [(g, float(m.geom_size[g][1]) if m.geom_type[g] == 3 else 0.0, float(m.geom_size[g][0]))
            for g, seg in model.body_geoms if seg == segment]


def surface_distance(points, geom_xpos, geom_xmat, caps: list):
    """(signed distance (..., k), outward normal (..., k, 3)) of points (..., k, 3) to the union of capsules;
    ``geom_xpos`` (..., ngeom, 3), ``geom_xmat`` (..., ngeom, 9)."""
    best = normal = None
    for g, half, r in caps:
        c, ax = geom_xpos[..., g, :], geom_xmat[..., g, :][..., [2, 5, 8]]
        rel = points - c[..., None, :]
        t = np.clip(np.sum(rel * ax[..., None, :], axis=-1), -half, half)
        v = rel - t[..., None] * ax[..., None, :]
        n = np.linalg.norm(v, axis=-1)
        d, u = n - r, v / np.maximum(n, 1e-9)[..., None]
        if best is None:
            best, normal = d, u
        else:
            near = d < best
            best, normal = np.where(near, d, best), np.where(near[..., None], u, normal)
    return best, normal


# ------------------------------------------------------------------ preacher bench

def bench_config(doc: dict, name: str, p: dict, q, scale: dict, error) -> dict:
    """Model config of a preacher bench; ``q`` and ``error`` as equipment_props.config. It has a seat when a
    contact is on it, and is set to the lifter's height where the spec does not say."""
    where = f"props.{name}"
    seated = any(c["on"] == f"prop.{name}.seat" for c in doc.get("contacts", []))
    known = (SEAT_FIELDS if seated else ()) + ARM_FIELDS + ("arm_angle",)
    extra = sorted(set(p) - {"kind"} - set(known))
    if extra:
        why = " (no contact is on its seat, so it has none)" if set(extra) & set(SEAT_FIELDS) and not seated else ""
        raise error(f"{where}: field(s) {', '.join(extra)} of a {KIND} are not applied by the model{why}; it takes "
                    f"{', '.join(known)}")
    t = table()[KIND]
    cfg = {"kind": KIND, "seat": seated}
    for k in known:
        if k == "arm_angle":
            cfg["arm_angle_deg"] = q(p[k], {"deg": 1.0}, f"{where}.{k}") if k in p else t["arm_angle_deg"]
        elif k in p:
            cfg[f"{k}_m"] = q(p[k], {"m": 1.0}, f"{where}.{k}")
        elif k != "arm_height":
            cfg[f"{k}_m"] = t[f"{k}_m"] if seated or k != "arm_forward" else t["arm_forward_standing_m"]
    if "arm_height_m" not in cfg:
        cfg["arm_height_m"] = (cfg["seat_height_m"] + scale["shoulder_over_seat"] if seated else scale["shoulder_over_floor"]) \
            - t["arm_below_shoulder_m"]
    return cfg


def bench_geometry(name: str, cfg: dict) -> dict:
    """prop_geometry of a preacher bench: its body at the seat's top, or on the floor without a seat."""
    from titere_motion.model.mjcf import _pad
    a = float(cfg["arm_angle_deg"])
    if not 0.0 <= a <= 90.0:
        raise ValueError(f"prop {name}: arm_angle must be in [0, 90] deg from the horizontal, got {a}")
    for k, v in cfg.items():
        if k.endswith("_m") and not v > 0:
            raise ValueError(f"prop {name}: {k[:-2]} must be positive, got {v}")
    t = table()[KIND]["pad_thickness_m"]
    base = float(cfg["seat_height_m"]) if cfg["seat"] else 0.0
    up = np.array([0.0, math.cos(math.radians(a)), math.sin(math.radians(a))])         # along the pad toward the lifter
    centre = np.array([0.0, -cfg["arm_forward_m"], cfg["arm_height_m"] - base]) - 0.5 * cfg["arm_length_m"] * up
    pads = {"arms": _pad(centre, a, cfg["arm_width_m"], cfg["arm_length_m"], t)}
    if cfg["seat"]:
        pads["seat"] = _pad((0.0, 0.0, 0.0), 0.0, cfg["seat_width_m"], cfg["seat_length_m"], t)
    geoms = [(part, "box", tuple(float(v) for v in np.asarray(pd["origin"]) - 0.5 * t * np.asarray(pd["R"])[:, 2]),
              (0.5 * pd["width_m"], 0.5 * pd["length_m"], 0.5 * t)) for part, pd in sorted(pads.items())]
    return {"kind": KIND, "mass_kg": 0.0, "geoms": geoms, "movable": False, "support_part": "arms", "pad_height_m": base,
            "geom_quat": {part: pd["quat"] for part, pd in pads.items()}, "pads": pads}
