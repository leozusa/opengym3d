"""Equipment beyond the standard barbell, the dumbbell and the pads: geometry, how the hands hold
it, and what pulls it (table ``equipment``).

A prop here is described in its own frame by ``geometry`` (the same dictionary as
mjcf.prop_geometry returns) with these extra entries, all optional:

    hands       "LR" (held between both palms), "L" or "R" (in one palm)
    palms_face  the palms lie flat under a head of the prop: how far (deg) their normals may turn from its z axis
    roll        what turns the prop about its x axis (below)
    grips       side -> (point, unit axis) of the hand's grip line in the prop frame; absent: the
                x axis through the origin
    com         the centre of mass in the prop frame; absent: the origin
    flexible    the hand's direction on the prop is free (a rope, a band held in the hand)
    pull        {"kind": "cable", "force_N"} | {"kind": "band", "rest_m", "stiffness_N_m"}
    anchor      where the pull goes: ("point", (x, y, z)) world, or ("sites", ((site, share), ...))
                a point under a foot, which takes the reaction, or ("sides", {side: site}) under both
                feet, each strand to the foot of its side
    attach_m    the pulled point, this far from the origin toward the anchor (prop z)
    strands     a band held in both hands: one line from each hand to the anchor and not one from the
                middle, each with its own stretch
    strand_m    a rope: the pulled point is where two strands of this length from the palms meet
    guide       (point, unit normal) of the rail's plane: the origin stays on it
    holds       a static bar: side -> (point, unit axis, half length) of the bar in the prop frame

THE PROP FRAME follows from the hands (``held_pose``): its origin is the palm centre, or the
midpoint of both; x runs from the right palm to the left one, or along the single hand's grip axis;
z is, across x, the direction ``roll`` names: "hand" the hands' long axis toward the wrist (the prop
turns with the hands, as a barbell or a dumbbell does), "grip" the thumbs' side (a goblet hold),
"palm" the way the palms face (a dumbbell's head resting on them),
"plumb" the vertical (a load swinging free under the hand) or "pull" the anchor (an attachment on
its swivel). The functions take arrays with any leading dimensions, so the solver's batches, the
gates and the emitted motion share one definition.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from titere_motion import tables
from titere_motion.model import plate

G = 9.81
KINDS = ("kettlebell", "fixed_bar", "cable", "band", "plate")
HELD_KINDS = ("kettlebell", "cable", "band", "plate")            # movable, held in the hands
PULLED_KINDS = ("cable", "band")
ATTACHMENTS = {"cable": ("bar", "handle", "rope"), "band": ("loop", "handle", "bar")}
WRAP_DEG = 45.0                    # where a static bar bears on the closed hand, from its top (deg)
KETTLEBELL_HOLDS = ("hang", "goblet", "rack")
DUMBBELL_HOLDS = ("handle", "end", "goblet")
X, Y, Z = np.eye(3)


def table() -> dict:
    return tables.load("equipment")


def threshold(key: str) -> float:
    return float(table()["thresholds"][key]["value"])


def allow_entries() -> list:
    """Every prop entry of the collision allow-list: the published table's, this equipment's, the arm supports', the
    machines', those of the supports of model.supports and the plate's."""
    from titere_motion.model import supports
    return plate.table()["allow"] + tables.load("collision_allowlist")["prop"] + table()["allow"] + tables.load("arm_supports")["allow"] + \
        tables.load("machines")["allow"] + supports.allow_entries()


# ------------------------------------------------------------------ geometry

def _positive(name: str, **values) -> None:
    for k, v in values.items():
        if not v > 0:
            raise ValueError(f"prop {name}: {k} must be positive, got {v}")


def barbell_params(name: str, cfg: dict, p: dict) -> dict:
    """model_geometry's barbell with the bar the spec describes: its own mass, length and sleeves."""
    if not {"bar_mass_kg", "length_m", "sleeve_length_m"} & set(cfg):
        return p
    e = table()["barbell"]
    length = float(cfg.get("length_m", p["length_m"]))
    sleeve = float(cfg.get("sleeve_length_m", e["sleeve_fraction"] * length))
    bar = float(cfg.get("bar_mass_kg", p["bar_mass_kg"]))
    _positive(name, bar_mass=bar, length=length, sleeve_length=sleeve)
    grip = 0.5 * length - sleeve - p["collar_m"]
    if grip < e["min_grip_half_length_m"]:
        raise ValueError(f"prop {name}: a bar of {length} m with sleeves of {sleeve} m leaves {2 * grip:.3f} m "
                         "between the collars, too short to hold in two hands")
    return {**p, "bar_mass_kg": bar, "length_m": length, "grip_half_length_m": grip}


def angled_grips(name: str, cfg: dict, half_length: float) -> dict:
    """side -> (point, axis) of two grips turned ``grip_angle_deg`` from the bar's axis, in the plane
    across the hands' long axis. The angle is signed (problem.py): positive for a pronated grip,
    negative for a supinated one, so that either way the hands turn toward neutral."""
    a = math.radians(float(cfg["grip_angle_deg"]))
    hw = float(cfg["grip_half_width_m"])
    if hw + table()["barbell"]["angled_grip_half_length_m"] > half_length:
        raise ValueError(f"prop {name}: angled grips {hw:.3f} m from the centre do not fit a bar whose hold is "
                         f"{half_length:.3f} m either side")
    return {s: (np.array([sg * hw, 0.0, 0.0]), np.array([math.cos(a), sg * math.sin(a), 0.0]))
            for s, sg in (("L", 1.0), ("R", -1.0))}


def angled_shaft(grips: dict, half_length: float, radius: float, first: str, ends: bool = True) -> list:
    """The shaft of a bar with angled grips: a straight centre (named ``first``), the two grips and the
    straight outer sections back on the bar's axis, which carry a barbell's sleeves. ``ends`` False: an
    attachment that ends at its grips."""
    g = table()["barbell"]["angled_grip_half_length_m"]
    (pl, al), (pr, ar) = grips["L"], grips["R"]
    inner = {"L": pl - g * al, "R": pr + g * ar}
    outer = {"L": pl + g * al, "R": pr - g * ar}
    out = []
    if inner["L"][0] - inner["R"][0] > 1e-6:
        out.append((first, "capsule", (tuple(inner["R"]), tuple(inner["L"])), radius))
    for s, sg in (("L", 1.0), ("R", -1.0)):
        out.append((f"grip.{s}", "capsule", (tuple(inner[s]), tuple(outer[s])), radius))
        x1 = half_length
        if ends and x1 > abs(outer[s][0]) + 1e-6:
            out.append((f"outer.{s}", "capsule", (tuple(outer[s]), (sg * x1, 0.0, 0.0)), radius))
    if out[0][0] != first:
        out[0] = (first,) + out[0][1:]
    return out


def geometry(name: str, cfg: dict) -> dict:
    """prop_geometry of the kinds in KINDS."""
    return {"kettlebell": _kettlebell, "fixed_bar": _fixed_bar, "cable": _pulled, "band": _pulled, "plate": plate.geometry}[cfg["kind"]](name, cfg)


def _kettlebell(name: str, cfg: dict) -> dict:
    p = table()["kettlebell"]
    if "mass_kg" not in cfg:
        raise ValueError(f"prop {name}: a kettlebell needs its mass")
    m = float(cfg["mass_kg"])
    _positive(name, mass=m)
    r = float(cfg.get("ball_radius_m", (3.0 * p["ball_mass_fraction"] * m /
                                         (4.0 * math.pi * p["effective_density_kg_m3"])) ** (1.0 / 3.0)))
    window = float(cfg.get("window_m", p["window_m"]))
    _positive(name, ball_radius=r, window=window)
    rh, hl = p["handle_radius_m"], p["handle_half_length_m"]
    drop = r + window + rh                                    # handle axis to the ball's centre
    hold, hands = cfg.get("hold", "hang"), cfg.get("hands", "R")
    if hold not in KETTLEBELL_HOLDS:
        raise ValueError(f"prop {name}: hold must be one of {', '.join(KETTLEBELL_HOLDS)}, got {hold!r}")
    if (hold == "goblet" and hands != "LR") or (hold == "rack" and hands == "LR"):
        raise ValueError(f"prop {name}: a {hold} hold takes {'both hands' if hold == 'goblet' else 'one hand'}")
    out = {"kind": "kettlebell", "mass_kg": m, "movable": True, "grip_part": "handle", "grip_half_length_m": hl,
           "axis": (1.0, 0.0, 0.0), "hands": hands}
    handle, down = np.zeros(3), -Z                            # the handle's centre and the way to the ball
    if hold == "goblet":
        handle = np.array([0.0, 0.0, p["goblet_below_handle_m"]])
        w = p["goblet_half_width_m"]
        out.update(roll="grip", grip_half_width_m=w, grip_half_length_m=0.5 * drop,
                   grips={s: (np.array([sg * w, 0.0, 0.0]), Z.copy()) for s, sg in (("L", 1.0), ("R", -1.0))})
    elif hold == "rack":
        # the ball on the back of the forearm: from the palm toward the wrist and out to the back of the
        # hand far enough to clear the forearm. In the hand's frame the back of the hand is -y for the
        # left hand and +y for the right one (x the grip axis, z toward the wrist)
        s = min((r + p["rack_clearance_m"]) / drop, 0.95)
        back = -1.0 if hands == "L" else 1.0
        down = np.array([0.0, back * s, math.sqrt(1.0 - s * s)])
        out.update(roll="hand")
    else:
        out.update(roll="plumb" if cfg.get("swings") else "hand")
        if hands == "LR":
            w = p["two_hand_half_width_m"]
            out.update(grip_half_width_m=w)
    ball = handle + drop * down
    side = 0.75 * hl
    horns = [(f"horn.{t}", "capsule", (tuple(handle + sg * hl * X), tuple(ball + sg * side * X - 0.45 * r * down)), rh)
             for t, sg in (("a", 1.0), ("b", -1.0))]
    out["geoms"] = [("handle", "capsule", (tuple(handle - hl * X), tuple(handle + hl * X)), rh), *horns,
                    ("ball", "sphere", tuple(ball), r)]
    f = p["ball_mass_fraction"]
    out["com"] = f * ball + (1.0 - f) * handle
    return out


def dumbbell_in_both_hands(name: str, cfg: dict, d: dict, head_width: float, head_radius: float) -> dict:
    """model_geometry's dumbbell ``d`` stood upright and held by its upper head in both hands (table
    dumbbell_hold): the origin between the palms, z along the handle toward the held head."""
    p = table()["dumbbell_hold"]
    hold = cfg["hold"]
    if hold not in DUMBBELL_HOLDS[1:]:
        raise ValueError(f"prop {name}: hold must be one of {', '.join(DUMBBELL_HOLDS)}, got {hold!r}")
    out = {**d, "hands": "LR", "hold": hold, "forearm_overlap_max_m": p["forearm_overlap_max_m"]}
    if hold == "end":
        w, face = p["end_half_width_m"], 0.0                      # the head's inner face on the palms
        out.update(roll="plumb" if cfg.get("swings") else "palm", palms_face=p["end_facing_max_deg"])
    else:
        a = math.radians(p["goblet_palm_tilt_deg"])
        w = p["goblet_width_of_radius"] * head_radius
        face = (head_radius - w) * math.tan(a)                    # its rim on both palms
        out.update(roll="grip", grips={s: (np.array([sg * w, 0.0, 0.0]), np.array([sg * math.cos(a), 0.0, math.sin(a)]))
                                       for s, sg in (("L", 1.0), ("R", -1.0))})
    hl = d["grip_half_length_m"]
    r = next(size for part, _, _, size in d["geoms"] if part == "handle")
    top, low = (0.0, 0.0, face), (0.0, 0.0, face - 2.0 * hl)
    out["geoms"] = [("handle", "capsule", (low, top), r),
                    ("head.a", "cylinder", (top, (0.0, 0.0, face + head_width)), head_radius),
                    ("head.b", "cylinder", (low, (0.0, 0.0, low[2] - head_width)), head_radius)]
    out.update(grip_half_width_m=w, com=np.array([0.0, 0.0, face - hl]))
    return out


def _fixed_bar(name: str, cfg: dict) -> dict:
    p = table()["fixed_bar"]
    layout = cfg.get("layout", "single")
    if layout not in ("single", "parallel"):
        raise ValueError(f"prop {name}: layout must be single or parallel, got {layout!r}")
    par = layout == "parallel"
    height = float(cfg.get("height_m", p["parallel_height_m" if par else "height_m"]))
    length = float(cfg.get("length_m", p["parallel_length_m" if par else "length_m"]))
    r = float(cfg.get("radius_m", p["radius_m"]))
    spacing = float(cfg.get("spacing_m", p["spacing_m"]))
    _positive(name, height=height, length=length, radius=r, spacing=spacing)
    h = 0.5 * length
    if par:
        t = math.radians(float(cfg.get("tilt_deg", 0.0)))           # the front end raised: a reclined seat's handles
        along = Y.copy() if t == 0.0 else np.array([0.0, math.cos(t), -math.sin(t)])
        holds = {s: (np.array([sg * 0.5 * spacing, 0.0, 0.0]), along, h) for s, sg in (("L", 1.0), ("R", -1.0))}
        geoms = [(f"bar.{s}", "capsule", (tuple(c - h * a), tuple(c + h * a)), r) for s, (c, a, _) in holds.items()]
    else:
        holds = {s: (np.zeros(3), X.copy(), h) for s in ("L", "R")}
        geoms = [("bar", "capsule", ((-h, 0.0, 0.0), (h, 0.0, 0.0)), r)]
    return {"kind": "fixed_bar", "mass_kg": 0.0, "geoms": geoms, "movable": False, "layout": layout, "holds": holds,
            "height_m": height, "spacing_m": spacing if par else None, "radius_m": r, "grip_half_m": p["grip_half_m"]}


def _pulled(name: str, cfg: dict) -> dict:
    kind = cfg["kind"]
    att = cfg.get("attachment", ATTACHMENTS[kind][0])
    if att not in ATTACHMENTS[kind]:
        raise ValueError(f"prop {name}: a {kind}'s attachment is one of {', '.join(ATTACHMENTS[kind])}, got {att!r}")
    p = table()["attachments"][att]
    hands = cfg.get("hands", "LR")
    if (att in ("bar", "rope")) != (hands == "LR") and not (att == "loop"):
        raise ValueError(f"prop {name}: a {att} is held by {'both hands' if att in ('bar', 'rope') else 'one hand'}")
    m = float(cfg.get("mass_kg", p["mass_kg"]))
    r = p["radius_m"]
    _positive(name, mass=m)
    out = {"kind": kind, "mass_kg": m, "movable": True, "axis": (1.0, 0.0, 0.0), "hands": hands, "roll": "pull",
           "attachment": att, "attach_m": p.get("attach_m", 0.0), "grip_radius_m": r,
           "line_radius_m": table()["lines"][f"{kind}_radius_m"]}
    if att == "bar":
        h = 0.5 * float(cfg.get("length_m", p["length_m"]))
        _positive(name, length=h)
        out.update(grip_part="shaft", grip_half_length_m=h)
        out["geoms"] = [("shaft", "capsule", ((-h, 0.0, 0.0), (h, 0.0, 0.0)), r)]
        if cfg.get("grip_angle_deg"):
            # angled grips lie across the hands, so the bar turns with them and not to the cable
            out["grips"] = angled_grips(name, cfg, h)
            # handles across the bar (over 60 deg) end the attachment
            out["geoms"] = angled_shaft(out["grips"], h, r, "shaft", ends=abs(cfg["grip_angle_deg"]) <= 60.0)
            out.update(roll="hand", attach_m=0.0)
    elif att == "handle":
        h, d = p["grip_half_length_m"], p["attach_m"]
        out.update(grip_part="handle", grip_half_length_m=h)
        out["geoms"] = [("handle", "capsule", ((-h, 0.0, 0.0), (h, 0.0, 0.0)), r)] + [
            (f"strap.{t}", "capsule", ((sg * h, 0.0, 0.0), (0.0, 0.0, d)), 0.3 * r) for t, sg in (("a", 1.0), ("b", -1.0))]
    elif att == "rope":
        # its strands bend and spread with the hands: drawn and checked as lines, not as solids
        out.update(grip_part=None, grip_half_length_m=1.0, geoms=[], flexible=True, strand_m=p["strand_length_m"])
    else:
        h = p["grip_half_length_m"]
        out.update(grip_part="grip", grip_half_length_m=h, flexible=True, roll="hand")
        out["geoms"] = [("grip", "capsule", ((-h, 0.0, 0.0), (h, 0.0, 0.0)), r)]
        if hands == "LR":                                  # two ends, nothing solid between the hands
            out.update(grip_part=None, grip_half_length_m=1.0, geoms=[])
    if kind == "cable":
        if not float(cfg.get("load_kg", 0.0)) > 0:
            raise ValueError(f"prop {name}: a cable needs its load (kg, positive)")
        out["pull"] = {"kind": "cable", "force_N": G * float(cfg["load_kg"])}
    else:
        rest, k = float(cfg.get("rest_length_m", 0.0)), float(cfg.get("stiffness_N_m", 0.0))
        _positive(name, rest_length=rest, stiffness=k)
        out["pull"] = {"kind": "band", "rest_m": rest, "stiffness_N_m": k}
    if hands == "LR" and (att == "loop" or cfg.get("anchor_at") == "feet"):
        out["strands"] = True
    if cfg.get("anchor_at") == "feet":
        out["anchor"] = ("sides", {s: f"midfoot.{s}" for s in ("L", "R")}) if hands == "LR" else \
            ("sites", ((f"heel_lat.{hands}", 0.5), (f"mt5_head.{hands}", 0.5)))
    elif {"anchor_x_m", "anchor_y_m", "anchor_z_m"} <= set(cfg):
        out["anchor"] = ("point", tuple(float(cfg[f"anchor_{a}_m"]) for a in "xyz"))
    else:
        raise ValueError(f"prop {name}: a {kind} needs its anchor (a point, or the feet)")
    return out


# ------------------------------------------------------------------ held pose and pull

def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def held_pose(data: dict, palms: dict, grip_axes: dict, hand_up: dict, anchor=None):
    """(origin (..., 3), R (..., 3, 3) with the prop's axes as columns) of a held prop from the hands
    holding it: side -> palm centre, grip axis and long axis toward the wrist (world)."""
    sides = data["hands"]
    if sides == "LR":
        c = 0.5 * (palms["L"] + palms["R"])
        x = _unit(palms["L"] - palms["R"])
    else:
        c = palms[sides].copy()
        x = _unit(grip_axes[sides])
    roll = data["roll"]
    if roll == "hand":
        ref = sum(hand_up[s] for s in sides)
    elif roll == "grip":
        ref = -sum(grip_axes[s] for s in sides)               # toward the thumbs
    elif roll == "palm":
        ref = sum(palm_normal(s, grip_axes[s], hand_up[s]) for s in sides)
    elif roll == "plumb":
        ref = np.broadcast_to(Z, x.shape)
    else:
        ref = _unit(anchor - c)
    z = ref - np.sum(ref * x, axis=-1, keepdims=True) * x
    up = np.where(np.abs(x[..., 2:3]) < 0.9, Z, X)             # the reference lies along x: any other one
    alt = up - np.sum(up * x, axis=-1, keepdims=True) * x
    z = _unit(np.where(np.linalg.norm(z, axis=-1, keepdims=True) < 1e-6, alt, z))
    return c, np.stack([x, np.cross(z, x), z], axis=-1)


def palm_normal(side: str, grip_axis, hand_up):
    """Unit way a palm faces, from the hand's grip axis (toward the little finger) and its long axis toward
    the wrist."""
    return (-1.0 if side == "L" else 1.0) * np.cross(grip_axis, hand_up)


def local(data: dict, c, R, p):
    """World place (..., 3) of a point of the prop frame."""
    return c + np.einsum("...ij,j->...i", R, np.asarray(p, float))


def com(data: dict, c, R):
    return c if "com" not in data else local(data, c, R, data["com"])


def grip_line(data: dict, side: str):
    """(point, unit axis) of a hand's grip line in the prop frame."""
    if "grips" in data:
        return data["grips"][side]
    if data.get("grip_half_width_m") is not None:
        return np.array([(1.0 if side == "L" else -1.0) * data["grip_half_width_m"], 0.0, 0.0]), X
    return np.zeros(3), X


def anchor_point(data: dict, site) -> np.ndarray:
    """World place the pull goes to, seen from the prop; ``site(name)`` gives a site's world place
    (..., 3). For a band under both feet, the middle between them."""
    kind, a = data["anchor"]
    if kind == "point":
        return np.asarray(a, float)
    if kind == "sides":
        return 0.5 * (site(a["L"]) + site(a["R"]))
    return sum(w * site(n) for n, w in a)


def attach_point(data: dict, c, R, palms: dict | None = None):
    """The pulled point of a cable's or a band's attachment (world)."""
    d = data["attach_m"]
    if "strand_m" in data:
        w = 0.5 * np.linalg.norm(palms["L"] - palms["R"], axis=-1, keepdims=True)
        return c + np.sqrt(np.maximum(data["strand_m"] ** 2 - w ** 2, 0.0)) * R[..., 2]
    return c + d * R[..., 2]


def tension(data: dict, length):
    """Tension (N) of the line at this length: a cable's is constant, a band's grows with its stretch
    and is never a push."""
    p = data["pull"]
    if p["kind"] == "cable":
        return p["force_N"] * np.ones_like(length)
    return p["stiffness_N_m"] * np.maximum(length - p["rest_m"], 0.0)


def pull_force(data: dict, attach, anchor):
    """Force (..., 3) of the line on the prop, at the pulled point toward the anchor."""
    v = np.asarray(anchor, float) - attach
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return tension(data, n) * v / np.maximum(n, 1e-9)


def grip_contacts(centre, axis, radius: float, half: float) -> list:
    """[(point, normal)] where a static bar bears on the hand closed round it: at the hand's two edges
    along the bar, WRAP_DEG either side of the top of the bar, each pushing out from the bar's axis.
    The bar carries the hand from below, and with friction it passes at most the moment about its own
    axis its load can hold by friction on a surface of that radius."""
    ax = np.asarray(axis, float)
    up = Z - (Z @ ax) * ax
    up /= np.linalg.norm(up)
    side = np.cross(ax, up)
    a = math.radians(WRAP_DEG)
    out = []
    for t in (-half, half):
        for sg in (-1.0, 1.0):
            n = math.cos(a) * up + sg * math.sin(a) * side
            out.append((np.asarray(centre, float) + t * ax + radius * n, n))
    return out


def off_the_rail(data: dict, centre, axis) -> tuple:
    """(how far (m) the ends of a guided bar are from where its rails hold them, how far its middle is from the
    machine's to a side): the ends off the plane of the rails, or one above the other by twice that."""
    point, normal = data["guide"]
    c, a = np.asarray(centre, float), np.asarray(axis, float)
    h = max(abs(float(p[0])) for _, _, ends, _ in data["geoms"] for p in ends)
    ends = [abs(float((c + sg * h * a - point) @ normal)) for sg in (-1.0, 1.0)]
    return max(*ends, h * abs(float(a[2]))), abs(float(c[0] - point[0]))


def on_feet(data: dict) -> bool:
    """The body itself holds the anchor (a band under a foot or both): no outside force pulls it."""
    return data["anchor"][0] != "point"


class Pull(NamedTuple):
    """One line that pulls a prop (world; arrays may have leading dimensions)."""

    name: str
    attach: np.ndarray                 # the pulled point
    anchor: np.ndarray
    force: np.ndarray                  # on the prop
    holds: tuple                       # ((site, share), ...) of the body holding the anchor, each pushed by
    #                                    the opposite of that share of the force; empty for an outside anchor


def pulls(data: dict, c, R, palms: dict, site) -> list:
    """The lines that pull a held prop: a cable's or a band's one, or a band's two strands (left first)."""
    kind, a = data["anchor"]
    if data.get("strands"):
        ends = [(f"line.{s}", palms[s], site(a[s]), ((a[s], 1.0),)) if kind == "sides" else
                (f"line.{s}", palms[s], np.broadcast_to(np.asarray(a, float), palms[s].shape), ()) for s in ("L", "R")]
    else:
        at = attach_point(data, c, R, palms)
        ends = [("line", at, np.broadcast_to(anchor_point(data, site), at.shape), a if kind == "sites" else ())]
    return [Pull(n, p, q, pull_force(data, p, q), h) for n, p, q, h in ends]


def own_strand(data: dict) -> bool:
    """Each hand holds the end of its own strand and nothing rigid joins them: it feels that one's pull."""
    return bool(data.get("strands")) and bool(data.get("flexible"))


def line_segments(data: dict, palms: dict, lines: list) -> list:
    """[(name, end a, end b)] of the flexible lines of a pulled prop: its pulls (``pulls``) and, for a
    rope, its two strands."""
    out = [(p.name, p.attach, p.anchor) for p in lines]
    if "strand_m" in data:
        out += [(f"strand.{s}", palms[s], lines[0].attach) for s in ("L", "R")]
    return out


def balance_point(com_xyz, mass: float, forces: list, height: float = 0.0, couple=(0.0, 0.0)):
    """The static centre of pressure (..., 2) of a body of mass ``mass`` (kg) with its centre of mass at
    ``com_xyz`` (..., 3) and outside forces [(point (..., 3), force (..., 3))] on it: where the supports'
    vertical resultant acts when nothing moves. Moments are taken about the supports' ``height``, where
    their horizontal reaction to the outside forces acts (0: the floor); ``couple`` (N m) is what that
    reaction adds when it acts at other heights too, as a backrest's push does
    (physics.contacts.support_level gives both). Without outside forces it is the point under the
    centre of mass."""
    W = mass * G
    num, den = W * com_xyz[..., :2] + np.asarray(couple, float), W
    for p, f in forces:
        num = num + (p[..., 2:3] - height) * f[..., :2] - p[..., :2] * f[..., 2:3]
        den = den - f[..., 2:3]
    return num / den
