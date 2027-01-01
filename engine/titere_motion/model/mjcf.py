"""Deterministic MJCF of the canonical skeleton for a subject profile, with props.

Body frames are aligned with the world in the standing anatomical pose, so every
local coordinate is the rest-pose world coordinate minus the body origin. Joint
axes are chosen so that each DOF of titere_motion.skeleton moves in its
anatomical positive direction; the right side mirrors the left (a left axis
(ax, ay, az) becomes (ax, -ay, -az)).

The XML text is a pure function of (profile, props, table versions): numbers are
written with a fixed format and elements in a fixed order, so the same inputs
give the same bytes and the same model key.
"""

from __future__ import annotations

import math

import numpy as np

from titere_motion import tables
from titere_motion.model import arm_supports, bar_places, equipment, machines, supports
from titere_motion.model.anthropometry import Anthropometry, _sx, mirror

SIDE_SIGN = {"L": 1.0, "R": -1.0}

# body -> (parent, origin landmark, [(dof base name, left axis, pivot landmark or None)])
TREE_CENTRAL = [
    ("lumbar", "pelvis", "omph", [("lumbar_flex", (1, 0, 0)), ("lumbar_lat_bend", (0, 1, 0)),
                                  ("lumbar_axial_rot", (0, 0, 1))]),
    ("thorax", "lumbar", "xyph", [("thoracic_flex", (1, 0, 0)), ("thoracic_lat_bend", (0, 1, 0)),
                                  ("thoracic_axial_rot", (0, 0, 1))]),
    ("head", "thorax", "cerv", [("cervical_flex", (1, 0, 0)), ("cervical_lat_bend", (0, 1, 0)),
                                ("cervical_axial_rot", (0, 0, 1))]),
]
TREE_SIDED = [
    ("scapula", "thorax", "sc", [("scap_abduction", (0, 0, -1)), ("scap_elevation", (0, -1, 0)),
                                 ("scap_upward_rot", (0, -1, 0), "ac"), ("scap_winging", (0, 0, -1), "ac")]),
    ("humerus", "scapula", "sjc", [("gh_plane_of_elevation", (0, 0, -1)), ("gh_elevation", (0, -1, 0)),
                                   ("gh_axial_rot", (0, 0, -1))]),
    ("ulna", "humerus", "ejc", [("elbow_flex", (-1, 0, 0))]),
    ("radius", "ulna", "ejc", [("forearm_pro", (0, 0, -1))]),
    ("hand", "radius", "wjc", [("wrist_flex", (0, 1, 0)), ("wrist_dev", (1, 0, 0))]),
    ("femur", "pelvis", "hjc", [("hip_flex", (-1, 0, 0)), ("hip_add", (0, 1, 0)), ("hip_rot", (0, 0, -1))]),
    ("tibia", "femur", "kjc", [("knee_flex", (1, 0, 0))]),
    ("talus", "tibia", "ajc", [("ankle_dorsi", (-1, 0, 0))]),
    ("calcaneus", "talus", "ajc", [("subtalar_inv", (0, 1, 0))]),
    ("toes", "calcaneus", "mtp_joint", [("mtp_ext", (-1, 0, 0))]),
]

CENTRAL_LANDMARKS = ("vert", "cerv", "xyph", "omph", "midh")


def fmt(x: float) -> str:
    x = float(x)
    if x == 0.0 or abs(x) < 5e-13:
        return "0"
    s = f"{x:.9g}"
    return s


def vec(v) -> str:
    return " ".join(fmt(c) for c in v)


def joint_range(dof: str) -> tuple[float, float]:
    """Model end stops (degrees) of a DOF base name, from model_geometry.joint_ranges."""
    jr = tables.load("model_geometry")["joint_ranges"][dof]
    if "from_limit" in jr:
        lims = [tables.limit(jr["from_limit"])]
        for cond in jr.get("conditions", []):
            lims.append(tables.limit(jr["from_limit"], cond))
        lo = min(lim["min"] for lim in lims)
        hi = max(lim["max"] for lim in lims)
        if jr.get("sign", 1) == -1:
            lo, hi = -hi, -lo
        return float(lo), float(hi)
    return float(jr["min"]), float(jr["max"])


def landmark(a: Anthropometry, name: str, side: str | None) -> np.ndarray:
    p = a.landmarks[name]
    if side == "R" and name not in CENTRAL_LANDMARKS:
        return mirror(p)
    return p.copy()


def axis_for(axis, side) -> np.ndarray:
    ax = np.asarray(axis, float)
    return ax if side in (None, "L") else np.array([ax[0], -ax[1], -ax[2]])


def body_origin(a: Anthropometry, body: str, side: str | None) -> np.ndarray:
    if body == "pelvis":
        return a.landmarks["midh"].copy()
    for name, _, origin, _ in TREE_CENTRAL:
        if name == body:
            return landmark(a, origin, None)
    for name, _, origin, _ in TREE_SIDED:
        if name == body:
            return landmark(a, origin, side)
    raise KeyError(body)


# ------------------------------------------------------------------ proxies

def proxy_points(a: Anthropometry, segment: str, side: str | None, spec: dict):
    """World rest-pose end points of a proxy from its landmark-relative definition. A calibrated
    table may give the radius and an end's d per sex ({male, female})."""
    H = a.H
    sex = a.profile.sex
    sgn = SIDE_SIGN.get(side, 1.0)

    def pt(end):
        frm = landmark(a, spec["from"], side)
        if spec.get("to"):
            to = landmark(a, spec["to"], side)
            base = frm + end.get("t", 0.0) * (to - frm)
        else:
            base = frm
        if end.get("medial"):
            base = base * np.array([0.0, 1.0, 1.0])
        d = np.asarray(_sx(end.get("d", [0.0, 0.0, 0.0]), sex), float) * H
        # d is [lateral, posterior, up]; lateral is +x on the left, -x on the right; central
        # segments use the sign as written (x).
        dx = d[0] * (sgn if side else 1.0)
        return base + np.array([dx, d[1], d[2]])

    pa = pt(spec["a"])
    pb = None if spec.get("sphere") else pt(spec["b"])
    return pa, pb, _sx(spec["radius"], sex) * H


def segments_with_side():
    out = [(b, None) for b in ("pelvis", "lumbar", "thorax", "head")]
    for side in ("L", "R"):
        out += [(b, side) for b, *_ in TREE_SIDED]
    return out


def seg_name(body: str, side: str | None) -> str:
    return body if side is None else f"{body}.{side}"


# ------------------------------------------------------------------ props

def prop_geometry(name: str, cfg: dict) -> dict:
    """Geoms (local frame) and physical data of a prop from its config."""
    kind = cfg["kind"]
    g = tables.load("model_geometry")["props"]
    if kind in equipment.KINDS:
        return equipment.geometry(name, cfg)
    if kind in supports.KINDS:
        return supports.geometry(name, cfg)
    if kind in machines.KINDS:
        return machines.geometry(name, cfg)
    if kind == arm_supports.KIND:
        return arm_supports.bench_geometry(name, cfg)
    if kind == "barbell":
        p = equipment.barbell_params(name, cfg, g["barbell"])
        total = float(cfg.get("mass_kg", p["bar_mass_kg"]))
        if total < p["bar_mass_kg"]:
            raise ValueError(f"prop {name}: a barbell weighs at least {p['bar_mass_kg']} kg, got {total}")
        if "plate_radius_m" in cfg:
            p = {**p, "plate_radius_m": float(cfg["plate_radius_m"])}
            if not p["plate_radius_m"] > 0:
                raise ValueError(f"prop {name}: plate radius must be positive")
        side_plates = (total - p["bar_mass_kg"]) / 2.0
        half = p["length_m"] / 2.0
        inner = p["grip_half_length_m"]
        geoms = [("shaft", "capsule", ((-half, 0, 0), (half, 0, 0)), p["shaft_radius_m"])]
        for sgn, tag in ((1, "L"), (-1, "R")):
            geoms.append((f"sleeve.{tag}", "capsule", ((sgn * (inner + p["collar_m"]), 0, 0), (sgn * half, 0, 0)),
                          p["sleeve_radius_m"]))
        if side_plates > 0:
            t = side_plates / (p["plate_density_kg_m3"] * math.pi * p["plate_radius_m"] ** 2)
            x0 = inner + p["collar_m"]
            for sgn, tag in ((1, "L"), (-1, "R")):
                geoms.append((f"plate.{tag}", "cylinder", ((sgn * x0, 0, 0), (sgn * (x0 + t), 0, 0)),
                              p["plate_radius_m"]))
        out = {"kind": kind, "mass_kg": total, "geoms": geoms, "axis": (1.0, 0.0, 0.0),
               "grip_half_length_m": inner, "movable": True, "grip_part": "shaft",
               "plate_radius_m": p["plate_radius_m"] if side_plates > 0 else None}
        if cfg.get("grip_angle_deg"):
            # an EZ bar: the hands' sections of the shaft turned toward a neutral grip
            out.update(hands="LR", roll="hand", grips=equipment.angled_grips(name, cfg, inner))
            out["geoms"] = equipment.angled_shaft(out["grips"], half, p["shaft_radius_m"], "shaft") + geoms[1:]
        if "guide_y_m" in cfg:
            t = math.radians(float(cfg.get("guide_tilt_deg", 0.0)))
            out["guide"] = (np.array([0.0, float(cfg["guide_y_m"]), 0.0]), np.array([0.0, math.cos(t), math.sin(t)]))
        return out
    if kind == "dumbbell":
        p = g["dumbbell"]
        total = float(cfg["mass_kg"])
        if total <= 0:
            raise ValueError(f"prop {name}: dumbbell mass must be positive")
        hl, r = p["handle_half_length_m"], float(cfg.get("head_radius_m", p["head_radius_m"]))
        # each head's width along the handle: the spec's, else from the mass at cast-iron density
        t = float(cfg["head_width_m"]) if "head_width_m" in cfg else \
            max(p["min_head_thickness_m"], (total / 2.0) / (p["head_density_kg_m3"] * math.pi * r * r))
        if not (r > 0 and t > 0):
            raise ValueError(f"prop {name}: dumbbell head radius and width must be positive")
        geoms = [("handle", "capsule", ((-hl, 0, 0), (hl, 0, 0)), p["handle_radius_m"]),
                 ("head.a", "cylinder", ((hl, 0, 0), (hl + t, 0, 0)), r),
                 ("head.b", "cylinder", ((-hl, 0, 0), (-hl - t, 0, 0)), r)]
        out = {"kind": kind, "mass_kg": total, "geoms": geoms, "axis": (1.0, 0.0, 0.0),
               "grip_half_length_m": hl, "movable": True, "grip_part": "handle"}
        return equipment.dumbbell_in_both_hands(name, cfg, out, t, r) if "hold" in cfg else out
    if kind == "bench":
        p = dict(g["bench"])
        for k in ("pad_height_m", "pad_length_m", "pad_width_m"):
            if k in cfg:
                p[k] = float(cfg[k])
        half = (p["pad_width_m"] / 2, p["pad_length_m"] / 2, p["pad_thickness_m"] / 2)
        geoms = [("pad", "box", (0.0, 0.0, -half[2]), half)]
        return {"kind": kind, "mass_kg": 0.0, "geoms": geoms, "movable": False, "support_part": "pad",
                "normal": (0.0, 0.0, 1.0), "pad_height_m": p["pad_height_m"], "pad_width_m": p["pad_width_m"],
                "pad_length_m": p["pad_length_m"],
                "pads": {"pad": _pad((0.0, 0.0, 0.0), 0.0, p["pad_width_m"], p["pad_length_m"], p["pad_thickness_m"])}}
    if kind == "adjustable_bench":
        p = dict(g["adjustable_bench"])
        for k in ("seat_height_m", "seat_length_m", "seat_width_m", "back_length_m", "back_width_m", "back_angle_deg"):
            if k in cfg:
                p[k] = float(cfg[k])
        if not 0.0 < p["back_angle_deg"] <= 90.0:
            raise ValueError(f"prop {name}: back_angle must be in (0, 90] deg from the horizontal, got {p['back_angle_deg']}")
        for k in ("seat_height_m", "seat_length_m", "seat_width_m", "back_length_m", "back_width_m"):
            if not p[k] > 0:
                raise ValueError(f"prop {name}: {k[:-2]} must be positive, got {p[k]}")
        t = p["pad_thickness_m"]
        a = math.radians(p["back_angle_deg"])
        seat = _pad((0.0, 0.0, 0.0), 0.0, p["seat_width_m"], p["seat_length_m"], t)
        # the backrest's front surface: from the seat's rear edge, level with the seat top, rising
        # toward +y at the back angle; its frame is the seat's turned about x by that angle
        up = np.array([0.0, math.cos(a), math.sin(a)])
        origin = np.array([0.0, 0.5 * p["seat_length_m"], 0.0]) + 0.5 * p["back_length_m"] * up
        back = _pad(tuple(float(v) for v in origin), p["back_angle_deg"], p["back_width_m"], p["back_length_m"], t)
        pads = {"seat": seat, "back": back}
        geoms = [(part, "box", tuple(float(v) for v in np.asarray(pd["origin"]) - 0.5 * t * np.asarray(pd["R"])[:, 2]),
                  (0.5 * pd["width_m"], 0.5 * pd["length_m"], 0.5 * t)) for part, pd in pads.items()]
        return {"kind": kind, "mass_kg": 0.0, "geoms": geoms, "movable": False, "support_part": "seat",
                "pad_height_m": p["seat_height_m"], "back_angle_deg": p["back_angle_deg"],
                "geom_quat": {part: pd["quat"] for part, pd in pads.items()}, "pads": pads}
    if kind == "box":
        p = dict(g["box"])
        for k in ("height_m", "width_m", "length_m"):
            if k in cfg:
                p[k] = float(cfg[k])
            if not p[k] > 0:
                raise ValueError(f"prop {name}: {k[:-2]} must be positive, got {p[k]}")
        h, w, ln = p["height_m"], p["width_m"], p["length_m"]
        return {"kind": kind, "mass_kg": 0.0, "geoms": [("top", "box", (0.0, 0.0, -h / 2), (w / 2, ln / 2, h / 2))],
                "movable": False, "support_part": "top", "normal": (0.0, 0.0, 1.0), "pad_height_m": h,
                "pad_width_m": w, "pad_length_m": ln, "pads": {"top": _pad((0.0, 0.0, 0.0), 0.0, w, ln, h)}}
    if kind == "mat":
        missing = [k for k in ("thickness_m", "length_m", "width_m") if k not in cfg]
        if missing:
            raise ValueError(f"prop {name}: a mat needs {', '.join(missing)} (from the spec's prop dimensions)")
        t, ln, w = (float(cfg[k]) for k in ("thickness_m", "length_m", "width_m"))
        if min(t, ln, w) <= 0:
            raise ValueError(f"prop {name}: mat dimensions must be positive")
        geoms = [("surface", "box", (0.0, 0.0, -t / 2), (w / 2, ln / 2, t / 2))]
        return {"kind": kind, "mass_kg": 0.0, "geoms": geoms, "movable": False, "support_part": "surface",
                "normal": (0.0, 0.0, 1.0), "pad_height_m": t, "pad_width_m": w, "pad_length_m": ln,
                "pads": {"surface": _pad((0.0, 0.0, 0.0), 0.0, w, ln, t)}}
    raise ValueError(f"prop {name}: unknown kind {kind!r}")


def _pad(origin, tilt_deg: float, width: float, length: float, thickness: float) -> dict:
    """A static support pad in its prop's frame: ``origin`` the centre of its top (front)
    surface, ``R`` its axes as columns (x across the pad, y along it, z the surface normal: the
    prop frame turned about x by ``tilt_deg``), the rectangle's width (x) and length (y), and the
    thickness below the surface; ``quat`` (w, x, y, z) of R for the MJCF box."""
    a = math.radians(tilt_deg)
    R = [[1.0, 0.0, 0.0], [0.0, math.cos(a), -math.sin(a)], [0.0, math.sin(a), math.cos(a)]]
    if tilt_deg == 0.0:
        R = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    return {"origin": tuple(float(v) for v in origin), "R": R, "width_m": float(width), "length_m": float(length),
            "thickness_m": float(thickness), "quat": (math.cos(a / 2), math.sin(a / 2), 0.0, 0.0)}


# ------------------------------------------------------------------ xml

def build_xml(a: Anthropometry, props: dict) -> str:
    """MJCF text for the subject and props (dict name -> config, emitted in sorted order)."""
    geo = tables.load("model_geometry")
    caps = geo["proxies"]["capsules"]
    H = a.H
    lines = [
        f'<mujoco model="titere_canonical_{a.profile.name}">',
        '  <compiler angle="radian" inertiafromgeom="false" autolimits="true"/>',
        '  <option gravity="0 0 -9.81" timestep="0.002"/>',
        '  <worldbody>',
        '    <geom name="floor" type="plane" size="0 0 1" contype="0" conaffinity="0"/>',
    ]

    def inertial(body, side, origin):
        i = a.inertials[body]
        com = i.com if side in (None, "L") else mirror(i.com)
        return (f'<inertial pos="{vec(com - origin)}" mass="{fmt(i.mass)}" '
                f'diaginertia="{vec(i.diag)}"/>')

    def proxy_xml(body, side, origin, indent):
        out = []
        for spec in caps.get(body, []):
            pa, pb, r = proxy_points(a, body, side, spec)
            gname = f"{seg_name(body, side)}:{spec['name']}"
            if pb is None:
                out.append(f'{indent}<geom name="{gname}" type="sphere" pos="{vec(pa - origin)}" '
                           f'size="{fmt(r)}" contype="0" conaffinity="0" group="3"/>')
            else:
                out.append(f'{indent}<geom name="{gname}" type="capsule" fromto="{vec(pa - origin)} '
                           f'{vec(pb - origin)}" size="{fmt(r)}" contype="0" conaffinity="0" group="3"/>')
        return out

    def sites_xml(body, side, origin, indent):
        out = []
        for name, (seg, p, zaxis) in sorted(site_table(a).items()):
            sb, sside = (seg.split(".") + [None])[:2]
            if sb == body and sside == side:
                extra = f' zaxis="{vec(zaxis)}"' if zaxis is not None else ""
                out.append(f'{indent}<site name="{name}" pos="{vec(p - origin)}" size="{fmt(0.005)}"{extra}/>')
        return out

    def joints_xml(dofs, side, origin, indent, body=None):
        out = []
        shift = central_pivot_offset(a, body)
        for spec in dofs:
            dof, ax = spec[0], spec[1]
            pivot = spec[2] if len(spec) > 2 else None
            pos = (landmark(a, pivot, side) - origin) if pivot else np.zeros(3)
            if shift is not None:
                pos = pos + shift
            lo, hi = joint_range(dof)
            name = dof if side is None else f"{dof}.{side}"
            out.append(f'{indent}<joint name="{name}" type="hinge" pos="{vec(pos)}" axis="{vec(axis_for(ax, side))}" '
                       f'range="{fmt(math.radians(lo))} {fmt(math.radians(hi))}" limited="true"/>')
        return out

    def emit(body, side, parent_origin, indent):
        origin = body_origin(a, body, side)
        name = seg_name(body, side)
        out = [f'{indent}<body name="{name}" pos="{vec(origin - parent_origin)}">']
        inner = indent + "  "
        if body == "pelvis":
            out.append(f'{inner}<freejoint name="root"/>')
        else:
            spec = next(t for t in (TREE_CENTRAL + TREE_SIDED) if t[0] == body)
            out += joints_xml(spec[3], side if body not in ("lumbar", "thorax", "head") else None, origin, inner,
                              body)
        out.append(inner + inertial(body, side, origin))
        out += proxy_xml(body, side, origin, inner)
        out += sites_xml(body, side, origin, inner)
        for child in children(body):
            if child in ("lumbar", "thorax", "head"):
                out += emit(child, None, origin, inner)
            elif body in ("pelvis", "thorax"):
                for s in ("L", "R"):
                    out += emit(child, s, origin, inner)
            else:
                out += emit(child, side, origin, inner)
        out.append(f"{indent}</body>")
        return out

    lines += emit("pelvis", None, np.zeros(3), "    ")

    for pname in sorted(props):
        pg = prop_geometry(pname, props[pname])
        lines.append(f'    <body name="prop.{pname}" mocap="true" pos="0 0 0">')
        for part, gtype, where, size in pg["geoms"]:
            gname = f"prop.{pname}.{part}"
            if gtype in ("capsule", "cylinder"):
                lines.append(f'      <geom name="{gname}" type="{gtype}" fromto="{vec(where[0])} {vec(where[1])}" '
                             f'size="{fmt(size)}" contype="0" conaffinity="0" group="2"/>')
            elif gtype == "sphere":
                lines.append(f'      <geom name="{gname}" type="sphere" pos="{vec(where)}" size="{fmt(size)}" '
                             f'contype="0" conaffinity="0" group="2"/>')
            else:
                quat = pg.get("geom_quat", {}).get(part)
                rot = f' quat="{vec(quat)}"' if quat is not None and tuple(quat) != (1.0, 0.0, 0.0, 0.0) else ""
                lines.append(f'      <geom name="{gname}" type="box" pos="{vec(where)}" size="{vec(size)}"{rot} '
                             f'contype="0" conaffinity="0" group="2"/>')
        lines.append("    </body>")
    lines += ["  </worldbody>", "</mujoco>", ""]
    return "\n".join(lines)


def children(body: str) -> list[str]:
    out = [n for n, parent, *_ in TREE_CENTRAL if parent == body]
    out += [n for n, parent, *_ in TREE_SIDED if parent == body]
    return out


# ------------------------------------------------------------------ sites

# central body -> its joints' pivot entry in a calibrated anthropometry table (geometry.joint_pivots)
PIVOT_OF_BODY = {"lumbar": "lumbar", "thorax": "thoracic", "head": "cervical"}
# the model's own estimates of the sites a body lies on (fractions of H), used unless the
# anthropometry table in force has geometry.sites (calibrated tables)
SITE_DEFAULTS = {"sacrum": {"posterior_H": 0.06, "above_midh_H": 0.025}, "upper_back": {"posterior_H": 0.065},
                 "occiput": {"posterior_H": 0.045, "from_cervicale": 0.45}}


def central_pivot_offset(a: Anthropometry, body: str | None):
    """Offset (m, from the body origin) where a spine body's joints turn, from a calibrated
    anthropometry table's geometry.joint_pivots; None (turn at the origin) otherwise."""
    key = PIVOT_OF_BODY.get(body)
    if key is None:
        return None
    piv = tables.load("anthropometry")["geometry"].get("joint_pivots")
    if piv is None:
        return None
    return np.asarray(piv[key][a.profile.sex], float) * a.H


def _site_params(a: Anthropometry) -> dict:
    cal = tables.load("anthropometry")["geometry"].get("sites")
    out = {}
    for site, d in SITE_DEFAULTS.items():
        out[site] = {k: (cal[site][k][a.profile.sex] if cal is not None else v) for k, v in d.items()}
    return out


def site_table(a: Anthropometry) -> dict:
    """site name -> (segment, rest world position, z axis or None)."""
    H = a.H
    lm = a.landmarks
    sp = _site_params(a)
    sa, ub, oc = sp["sacrum"], sp["upper_back"], sp["occiput"]
    out = {
        "sacrum": ("pelvis", lm["midh"] + np.array([0.0, sa["posterior_H"] * H, sa["above_midh_H"] * H]), None),
        "upper_back": ("thorax", 0.5 * (lm["xyph"] + lm["sjc"] * np.array([0.0, 1, 1])) + np.array([0.0, ub["posterior_H"] * H, 0.0]),
                       None),
        "mid_back": ("thorax", np.array([0.0, 0.5 * (lm["xyph"][1] + lm["sjc"][1]) + ub["posterior_H"] * H, lm["xyph"][2]]), None),
        "occiput": ("head", lm["cerv"] + oc["from_cervicale"] * (lm["vert"] - lm["cerv"]) + np.array([0.0, oc["posterior_H"] * H, 0.0]),
                    None),
        # sitting bones: between the ischial tuberosities, below and a little behind the mid-hip
        # (model_geometry contact_patches.ischia)
        "ischia": ("pelvis", lm["midh"] + np.array([0.0, 0.01 * H, -0.045 * H]), None),
    }
    for side in ("L", "R"):
        m = (lambda v: v) if side == "L" else mirror
        f, h = a.foot, a.hand
        out[f"palm_center.{side}"] = (f"hand.{side}", m(h["palm_center"]), None)
        out[f"grip_axis.{side}"] = (f"hand.{side}", m(h["palm_center"]), h["grip_axis"])
        for k in ("sole", "heel", "mt1_head", "mt5_head", "heel_med", "heel_lat", "midfoot"):
            out[f"{k}.{side}"] = (f"calcaneus.{side}", m(f[k]), None)
        out[f"toe_tip.{side}"] = (f"toes.{side}", m(f["toe_tip"]), None)
        for name, e in arm_supports.contact_sites().items():
            out[f"{name}.{side}"] = (f"{e['segment']}.{side}", contact_site_point(a, e["site"], side), None)
    for name, e in tables.load("model_geometry")["contact_sites"]["sites"].items():
        for side in ("L", "R") if e["sided"] else (None,):
            sfx = f".{side}" if side else ""
            out[name + sfx] = (e["segment"] + sfx, contact_site_point(a, e["site"], side), None)
    for site, (seg, pts, _) in bar_places.rest_points(a).items():
        out[site] = (seg, np.mean(pts, axis=0), None)
    for site, (seg, p, _, _) in {**machines.site_points(a), **supports.site_points(a)}.items():
        out[site] = (seg, p, None)
    return out


def contact_site_point(a: Anthropometry, spec: dict, side: str | None) -> np.ndarray:
    """World rest position of a point of a data-defined contact site (model_geometry contact_sites, arm_supports):
    P(from) + t (P(to) - P(from)) + d H, d = [lateral, posterior, up], lateral mirrored on the right.
    A calibrated table may give d per sex ({male, female})."""
    p = landmark(a, spec["from"], side)
    if spec.get("to"):
        p = p + spec["t"] * (landmark(a, spec["to"], side) - p)
    d = np.asarray(_sx(spec["d"], a.profile.sex), float) * a.H
    return p + (mirror(d) if side == "R" else d)
