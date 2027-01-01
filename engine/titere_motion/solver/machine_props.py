"""Spec props of the machines in titere_motion.model.machines -> model configs (problem.model_props).

    lever      turns: sagittal | frontal | horizontal, the plane its arm moves in
               axis {height, forward, lateral} (H or m, from the world origin; lateral away from the midline
               toward the lever's own side): the two its plane needs, or ``joint`` (knee, hip, ankle, shoulder,
               elbow, lumbar): the axis is set level with that joint of the first keypose. With both, the axis
               is where ``axis`` says and the contact gate judges how far the joint is from it
               arm (H or m): from the axis to the centre of the roller or the handle; left out, the end is set
               where the first keypose has the limb or the hands
               load (kg): a stack, felt the same at the end of the arm at any angle; or plates_mass (kg) hung on
               the arm, plates_arm (H or m, default arm) from the axis and plates_angle (deg, default 0) round
               from it: their torque changes with the angle
               drives: forward | back | up | down | out | in, the way the stack pulls a handle at the start. A
               roller's follows from the contact (it can only push the body), and plates pull down
               handle: across | upright | lengthwise, how a handle lies at the start; radius (m): a roller's
    carriage   rail {tilt, height, forward}: deg from the horizontal, rising toward the front (over 90 toward the
               back), and a point its first pad passes through (H or m; without them the carriage is set where
               the body is at the first keypose)
               mass (kg): the carriage's own; plates_mass (kg): its discs; load (kg): a stack, with ``drives``
               pads {name: {to_rail, width, length}}: platform, shoulders and back have defaults; the contacts
               name the ones it has
    pad        a fixed flat pad or plate: height (of its middle), tilt (deg, its front edge raised: 0 faces up, 90
               back toward the lifter, 180 down onto the thighs, -90 front), width, length, and forward, lateral: a plate for the feet,
               a pad for the chest or the back of the arms. Its contacts are on prop.<name>.top

One lever serves both sides (its contacts name both), or one each: two props, one per side. Contacts on a
moving part last the whole rep. A handle is held with lock ``full`` and may turn in the hand; a roller is
touched with lock ``none``: it pushes, and may travel a little along the limb. What a field cannot do is
refused, never dropped.
"""

from __future__ import annotations

from titere_motion import skeleton
from titere_motion.model import machines

FIELDS = {
    "lever": ("turns", "axis", "joint", "arm", "load", "plates_mass", "plates_arm", "plates_angle", "drives", "handle", "radius"),
    "carriage": ("rail", "mass", "plates_mass", "load", "drives", "pads"),
    "pad": ("height", "tilt", "width", "length", "forward", "lateral"),
}
PAD_FIELDS = ("to_rail", "width", "length")
AXIS_NEEDS = {"sagittal": ("height", "forward"), "frontal": ("height", "lateral"), "horizontal": ("forward", "lateral")}
LEVER_PARTS = ("handle", "roller")
# the joints a lever that ends on a segment may turn about: those between it and the trunk
JOINTS_OF = {"tibia": ("knee", "hip"), "femur": ("hip",), "talus": ("ankle", "knee", "hip"), "calcaneus": ("ankle", "knee", "hip"),
             "toes": ("ankle", "knee", "hip"), "humerus": ("shoulder",), "ulna": ("elbow", "shoulder"), "hand": ("elbow", "shoulder"),
             "thorax": ("lumbar", "hip"), "lumbar": ("lumbar", "hip"), "pelvis": ("lumbar", "hip"), "head": ("lumbar", "hip")}


def contacts_on(doc: dict, name: str) -> list:
    """[(site, part, contact)] of the contacts on a prop."""
    out = []
    for c in doc.get("contacts", []):
        parts = c["on"].split(".")
        if parts[0] == "prop" and parts[1] == name:
            out += [(s, ".".join(parts[2:]), c) for s in (c["site"] if isinstance(c["site"], list) else [c["site"]])]
    return out


def _word(p: dict, k: str, known, where: str, error) -> str:
    if p[k] not in known:
        raise error(f"{where}.{k}: expected one of {', '.join(known)}, got {p[k]!r}")
    return p[k]


def config(doc: dict, name: str, p: dict, q, scale: dict, error) -> dict:
    """Model config of a prop of one of FIELDS' kinds. ``q(quantity, units, where)`` reads a quantity."""
    kind, where = p["kind"], f"props.{name}"
    extra = sorted(set(p) - {"kind"} - set(FIELDS[kind]))
    if extra:
        raise error(f"{where}: field(s) {', '.join(extra)} of a {kind} are not applied by the model "
                    f"(it takes {', '.join(FIELDS[kind])})")
    length = {"H": scale["H"], "m": 1.0} if "H" in scale else {"m": 1.0}

    def num(k, units, key, node=p, at=where):
        return {key: q(node[k], units, f"{at}.{k}")} if k in node else {}

    if kind == "pad":
        return {"kind": kind, **num("height", length, "height_m"), **num("tilt", {"deg": 1.0}, "tilt_deg"),
                **num("width", {"m": 1.0}, "width_m"), **num("length", {"m": 1.0}, "length_m")}
    on = contacts_on(doc, name)
    if not on:
        raise error(f"{where}: no contact is on this {kind}; the body moves it")
    for s, part, c in on:
        if c.get("phase", "all") != "all":
            raise error(f"contact {s} on {c['on']}: a contact on a {kind} lasts the whole rep (phase all): released, its "
                        "load would carry it away")
    if "load" in p and ("plates_mass" in p or "mass" in p):
        raise error(f"{where}: a stack (load) or {'its own mass and ' if kind == 'carriage' else ''}plates, not both")
    cfg = {"kind": kind, **num("load", {"kg": 1.0}, "load_kg"), **num("plates_mass", {"kg": 1.0}, "plates_kg")}
    return (_lever if kind == "lever" else _carriage)(doc, p, where, on, cfg, num, length, error)


def _lever(doc, p, where, on, cfg, num, length, error) -> dict:
    if "turns" not in p:
        raise error(f"{where}: a lever needs turns, the plane its arm moves in ({', '.join(machines.PLANES)})")
    turns = cfg["turns"] = _word(p, "turns", tuple(machines.PLANES), where, error)
    parts = {part for _, part, _ in on}
    if len(parts) != 1 or not parts <= set(LEVER_PARTS):
        raise error(f"{where}: the contacts on a lever are all on its handle or all on its roller "
                    f"(prop.<name>.handle, prop.<name>.roller), not on {', '.join(sorted(parts)) or 'no part'}")
    end = cfg["end"] = parts.pop()
    lock = "full" if end == "handle" else "none"
    for s, _, c in on:
        palm = s.startswith("palm_center.")
        if palm != (end == "handle"):
            raise error(f"contact {s} on {c['on']}: " + ("a handle is held by a palm" if end == "handle" else
                                                          "a palm holds a handle; a roller pushes another part of the body"))
        if c.get("lock", "full") != lock:
            raise error(f"contact {s} on {c['on']}: lock {lock}: " + ("the hand stays on its handle, which may turn in it"
                                                                      if end == "handle" else "a roller only touches and may slide"))
        if c.get("at") or c.get("orient"):
            raise error(f"contact {s} on {c['on']}: at and orient place a contact on a pad; a lever's axis and arm say "
                        "where its end is")
    sides = {s[-1] if s[-2:] in (".L", ".R") else "C" for s, _, _ in on}
    if len(on) != len(sides):
        raise error(f"{where}: one contact per side on a lever, got {', '.join(sorted(s for s, _, _ in on))}")
    if "C" in sides and len(sides) > 1:
        raise error(f"{where}: a lever's contacts are on both limbs or on the trunk, not on both at once")
    cfg["sides"] = "".join(sorted(sides))
    if turns != "sagittal" and cfg["sides"] == "LR":
        raise error(f"{where}: an arm that turns in the {turns} plane takes both limbs the same way round; give each side "
                    "a lever of its own")
    if "load" in p and "plates_mass" in p or not ("load" in p or "plates_mass" in p):
        raise error(f"{where}: a lever needs its resistance: load (a stack) or plates_mass (plates on the arm)")
    if not (cfg.get("load_kg", 0.0) > 0 or cfg.get("plates_kg", 0.0) > 0):
        raise error(f"{where}: its load must be positive")
    if turns == "horizontal" and "plates_mass" in p:
        raise error(f"{where}: plates on an arm that turns horizontally resist nothing; give it a stack (load)")
    for k in ("plates_arm", "plates_angle"):
        if k in p and "plates_mass" not in p:
            raise error(f"{where}.{k}: not applied without plates_mass: a stack pulls the same wherever it hangs")
    cfg.update(num("plates_arm", length, "plates_arm_m"))
    cfg.update(num("plates_angle", {"deg": 1.0}, "plates_angle_deg"))
    if "load" in p and end == "handle":
        if "drives" not in p:
            raise error(f"{where}: a stack on a handle needs drives, the way it pulls it at the start "
                        f"({', '.join(machines.WAYS)})")
        cfg["drives"] = _word(p, "drives", tuple(machines.WAYS), where, error)
    elif "drives" in p:
        raise error(f"{where}.drives: not applied: " + ("plates pull down" if "load" not in p else
                                                         "a roller can only push the body, and its stack pulls that way"))
    if end == "handle":
        if "radius" in p:
            raise error(f"{where}.radius: only a roller has a radius to set")
        if "handle" not in p:
            raise error(f"{where}: a handle needs to say how it lies at the start ({', '.join(machines.HANDLES)})")
        cfg["handle"] = _word(p, "handle", tuple(machines.HANDLES), where, error)
    else:
        if "handle" in p:
            raise error(f"{where}.handle: not applied to a roller, which lies along the axis")
        cfg.update(num("radius", {"m": 1.0}, "radius_m"))
    if "joint" in p:
        cfg["joint"] = _word(p, "joint", tuple(machines.JOINTS), where, error)
        seg = skeleton.SITES[on[0][0]].segment.split(".")[0]
        if cfg["joint"] not in JOINTS_OF[seg]:
            raise error(f"{where}.joint: what pushes the {seg} turns about the {' or the '.join(JOINTS_OF[seg])}, not the {cfg['joint']}")
    if "axis" in p:
        need, a = AXIS_NEEDS[turns], p["axis"]
        if turns != "sagittal" and "C" in sides:
            need = tuple(k for k in need if k != "lateral")
        if not isinstance(a, dict) or set(a) != set(need):
            raise error(f"{where}.axis: an arm that turns in the {turns} plane needs {{{', '.join(need)}}} and nothing "
                        f"else, got {a!r}")
        side = -1.0 if cfg["sides"] == "R" else 1.0
        for k, key, sg in (("height", "set_z_m", 1.0), ("forward", "set_y_m", -1.0), ("lateral", "set_x_m", side)):
            if k in a:
                cfg[key] = sg * num(k, length, "v", a, f"{where}.axis")["v"]
        if "C" in sides and turns != "sagittal":
            cfg["set_x_m"] = 0.0
    elif "joint" not in p:
        raise error(f"{where}: a lever needs its axis, or the joint it is set to")
    cfg.update(num("arm", length, "set_arm_m"))
    return cfg


def _carriage(doc, p, where, on, cfg, num, length, error) -> dict:
    rail = p.get("rail")
    if not isinstance(rail, dict) or "tilt" not in rail or set(rail) - {"tilt", "height", "forward"} or \
            ("height" in rail) != ("forward" in rail):
        raise error(f"{where}.rail: expected {{tilt}} or {{tilt, height, forward}}, got {rail!r}")
    cfg.update(num("tilt", {"deg": 1.0}, "rail_tilt_deg", rail, f"{where}.rail"))
    if not 0.0 <= cfg["rail_tilt_deg"] <= 180.0:
        raise error(f"{where}.rail.tilt: from 0 (level, toward the front) to 180 deg (level, toward the back)")
    if "height" in rail:
        cfg["set_z_m"] = num("height", length, "v", rail, f"{where}.rail")["v"]
        cfg["set_y_m"] = -num("forward", length, "v", rail, f"{where}.rail")["v"]
    cfg.update(num("mass", {"kg": 1.0}, "sled_kg"))
    if not any(cfg.get(k, 0.0) > 0 for k in ("load_kg", "sled_kg", "plates_kg")):
        raise error(f"{where}: a carriage needs its resistance: mass, plates_mass or load (a stack)")
    if "load" not in p and cfg["rail_tilt_deg"] in (0.0, 180.0):
        raise error(f"{where}: a weight on a level rail resists nothing; give it a stack (load)")
    if "load" in p:
        if "drives" not in p:
            raise error(f"{where}: a stack needs drives, the way it pulls the carriage ({', '.join(machines.WAYS)})")
        way = machines.WAYS[_word(p, "drives", tuple(machines.WAYS), where, error)]
        along = float(way @ machines.rail_direction(cfg["rail_tilt_deg"]))
        if abs(along) < 0.3:
            raise error(f"{where}.drives: {p['drives']} is across the rail; say which way along it")
        cfg["drives"], cfg["drive_sign"] = p["drives"], 1.0 if along > 0 else -1.0
    elif "drives" in p:
        raise error(f"{where}.drives: not applied without a stack (load): weights pull down the rail")
    known, own = machines.table()["carriage"]["pads"], p.get("pads", {})
    used = {part for _, part, _ in on}
    idle = sorted(set(own) - used)
    if idle:
        raise error(f"{where}.pads: no contact is on {', '.join(idle)}; nothing says where it is")
    for pad in sorted(used):
        given = own.get(pad, {})
        base = dict(known.get(pad, {}))
        if not isinstance(given, dict) or set(given) - set(PAD_FIELDS):
            raise error(f"{where}.pads.{pad}: expected {{{', '.join(PAD_FIELDS)}}}, got {given!r}")
        at = f"{where}.pads.{pad}"
        base.update(num("to_rail", {"deg": 1.0}, "to_rail_deg", given, at))
        for k in ("width", "length"):
            base.update(num(k, {"m": 1.0}, f"{k}_m", given, at))
        missing = [k for k, key in (("to_rail", "to_rail_deg"), ("width", "width_m"), ("length", "length_m")) if key not in base]
        if missing or not pad:
            raise error(f"contact on prop.{where[6:]}{'.' + pad if pad else ''}: a carriage's pad is platform, shoulders or "
                        f"back, or one of its own with {', '.join(PAD_FIELDS)}")
        cfg.update({f"pad.{pad}.{k}": v for k, v in base.items()})
    for s, _, c in on:
        if c["site"] and s.startswith("palm_center."):
            raise error(f"contact {s} on {c['on']}: a hand on a carriage is not solved yet")
        if c.get("orient"):
            raise error(f"contact {s} on {c['on']}: orient is not imposed on a carriage's pad; its feet point up the pad")
        if "forward" in c.get("at", {}):
            raise error(f"contact {s} on {c['on']}: at.forward is from the world origin, and the pad moves; at.lateral and "
                        "at.turn_out place a foot on it")
    if not any(c.get("lock", "full") == "full" for _, _, c in on):
        raise error(f"{where}: no contact is locked full on this carriage; nothing would move it")
    return cfg


def machine_names(doc: dict) -> list:
    return sorted(n for n, p in (doc.get("props") or {}).items() if (p or {}).get("kind") in machines.MOVING)


def problems(doc: dict) -> list:
    """Why the solver would refuse the machines of this spec, without solving anything (semantic.check)."""
    from titere_motion.model.anthropometry import anthropometry, profile
    from titere_motion.model.mjcf import prop_geometry
    from titere_motion.quantities import for_profile
    from titere_motion.solver.problem import ProblemError, length_scale, model_props

    own = {n: p for n, p in (doc.get("props") or {}).items() if (p or {}).get("kind") in FIELDS}
    out = posture_problems(doc)
    for prof in ("male", "female") if own else ():
        d = for_profile({**doc, "props": own}, prof)
        scale = length_scale(anthropometry(profile(prof)))
        for name in sorted(own):
            try:
                for n, cfg in model_props({**d, "props": {name: d["props"][name]}}, scale).items():
                    prop_geometry(n, cfg)
            except (ProblemError, ValueError) as err:
                if str(err) not in out:
                    out.append(str(err))
    return out


def posture_problems(doc: dict) -> list:
    """A machine is solved by the postures that start from a fit (postures table ``start``), and with no
    other load in the hands."""
    from titere_motion import tables

    if not machine_names(doc):
        return [f"props.{n}.{k}: only the handles of a machine stand off the origin or tilt; a body that hangs from a "
                "bar or dips on two is placed under or between them" for n, p in sorted((doc.get("props") or {}).items())
                if (p or {}).get("kind") == "fixed_bar" for k in ("forward", "tilt") if k in p]
    table = tables.load("postures")["postures"]
    name = doc.get("params", {}).get("posture")
    out = []
    if "start" not in (table.get(name) or {}):
        fit = ", ".join(sorted(k for k, e in table.items() if isinstance(e, dict) and "start" in e))
        out.append(f"params.posture: a lever or a carriage is solved in a posture that starts from a fit ({fit}), not in "
                   f"{name or 'standing'}")
    if "bar_path" in doc.get("params", {}):
        out.append("params.bar_path: not applied: the handle of a machine goes where its arm takes it, and no bar is held")
    from titere_motion.model import equipment
    held = sorted(n for n, p in doc["props"].items() if p.get("kind") in ("barbell", "dumbbell") + equipment.HELD_KINDS)
    if held:
        out.append(f"props.{held[0]}: a free load together with a machine is not solved yet")
    return out
