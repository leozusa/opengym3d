"""Spec props of the equipment in titere_motion.model.equipment -> model configs (problem.model_props).

    barbell     mass, plate_radius as before, plus the bar itself: bar_mass (kg, the bar without plates),
                length, sleeve_length (m); grip_angle (deg, 0-90: an EZ bar's or a neutral-grip bar's
                hand sections turned this far from the bar's axis toward a neutral grip; needs
                params.grip.half_width and grip.type); rail {forward, tilt}: a guided bar (Smith machine),
                its rail crossing the floor ``forward`` of the world origin (toward -Y, signed, H or m)
                and leaning ``tilt`` deg from the vertical (+ the top forward)
    dumbbell    mass, head_radius, head_width as before, plus hold: handle (default, one palm) | end (both palms
                under its upper head: it hangs from them) | goblet (its upper head cupped in front of the
                chest). A contact with lock 'position' lets one held by its end hang plumb
    kettlebell  mass; hold: hang (default) | goblet | rack; ball_radius, window (m). A contact with lock
                'position' lets a hanging one swing free: it hangs plumb instead of turning with the hand
    fixed_bar   layout: single (default, one bar across the body) | parallel (one per hand, along the
                body); height, length, radius, spacing (m); forward (m, signed): its middle ahead of the
                world origin, and tilt (deg, the front ends raised, parallel bars), for the handles beside a
                machine's seat (without a lever or a carriage in the spec they are refused)
    cable       load (kg on the hand: the constant tension over g), anchor {height, forward, left} (H or
                m; forward and left signed, from the world origin; left 0 by default),
                attachment: bar (default) | handle | rope; mass, length (m, a bar) and grip_angle (a bar)
    plate       mass; radius, width (m): a weight plate, its rim in both hands (titere_motion.model.plate)
    band        rest_length (m), stiffness (N/m), anchor as a cable's or "feet", attachment: loop
                (default, the band in the hand) | handle | bar. Under the feet it runs from the hand to the
                foot of its side, which stands on it (a sole or a forefoot contact) from start to end of the
                rep. A loop in both hands, or any band from both hands to both feet, runs
                as two strands, one per hand, each of that rest length and stiffness

Whether one hand or both hold a prop follows from the spec's contacts. Every other field is refused:
the model would drop it silently. So is a field that this prop's attachment or layout does not use (NOT_USED)
and a missing one it cannot do without (NEEDS). ``problems`` says the same to ``validate``.
"""

from __future__ import annotations

from titere_motion.model import arm_supports, equipment, plate

LENGTH = {"m": 1.0}
BAR_FIELDS = ("bar_mass", "length", "sleeve_length", "grip_angle", "rail")
FIELDS = {
    "kettlebell": ("mass", "hold", "ball_radius", "window"),
    "fixed_bar": ("layout", "height", "length", "radius", "spacing", "forward", "tilt"),
    "cable": ("load", "anchor", "attachment", "mass", "length", "grip_angle"),
    "band": ("rest_length", "stiffness", "anchor", "attachment", "mass", "length", "grip_angle"),
    plate.KIND: plate.FIELDS,
}
# what a kind cannot be built without
NEEDS = {"kettlebell": ("mass",), plate.KIND: ("mass",), "cable": ("load", "anchor"), "band": ("rest_length", "stiffness", "anchor")}
# (kind, field that decides, its value) -> {field: why the model does not use it}
_BAR_ONLY = {"length": "only a bar has a length to set", "grip_angle": "only a bar has hand sections to turn"}
NOT_USED = {
    **{(kind, "attachment", att): _BAR_ONLY for kind, atts in equipment.ATTACHMENTS.items() for att in atts if att != "bar"},
    ("fixed_bar", "layout", "single"): {"spacing": "one bar has nothing to be spaced from; layout parallel has two",
                                        "tilt": "a bar across the body lies level; parallel ones may rise to the front"},
}


def hands_on(doc: dict, name: str) -> str:
    """'LR', 'L', 'R' or '': the palms the spec's contacts put on a prop."""
    sites = set()
    for c in doc.get("contacts", []):
        if c["on"].startswith("prop.") and c["on"].split(".")[1] == name:
            sites |= set(c["site"] if isinstance(c["site"], list) else [c["site"]])
    return "".join(s for s in ("L", "R") if f"palm_center.{s}" in sites)


FOOT_SITES = ("sole", "forefoot")


def loose_foot(doc: dict, side: str) -> str | None:
    """Where in the rep no contact keeps this foot down: a keypose, or a movement between two that no one
    contact spans (the foot steps). None when it stands all the way."""
    feet = [c for c in doc.get("contacts", []) if {f"{b}.{side}" for b in FOOT_SITES} &
            set(c["site"] if isinstance(c["site"], list) else [c["site"]])]

    def down(*kps) -> bool:
        return any(c.get("phase", "all") == "all" or
                   set(kps) <= set([c["phase"]] if isinstance(c["phase"], str) else c["phase"]) for c in feet)

    phases = doc.get("phases", [])
    before = [ph.get("hold", ph.get("to")) for ph in phases]
    for i, ph in enumerate(phases):
        if not down(before[i]):
            return f"in keypose {before[i]}"
        if "to" in ph and not down(before[i - 1], before[i]):
            return f"from {before[i - 1]} to {before[i]}"
    return None if feet else "at any time"


def config(doc: dict, name: str, p: dict, q, scale: dict, error) -> dict:
    """Model config of a prop of one of FIELDS' kinds. ``q(quantity, units, where)`` reads a quantity;
    ``error`` is the exception class to raise."""
    kind = p["kind"]
    where = f"props.{name}"
    extra = sorted(set(p) - {"kind"} - set(FIELDS[kind]))
    if extra:
        raise error(f"{where}: field(s) {', '.join(extra)} of a {kind} are not applied by the model "
                    f"(it takes {', '.join(FIELDS[kind])})")
    missing = [k for k in NEEDS.get(kind, ()) if k not in p]
    if missing:
        raise error(f"{where}: a {kind} needs its {' and its '.join(missing)}")
    cfg = {"kind": kind}
    for k in ("ball_radius", "window", "height", "length", "radius", "width", "spacing", "rest_length"):
        if k in p:
            cfg[f"{k}_m"] = q(p[k], LENGTH, f"{where}.{k}")
    for k, unit, key in (("tilt", "deg", "tilt_deg"), ("mass", "kg", "mass_kg"), ("load", "kg", "load_kg"), ("stiffness", "N/m", "stiffness_N_m")):
        if k in p:
            cfg[key] = q(p[k], {unit: 1.0}, f"{where}.{k}")
    for k in ("hold", "layout", "attachment"):
        if k in p:
            if not isinstance(p[k], str):
                raise error(f"{where}.{k}: expected a name, got {p[k]!r}")
            cfg[k] = p[k]
    if kind == "fixed_bar":
        layout = cfg.get("layout", "single")
        _refuse_unused(kind, "layout", layout, p, where, error)
        grip = doc.get("params", {}).get("grip")
        if layout == "parallel" and isinstance(grip, dict) and "half_width" in grip:
            raise error(f"params.grip.half_width: each hand holds its own bar of {where}, whose spacing says how far apart "
                        "they are; set spacing and drop it")
        return cfg
    hands = hands_on(doc, name)
    if not hands:
        raise error(f"{where}: no palm holds this {kind}; the solver places it in the hands")
    cfg["hands"] = hands
    if kind == "kettlebell" and any(c.get("lock") == "position" for c in doc["contacts"]
                                    if c["on"].startswith(f"prop.{name}.")):
        cfg["swings"] = True
    if kind in equipment.PULLED_KINDS:
        cfg.setdefault("attachment", equipment.ATTACHMENTS[kind][0] if hands == "LR" or kind == "band" else "handle")
        _refuse_unused(kind, "attachment", cfg["attachment"], p, where, error)
        cfg.update(_anchor(p.get("anchor"), f"{where}.anchor", kind, q, scale, error))
        for s in hands if cfg.get("anchor_at") == "feet" else ():
            when = loose_foot(doc, s)
            if when:
                raise error(f"{where}.anchor: feet: the foot of hand {s} holds the band down, and needs a contact of sole.{s} "
                            f"or forefoot.{s} through the whole rep; it has none {when}")
        if "grip_angle" in p:
            cfg.update(grip_angle(doc, p, where, q, scale, error))
    return cfg


def dumbbell_config(doc: dict, name: str, p: dict, error) -> dict:
    """The hold of a dumbbell in both hands: {} for the usual one-palm grip of its handle."""
    where = f"props.{name}"
    hold, both = p.get("hold", "handle"), hands_on(doc, name) == "LR"
    if hold not in equipment.DUMBBELL_HOLDS:
        raise error(f"{where}.hold: one of {', '.join(equipment.DUMBBELL_HOLDS)}, got {hold!r}")
    if both == (hold == "handle"):
        raise error(f"{where}: both palms hold this dumbbell; say how with hold, end or goblet" if both else
                    f"{where}.hold: {hold} takes both hands on the dumbbell")
    if not hands_on(doc, name):
        raise error(f"{where}: no palm holds this dumbbell; the solver places it in the hands")
    if not both:
        return {}
    mine = [c for c in doc["contacts"] if c["on"].startswith("prop.") and c["on"].split(".")[1] == name]
    for c in mine:
        if c["on"] != f"prop.{name}.head":
            raise error(f"{where}.hold: {hold} holds the dumbbell by its upper head: both palms on prop.{name}.head, not {c['on']}")
    if len({c.get("lock", "full") for c in mine}) > 1:
        raise error(f"{where}.hold: one dumbbell either hangs from both palms (lock position) or turns with them (lock full); "
                    "its two contacts have different locks")
    swings = any(c.get("lock") == "position" for c in mine)
    if swings and hold == "goblet":
        raise error(f"{where}.hold: a goblet hold cannot swing in the hands; its contacts are locked 'full'")
    return {"hold": hold, "hands": "LR", **({"swings": True} if swings else {})}


def _refuse_unused(kind: str, by: str, value: str, p: dict, where: str, error) -> None:
    for k, why in NOT_USED.get((kind, by, value), {}).items():
        if k in p:
            raise error(f"{where}.{k}: not applied to a {kind} with {by} {value}: {why}")


def problems(doc: dict) -> list:
    """Why the solver would refuse this equipment, without solving anything: the fields it reads (config,
    bar_config) and the geometry they give, for each profile. Other props are left to the compile."""
    from titere_motion.model.anthropometry import anthropometry, profile
    from titere_motion.model.mjcf import prop_geometry
    from titere_motion.quantities import for_profile
    from titere_motion.solver.problem import ProblemError, length_scale, model_props

    own = {n: p for n, p in (doc.get("props") or {}).items()
           if p.get("kind") in FIELDS or (p.get("kind") == "barbell" and set(BAR_FIELDS) & set(p))
           or (p.get("kind") == "dumbbell" and ("hold" in p or hands_on(doc, n) in ("", "LR")))
           or p.get("kind") == arm_supports.KIND}
    out = []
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


def bar_config(doc: dict, name: str, p: dict, q, scale: dict, error) -> dict:
    """The fields of a barbell that change the bar itself or guide it (BAR_FIELDS)."""
    where = f"props.{name}"
    cfg = {}
    if "bar_mass" in p:
        cfg["bar_mass_kg"] = q(p["bar_mass"], {"kg": 1.0}, f"{where}.bar_mass")
    for k in ("length", "sleeve_length"):
        if k in p:
            cfg[f"{k}_m"] = q(p[k], LENGTH, f"{where}.{k}")
    if "grip_angle" in p:
        cfg.update(grip_angle(doc, p, where, q, scale, error))
    if "rail" in p:
        r = p["rail"]
        if not isinstance(r, dict) or "forward" not in r or set(r) - {"forward", "tilt"}:
            raise error(f"{where}.rail: expected {{forward, tilt}} (tilt optional), got {r!r}")
        cfg["guide_y_m"] = -_length(r["forward"], f"{where}.rail.forward", q, scale)
        cfg["guide_tilt_deg"] = q(r["tilt"], {"deg": 1.0}, f"{where}.rail.tilt") if "tilt" in r else 0.0
        if not abs(cfg["guide_tilt_deg"]) <= 45.0:
            raise error(f"{where}.rail.tilt: at most 45 deg from the vertical, got {cfg['guide_tilt_deg']}")
    return cfg


def grip_angle(doc: dict, p: dict, where: str, q, scale: dict, error) -> dict:
    """Angled hand sections: the angle signed by the way the palms face (equipment.angled_grips) and the
    place of the hands, which the bar's bends must match."""
    a = q(p["grip_angle"], {"deg": 1.0}, f"{where}.grip_angle")
    if not 0.0 <= a <= 90.0:
        raise error(f"{where}.grip_angle: 0 (a straight bar) to 90 deg (neutral grips), got {a}")
    if a == 0.0:
        return {}
    grip = doc.get("params", {}).get("grip")
    grip = grip if isinstance(grip, dict) else {}
    kind = grip.get("type")
    if "half_width" not in grip or not (kind in ("pronated", "supinated") or (kind == "neutral" and a == 90.0)):
        raise error(f"{where}.grip_angle: declare params.grip.half_width (where the angled sections are) and grip.type, "
                    "pronated or supinated (which way they turn the hands; neutral only at 90 deg)")
    return {"grip_angle_deg": -a if kind == "supinated" else a,
            "grip_half_width_m": q(grip["half_width"], scale, "params.grip.half_width")}


def _length(x, where: str, q, scale: dict) -> float:
    return q(x, {"H": scale["H"], "m": 1.0}, where)


def _anchor(a, where: str, kind: str, q, scale: dict, error) -> dict:
    if a == "feet" and kind == "band":
        return {"anchor_at": "feet"}
    if not isinstance(a, dict) or not {"height", "forward"} <= set(a) or set(a) - {"height", "forward", "left"}:
        raise error(f"{where}: expected {{height, forward, left}} (left optional)"
                    f"{' or feet' if kind == 'band' else ''}, got {a!r}")
    height = _length(a["height"], f"{where}.height", q, scale)
    if not height > 0.0:
        raise error(f"{where}.height: the {'pulley' if kind == 'cable' else 'anchor'} is above the floor, got {height:g} m")
    return {"anchor_x_m": _length(a["left"], f"{where}.left", q, scale) if "left" in a else 0.0,
            "anchor_y_m": -_length(a["forward"], f"{where}.forward", q, scale),
            "anchor_z_m": height}
