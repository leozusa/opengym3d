"""The spec fields of the supports of model.supports, as the model's prop configs.

    foot_hold      radius, length (m). Contacts on ``prop.<name>.roller``: instep, shin, shank_back or heel_back
    decline_bench  angle (deg the pad drops toward the head), pad_height (of its middle), pad_length, pad_width,
                   roller_radius (m). Contacts on ``.pad`` as on any bench, knee_back on ``.knees``, shin or instep on ``.feet``
    ball           diameter, forward, lateral (m: where it stands, ahead of the origin and toward the left). Any site on ``.shell``
    straps         height (m, where they are tied), forward (m, of that point), spacing (m, between the two), length (m; the
                   first keypose sets it when the spec does not). palm_center on ``.handles``, instep or heel_back on ``.loops``

A roller is there when a contact is on it, both sides alike; the first keypose that uses it sets its place
(solver.support_rows). One that holds the legs down does so for the whole rep; the thighs may come off the knee roller. Its contacts are locked ``position`` (the limb stays where it is under it and may turn) or
``none`` (it may slide): nothing flat rests on a roller.
"""

from __future__ import annotations

import math

from titere_motion.model import supports

LENGTHS = {"foot_hold": ("radius", "length"), "decline_bench": ("pad_height", "pad_length", "pad_width", "roller_radius"),
           "straps": ("height", "spacing", "length"), "ball": ("diameter",)}
SITES = {("foot_hold", "roller"): ("instep", "shin", "shank_back", "heel_back"), ("decline_bench", "knees"): ("knee_back",),
         ("decline_bench", "feet"): ("shin", "instep"), ("straps", "handles"): ("palm_center",),
         ("straps", "loops"): ("instep", "heel_back")}


def _sites(c) -> list:
    return list(c["site"]) if isinstance(c["site"], list) else [c["site"]]


def _on(doc: dict, name: str) -> dict:
    """part -> [(site, contact)] of the contacts on a prop."""
    out: dict = {}
    for c in doc.get("contacts", []):
        bits = c["on"].split(".", 2)
        if bits[0] == "prop" and len(bits) > 1 and bits[1] == name:
            out.setdefault(bits[2] if len(bits) > 2 else None, []).extend((s, c) for s in _sites(c))
    return out


def problems(doc: dict) -> list:
    """Why the supports of a spec cannot be built or used as it asks."""
    out = []
    for name, p in sorted((doc.get("props") or {}).items()):
        kind = p.get("kind")
        if kind not in supports.KINDS:
            continue
        where = f"props.{name}"
        known = LENGTHS[kind] + {"decline_bench": ("angle",), "straps": ("forward",), "ball": ("forward", "lateral")}.get(kind, ())
        extra = sorted(set(p) - {"kind"} - set(known))
        if extra:
            out.append(f"{where}: field(s) {', '.join(extra)} of a {kind} are not applied by the solver (it takes {', '.join(known)})")
        on, parts = _on(doc, name), supports.ROUND_PARTS[kind]
        if kind == "straps":
            out += _strap_problems(where, kind, on)
            continue
        if kind == "ball":
            out += _ball_problems(where, on)
            continue
        for part, held in sorted(on.items(), key=str):
            if kind == "decline_bench" and part == "pad":
                continue
            if part not in parts:
                out.append(f"{where}: a {kind} has no part {part!r} (parts: {', '.join(parts + (('pad',) if kind == 'decline_bench' else ()))})")
                continue
            for site, c in held:
                base = site.split(".")[0]
                if base not in SITES[(kind, part)]:
                    out.append(f"contact {site} on {c['on']}: takes {', '.join(SITES[(kind, part)])}")
                if c.get("lock", "full") == "full":
                    out.append(f"contact {site} on {c['on']}: a roller is round: lock 'position' (the limb stays where it is "
                               "under it) or 'none' (it may slide)")
                if c.get("phase", "all") != "all" and (kind, part) in supports.HOLDS:
                    out.append(f"contact {site} on {c['on']}: what holds the legs down holds them the whole rep: phase all")
                if "at" in c:
                    out.append(f"contact {site} on {c['on']}: the roller goes where the first keypose puts the legs; drop at")
            sites = sorted(s for s, _ in held)
            if len(sites) != 2 or {s[-2:] for s in sites} != {".L", ".R"} or sites[0][:-2] != sites[1][:-2]:
                out.append(f"{where}.{part}: one roller lies across both legs: the same site of each, got {', '.join(sites)}")
        if kind == "decline_bench" and "feet" not in on:
            out.append(f"{where}: nothing holds the lifter on a pad that drops toward the head: lay the shins or the insteps "
                       f"under its roller, a contact on prop.{name}.feet")
        if kind == "foot_hold" and not on:
            out.append(f"{where}: a foot_hold with no contact on prop.{name}.roller holds nothing")
    return out


def _degrees(q) -> list:
    """The values (deg) a quantity takes, in any profile."""
    if not isinstance(q, dict):
        return [float(q)] if isinstance(q, (int, float)) else []
    return [float(x) for x in (*q.get("by_profile", {}).values(), *([q["v"]] if "v" in q else []))]


def _drops(p: dict, part: str) -> list:
    """How far (deg) a pad of a prop that tilts drops toward the back, where the head of a lifter on their back is, in
    any profile; turned about the vertical (``turn``) it drops that way as much less, or the other way."""
    from titere_motion.model import machines
    if p.get("kind") == "pad":
        turns = _degrees(p.get("tilt", 0.0))
    elif p.get("kind") == "carriage":
        base = machines.table()["carriage"]["pads"].get(part, {}).get("to_rail_deg", 0.0)
        own = _degrees(((p.get("pads") or {}).get(part) or {}).get("to_rail", base))
        turns = [r - 180.0 - a for r in _degrees((p.get("rail") or {}).get("tilt", 90.0)) for a in own]
    else:
        return []
    way = [math.cos(math.radians(x)) for x in _degrees(p.get("turn", 0.0))]
    return [math.degrees(math.asin(math.sin(math.radians(x)) * w)) for x in turns for w in way]


def lean_problems(doc: dict) -> list:
    """A lifter laid head down on a pad of any machine with the legs in the air: what a decline bench refuses by its kind."""
    from titere_motion import skeleton
    sites = [(s, c["on"]) for c in doc.get("contacts", []) for s in _sites(c)]
    if any(s in skeleton.SITES and skeleton.SITES[s].segment.split(".")[0] in supports.LEGS for s, _ in sites):
        return []
    out = []
    for site, on in sites:
        _, name, part = (on.split(".", 2) + ["", ""])[:3]
        p = (doc.get("props") or {}).get(name) or {}
        way = 1.0 if site in supports.BACK else -1.0 if site in supports.FRONT else 0.0
        drop = max((way * x for x in _drops(p, part)), default=0.0)
        if drop >= supports.LEAN_DEG and not any(m.startswith(f"props.{name}:") for m in out):
            out.append(f"props.{name}: {site} lies on a surface that drops {drop:g} deg toward the head and no contact holds a leg: "
                       "hold the shins or the insteps under a roller (foot_hold, or a decline_bench)")
    return out


def _ball_problems(where: str, on: dict) -> list:
    out = [] if on else [f"{where}: a ball with no contact on its .shell carries nothing"]
    for part, held in sorted(on.items(), key=str):
        if part != "shell":
            out.append(f"{where}: a ball has no part {part!r} (part: shell)")
        for site, c in held:
            if c.get("lock", "full") == "full":
                out.append(f"contact {site} on {c['on']}: nothing lies flat on a ball: lock 'position' (the place stays, the "
                           "body rolls over it) or 'none' (it may slide)")
            if c.get("orient") or "turn_out" in c.get("at", {}):
                out.append(f"contact {site} on {c['on']}: on a ball only at.forward and at.lateral place a contact")
    return out


def _strap_problems(where: str, kind: str, on: dict) -> list:
    out = []
    sides = [s[-1] for held in on.values() for s, _ in held]
    if not sides or len(set(sides)) != len(sides):
        out.append(f"{where}: one strap per side, each held by one hand or one foot")
    for part, held in sorted(on.items(), key=str):
        if part not in supports.STRAP_ENDS:
            out.append(f"{where}: straps have no part {part!r} (parts: {', '.join(supports.STRAP_ENDS)})")
            continue
        for site, c in held:
            if site.split(".")[0] not in SITES[(kind, part)]:
                out.append(f"contact {site} on {c['on']}: takes {', '.join(SITES[(kind, part)])}")
            if c.get("lock", "full") != "position":
                out.append(f"contact {site} on {c['on']}: the end of a strap swings and turns: lock 'position' (held at the strap's length)")
            if c.get("phase", "all") != "all":
                out.append(f"contact {site} on {c['on']}: a strap is held the whole rep: phase all")
            if "at" in c or c.get("orient"):
                out.append(f"contact {site} on {c['on']}: a strap's end goes where the strap lets it; drop {'at' if 'at' in c else 'orient'}")
    return out


def config(doc: dict, name: str, p: dict, q, scale: dict, error) -> dict:
    """Model config of one of these props; ``q`` and ``error`` as equipment_props.config."""
    mine = [m for m in problems({"props": {name: p}, "contacts": doc.get("contacts", [])})]
    if mine:
        raise error("; ".join(mine))
    kind = p["kind"]
    cfg = {"kind": kind, **{f"{k}_m": q(p[k], {"m": 1.0}, f"props.{name}.{k}") for k in LENGTHS[kind] if k in p}}
    if "angle" in p:
        cfg["angle_deg"] = q(p["angle"], {"deg": 1.0}, f"props.{name}.angle")
    if kind == "decline_bench":
        cfg["rollers"] = "+".join(part for part in supports.ROUND_PARTS[kind] if part in _on(doc, name))
    return cfg
