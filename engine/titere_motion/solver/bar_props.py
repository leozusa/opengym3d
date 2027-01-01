"""What a spec says about where its barbell is and how the arms meet it (problem.build, semantic.check).

    contacts          a bar borne by the body: one of model.bar_places.names() on prop.<bar>.shaft, lock full,
                      through the whole rep. On the back it needs both palms on the bar as well; on the front
                      of the shoulders, on the hips and in the crooks of the elbows the hands may be off it (the
                      palms never hold a bar the elbows carry)
    params.bar_position   the same in words, checked against the contacts: high_bar, low_bar, front_rack, zercher,
                      hip_crease; behind_body: no place, the hands hold the bar behind the legs.
                      ``low_bar`` moves the contact of a back squat from upper_back to rear_shoulders, so
                      a spec over a high-bar template says only that
    params.elbows     behind_trunk: the elbows are drawn back past the trunk (a drag curl). It lets the arm
                      extend straight back (table bar_places arm_behind); behind_body implies it
    params.arm_start  targets: the arms start each keypose from a fit to its own arm targets with the bar in
                      the hands, instead of from the posture's preset (solver.bar_seeds). Always so where
                      a posture has no preset that reaches the bar
    params.stance     sumo: the feet wide and turned out, the knees out over the toes. A pull starts from a pose
                      with the hips open (solver.bar_body_seeds), and the knees' angle seen from the front is
                      not taken for a varus (table bar_places sumo)
    params.grip.oblique   deg, at most OBLIQUE_MAX_DEG: how far from square across the palms a straight bar may lie.
                      Without it the bar lies exactly along the knuckles, and an underhand bar brought to the
                      chest asks for more supination than a forearm has: a lifter lets it lie across the palm
"""

from __future__ import annotations

from titere_motion import grip, tables
from titere_motion.model import arm_supports, bar_places

OBLIQUE_MAX_DEG = 25.0          # the contact gate allows 30 (grip_axis_angle_max_deg)
PALMS = ("palm_center.L", "palm_center.R")
WORDS = {"elbows": ("behind_trunk",), "arm_start": ("targets",), "stance": ("sumo",)}


def low_bar(params: dict, site: str, on_barbell: bool) -> str:
    """The site a contact is on once params.bar_position is read (see the module docstring)."""
    if on_barbell and site == bar_places.UPPER_BACK and params.get("bar_position") == "low_bar":
        return "rear_shoulders"
    return site


def _barbells(doc: dict) -> set:
    return {n for n, p in (doc.get("props") or {}).items() if (p or {}).get("kind") == "barbell"}


def on_bar(doc: dict) -> dict:
    """prop -> [(site, contact)] of the contacts on each barbell."""
    out = {n: [] for n in _barbells(doc)}
    for c in doc.get("contacts", []):
        parts = c["on"].split(".")
        if parts[0] == "prop" and parts[1] in out:
            for s in c["site"] if isinstance(c["site"], list) else [c["site"]]:
                out[parts[1]].append((low_bar(doc.get("params", {}), s, True), c))
    return out


def place_of(sites) -> str | None:
    """The base name of the place that bears a bar with contacts on ``sites``."""
    return next((bar_places.base(s) for s in sites if s in bar_places.names()), None)


def problems(doc: dict) -> list:
    """Why the solver would refuse where this spec puts its bar and its arms."""
    params = doc.get("params") or {}
    out = []
    bars = on_bar(doc)
    for bar, held in sorted(bars.items()):
        sites = [s for s, _ in held]
        place = place_of(sites)
        if place is None:
            continue
        where = f"props.{bar}"
        palms = [s for s in PALMS if s in sites]
        if len({bar_places.base(s) for s in sites if s in bar_places.names()}) > 1:
            out.append(f"{where}: a bar rests on one place; the contacts name {', '.join(sorted(set(sites) - set(PALMS)))}")
        if len(palms) == 1:
            out.append(f"{where}: a bar borne on {place} is held by both palms or by none, not by {palms[0]} alone")
        if not palms and place not in bar_places.FREE_OF_HANDS:
            out.append(f"{where}: a bar on {place} needs both palms on it: nothing else keeps it there")
        if place == "elbow_crook":
            if set(sites) & set(PALMS):
                out.append(f"{where}: a bar in the crooks of the elbows is out of the reach of the hands")
            if not {"elbow_crook.L", "elbow_crook.R"} <= set(sites):
                out.append(f"{where}: a bar in the crooks of the elbows needs both (elbow_crook.L, elbow_crook.R)")
        if place != bar_places.UPPER_BACK:
            for s, c in held:
                if c.get("lock", "full") != "full" or c.get("phase", "all") != "all":
                    out.append(f"contact {s} on {c['on']}: a bar borne on {place} keeps every contact through the whole rep "
                               "(phase all, lock full)")
        if not palms and "grip_angle" in doc["props"][bar]:
            out.append(f"{where}.grip_angle: no hand holds this bar; an angled bar is placed by the hands")
    g = params.get("grip")
    if isinstance(g, dict) and "oblique" in g and not _descriptive(g["oblique"]):
        v = g["oblique"]
        if not (isinstance(v, dict) and v.get("unit") == "deg" and 0.0 < v.get("v", 0.0) <= OBLIQUE_MAX_DEG):
            out.append(f"params.grip.oblique: expected an angle over 0 and at most {OBLIQUE_MAX_DEG:g} deg, got {v!r}")
        elif not any(set(PALMS) <= {s for s, _ in h} and "grip_angle" not in doc["props"][b] for b, h in bars.items()):
            out.append("params.grip.oblique: it turns a straight bar across both palms; none is held here")
    if isinstance(g, dict) and grip.differ(params) and (
            bar_places.arms_behind(params) or (params.get("bar_path") or {}).get("kind") == "around_head"
            or any(place_of([s for s, _ in h]) not in (None, bar_places.UPPER_BACK) for h in bars.values())):
        out.append("params.grip.type: a different grip in each hand is solved only for a bar that hangs in front of the "
                   "body: behind it, on the body or round the head the turned arm runs past the shoulder's limits")
    for name, known in WORDS.items():
        v = params.get(name)
        if v is not None and not _descriptive(v) and v not in known:
            out.append(f"params.{name}: expected {' or '.join(known)}, got {v!r}")
    for name, postures in (("bar_position", ("standing",)), ("elbows", ("standing", "seated"))):
        lying = params.get("posture", "standing") not in postures
        if lying and params.get(name) == bar_places.DECLARED[name] and not own_start(params):
            out.append(f"params.{name}: {params[name]} is for a body {' or '.join(postures)}, not {params['posture']}")
    if bar_places.sumo(params):
        out += _narrow(params)
    if params.get("bar_position") == "behind_body" and any(place_of([s for s, _ in h]) for h in bars.values()):
        out.append("params.bar_position: behind_body is a bar held by the hands alone; a contact rests it on the body")
    return out


def own_start(params: dict) -> bool:
    """The posture starts from its own table entry (solver.poses): none of these words moves it."""
    return "start" in (tables.load("postures")["postures"].get(params.get("posture")) or {})


def _narrow(params: dict) -> list:
    """Why these feet are not a sumo stance (table bar_places sumo). A width in another unit than hip_width is
    judged on the frames (gates.declared)."""
    t, out = bar_places.sumo_table(), []
    for name, unit, least in (("stance_width", "hip_width", t["stance_min_hip_widths"]), ("toe_out", "deg", t["toe_out_min_deg"])):
        q = params.get(name)
        values = [None] if not isinstance(q, dict) else [e["v"] for e in (q.get("by_profile") or {}).values() if isinstance(e, dict)] or \
            list((q.get("by_profile") or {}).values()) or [q.get("v")]
        if q is None or _descriptive(q):
            out.append(f"params.stance: sumo needs params.{name} of at least {least:g} {unit}")
        elif q.get("unit", unit) == unit and min(values) < least:
            out.append(f"params.stance: sumo needs params.{name} of at least {least:g} {unit}, got {min(values):g}")
    return out


def _descriptive(v) -> bool:
    return isinstance(v, dict) and v.get("descriptive") is True


def held_free(contacts, props: dict) -> bool:
    """Both palms hold a straight barbell that rests on no part of the body."""
    bar = next((n for n, cfg in props.items() if cfg["kind"] == "barbell"), None)
    sites = [] if bar is None else bar_places.bar_sites(contacts, bar)
    return set(PALMS) <= set(sites) and place_of(sites) is None


def used(params: dict, contacts, props: dict) -> set:
    """Which of bar_position, elbows, stance and arm_start the solver applies (the rest are reported as not used).
    None of them moves a posture with a start of its own."""
    bar = next((n for n, cfg in props.items() if cfg["kind"] == "barbell"), None)
    if bar is None:
        return set()
    sites = bar_places.bar_sites(contacts, bar)
    # a bar that rests on the body keeps the arms where they reach it, arms at rest lie where their support is
    held = set(PALMS) <= set(sites) and place_of(sites) is None and not own_start(params) and \
        not any(arm_supports.rests(c) for c in contacts)
    out = set()
    pos = params.get("bar_position")
    if isinstance(pos, str) and pos in bar_places.POSITIONS:
        place = bar_places.POSITIONS[pos]
        if place is not None and place == place_of(sites) or place is None and held:
            out.add("bar_position")
    if held and params.get("elbows") in WORDS["elbows"]:
        out.add("elbows")
    if held and params.get("arm_start") in WORDS["arm_start"] and not grip.differ(params):
        out.add("arm_start")
    if held and params.get("stance") in WORDS["stance"] and {"sole.L", "sole.R"} <= {c.site for c in contacts}:
        out.add("stance")
    return out
