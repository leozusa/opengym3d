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
"""

from __future__ import annotations

from titere_motion import grip
from titere_motion.model import bar_places

PALMS = ("palm_center.L", "palm_center.R")
WORDS = {"elbows": ("behind_trunk",), "arm_start": ("targets",)}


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
    for name, known in WORDS.items():
        v = params.get(name)
        if v is not None and not _descriptive(v) and v not in known:
            out.append(f"params.{name}: expected {' or '.join(known)}, got {v!r}")
    if params.get("bar_position") == "behind_body" and any(place_of([s for s, _ in h]) for h in bars.values()):
        out.append("params.bar_position: behind_body is a bar held by the hands alone; a contact rests it on the body")
    return out


def _descriptive(v) -> bool:
    return isinstance(v, dict) and v.get("descriptive") is True


def used(params: dict, contacts, props: dict) -> set:
    """Which of bar_position, elbows and arm_start the solver applies (the rest are reported as not used)."""
    bar = next((n for n, cfg in props.items() if cfg["kind"] == "barbell"), None)
    if bar is None:
        return set()
    sites = bar_places.bar_sites(contacts, bar)
    held = set(PALMS) <= set(sites)
    out = set()
    pos = params.get("bar_position")
    if isinstance(pos, str) and pos in bar_places.POSITIONS:
        place = bar_places.POSITIONS[pos]
        if place == place_of(sites) and (place is not None or held):
            out.add("bar_position")
    if held and params.get("elbows") in WORDS["elbows"]:
        out.add("elbows")
    if held and params.get("arm_start") in WORDS["arm_start"] and not grip.differ(params):
        out.add("arm_start")
    return out
