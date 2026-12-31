"""How each hand grips: two independent parts of a spec's ``params.grip``.

``type`` says which way the palm faces, and it is motion (the solver turns the forearm, and what the
forearm cannot give the shoulder does): ``pronated``, ``supinated`` or ``neutral`` for both hands,
``mixed`` (the left hand pronated, the right one supinated: table couplings) or one of them per hand,
``{"L": "supinated", "R": "pronated"}``.

``style`` says how the hand closes, and it is only drawn: it changes no joint, mass, contact or gate, and
the motion solved is the same with any of them. One for both hands or ``{"L": ..., "R": ...}``:

    full       fingers around the bar, the thumb round it from the other side, over the fingers (default)
    hook       the thumb along the bar, held under the index and middle fingers
    thumbless  the thumb on the same side as the fingers
    straps     a full hand and a strap round the wrist and the bar
    open       the hand flat, fingers straight, whatever it touches
    relaxed    the fingers half bent, whatever it touches

The first four need something to close on; a hand that holds nothing is drawn relaxed, except with
``full`` written in the spec, which closes it into a fist.
"""

from __future__ import annotations

from titere_motion import tables

SIDES = ("L", "R")
TYPES = ("pronated", "supinated", "neutral")
CLOSED = ("full", "hook", "thumbless", "straps")
STYLES = CLOSED + ("open", "relaxed")
# the joints of an arm that a hand turned the other way takes with it: with a different grip type in each
# hand the two arms are not mirror images from the shoulder joint down. The shoulder blades, the spine,
# the pelvis and the legs still are
ARM_DOFS = ("gh_plane_of_elevation", "gh_elevation", "gh_axial_rot", "elbow_flex", "forearm_pro", "wrist_flex", "wrist_dev")


def _grip(params: dict | None) -> dict:
    g = (params or {}).get("grip")
    return g if isinstance(g, dict) else {}


def types(params: dict | None) -> dict:
    """side -> grip type of each hand, None where the spec does not say."""
    t = _grip(params).get("type")
    if t == "mixed":
        t = tables.load("couplings")["couplings"]["pronation_by_grip"]["grips"]["mixed"]
    return {s: t.get(s) if isinstance(t, dict) else t for s in SIDES}


def differ(params: dict | None) -> bool:
    """The two palms face different ways."""
    t = types(params)
    return t["L"] != t["R"]


def styles(params: dict | None) -> dict:
    """side -> how the spec draws each hand; a hand it does not name is absent, and without the field all are."""
    st = _grip(params).get("style")
    both = {s: st.get(s) if isinstance(st, dict) else st for s in SIDES}
    return {s: v for s, v in both.items() if v is not None}


def problems(params: dict | None) -> list:
    """What is wrong with the declared type and style (empty when nothing is)."""
    out = []
    g = _grip(params)
    for key, known in (("type", TYPES + ("mixed",)), ("style", STYLES)):
        v = g.get(key)
        if v is None or (isinstance(v, dict) and v.get("descriptive") is True):
            continue
        if isinstance(v, dict) and (not v or set(v) - set(SIDES) or (key == "type" and set(v) != set(SIDES))):
            out.append(f"params.grip.{key}: expected one name, or {{L, R}}, got {v!r}")
            continue
        for s, name in v.items() if isinstance(v, dict) else ((None, v),):
            allowed = tuple(k for k in known if s is None or k != "mixed")
            if name not in allowed:
                out.append(f"params.grip.{key}{'.' + s if s else ''}: {name!r} is not one of {', '.join(allowed)}")
    return out


def carried(params: dict | None) -> dict | None:
    """The part of the grip a compiled motion carries: the types when the two hands differ (the symmetry gate
    then compares everything but the arms), the styles when the spec declares any. None: nothing, as ever."""
    out = {}
    if differ(params):
        out["type"] = types(params)
    if styles(params):
        out["style"] = styles(params)
    return out or None
