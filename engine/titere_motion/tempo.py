"""The controlled didactic tempo the project owner set on 2026-12-08: an eccentric phase of
about 2 s, a short pause, a concentric phase of about 1-1.5 s.

A 'to' phase with ease ``eccentric_ctl`` is eccentric, one with ``concentric_drive`` concentric;
a pause is the hold between an eccentric and the following concentric phase (or the reverse, for
reps that start with the concentric phase). ``tempo_problems`` lists what breaks the tempo; specs
are checked against it (the designed-to-fail specs are built to break it and are not).

A static hold (a plank, a stretch) has no eccentric and no concentric phase: its rep is one keypose
held for HELD_S seconds, entered and left slowly. A spec is one when no phase is eccentric or
concentric; then every movement is judged as an entry or an exit instead.
"""

from __future__ import annotations

ECCENTRIC_S = (1.8, 2.2)        # about 2 s
CONCENTRIC_S = (1.0, 1.5)       # about 1-1.5 s
PAUSE_S = (0.1, 0.6)            # a short pause between the two
HELD_S = (3.0, 60.0)            # the held keypose of a static hold
ENTRY_S = (1.5, 4.0)            # each movement into and out of it


def phase_seconds(doc: dict) -> dict:
    """Seconds of the eccentric and concentric phases and of the pauses between them."""
    rep = float(doc["params"]["rep_duration"]["v"])
    phases = doc["phases"]
    out = {"eccentric": [], "concentric": [], "pause": []}
    kinds = []
    for ph in phases:
        ease = ph.get("ease")
        kinds.append("eccentric" if ease == "eccentric_ctl" else "concentric" if ease == "concentric_drive"
                     else "hold" if "hold" in ph else "other")
    for k, ph in enumerate(phases):
        sec = float(ph["dur"]) * rep
        if kinds[k] in ("eccentric", "concentric"):
            if k and kinds[k - 1] == kinds[k]:      # a movement split by an added point is one movement
                out[kinds[k]][-1] += sec
            else:
                out[kinds[k]].append(sec)
        elif kinds[k] == "hold" and 0 < k < len(phases) - 1 and \
                {kinds[k - 1], kinds[k + 1]} == {"eccentric", "concentric"}:
            out["pause"].append(sec)
    return out


def is_static_hold(doc: dict) -> bool:
    """Whether a rep holds one position: no eccentric and no concentric phase, and a hold of at least
    the shortest static one."""
    rep = float(doc["params"]["rep_duration"]["v"])
    return not any(ph.get("ease") in ("eccentric_ctl", "concentric_drive") for ph in doc["phases"]) and \
        any("hold" in ph and float(ph["dur"]) * rep >= HELD_S[0] - 1e-6 for ph in doc["phases"])


def _static_problems(doc: dict) -> list[str]:
    rep = float(doc["params"]["rep_duration"]["v"])
    out = []
    held = [ph for ph in doc["phases"] if "hold" in ph and float(ph["dur"]) * rep >= HELD_S[0] - 1e-6]
    if len({ph["hold"] for ph in held}) > 1:
        out.append("a static hold holds one keypose")
    for ph in held:
        v = float(ph["dur"]) * rep
        if v > HELD_S[1] + 1e-6:
            out.append(f"hold lasts {v:.2f} s, outside [{HELD_S[0]}, {HELD_S[1]}] s")
    for ph in doc["phases"]:
        v = float(ph["dur"]) * rep
        if "to" in ph and not ENTRY_S[0] - 1e-6 <= v <= ENTRY_S[1] + 1e-6:
            out.append(f"entry or exit to {ph['to']} lasts {v:.2f} s, outside [{ENTRY_S[0]}, {ENTRY_S[1]}] s")
    return out


def tempo_problems(doc: dict) -> list[str]:
    if is_static_hold(doc):
        return _static_problems(doc)
    s = phase_seconds(doc)
    out = []
    for kind, (lo, hi) in (("eccentric", ECCENTRIC_S), ("concentric", CONCENTRIC_S), ("pause", PAUSE_S)):
        if not s[kind]:
            out.append(f"no {kind} phase")
        for v in s[kind]:
            if not lo <= v <= hi:
                out.append(f"{kind} phase lasts {v:.2f} s, outside [{lo}, {hi}] s")
    return out
