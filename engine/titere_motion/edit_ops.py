"""Structural edits of a motion timeline expressed as overlay ops.

Every helper takes the resolved spec (a dict), never changes it, and returns partial ops
({"op", "path", "value"}) that the caller completes with base_rev, source, author, ts and cid.
Times are seconds inside the rep (0 .. params.rep_duration); phase durations are stored as
fractions of the rep, as in the spec.

* ``insert_keypose``: a new edit point strictly inside a 'to' phase splits it in two.
* ``remove_keypose``: merges the phases that reach and hold the keypose into the next 'to'
  phase and drops the keypose with its targets (a 'set' of null on /keyposes/<name>).
* ``retime``: moves the boundary between two neighbouring phases.
* ``dependent_cids``: later corrections that a revert would orphan.
"""

import copy
import re

from titere_motion import pointer, semantic, tempo
from titere_motion.errors import OverlayError

MIN_PHASE_S = semantic.MIN_PHASE_S
SUM_TOL_S = 0.001
_EPS = 1e-9
_IDENT = re.compile(r"^[a-z][a-z0-9_]*$")


def _rep(doc: dict) -> float:
    return float(doc["params"]["rep_duration"]["v"])


def _key(phase: dict) -> str:
    return phase.get("hold", phase.get("to"))


def _bounds(doc: dict) -> list[tuple[float, float]]:
    rep, t, out = _rep(doc), 0.0, []
    for p in doc["phases"]:
        out.append((t, t + p["dur"] * rep))
        t += p["dur"] * rep
    return out


def _seconds_total_ok(doc: dict, phases: list[dict]):
    total = sum(p["dur"] for p in phases) * _rep(doc)
    if abs(total - _rep(doc)) > SUM_TOL_S:
        raise OverlayError(f"phase durations add up to {total:.3f} s, the rep lasts {_rep(doc):g} s")


def _scalar(target):
    if isinstance(target, bool):
        return None
    if isinstance(target, (int, float)):
        return float(target)
    if isinstance(target, dict) and isinstance(target.get("v"), (int, float)) and not isinstance(target["v"], bool):
        return float(target["v"])
    return None


def _blend(doc: dict, before: str, after: str, u: float) -> dict:
    """Targets for a keypose between two others: the scalar targets both define, blended by u."""
    a, b = doc["keyposes"][before]["targets"], doc["keyposes"][after]["targets"]
    out = {}
    for name in b:
        va, vb = _scalar(a.get(name)), _scalar(b[name])
        if va is None or vb is None:
            continue
        entry = {"v": round(va + (vb - va) * u, 4)}
        for extra in ("w", "unit"):
            src = b[name] if isinstance(b[name], dict) else {}
            if extra in src:
                entry[extra] = src[extra]
        out[name] = entry
    if not out:                       # nothing blendable: start from the previous pose
        out = copy.deepcopy(a)
    return out


def insert_keypose(spec: dict, frame_t: float, name: str) -> list[dict]:
    if not isinstance(name, str) or not _IDENT.match(name):
        raise OverlayError(f"keypose name {name!r} must be lower-case letters, digits and underscores")
    if name in spec["keyposes"]:
        raise OverlayError(f"keypose {name!r} already exists")
    rep = _rep(spec)
    if not 0 < frame_t < rep:
        raise OverlayError(f"time {frame_t:g} s is outside the rep (0 to {rep:g} s)")
    phases = spec["phases"]
    for i, (lo, hi) in enumerate(_bounds(spec)):
        if lo - _EPS <= frame_t <= hi + _EPS:
            break
    else:
        raise OverlayError(f"time {frame_t:g} s is not inside the rep")
    ph = phases[i]
    if "to" not in ph:
        raise OverlayError(f"{frame_t:g} s falls in a hold of {ph['hold']!r}: pick a frame inside a movement phase")
    if abs(frame_t - lo) <= _EPS or abs(frame_t - hi) <= _EPS:
        raise OverlayError(f"{frame_t:g} s is the frame of a keypose: pick a frame inside the movement phase")
    if frame_t - lo < MIN_PHASE_S - _EPS or hi - frame_t < MIN_PHASE_S - _EPS:
        raise OverlayError(f"each part of the split phase must last at least {MIN_PHASE_S:g} s")
    first = round((frame_t - lo) / rep, 9)
    second = round(ph["dur"] - first, 9)
    ease = {"ease": ph["ease"]} if "ease" in ph else {}
    before = _key(phases[i - 1]) if i > 0 else None
    if before is None:
        raise OverlayError("cannot insert before the first keypose")
    u = (frame_t - lo) / (hi - lo)
    new_phases = copy.deepcopy(phases[:i]) + [
        {"to": name, "dur": first, **ease}, {"to": ph["to"], "dur": second, **ease}] + copy.deepcopy(phases[i + 1:])
    return [
        {"op": "set", "path": "/keyposes/" + pointer.escape(name),
         "value": {"targets": _blend(spec, before, ph["to"], u)}},
        {"op": "set", "path": "/phases", "value": new_phases},
    ]


def remove_keypose(spec: dict, name: str, confirm: bool, provenance: dict | None = None) -> list[dict]:
    """provenance (optional): the resolved spec's provenance map; a keypose written by the overlay
    (an edit point the user added) needs no confirmation, one that comes from the spec does."""
    if name not in spec["keyposes"]:
        raise OverlayError(f"unknown keypose {name!r}")
    phases = spec["phases"]
    if _key(phases[0]) == name or _key(phases[-1]) == name:
        raise OverlayError(f"{name!r} is the first or last pose of the rep and cannot be removed")
    for i, c in enumerate(spec.get("contacts", []), start=1):
        ph = c.get("phase", "all")
        if ph != "all" and name in (ph if isinstance(ph, list) else [ph]):
            raise OverlayError(f"contact {i} is bound to keypose {name!r}; change the contact first")
    added = provenance is not None and \
        provenance.get("/keyposes/" + pointer.escape(name), {}).get("layer") == "overlay"
    if not added and not confirm:
        raise OverlayError(f"{name!r} is part of the exercise spec: removing it needs confirm")
    out, carry = [], 0.0
    for k, ph in enumerate(phases):
        if _key(ph) == name:
            carry += ph["dur"]
            continue
        if carry:
            if "to" not in ph:
                raise OverlayError(f"cannot remove {name!r}: it is followed by a hold")
            ph = {**ph, "dur": round(ph["dur"] + carry, 9)}
            carry = 0.0
        out.append(copy.deepcopy(ph))
    if carry:
        raise OverlayError(f"{name!r} is the first or last pose of the rep and cannot be removed")
    _seconds_total_ok(spec, out)
    return [
        {"op": "set", "path": "/phases", "value": out},
        {"op": "set", "path": "/keyposes/" + pointer.escape(name), "value": None},
    ]


def retime(spec: dict, boundary_index: int, new_t: float) -> list[dict]:
    """Move the boundary between phases[i] and phases[i+1] to new_t seconds; the total is kept."""
    phases = spec["phases"]
    if not isinstance(boundary_index, int) or not 0 <= boundary_index < len(phases) - 1:
        raise OverlayError(f"no boundary {boundary_index}: the rep has {len(phases) - 1} boundaries")
    rep = _rep(spec)
    lo = _bounds(spec)[boundary_index][0]
    hi = _bounds(spec)[boundary_index + 1][1]
    if new_t - lo < MIN_PHASE_S - _EPS or hi - new_t < MIN_PHASE_S - _EPS:
        raise OverlayError(f"each neighbouring phase must last at least {MIN_PHASE_S:g} s")
    left = round((new_t - lo) / rep, 9)
    out = copy.deepcopy(phases)
    out[boundary_index]["dur"] = left
    out[boundary_index + 1]["dur"] = round(phases[boundary_index]["dur"] + phases[boundary_index + 1]["dur"] - left, 9)
    _seconds_total_ok(spec, out)
    return [{"op": "set", "path": "/phases", "value": out}]


def apply_to_doc(spec: dict, ops: list[dict]) -> dict:
    """Copy of spec with the partial ops of these helpers applied (for checks and previews)."""
    doc = copy.deepcopy(spec)
    for o in ops:
        toks = pointer.split(o["path"])
        if toks == ["phases"]:
            doc["phases"] = copy.deepcopy(o["value"])
        elif len(toks) == 2 and toks[0] == "keyposes":
            if o["value"] is None:
                doc["keyposes"].pop(toks[1], None)
            else:
                doc["keyposes"][toks[1]] = copy.deepcopy(o["value"])
    return doc


def check_ops(spec: dict, ops: list[dict], family=None) -> semantic.Report:
    """Semantic report of the spec with these ops applied, plus tempo warnings."""
    rep = semantic.check(apply_to_doc(spec, ops), family)
    return rep


def tempo_warnings(spec: dict, ops: list[dict]) -> list[str]:
    """What the edit breaks in the didactic tempo, beyond what the spec already broke."""
    before = set(tempo.tempo_problems(spec))
    return [m for m in tempo.tempo_problems(apply_to_doc(spec, ops)) if m not in before]


def dependent_cids(overlay_ops, cids: list[str]) -> list[str]:
    """cids of later corrections that reverting `cids` would orphan.

    Keypose names whose existence the reverted ops change (a set on /keyposes/<name>, adding or
    removing it) are collected; every other effective op that writes under /keyposes/<name>/ or
    sets /phases to something naming it depends on them. Ops without a cid cannot be listed."""
    from titere_motion.overlay import reverted_cids

    data = [getattr(o, "data", o) for o in overlay_ops]
    gone = reverted_cids(overlay_ops)
    listed = set(cids)
    names = set()
    for d in data:
        if d.get("cid") in listed and d["op"] == "set":
            t = pointer.split(d["path"])
            if len(t) == 2 and t[0] == "keyposes":
                names.add(t[1])
    out = []
    for d in data:
        c = d.get("cid")
        if not c or c in listed or c in gone or d["op"] == "revert" or c in out:
            continue
        t = pointer.split(d["path"])
        hit = len(t) >= 2 and t[0] == "keyposes" and t[1] in names and len(t) > 2
        if not hit and t == ["phases"] and isinstance(d["value"], list):
            hit = any(_key(p) in names for p in d["value"])
        if hit:
            out.append(c)
    return out
