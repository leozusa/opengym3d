"""Quantities that differ per subject profile.

A quantity ``{v, unit}`` may carry ``by_profile: {male: x, female: y}``: the value for that
profile (reference loads per profile). ``v`` stays the value of any profile
not listed. The engine resolves it once per profile, before the solver reads the spec, so every
consumer sees a plain ``{v, unit}``; the motion key hashes the resolved spec with the map and the
profile, so the two profiles' keys stay distinct.
"""

from __future__ import annotations

import copy


def is_quantity(node) -> bool:
    return isinstance(node, dict) and "v" in node and "unit" in node


def _profile_targets(targets: dict, profile: str) -> dict:
    """A keypose's targets for a profile. A target's ``by_profile`` entry is a hard target for that
    profile: it replaces the target (weight and bounds included). A target that has no ``v``, ``min``
    or ``max`` of its own and no entry for the profile does not exist for it."""
    out = {}
    for name, t in targets.items():
        if isinstance(t, dict) and "by_profile" in t:
            entry = t["by_profile"].get(profile)
            if entry is not None:
                out[name] = {"v": entry["v"]}
                continue
            t = {k: v for k, v in t.items() if k != "by_profile"}
            if not t:
                continue
        out[name] = copy.deepcopy(t)
    return out


def for_profile(doc: dict, profile: str) -> dict:
    """A copy of a resolved spec with every ``by_profile`` quantity (and per-profile keypose target)
    set to the profile's value."""
    if isinstance(doc.get("keyposes"), dict):
        doc = {**doc, "keyposes": {kp: {**pose, "targets": _profile_targets(pose.get("targets", {}), profile)}
                                   for kp, pose in doc["keyposes"].items()}}
    def walk(node):
        if is_quantity(node):
            out = {k: copy.deepcopy(v) for k, v in node.items() if k != "by_profile"}
            if profile in (node.get("by_profile") or {}):
                out["v"] = node["by_profile"][profile]
            return out
        if isinstance(node, dict):
            return {k: walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return copy.deepcopy(node)

    return walk(doc)
