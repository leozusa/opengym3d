"""Quantities that differ per subject profile.

A quantity ``{v, unit}`` may carry ``by_profile: {male: x, female: y}``: the value for that
profile (owner decision T15: reference loads per profile). ``v`` stays the value of any profile
not listed. The engine resolves it once per profile, before the solver reads the spec, so every
consumer sees a plain ``{v, unit}``; the motion key hashes the resolved spec with the map and the
profile, so the two profiles' keys stay distinct.
"""

from __future__ import annotations

import copy


def is_quantity(node) -> bool:
    return isinstance(node, dict) and "v" in node and "unit" in node


def for_profile(doc: dict, profile: str) -> dict:
    """A copy of a resolved spec with every ``by_profile`` quantity set to the profile's value."""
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
