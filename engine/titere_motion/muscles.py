"""Canonical muscle-group vocabulary (data/muscles@1.json)."""

import json
from functools import lru_cache

from titere_motion.paths import DATA


@lru_cache(maxsize=None)
def vocabulary() -> dict:
    return json.loads((DATA / "muscles@1.json").read_text())["muscles"]


def is_muscle(name: str) -> bool:
    return name in vocabulary()
