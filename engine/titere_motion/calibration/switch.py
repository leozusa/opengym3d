"""The opt-in calibration switch.

    TITERE_CALIBRATION=mpfb2@2 uv run python -m titere_motion compile ...

Unset (or empty, or ``none``): the engine's default tables, byte for byte as without this
module. Set to a calibration set (``data/calibration/<name>@<N>.json``; ``<name>`` alone
picks its latest version): every ``tables.load(name)`` of a table the set lists returns the
set's calibrated table instead (``anthropometry`` -> ``anthropometry_mpfb@2``, ``model_geometry`` ->
``model_geometry_mpfb@1``, ``collision_allowlist`` -> ``collision_allowlist_mpfb@1``), so the model,
the solver, the gates and the motion key (through the tables' identity) all see the
calibrated skeleton. An unknown value is an error, never a silent default.

The switch is read on every lookup, and every cache keyed by a profile is keyed by
``active()`` too, so changing it inside a process (tests) is safe. A model records the set it
was built under (``Model.calibration``), a compiled motion the set it was compiled under, and
the gates refuse a motion on a model of another set (``errors.CalibrationMismatch``).

A set's manifest lists its open blockers (``open_blockers``): what must be resolved before the
set may become the default or feed a later phase.
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache

from titere_motion.paths import DATA

ENV = "TITERE_CALIBRATION"
SET_DIR = DATA / "calibration"
_SET = re.compile(r"^(?P<name>[a-z][a-z0-9_]*)@(?P<v>[1-9][0-9]*)\.json$")
OFF = ("", "none", "off", "default")


def sets() -> dict[str, dict[int, str]]:
    """name -> {version: file name} of the calibration sets shipped with the engine."""
    out: dict[str, dict[int, str]] = {}
    for p in sorted(SET_DIR.glob("*@*.json")):
        m = _SET.match(p.name)
        if m:
            out.setdefault(m["name"], {})[int(m["v"])] = p.name
    return out


def resolve(value: str | None) -> str | None:
    """Canonical id (``name@N``) of a switch value, None when off; ValueError when unknown."""
    if value is None or value.strip().lower() in OFF:
        return None
    v = value.strip()
    known = sets()
    name, _, ver = v.partition("@")
    if name not in known:
        raise ValueError(f"{ENV}={value!r}: no calibration set {name!r} (known: {', '.join(sorted(known)) or 'none'})")
    if not ver:
        return f"{name}@{max(known[name])}"
    if not ver.isdigit() or int(ver) not in known[name]:
        raise ValueError(f"{ENV}={value!r}: {name} has versions {sorted(known[name])}")
    return f"{name}@{int(ver)}"


def active() -> str | None:
    """The calibration set in force (``name@N``) or None."""
    return resolve(os.environ.get(ENV))


@lru_cache(maxsize=None)
def manifest(set_id: str) -> dict:
    doc = json.loads((SET_DIR / f"{set_id}.json").read_text())
    if doc.get("calibration") != set_id:
        raise ValueError(f"{set_id}.json declares calibration {doc.get('calibration')!r}")
    return doc


def redirect(table: str) -> tuple[str, int] | None:
    """(calibrated table, version) standing in for ``table`` under the active set, else None."""
    sid = active()
    if sid is None:
        return None
    ref = manifest(sid)["tables"].get(table)
    if ref is None:
        return None
    name, _, ver = ref.partition("@")
    return name, int(ver)


def open_blockers(set_id: str) -> list[dict]:
    """The set's open blockers (``blockers`` in its manifest, status ``open``): what must be
    resolved before the set may become the default or feed a later phase. Each names what it
    blocks (``default_on``, ``f2_render_acceptance``, ``f3_muscle_mapping``, ...)."""
    return [dict(b) for b in manifest(set_id).get("blockers", []) if b.get("status") == "open"]
