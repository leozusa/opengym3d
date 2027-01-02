"""Versioned data tables (data/tables/<name>@<N>.json).

* anatomical_limits - hard ROM limits; > tolerance_deg outside is a failure. Joint
                      measures have limits (with per-condition overrides, e.g. a palm
                      bearing weight on the floor); segment orientations have sanity
                      ranges per posture; per-archetype rules (knee valgus over 10 deg).
                      A degree measure with no entry at all is a failure.
* technique_windows - per template family and keypose corridors; outside is a warning
* couplings         - scapulohumeral rhythm, lumbopelvic rhythm in hinges,
                      pronation by grip type, neutral wrist under load

Every value cites a public source (author, year); the full references sit in
each file. Changing a value means a new file version, which changes every
motion_key through hashing.compiler_identity().
"""

import json
import re
from functools import lru_cache
from pathlib import Path

from titere_motion.paths import DATA

TABLE_DIR = DATA / "tables"
TABLES = ("anatomical_limits", "technique_windows", "couplings")
# F1 physical model and QA gates (titere_motion.model, titere_motion.gates).
MODEL_TABLES = ("anthropometry", "model_geometry", "collision_allowlist", "gate_thresholds",
                "joint_torque_capacity", "equipment", "bar_places", "arm_supports", "machines", "supports", "plate")
# only of a spec with params.dynamics: in its key and in no other
DYNAMIC_TABLES = ("dynamics",)
# F1b solver (titere_motion.solver): the eases of the phases, the alignment a posture keeps.
SOLVER_TABLES = ("easing", "postures")
_FILE = re.compile(r"^(?P<name>[a-z_]+)@(?P<v>[1-9][0-9]*)\.json$")


def _versions(name: str) -> dict[int, Path]:
    out = {}
    for p in TABLE_DIR.glob(f"{name}@*.json"):
        m = _FILE.match(p.name)
        if m and m["name"] == name:
            out[int(m["v"])] = p
    if not out:
        raise FileNotFoundError(f"no table named {name!r} in {TABLE_DIR}")
    return out


def path_of(name: str, version: int | None = None) -> Path:
    vs = _versions(name)
    return vs[max(vs) if version is None else version]


def load(name: str, version: int | None = None) -> dict:
    """The table's latest version (or ``version``). With the calibration switch on
    (``titere_motion.calibration.switch``), a table its set lists is replaced by the set's
    calibrated table; an explicit version always reads the named table."""
    if version is None:
        from titere_motion.calibration import switch
        red = switch.redirect(name)
        if red is not None:
            return _load(*red)
    return _load(name, version)


@lru_cache(maxsize=None)
def _load(name: str, version: int | None) -> dict:
    doc = json.loads(path_of(name, version).read_text())
    if doc.get("table") != name:
        raise ValueError(f"{path_of(name, version)} declares table {doc.get('table')!r}")
    return doc


def entries(table: dict):
    """(key, entry) for every sourced entry in a table."""
    name = table["table"]
    if name == "anatomical_limits":
        yield from table["limits"].items()
        for cond, c in table.get("conditions", {}).items():
            for m, e in c["limits"].items():
                yield f"{cond}/{m}", e
        for m, o in table.get("orientation", {}).get("measures", {}).items():
            yield f"orientation/{m}/any", o["any"]
            for posture, e in o.get("postures", {}).items():
                yield f"orientation/{m}/{posture}", e
        for rule, e in table.get("rules", {}).items():
            yield f"rule/{rule}", e
    elif name == "technique_windows":
        for family, poses in table["windows"].items():
            for pose, measures in poses.items():
                for m, e in measures.items():
                    yield f"{family}/{pose}/{m}", e
    elif name == "couplings":
        yield from table["couplings"].items()
    else:
        raise ValueError(f"unknown table {name!r}")


def identity(names=TABLES) -> dict:
    from titere_motion.hashing import canonical_json, sha256_hex
    out = {}
    for name in names:
        doc = load(name)
        out[name] = f"{doc['table']}@{doc['version']}:{sha256_hex(canonical_json(doc))}"
    return out


def limit(measure: str, condition: str | None = None):
    """Joint limit for a measure, the condition's override first (e.g. 'palm_support')."""
    t = load("anatomical_limits")
    if condition is not None:
        hit = t.get("conditions", {}).get(condition, {}).get("limits", {}).get(measure)
        if hit is not None:
            return hit
    return t["limits"].get(measure)


def lower_bound(measure: str, lim: dict, elevation_deg):
    """The lower bound (deg) of a limit at a humerothoracic elevation: the limit's own ``min``, except
    where it ``opens`` below an elevation (shoulder_plane, anatomical_limits version 3): none while
    the arm is low, then along the plane at which shoulder_ext reaches its limit. Arrays broadcast."""
    import numpy as np
    e = np.asarray(elevation_deg, float)
    o = lim.get("opens")
    if o is None:
        return np.full(e.shape, float(lim["min"]))
    most = np.radians(load("anatomical_limits")["limits"][o["then_along"]]["max"])
    up = np.radians(np.clip(e, o["free_up_to_deg"] + 1e-6, 89.999))
    curve = -np.degrees(np.arcsin(np.clip(np.tan(most) / np.tan(up), 0.0, 1.0)))
    return np.where(e <= o["free_up_to_deg"], float(o["min"]), np.minimum(curve, float(lim["min"])))


def own_range(measure: str):
    """The model's end stop (model_geometry joint_ranges) of an opt-in measure (skeleton.OPT_IN_MEASURES),
    the range the ROM gate and the spec checks use for it; None for any other measure."""
    from titere_motion import skeleton
    if measure not in skeleton.OPT_IN_MEASURES:
        return None
    jr = load("model_geometry")["joint_ranges"].get(measure)
    return None if jr is None or "min" not in jr else {"min": jr["min"], "max": jr["max"]}


def orientation_range(measure: str, posture: str | None = None):
    """(label, range) of a segment-orientation sanity range: the posture's, else 'any'."""
    o = load("anatomical_limits").get("orientation", {}).get("measures", {}).get(measure)
    if o is None:
        return None
    if posture is not None and posture in o.get("postures", {}):
        return posture, o["postures"][posture]
    return None, o["any"]


def rom_violation(measure: str, value: float, posture: str | None = None,
                  condition: str | None = None) -> str | None:
    """None when value is within the measure's limit or sanity range (plus tolerance), else a message.

    A measure with neither a joint limit nor a sanity range is reported: an unbounded degree
    target would let impossible anatomy pass unchecked.
    """
    tol = load("anatomical_limits")["tolerance_deg"]
    lim = limit(measure, condition)
    if lim is not None:
        lo = lim.get("opens", lim)["min"]        # the widest: the pose decides (lower_bound)
        if lo - tol <= value <= lim["max"] + tol:
            return None
        return f"is outside the anatomical limit [{lo}, {lim['max']}] deg"
    own = own_range(measure)
    if own is not None:
        if own["min"] - tol <= value <= own["max"] + tol:
            return None
        return f"is outside the anatomical limit [{own['min']}, {own['max']}] deg"
    hit = orientation_range(measure, posture)
    if hit is None:
        return "has no anatomical limit or sanity range"
    label, r = hit
    if r["min"] - tol <= value <= r["max"] + tol:
        return None
    where = f"the {label} sanity range" if label else "the sanity range"
    return f"is outside {where} [{r['min']}, {r['max']}] deg"


def knee_valgus_severity(value: float, families) -> str | None:
    """'error' or 'warning' when knee valgus exceeds the rule's threshold, by archetype; else None."""
    r = load("anatomical_limits")["rules"]["knee_valgus_over_threshold"]
    if value <= r["above_deg"]:
        return None
    return "error" if any(f in r["fail_in"] for f in families) else r["otherwise"]


def window(families, keypose: str, measure: str):
    """First technique window found for (family, keypose, measure), nearest family first."""
    windows = load("technique_windows")["windows"]
    for fam in families:
        w = windows.get(fam, {}).get(keypose, {}).get(measure)
        if w is not None:
            return fam, w
    return None
