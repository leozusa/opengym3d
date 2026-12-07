"""Versioned data tables (data/tables/<name>@<N>.json).

* anatomical_limits - hard ROM limits; > tolerance_deg outside is a failure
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


@lru_cache(maxsize=None)
def load(name: str, version: int | None = None) -> dict:
    doc = json.loads(path_of(name, version).read_text())
    if doc.get("table") != name:
        raise ValueError(f"{path_of(name, version)} declares table {doc.get('table')!r}")
    return doc


def entries(table: dict):
    """(key, entry) for every sourced entry in a table."""
    name = table["table"]
    if name == "anatomical_limits":
        yield from table["limits"].items()
    elif name == "technique_windows":
        for family, poses in table["windows"].items():
            for pose, measures in poses.items():
                for m, e in measures.items():
                    yield f"{family}/{pose}/{m}", e
    elif name == "couplings":
        yield from table["couplings"].items()
    else:
        raise ValueError(f"unknown table {name!r}")


def identity() -> dict:
    from titere_motion.hashing import canonical_json, sha256_hex
    out = {}
    for name in TABLES:
        doc = load(name)
        out[name] = f"{name}@{doc['version']}:{sha256_hex(canonical_json(doc))}"
    return out


def limit(measure: str):
    return load("anatomical_limits")["limits"].get(measure)


def rom_violation(measure: str, value: float) -> str | None:
    """None when value is within the anatomical limit (plus tolerance), else a message."""
    lim = limit(measure)
    if lim is None:
        return None
    tol = load("anatomical_limits")["tolerance_deg"]
    if lim["min"] - tol <= value <= lim["max"] + tol:
        return None
    return f"is outside the anatomical limit [{lim['min']}, {lim['max']}] deg"


def window(families, keypose: str, measure: str):
    """First technique window found for (family, keypose, measure), nearest family first."""
    windows = load("technique_windows")["windows"]
    for fam in families:
        w = windows.get(fam, {}).get(keypose, {}).get(measure)
        if w is not None:
            return fam, w
    return None
