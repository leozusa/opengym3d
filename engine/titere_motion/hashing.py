"""Content keys (design section 7).

    motion_key = sha256(canonical JSON of {spec, templates, compiler, profile, assets})

* spec      - the resolved spec without its review block, provenance and x_* extension
              blocks (none of them changes the motion; review holds the key itself)
* templates - every template in the extends chain as {ref: name@N, sha256 of its file's
              canonical JSON}, so a published version edited in place is still detected
* compiler  - engine name + COMPILER_VERSION + the identity (name@N:sha256) of every data table + the solver's constants;
              for a spec with params.dynamics also the ``dynamics`` table and the numbers of the solver of
              trajectories, which no other spec reads
* profile   - subject profile (male | female)
* assets    - asset id -> sha256 (rig, props) once the compiler consumes them

Canonical JSON: UTF-8, sorted keys, no whitespace, integral floats written as
integers, -0.0 as 0, NaN/Infinity rejected.
"""

import hashlib
import json
import math

COMPILER_NAME = "titere_motion"
# The last release that moved a motion of the one before it, not the package's version. Raise it when the curves of an
# existing spec change; compare those of the examples to know. Leaving it alone is not enough to keep the keys: they also
# hold the hash of every table that tables.TABLES, MODEL_TABLES and SOLVER_TABLES name and every constant in capitals of
# solver/settings.py (compiler_identity), so a release that adds a table or a constant there, or edits one, changes the key
# of every motion, moved or not. Whoever adds one for a new kind of exercise has to make it enter the identity only of the
# specs that use it; a value that only a gate reads may live beside the gate.
COMPILER_VERSION = "0.12.0"
EXCLUDED_KEYS = ("review", "provenance")


def _normalise(x):
    if isinstance(x, bool) or x is None or isinstance(x, (str, int)):
        return x
    if isinstance(x, float):
        if not math.isfinite(x):
            raise ValueError(f"non-finite number in canonical JSON: {x!r}")
        if x == 0:
            return 0
        return int(x) if x.is_integer() else x
    if isinstance(x, dict):
        return {str(k): _normalise(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_normalise(v) for v in x]
    raise TypeError(f"not JSON-serialisable: {type(x).__name__}")


def canonical_json(obj) -> bytes:
    return json.dumps(_normalise(obj), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def motion_spec_part(resolved_doc: dict) -> dict:
    return {k: v for k, v in resolved_doc.items()
            if k not in EXCLUDED_KEYS and not k.startswith("x_")}


def compiler_identity(dynamics: bool = False) -> dict:
    """What compiles a spec; ``dynamics``: one that says params.dynamics."""
    from titere_motion import tables
    from titere_motion.solver import settings
    out = {"name": COMPILER_NAME, "version": COMPILER_VERSION, "tables": tables.identity(),
           "model_tables": tables.identity(tables.MODEL_TABLES),
           "solver_tables": tables.identity(tables.SOLVER_TABLES), "solver": settings.identity()}
    if dynamics:
        from titere_motion.solver import dynamic_run, dynamic_spec, joint_effort, trajectory
        out["dynamics"] = {"tables": tables.identity(tables.DYNAMIC_TABLES), "spec": dynamic_spec.identity(),
                           "keyposes": dynamic_run.identity(), "trajectory": trajectory.identity(),
                           "effort": joint_effort.identity()}
    return out


def motion_key_of(spec: dict, templates, compiler: dict, profile: str, assets: dict) -> str:
    payload = {
        "spec": spec,
        "templates": [{"ref": ref, "sha256": sha} for ref, sha in templates],
        "compiler": compiler,
        "profile": profile,
        "assets": assets,
    }
    return sha256_hex(canonical_json(payload))
