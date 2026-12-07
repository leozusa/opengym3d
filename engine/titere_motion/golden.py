"""Golden curves: a compact fingerprint of a compiled motion, stored and diffed.

Each joint DOF and each effector is resampled at 30 points evenly spaced over the
rep (normalised time 0..1, linear interpolation between frames). A new compile
matches its golden file when every joint is within 1 deg and every effector
within 5 mm at every sample (design section 7).

Effectors: palm centres, soles, toe tips, the pelvis origin and every prop centre.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from titere_motion.gates.context import Context
from titere_motion.hashing import canonical_json
from titere_motion.motion.format import CompiledMotion

FORMAT = "titere.golden/1"
SAMPLES = 30
JOINT_TOL_DEG = 1.0
EFFECTOR_TOL_M = 0.005
EFFECTOR_SITES = ("palm_center.L", "palm_center.R", "sole.L", "sole.R", "toe_tip.L", "toe_tip.R")
DIGITS = 6


def _resample(values: np.ndarray, samples: int = SAMPLES) -> np.ndarray:
    v = np.asarray(values, float)
    n = v.shape[0]
    t = np.linspace(0.0, 1.0, samples)
    src = np.linspace(0.0, 1.0, n) if n > 1 else np.zeros(1)
    if v.ndim == 1:
        return np.interp(t, src, v) if n > 1 else np.full(samples, v[0])
    return np.stack([np.interp(t, src, v[:, k]) if n > 1 else np.full(samples, v[0, k])
                     for k in range(v.shape[1])], axis=1)


def _r(a) -> list:
    a = np.round(np.asarray(a, float), DIGITS) + 0.0
    return a.tolist()


def curves(motion: CompiledMotion, ctx: Context | None = None) -> dict:
    ctx = Context(motion) if ctx is None else ctx
    eff = {s: _r(_resample(ctx.site(s))) for s in EFFECTOR_SITES}
    eff["pelvis"] = _r(_resample(motion.root_pos))
    for k, (p, _) in sorted(motion.prop_poses.items()):
        eff[f"prop.{k}"] = _r(_resample(p))
    return {
        "format": FORMAT,
        "motion_key": motion.motion_key,
        "slug": motion.slug,
        "profile": motion.profile,
        "samples": SAMPLES,
        "tolerance": {"joint_deg": JOINT_TOL_DEG, "effector_m": EFFECTOR_TOL_M},
        "joints": {k: _r(_resample(motion.joints[k])) for k in sorted(motion.joints)},
        "effectors": eff,
    }


def save(doc: dict, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json(doc) + b"\n")
    return path


def load(path) -> dict:
    doc = json.loads(Path(path).read_text())
    if doc.get("format") != FORMAT:
        raise ValueError(f"{path}: not a {FORMAT} file")
    return doc


def diff(golden: dict, new: dict) -> dict:
    """Per-joint max |delta| (deg) and per-effector max distance (m); failures listed."""
    out = {"pass": True, "joints": {}, "effectors": {}, "failures": [], "missing": [], "added": []}
    for kind, tol, dist in (("joints", golden["tolerance"]["joint_deg"], lambda a, b: np.abs(a - b)),
                            ("effectors", golden["tolerance"]["effector_m"],
                             lambda a, b: np.linalg.norm(a - b, axis=1))):
        g, n = golden[kind], new[kind]
        out["missing"] += [f"{kind}.{k}" for k in sorted(set(g) - set(n))]
        out["added"] += [f"{kind}.{k}" for k in sorted(set(n) - set(g))]
        for k in sorted(set(g) & set(n)):
            d = dist(np.asarray(g[k], float), np.asarray(n[k], float))
            worst = float(d.max())
            out[kind][k] = round(worst, DIGITS)
            if worst > tol:
                out["failures"].append({"curve": f"{kind}.{k}", "max_delta": round(worst, DIGITS),
                                        "tolerance": tol, "sample": int(d.argmax())})
    out["pass"] = not out["failures"] and not out["missing"] and not out["added"]
    return out
