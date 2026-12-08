"""Scene bundles (titere.scene/1): a compiled motion as the world transform of every geom per frame.

The bundle is what a viewer needs to draw the motion without MuJoCo: the geom list (shape and
size as MuJoCo has them, the segment or prop each belongs to) and, per frame, each geom's world
position (m) and quaternion (w, x, y, z). World axes are the engine's (Z up). The output is
canonical: sorted keys, compact separators, positions rounded to 5 decimals, quaternions to 6,
so the same motion gives the same bytes in any process.

Besides the geometry the bundle carries what the Estudio shows next to it: the measured series of
every skeleton measure and hinge DOF, the technique corridors of the ROM gate, the issues of a QA
report (every non-PASS check and INFEASIBLE item, with frame ranges and segments) and, per phase,
the muscle groups the net joint torques call for (table muscle_groups@1).
"""

from __future__ import annotations

import json

import mujoco
import numpy as np

from titere_motion import skeleton, tables
from titere_motion.gates import dynamics as dynamics_gate
from titere_motion.gates import rom
from titere_motion.gates.context import Context
from titere_motion.model.build import Model
from titere_motion.motion.format import CompiledMotion

FORMAT = "titere.scene/1"
POS_DECIMALS = 5
QUAT_DECIMALS = 6
SIZE_DECIMALS = 5
SERIES_DECIMALS = 4

# segments a measure or DOF acts on (base name without the side), used to point an issue at the body
JOINT_SEGMENTS = {
    "knee": ("femur", "tibia"), "hip": ("pelvis", "femur"), "ankle": ("tibia", "talus"), "mtp": ("talus", "toes"),
    "shin": ("tibia",), "elbow": ("humerus", "ulna"), "forearm": ("ulna", "radius"), "wrist": ("radius", "hand"),
    "shoulder": ("thorax", "humerus"), "gh": ("scapula", "humerus"), "scap": ("thorax", "scapula"),
    "subtalar": ("talus", "calcaneus"), "lumbar": ("pelvis", "lumbar"), "thoracic": ("lumbar", "thorax"),
    "cervical": ("thorax", "head"), "trunk": ("pelvis", "thorax", "head"), "pelvis": ("pelvis",),
    "chest": ("thorax",), "body": ("pelvis", "thorax", "femur.L", "femur.R"),
}

# MuJoCo geom type -> (kind, number of size values that matter)
KINDS = {
    mujoco.mjtGeom.mjGEOM_PLANE: ("plane", 3),
    mujoco.mjtGeom.mjGEOM_SPHERE: ("sphere", 1),
    mujoco.mjtGeom.mjGEOM_CAPSULE: ("capsule", 2),
    mujoco.mjtGeom.mjGEOM_CYLINDER: ("cylinder", 2),
    mujoco.mjtGeom.mjGEOM_BOX: ("box", 3),
}


def _clean(a, decimals: int) -> np.ndarray:
    """Rounded, with negative zero folded into zero (so equal values print equally)."""
    return np.round(np.asarray(a, float), decimals) + 0.0


def _geom_list(model: Model) -> list:
    m = model.mj
    out = []
    for g in range(m.ngeom):
        name = m.geom(g).name
        body = m.body(int(m.geom_bodyid[g])).name
        if g == model.floor_geom:
            role, segment = "floor", "world"
        elif ":" in name:
            role, segment = "body", name.split(":")[0]
        elif body.startswith("prop."):
            role, segment = "prop", body
        else:
            continue
        kind, n = KINDS[mujoco.mjtGeom(m.geom_type[g])]
        out.append({"id": g, "segment": segment, "kind": kind, "role": role,
                    "size": [float(v) for v in _clean(m.geom_size[g][:n], SIZE_DECIMALS)]})
    return out


def _quat(xmat) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(xmat, float))
    q /= np.linalg.norm(q)
    return -q if q[0] < 0 else q          # one of the two equal rotations: w >= 0


def _val(v, decimals):
    v = float(v)
    return None if not np.isfinite(v) else float(_clean(v, decimals))


def _series(ctx: Context) -> dict:
    """Every measure the gates judge and every hinge DOF: name -> {unit, values} (undefined: null)."""
    out = {}
    for name, vals in ctx.measures().items():
        unit = skeleton.MEASURES[skeleton.measure_of(name) or name]["unit"]
        out[name] = {"unit": unit, "values": [_val(v, SERIES_DECIMALS) for v in vals]}
    for name in ctx.model.dof_names:
        if name not in out:
            out[name] = {"unit": "deg", "values": [_val(v, SERIES_DECIMALS) for v in ctx.joint_deg(name)]}
    return dict(sorted(out.items()))


def _collapse(frames: dict) -> list:
    """{frame: (lo, hi)} -> [[from, to, lo, hi]] with consecutive frames of equal bounds joined."""
    out = []
    for i in sorted(frames):
        lo, hi = frames[i]
        if out and out[-1][1] == i - 1 and out[-1][2] == lo and out[-1][3] == hi:
            out[-1][1] = i
        else:
            out.append([i, i, lo, hi])
    return out


def _corridors(ctx: Context) -> dict:
    """Per measure, the ROM gate's technique corridor (its union where two keyposes meet)."""
    per = {}
    for _key, (_fam, frames, _window, names) in rom.corridors(ctx.motion, ctx.measures()).items():
        for nm in names:
            acc = per.setdefault(nm, {})
            for i, (lo, hi, _at) in frames.items():
                lo, hi = _val(lo, SERIES_DECIMALS), _val(hi, SERIES_DECIMALS)
                if i in acc:
                    lo, hi = min(lo, acc[i][0]), max(hi, acc[i][1])
                acc[i] = (lo, hi)
    return {nm: _collapse(f) for nm, f in sorted(per.items())}


def _issue_segments(check: str, detail: dict | None, segments) -> list:
    """The segments or props a check is about, best effort: the colliding pair, the prop, or the
    segments of the joint a measure or torque belongs to. Empty for whole-body checks."""
    found = set()
    pair = (detail or {}).get("worst_pair")
    if pair:
        for part in pair.split("|"):
            tok = part.split(":")[0]
            if tok in segments:
                found.add(tok)
            elif tok.startswith("prop."):
                found.add(".".join(tok.split(".")[:2]))
            elif tok == "floor":
                found.add("world")
    parts = check.split(".")
    if parts[0] == "prop" and len(parts) > 1:
        found.add(f"prop.{parts[1]}")
    elif parts[0] == "prop_equilibrium" and len(parts) > 1:
        found.add(f"prop.{parts[1]}")
    else:
        side = parts[-1] if parts[-1] in ("L", "R") else None
        for p in parts:
            base = p.rstrip("+-")
            head = base.split("_")[0]
            if head in JOINT_SEGMENTS:
                for seg in JOINT_SEGMENTS[head]:
                    full = seg if "." in seg or side is None else f"{seg}.{side}"
                    if full in segments:
                        found.add(full)
                    elif f"{seg}.L" in segments and side is None:
                        found.update((f"{seg}.L", f"{seg}.R"))
                break
    return sorted(found)


def _issues(qa: dict, segments) -> list:
    out = []
    for family, gate in qa["gates"].items():
        for name, c in gate["checks"].items():
            if c["status"] == "PASS":
                continue
            frames = c.get("fail_frames" if c["status"] == "FAIL" else "warn_frames", [])
            out.append({"family": family, "check": name, "status": c["status"], "unit": c.get("unit", ""),
                        "worst": c.get("worst"), "worst_frame": c.get("worst_frame"),
                        "frames": [list(r) for r in frames], "threshold": c.get("threshold", {}),
                        "segments": _issue_segments(name, c.get("detail"), segments)})
    for it in qa.get("infeasible", {}).get("items", []):
        out.append({"family": "infeasible", "check": it["target"], "status": "FAIL", "priority": it["priority"],
                    "residual": it["residual"], "frames": [list(r) for r in it["frame_ranges"]]})
    out.sort(key=lambda x: (0 if x["status"] == "FAIL" else 1, x["family"], x["check"]))
    return out


def muscle_table() -> dict:
    return tables.load("muscle_groups")


def _muscles(ctx: Context) -> list:
    """Per phase, the muscle groups behind the sign of each joint's mean net torque."""
    tab = muscle_table()
    tau = dynamics_gate.inverse(ctx)["tau"]
    model = ctx.model
    dofs = sorted({e["dof"] for e in tab["entries"].values()})
    out = []
    for idx, ph in enumerate(ctx.motion.phases):
        a, b = ph.frames
        found = {}
        for dof in dofs:
            sided = f"{dof}.L" in model.dadr
            for side in (("L", "R") if sided else (None,)):
                nm = f"{dof}.{side}" if side else dof
                mean = float(np.mean(tau[a:b + 1, model.dadr[nm]]))
                if abs(mean) < tab["min_torque_Nm"]:
                    continue
                key = f"{dof}{'+' if mean > 0 else '-'}"
                entry = tab["entries"].get(key)
                for g in (entry["groups"] if entry else []):
                    seg = f"{g['segment']}.{side}" if side else g["segment"]
                    found.setdefault((key, g["group"]), set()).add(seg)
        out.append({"phase": idx, "groups": [{"group": g, "segments": sorted(segs), "direction": k}
                                              for (k, g), segs in sorted(found.items(), key=lambda kv: (kv[0][0], kv[0][1]))]})
    return out


def export_scene(motion: CompiledMotion, qa: dict | None = None, model: Model | None = None) -> dict:
    """The scene bundle of a compiled motion. ``qa`` (the report of ``report.evaluate`` for this
    motion) supplies the issues; without it the bundle has none."""
    if qa is not None and qa.get("motion_key") != motion.motion_key:
        raise ValueError(f"the QA report is for motion_key {qa.get('motion_key')!r}, "
                         f"the motion has motion_key {motion.motion_key!r}")
    ctx = Context(motion, model)
    geoms = _geom_list(ctx.model)
    ids = [g["id"] for g in geoms]
    pos, quat = [], []
    for i in range(motion.n):
        d = ctx.data(i)
        pos.append(_clean(d.geom_xpos[ids], POS_DECIMALS).tolist())
        quat.append([_clean(_quat(d.geom_xmat[g]), QUAT_DECIMALS).tolist() for g in ids])
    doc = motion.to_dict()
    return {
        "format": FORMAT,
        "slug": motion.slug,
        "profile": motion.profile,
        "motion_key": motion.motion_key,
        "fps": motion.fps,
        "n_frames": motion.n,
        "stature_m": round(float(ctx.H), 5),
        "geoms": geoms,
        "frames": {"pos": pos, "quat": quat},
        "phases": doc["phases"],
        "contacts": doc["contacts"],
        "series": _series(ctx),
        "corridors": _corridors(ctx),
        "issues": [] if qa is None else _issues(qa, ctx.model.segments),
        "muscles": _muscles(ctx),
    }


def dumps_scene(scene: dict) -> str:
    return json.dumps(scene, sort_keys=True, separators=(",", ":"), allow_nan=False)
