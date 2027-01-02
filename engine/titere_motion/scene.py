"""Scene bundles (titere.scene/1): a compiled motion as the world transform of every geom per frame.

The bundle is what a viewer needs to draw the motion without MuJoCo: the geom list (shape and
size as MuJoCo has them, the segment or prop each belongs to) and, per frame, each geom's world
position (m) and quaternion (w, x, y, z). World axes are the engine's (Z up). The output is
canonical: sorted keys, compact separators, positions rounded to 5 decimals, quaternions to 6,
so the same motion gives the same bytes in any process.

A held cable or band, a rope's strands, a guided bar's rail and the post of a roller are not solids of the model: the bundle
lists them as ``lines`` (only when the motion has any), each with its end points per frame, and for a
cable or a band what it is anchored to and its tension.

Besides the geometry the bundle carries what the Estudio shows next to it: the measured series of
every skeleton measure and hinge DOF, the technique corridors of the ROM gate, the issues of a QA
report (every non-PASS check and INFEASIBLE item, with frame ranges and segments) and, per phase,
the muscle groups the net joint torques call for (table muscle_groups), and what each hand does
(``hands``: closed around what it holds, flat on a support or relaxed; drawn only) and where each
foot's sole, toes and lower leg are (``feet``; drawn only).
"""

from __future__ import annotations

import json

import mujoco
import numpy as np

from titere_motion import feet, hands, pointer, skeleton, tables
from titere_motion.gates import dynamics as dynamics_gate
from titere_motion.gates import rom
from titere_motion.gates import supports as supports_gate
from titere_motion.gates.context import Context
from titere_motion.model import equipment, machines, supports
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
    guided = any(p.kind in machines.MOVING for p in model.props.values())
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
        # on a machine, which part of its prop a solid is: its padding and its frame are drawn apart
        part = {"part": name[len(body) + 1:]} if role == "prop" and guided else {}
        out.append({"id": g, "segment": segment, "kind": kind, "role": role,
                    "size": [float(v) for v in _clean(m.geom_size[g][:n], SIZE_DECIMALS)], **part})
    return out


# The joints the Estudio lets a physiotherapist turn, in the order a repeated click cycles them:
# (group, [(control name, plane)]). A control is a hinge of the model (measure = sign * hinge angle) or,
# for the shoulder, a humerothoracic angle with no single hinge behind it (a virtual joint).
SAG, FRO, TRA = "sag", "fro", "tra"
EDIT_CYCLE = (
    ("hip", (("hip_flex", SAG), ("hip_add", FRO), ("hip_rot", TRA)), True),
    ("knee", (("knee_flex", SAG),), True),
    ("ankle", (("ankle_dorsi", SAG), ("subtalar_inv", FRO)), True),
    ("lumbar", (("lumbar_flex", SAG), ("lumbar_lat_bend", FRO), ("lumbar_axial_rot", TRA)), False),
    ("shoulder", (("shoulder_flex", SAG), ("shoulder_abd", FRO), ("shoulder_rot", TRA)), True),
    ("elbow", (("elbow_flex", SAG),), True),
    ("wrist", (("forearm_pro", TRA), ("wrist_flex", SAG), ("wrist_dev", FRO)), True),
)
# controls drawn at another joint's pivot: the forearm turns about its long axis from the elbow to the wrist, and
# what it turns is the hand, so its ring belongs at the wrist and not over the elbow's
DRAWN_AT = {"forearm_pro": "wrist_flex"}
# hinge -> (measure, sign): the measure is sign * the hinge angle; hinges not listed carry no measure of their own
HINGE_MEASURE = {
    "lumbar_flex": ("lumbar_flex", 1), "cervical_flex": ("cervical_flex", 1),
    "scap_abduction": ("scap_retract", -1), "scap_elevation": ("scap_elev", 1),
    "elbow_flex": ("elbow_flex", 1), "forearm_pro": ("forearm_pro", 1),
    "wrist_flex": ("wrist_flex", 1), "wrist_dev": ("wrist_ulnar_dev", 1),
    "hip_flex": ("hip_flex", 1), "hip_add": ("hip_abd", -1), "hip_rot": ("hip_rot", 1),
    "knee_flex": ("knee_flex", 1), "ankle_dorsi": ("ankle_dorsi", 1), "subtalar_inv": ("subtalar_inv", 1),
    "mtp_ext": ("mtp_ext", 1), "lumbar_lat_bend": ("lumbar_lat_bend", 1),
    "lumbar_axial_rot": ("lumbar_axial_rot", 1),
}
# the shoulder's controls, as rotations of the humerus in the thorax frame (left axes; the right
# side reflects through the sagittal plane: (x, y, z) -> (x, -y, -z)): flexion about -x, abduction
# about -y, external rotation about +z
SHOULDER_AXES = {"shoulder_flex": (-1.0, 0.0, 0.0), "shoulder_abd": (0.0, -1.0, 0.0), "shoulder_rot": (0.0, 0.0, 1.0)}
# measures that are the negation of an editable one: their technique windows are mirrored onto it
NEGATED = {"hip_ext": "hip_flex", "shoulder_ext": "shoulder_flex", "wrist_ext": "wrist_flex"}
PLANE_OF = {name: plane for _g, controls, _s in EDIT_CYCLE for name, plane in controls}


def editable_groups(joints: list) -> dict:
    """{group: [control names in cycle order]} of the joints list: a control with no measure or no
    range is left out, and so is a group left with none."""
    by_name = {j["dof"]: j for j in joints}
    out = {}
    for group, controls, sided in EDIT_CYCLE:
        for side in (("L", "R") if sided else (None,)):
            names = []
            for base, _plane in controls:
                name = f"{base}.{side}" if side else base
                j = by_name.get(name)
                if j and j.get("measure") and j.get("range"):
                    names.append(name)
            if names:
                out[f"{group}.{side}" if side else group] = names
    return out


def _round(v, decimals):
    return [float(x) for x in _clean(v, decimals)]


def _joint_entry(name, body, pos, axis, rng, measure, sign):
    base = name.rsplit(".", 1)[0] if name[-2:] in (".L", ".R") else name
    out = {"dof": name, "body": body, "pos": _round(pos, POS_DECIMALS), "axis": _round(axis, 6),
           "range": None if rng is None else [float(rng[0]), float(rng[1])],
           "measure": measure, "sign": sign, "plane": PLANE_OF.get(base)}
    if base in DRAWN_AT:
        out["at"] = name.replace(base, DRAWN_AT[base], 1)
    return out


def _skeleton_joints(model: Model) -> list:
    m = model.mj
    out = []
    for name in model.dof_names:
        j = m.joint(name).id
        base = name.rsplit(".", 1)[0] if name[-2:] in (".L", ".R") else name
        side = name[-1] if name[-2:] in (".L", ".R") else None
        meas, sign = HINGE_MEASURE.get(base, (None, 1))
        measure = None if meas is None else (f"{meas}.{side}" if side and meas not in skeleton.UNSIDED_MEASURES
                                             else meas)
        out.append(_joint_entry(name, m.body(int(m.jnt_bodyid[j])).name, m.jnt_pos[j], m.jnt_axis[j],
                                model.range_deg[name], measure, sign))
    # the shoulder's humerothoracic controls: virtual joints, turned in the thorax frame
    for side in ("L", "R"):
        for base, ax in SHOULDER_AXES.items():
            lim = tables.limit(base)
            axis = np.asarray(ax) if side == "L" else np.array([ax[0], -ax[1], -ax[2]])
            e = _joint_entry(f"{base}.{side}", f"humerus.{side}", np.zeros(3), axis,
                             None if lim is None else (lim["min"], lim["max"]), f"{base}.{side}", 1)
            e["virtual"] = True
            e["frame"] = "thorax"
            out.append(e)
    return out


def _hand_windows(ctx: Context, frame: int) -> dict:
    """{measure.side: [lo, hi]} of the wrists and forearms on a frame, by what each palm does (table couplings):
    a loaded grip keeps the wrist near neutral and turns the forearm as its type says, a flat palm under the
    body bends the wrist back; a wrist that moves the load (wrist_moves) has none of its own. The type is the motion's, else the one whose window the forearm is nearest."""
    cpl = tables.load("couplings")["couplings"]
    pro = {k: w for k, w in cpl["pronation_by_grip"]["grips"].items() if "min" in w}
    out = {}
    for c in ctx.motion.active_contacts(frame):
        if not c.site.startswith("palm_center."):
            continue
        s = c.site[-1]
        if ctx.is_grip(c) or ctx.is_static_grip(c):
            under_head = "palms_face" in ctx.model.props[c.prop].data
            w = equipment.table()["dumbbell_hold"]["end_wrist"] if under_head else cpl["neutral_wrist_under_load"]
            out.update({f"{m}.{s}": [w[m]["min"], w[m]["max"]] for m in ("wrist_flex", "wrist_ulnar_dev")
                        if f"{m}.{s}" not in ctx.motion.wrist_moves})
            if ctx.is_static_grip(c):
                pro_ = {k: w for k, w in equipment.table()["fixed_bar"]["forearm_pro_by_grip"].items() if "min" in w}
            else:
                pro_ = pro
            v = float(ctx.joint_deg(f"forearm_pro.{s}")[frame])
            off = {k: max(w["min"] - v, v - w["max"], 0.0) for k, w in pro_.items()}
            kinds = [((ctx.motion.grip or {}).get("type") or {}).get(s)]
            if kinds[0] is None:
                kinds = [k for k in off if off[k] == min(off.values())]
            if len(kinds) == 1:                    # between two types that overlap (a static bar's): neither
                out[f"forearm_pro.{s}"] = [pro_[kinds[0]]["min"], pro_[kinds[0]]["max"]]
        elif ctx.palm_support(s, frame):
            w = cpl["wrist_extension_palm_support"]["wrist_flex"]
            out[f"wrist_flex.{s}"] = [w["min"], w["max"]]
    return out


def _windows(ctx: Context) -> dict:
    """{keypose: {measure: [lo, hi]}}: the technique windows of the motion's families, nearest first, and those of
    the hands (_hand_windows) for the measures no family bounds."""
    motion = ctx.motion
    tw = tables.load("technique_windows")["windows"]
    out = {}
    for ph in motion.phases:
        kp = ph.keypose
        if kp in out:
            continue
        names = sorted({m for fam in motion.families for m in tw.get(fam, {}).get(kp, {})})
        wins = {}
        for m in names:
            _fam, w = tables.window(motion.families, kp, m)
            wins[m] = [w["min"], w["max"]]
        for neg, pos_ in NEGATED.items():
            if neg in wins and pos_ not in wins:
                wins[pos_] = [-wins[neg][1], -wins[neg][0]]
        for m, w in _hand_windows(ctx, ph.frames[1]).items():
            if m not in wins and m[:-2] not in wins:
                wins[m] = w
        out[kp] = dict(sorted(wins.items()))
    return out


def _skeleton(ctx: Context) -> dict:
    """The kinematic skeleton a viewer needs to pose the body from hinge angles: bodies (parents
    first, each placed in its parent's frame at rest), hinges in the order MuJoCo applies them on a
    body (axis in the body's frame after the earlier hinges, pivot ``pos`` in the same frame), the
    body proxies' pose in their body, the editable controls with their ranges and technique windows."""
    model = ctx.model
    m = model.mj
    bodies = []
    for name, b in model.segments.items():
        parent = int(m.body_parentid[b])
        bodies.append({"name": name, "parent": None if parent == 0 else m.body(parent).name,
                       "pos": _round(m.body_pos[b], POS_DECIMALS), "quat": _round(m.body_quat[b], QUAT_DECIMALS)})
    geoms = [{"id": g, "body": seg, "pos": _round(m.geom_pos[g], POS_DECIMALS),
              "quat": _round(m.geom_quat[g], QUAT_DECIMALS)} for g, seg in model.body_geoms]
    joints = _skeleton_joints(model)
    for j in joints:                    # the model's hinge reaches what a flat palm under the body needs; without one
        if j["dof"].startswith("wrist_flex.") and not any(ctx.palm_support(j["dof"][-1], i) for i in range(ctx.motion.n)):
            lim = tables.limit("wrist_flex")                    # no target may ask for more than the active range
            j["range"] = [float(lim["min"]), float(lim["max"])]
    patches = {}
    for c in ctx.motion.contacts:
        if c.site in patches:
            continue
        pts = model.patch(c.site)
        patches[c.site] = {"body": m.body(pts[0][0]).name, "points": [_round(p, POS_DECIMALS) for _b, p in pts]}
    return {"bodies": bodies, "geoms": geoms, "joints": joints, "editable": editable_groups(joints),
            "windows": _windows(ctx), "patches": dict(sorted(patches.items()))}


def _lines(ctx: Context) -> list:
    """The flexible lines of the props and the rails, as segments: [{prop, name, kind, radius, points
    (frames x 2 x 3), anchor?, tension_N?}]. The second point of a cable's or a band's own line is its
    anchor: a pulley, a fixed point for a band, or the feet that stand on it."""
    from titere_motion.sheet import guide_ends

    out = []
    n = ctx.motion.n
    for name, p in sorted(ctx.model.props.items()):
        if "pull" in p.data:
            states = [ctx.held_pull(name, i) for i in range(n)]
            for k, (part, _, _) in enumerate(states[0]["lines"]):
                pulls = k < len(states[0]["pulls"])                # then a rope's strands
                e = {"prop": name, "name": part, "kind": p.kind if pulls else "rope",
                     "radius": float(_clean(p.data["line_radius_m"] if pulls else p.data["grip_radius_m"], SIZE_DECIMALS)),
                     "points": [[_round(s["lines"][k][1], POS_DECIMALS), _round(s["lines"][k][2], POS_DECIMALS)] for s in states]}
                if pulls:
                    e["anchor"] = "feet" if equipment.on_feet(p.data) else ("pulley" if p.kind == "cable" else "point")
                    e["tension_N"] = [_val(s["tension"][k], 2) for s in states]
                out.append(e)
        if "tethers" in p.data:
            # where a strap is used on no frame of the rep it is not drawn
            own = [supports_gate.strap_lines(ctx, i) for i in range(n)]
            for s in "LR":
                ends = [next(((a, b) for prop, side, a, b in x if (prop, side) == (name, s)), None) for x in own]
                if all(e is not None for e in ends):
                    out.append({"prop": name, "name": f"strap.{s}", "kind": "rope", "radius": p.data["line_radius_m"],
                                "points": [[_round(a, POS_DECIMALS), _round(b, POS_DECIMALS)] for a, b in ends]})
        for part, *ends in supports.stands(p.data):
            out.append({"prop": name, "name": f"post.{part}", "kind": "rail", "radius": 0.02,
                        "points": [[_round(ctx.xpos[0, p.body] + v, POS_DECIMALS) for v in ends]] * n})
        if "rail" in p.data:
            for side, ends in zip("RL", machines.rail_ends(p.data, ctx.xpos[:, p.body])):
                out.append({"prop": name, "name": f"rail.{side}", "kind": "rail", "radius": 0.02,
                            "points": [[_round(v, POS_DECIMALS) for v in ends]] * n})
        if "axle" in p.data:
            ends = [_round(v, POS_DECIMALS) for v in machines.axle_ends(p.data)]
            out.append({"prop": name, "name": "axle", "kind": "rail", "radius": 0.012, "points": [ends] * n})
        if "guide" in p.data:
            ends = [_round(v, POS_DECIMALS) for v in guide_ends(p.data["guide"], ctx.H)]
            out.append({"prop": name, "name": "rail", "kind": "rail", "radius": 0.015, "points": [ends] * n})
    return out


def _quat(xmat) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(xmat, float))
    q /= np.linalg.norm(q)
    return -q if q[0] < 0 else q          # one of the two equal rotations: w >= 0


def _quat_of(q) -> np.ndarray:
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q)
    return -q if q[0] < 0 else q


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
    """Per phase, the muscle groups behind the sign of each joint's mean net torque; where the table gives them a
    role by the position of another joint, main or assist, in the table's order, and the position."""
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
                case = _role_case(ctx, entry, side, a, b)
                order = {r["group"]: (n, r["role"]) for n, r in enumerate(case["groups"])} if case else {}
                for g in (entry["groups"] if entry else []):
                    seg = f"{g['segment']}.{side}" if side else g["segment"]
                    n, role = order.get(g["group"], (0, None))
                    where = f"{entry['roles']['measure']}:{case['name']}" if case else None
                    found.setdefault((key, where or "", n, g["group"], role), set()).add(seg)
        out.append({"phase": idx, "groups": [{"group": g, "segments": sorted(segs), "direction": k,
                                              **({"role": role, "position": where} if role else {})}
                                             for (k, where, _, g, role), segs in sorted(found.items(), key=lambda kv: kv[0][:4])]})
    return out


def _role_case(ctx: Context, entry: dict | None, side: str | None, a: int, b: int):
    """The case of an entry's ``roles`` that the phase's mean angle falls in, or None without roles."""
    roles = (entry or {}).get("roles")
    if not roles:
        return None
    vals = ctx.measures()[f"{roles['measure']}.{side}" if side else roles["measure"]][a:b + 1]
    if np.isnan(vals).all():
        return None
    v = float(np.nanmean(vals))
    return next((c for c in roles["cases"] if c.get("min", -np.inf) <= v <= c.get("max", np.inf)), None)


def added_keyposes(provenance: dict) -> set:
    """Names of the keyposes a resolved spec's overlay created (edit points the user added), from its
    provenance map: only the exact pointer ``/keyposes/<name>`` counts, since a deeper pointer such as
    ``/keyposes/<name>/targets/...`` is an edit of a pose that already existed."""
    out = set()
    for ptr, layer in provenance.items():
        toks = pointer.split(ptr)
        if len(toks) == 2 and toks[0] == "keyposes" and layer.get("layer") == "overlay":
            out.add(toks[1])
    return out


def _keyposes(motion: CompiledMotion, added) -> list:
    """The edit points of one rep in order: a hold phase is the frames it covers, a 'to' phase its
    last frame. A name the overlay added is freely removable; a spec's own needs confirmation; the
    first and last pose of the rep never go (by name, as the overlay op refuses them)."""
    added = set(added or ())
    ends = {motion.phases[0].keypose, motion.phases[-1].keypose} if motion.phases else set()
    out = []
    for ph in motion.phases:
        a, b = ph.frames
        hold = ph.name == "hold"
        kp = ph.keypose
        out.append({"name": kp, "frames": [int(a), int(b)] if hold else [int(b), int(b)],
                    "kind": "hold" if hold else "end_of_to",
                    "origin": "added" if kp in added else "spec",
                    "removable": "never" if kp in ends else ("free" if kp in added else "confirm")})
    return out


def export_scene(motion: CompiledMotion, qa: dict | None = None, model: Model | None = None,
                 added=None) -> dict:
    """The scene bundle of a compiled motion. ``qa`` (the report of ``report.evaluate`` for this
    motion) supplies the issues; without it the bundle has none. ``added`` names the keyposes an
    overlay added (see ``added_keyposes``)."""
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
    hinges = ctx.model.dof_names
    root_q = [_quat_of(q) for q in motion.root_quat]
    lines = _lines(ctx)
    return {
        **({"lines": lines} if lines else {}),
        **({"dynamics": doc["dynamics"]} if motion.dynamics else {}),
        "format": FORMAT,
        "slug": motion.slug,
        "profile": motion.profile,
        "motion_key": motion.motion_key,
        "fps": motion.fps,
        "n_frames": motion.n,
        "stature_m": round(float(ctx.H), 5),
        "geoms": geoms,
        "frames": {"pos": pos, "quat": quat,
                   "joints": [[_val(motion.joints[n][i], SERIES_DECIMALS) for n in hinges] for i in range(motion.n)],
                   "root": {"pos": [_clean(p, POS_DECIMALS).tolist() for p in motion.root_pos],
                            "quat": [_clean(q, QUAT_DECIMALS).tolist() for q in root_q]}},
        "skeleton": _skeleton(ctx),
        "phases": doc["phases"],
        "keyposes": _keyposes(motion, added),
        "contacts": doc["contacts"],
        "hands": hands.export(ctx),
        "feet": feet.export(ctx),
        "series": _series(ctx),
        "corridors": _corridors(ctx),
        "issues": [] if qa is None else _issues(qa, ctx.model.segments),
        "muscles": _muscles(ctx),
    }


def dumps_scene(scene: dict) -> str:
    return json.dumps(scene, sort_keys=True, separators=(",", ":"), allow_nan=False)
