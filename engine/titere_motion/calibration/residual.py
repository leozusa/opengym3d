"""Canonical-to-MPFB2 joint residuals and the calibration gate (design sections 5.1 and 7).

The residual of a joint is how far the canonical joint is from the MPFB2 rig's joint when the
canonical skeleton stands in the MPFB2 rest pose, which is what a rest-aware retarget does:

* both skeletons share the mid-hip;
* the trunk is one rigid body at rest in both (MPFB2's turned by the calibration's rest
  rotation, ``fit.Subject``): hips, shoulders, sternoclavicular joints, the cervical joint and
  the spine's pivots are compared where they are;
* each limb segment points where MPFB2's points (its rest is an A-pose), from the canonical
  joint before it, so a limb joint carries the residual of the joint it hangs from plus the
  difference in segment length;
* the foot turns about the vertical through the ankle to MPFB2's heading (both stand flat);
* the cervical joint (where the canonical neck turns) is compared with the rig's lowest neck
  joint; the lumbar and thoracic pivots with the rig's spine polyline (MPFB2 bends at five spine
  joints, the canonical trunk at two).

``bound_m`` adds the absolute differences along each chain instead: no pose of the limb can
make the residual larger. The gate (``joint_residual_max_m``, 1.5 cm, design 5.1) applies to
the residual; distances are at the profile's stature.

Design 5.1: the residual per joint is measured and corrected with offsets. For an anatomical set
the gated residual is the canonical skeleton against the rig corrected by the table's per-joint
offsets (``offset_subject``: the measured rig's bone heads moved by ``rig_offsets``, the rest
alignment taken on the corrected rig); against the rig as it is, the residual is the correction
the offsets make. A table that copied the rig's joints (mpfb2@1) passed the gate by construction,
whatever the rig's anatomy. ``plausibility`` is the hard check on the canonical side: the
calibrated skeleton's joint centre separations, segment lengths and length ratios against the
engine's anatomical skeleton (the default tables), within a policy band, and the thigh-to-shank
ratio within absolute bounds (``anatomical_plausibility`` in the set's manifest).
"""

from __future__ import annotations

import numpy as np

from titere_motion.calibration.fit import Subject

LEG = ("hjc", "kjc", "ajc")
ARM = ("sjc", "ejc", "wjc", "met3")
TRUNK = ("hjc", "sjc", "sc", "cerv")
PIVOTS = {"lumbar": "lumbar_flex", "thoracic": "thoracic_flex"}
JOINT_ORDER = ("hjc", "kjc", "ajc", "mtp", "sjc", "ejc", "wjc", "met3", "sc", "cerv",
               "pivot.lumbar", "pivot.thoracic")


def canonical_points(model) -> dict:
    """Left-side joints of a model's rest pose, the spine's pivots, in fractions of stature."""
    import mujoco
    H = model.profile.stature_m
    d = model.forward(model.rest_qpos())
    mujoco.mj_kinematics(model.mj, d)
    seg = model.segments
    body = {"midh": "pelvis", "hjc": "femur.L", "kjc": "tibia.L", "ajc": "talus.L", "mtp": "toes.L",
            "sjc": "humerus.L", "ejc": "ulna.L", "wjc": "hand.L", "sc": "scapula.L"}
    out = {k: d.xpos[seg[b]].copy() / H for k, b in body.items()}
    out["cerv"] = d.xanchor[model.mj.joint("cervical_flex").id].copy() / H   # where the neck turns
    out["met3"] = np.asarray(model.anth.landmarks["met3"], float) / H
    for k, j in PIVOTS.items():
        out[f"pivot.{k}"] = d.xanchor[model.mj.joint(j).id].copy() / H
    return out


def offset_subject(doc: dict, offsets: dict | None) -> Subject:
    """The measured subject with its rig corrected as a retarget corrects it: every joint the
    offsets name (a calibrated table's ``calibration.rig_offsets`` of the subject's sex) moved
    from the rig's bone head by its offset (left side; the right side mirrored), the rest
    alignment taken on the corrected rig. Without offsets: the rig as it is."""
    if not offsets:
        return Subject.from_doc(doc)
    j = doc["measurement"]["joints"]
    over = {k: np.asarray(j[f"{k}.L"], float) + np.asarray(e["offset_m"], float) for k, e in offsets.items()}
    return Subject.from_doc(doc, override=over)


def mpfb_points(sub: Subject) -> dict:
    """The subject's joints (canonical frame, H): the rig's, or the override's where it has one."""
    out = {k: sub.joint(k) for k in ("hjc", "kjc", "ajc", "sjc", "ejc", "wjc", "met3", "sc", "mtp1", "mtp5")}
    out["mtp"] = 0.5 * (out.pop("mtp1") + out.pop("mtp5"))
    out["cerv"] = sub.spine_bone("neck01")
    out["midh"] = np.array([0.0, 0.0, out["hjc"][2]])
    return out


def rig_offsets(sex: str) -> dict | None:
    """The per-joint rig offsets of the anthropometry table in force (None: it has none)."""
    from titere_motion import tables
    return tables.load("anthropometry").get("calibration", {}).get("rig_offsets", {}).get(sex)


def _unit(v):
    return v / np.linalg.norm(v)


def _seg_dist(p, a, b):
    ab = b - a
    t = np.clip((p - a) @ ab / (ab @ ab), 0.0, 1.0)
    return float(np.linalg.norm(p - (a + t * ab)))


def residuals(model, sub: Subject) -> dict:
    """joint -> {residual_m, bound_m, canonical_H, mpfb_H} at the model's stature."""
    H = model.profile.stature_m
    c = canonical_points(model)
    m = mpfb_points(sub)
    shift = m["midh"] - c["midh"]
    posed = {k: c[k] + shift for k in TRUNK}
    for k in PIVOTS:
        posed[f"pivot.{k}"] = c[f"pivot.{k}"] + shift
    bound = {k: float(np.linalg.norm(posed[k] - m[k])) for k in TRUNK}
    for chain in (LEG, ARM):
        for a, b in zip(chain[:-1], chain[1:]):
            lc = np.linalg.norm(c[b] - c[a])
            posed[b] = posed[a] + lc * _unit(m[b] - m[a])
            bound[b] = bound[a] + abs(lc - float(np.linalg.norm(m[b] - m[a])))
    # foot: turn the canonical ankle-to-MTP vector about the vertical to MPFB2's heading
    vc, vm = c["mtp"] - c["ajc"], m["mtp"] - m["ajc"]
    yaw = np.arctan2(vm[0], -vm[1]) - np.arctan2(vc[0], -vc[1])
    cz, sz = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    posed["mtp"] = posed["ajc"] + Rz @ vc
    bound["mtp"] = bound["ajc"] + float(np.linalg.norm(Rz @ vc - vm))
    spine = sub.spine()
    out = {}
    for k in JOINT_ORDER:
        if k.startswith("pivot."):
            p = posed[k]
            r = min(_seg_dist(p, a, b) for a, b in zip(spine[:-1], spine[1:]))
            out[k] = {"residual_m": r * H, "bound_m": r * H, "canonical_H": c[k].tolist(), "mpfb_H": None}
        else:
            r = float(np.linalg.norm(posed[k] - m[k]))
            out[k] = {"residual_m": r * H, "bound_m": max(bound[k], r) * H, "canonical_H": c[k].tolist(),
                      "mpfb_H": m[k].tolist()}
    return out


def lengths(model, sub: Subject) -> dict:
    """Segment lengths (H) of the model and of MPFB2, and their ratio."""
    c, m = canonical_points(model), mpfb_points(sub)
    segs = {"thigh": ("hjc", "kjc"), "shank": ("kjc", "ajc"), "upper_arm": ("sjc", "ejc"),
            "forearm": ("ejc", "wjc"), "hand": ("wjc", "met3")}
    out = {}
    for k, (a, b) in segs.items():
        lc, lm = float(np.linalg.norm(c[b] - c[a])), float(np.linalg.norm(m[b] - m[a]))
        out[k] = {"canonical_H": lc, "mpfb_H": lm, "ratio": lc / lm}
    return out


PLAUSIBILITY = ("hip_joint_separation", "shoulder_joint_separation", "thigh", "shank", "upper_arm", "forearm",
                "hand", "upper_arm_to_forearm", "hand_to_forearm", "thigh_to_shank")
RATIOS = ("upper_arm_to_forearm", "hand_to_forearm", "thigh_to_shank")


def proportions(model) -> dict:
    """The quantities of the anatomical plausibility screen: joint centre separations and
    segment lengths (fractions of stature) and two length ratios, at the model's rest."""
    c = canonical_points(model)
    L = lambda a, b: float(np.linalg.norm(c[b] - c[a]))  # noqa: E731
    out = {"hip_joint_separation": 2.0 * abs(float(c["hjc"][0] - c["midh"][0])),
           "shoulder_joint_separation": 2.0 * abs(float(c["sjc"][0] - c["midh"][0])),
           "thigh": L("hjc", "kjc"), "shank": L("kjc", "ajc"), "upper_arm": L("sjc", "ejc"),
           "forearm": L("ejc", "wjc"), "hand": L("wjc", "met3")}
    out["upper_arm_to_forearm"] = out["upper_arm"] / out["forearm"]
    out["hand_to_forearm"] = out["hand"] / out["forearm"]
    out["thigh_to_shank"] = out["thigh"] / out["shank"]
    return out


def plausibility(model, reference, rel_tol: float, absolute: dict | None = None,
                 quantities=PLAUSIBILITY) -> dict:
    """Anatomical plausibility of a (calibrated) skeleton: each quantity of ``proportions``
    within ``rel_tol`` of the same quantity of the anatomical ``reference`` model (the default
    tables), or, for a quantity ``absolute`` bounds ({name: [lo, hi]}), within those bounds.
    Lengths are reported in m at the model's stature as well (``value_m``)."""
    H = model.profile.stature_m
    p, r = proportions(model), proportions(reference)
    absolute = absolute or {}
    q = {}
    for k in quantities:
        dev = p[k] / r[k] - 1.0
        if k in absolute:
            lo, hi = absolute[k]
            ok = lo <= p[k] <= hi
            row = {"value": p[k], "reference": r[k], "rel_dev": dev, "bounds": [lo, hi]}
        else:
            ok = abs(dev) <= rel_tol
            row = {"value": p[k], "reference": r[k], "rel_dev": dev}
        row["verdict"] = "PASS" if ok else "FAIL"
        if k not in RATIOS:
            row["value_m"], row["reference_m"] = p[k] * H, r[k] * H
        q[k] = row
    worst = max(q, key=lambda k: abs(q[k]["rel_dev"]))
    return {"rel_tol": rel_tol, "quantities": q, "worst": worst, "worst_rel_dev": q[worst]["rel_dev"],
            "verdict": "PASS" if all(v["verdict"] == "PASS" for v in q.values()) else "FAIL"}


def gate(res: dict, limit_m: float) -> dict:
    """PASS / FAIL per joint and overall, worst joint first in ``worst``."""
    rows = {k: {"residual_m": v["residual_m"], "verdict": "PASS" if v["residual_m"] <= limit_m else "FAIL"}
            for k, v in res.items()}
    worst = max(res, key=lambda k: res[k]["residual_m"])
    return {"limit_m": limit_m, "joints": rows, "worst": worst, "worst_m": res[worst]["residual_m"],
            "verdict": "PASS" if all(r["verdict"] == "PASS" for r in rows.values()) else "FAIL"}
