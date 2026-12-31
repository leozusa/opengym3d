"""Skeleton measures (titere_motion.skeleton.MEASURES) of a batch of poses of a model.

One definition shared by the QA gates (gates.context.Context, a batch = the frames of a
motion) and the solver (a batch = one pose and its finite-difference perturbations), so a
target the solver reaches is the value the gates measure.

Inputs are the kinematics of each pose of the batch: body positions ``xpos`` (B, nbody, 3),
body orientations ``xmat`` (B, nbody, 9), the hinge angles in degrees (name -> (B,)), and
the height of the support surface under the body (B,), used by ``chest_clearance``.
Joint-angle measures equal the model's DOFs because its joints are built on the anatomical
axes; segment orientations and the humerothoracic shoulder angles are computed
geometrically.
"""

from __future__ import annotations

import numpy as np

from titere_motion import skeleton

SIDES = ("L", "R")
# The frontal-plane projection angle is judged only while the thigh (and the shank) project onto the
# frontal plane at least this fraction of their length: thigh within about 53 deg of the vertical.
# Nearer the horizontal the angle grows by foreshortening alone: in a squat with the knee within 2 cm
# of the ankle, sideways, it read -14 deg at 0.6 and -19 at 0.5, against a -20 deg limit, and that
# limit stopped the descent at 86-92 deg of knee flexion.
VALGUS_MIN_PROJECTION = 0.6


def _sag_incl(v):
    """Angle from vertical in the sagittal plane, + forward (-Y); v (B, 3)."""
    return np.degrees(np.arctan2(-v[:, 1], v[:, 2]))


def _from_up(v):
    """Angle (deg) of v (B, 3) from the upward vertical, in 3-D: 0 up, 90 horizontal, 180 down."""
    return np.degrees(np.arctan2(np.linalg.norm(v[:, :2], axis=1), v[:, 2]))


def _capsule_ends(m, g):
    import mujoco
    half = float(m.geom_size[g][1])
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, m.geom_quat[g])
    ax = R.reshape(3, 3)[:, 2]
    c = m.geom_pos[g]
    return int(m.geom_bodyid[g]), c - half * ax, c + half * ax, float(m.geom_size[g][0])


def chest_capsules(model) -> list:
    """[(body id, end a, end b, radius)] of every thorax proxy, in the thorax body frame: the
    default model has one ("thorax:chest"); a calibrated model may stack several over the chest."""
    m = model.mj
    return [_capsule_ends(m, g) for g in range(m.ngeom) if m.geom(g).name.startswith("thorax:")]


def chest_points(model):
    """(body id, end a, end b, radius) of the first thorax proxy (the chest proxy of the default
    model), in the thorax body frame."""
    return chest_capsules(model)[0]


def bench_bar(model, xpos, xmat, centre, bar_radius: float) -> dict:
    """Where a bar is over a body lying on a bench, per pose (B,): ``along``, its centre's distance
    from the midpoint of the shoulder joints along the body's long axis (the thorax axis made
    horizontal; positive toward the head), ``level``, its centre's height along the thorax above
    the xiphoid's level (the thorax origin), and ``gap``, its surface's distance to the chest
    proxy's surface (m). ``xpos`` (B, nbody, 3), ``xmat`` (B, nbody, 9), ``centre`` (B, 3)."""
    seg = model.segments
    caps = chest_capsules(model)
    body = caps[0][0]
    R = xmat[:, body].reshape(-1, 3, 3)
    local = np.einsum("bji,bj->bi", R, centre - xpos[:, body])
    gap = None
    for _, a, e, r in caps:
        ab = e - a
        u = np.clip((local - a) @ ab / (ab @ ab), 0.0, 1.0)
        g = np.linalg.norm(local - (a[None] + u[:, None] * ab[None]), axis=1) - r - bar_radius
        gap = g if gap is None else np.minimum(gap, g)
    sh = 0.5 * (xpos[:, seg["humerus.L"]] + xpos[:, seg["humerus.R"]])
    ax = xmat[:, seg["thorax"]].reshape(-1, 3, 3)[:, :, 2].copy()
    ax[:, 2] = 0.0
    ax /= np.maximum(np.linalg.norm(ax, axis=1, keepdims=True), 1e-9)
    return {"along": np.sum((centre - sh) * ax, axis=1), "level": local[:, 2], "gap": gap}


DUMBBELL_PATH_FIELDS = {
    # a dumbbell press path (solver.problem, params.path):
    # field -> (end of the path, units it accepts, the dumbbell_offsets key it sets)
    "rack_lateral_of_shoulder": ("rack", ("H", "m"), "lateral"),
    "rack_forward": ("rack", ("H", "m"), "forward"),
    "rack_above_shoulder": ("rack", ("H", "m"), "above"),
    "lockout_half_width": ("lockout", ("shoulder_half", "H", "m"), "half_width"),
    "lockout_forward": ("lockout", ("H", "m"), "forward"),
}


def dumbbell_path_progress(dp: dict, axis: str, h: float):
    """Progress (0 at the rack, 1 at the lockout) of a dumbbell's centre along one world axis of
    its press path at progress in height h, or None where the path leaves that axis to the arms
    (lateral, without an exponent for it). Shared by the solver's frame rows
    and the balance gate."""
    if axis == "z":
        return h
    if "horizontal_exponent" in dp:
        return h ** dp["horizontal_exponent"]
    if axis == "x":
        return h ** dp["lateral_exponent"] if "lateral_exponent" in dp else None
    return h


def dumbbell_offsets(model, xpos, centre, side: str) -> dict:
    """Where a dumbbell held on one side is from that side's glenohumeral centre, per pose (B,), in
    world axes (m): ``lateral`` away from the midline, ``forward`` (-Y), ``above`` (+Z), and
    ``half_width``, its centre's distance from the midline (the midpoint of the two shoulder
    joints), away from it. ``xpos`` (B, nbody, 3), ``centre`` (B, 3), ``side`` 'L' or 'R'."""
    seg = model.segments
    lat = 1.0 if side == "L" else -1.0
    sh = xpos[:, seg[f"humerus.{side}"]]
    mid = 0.5 * (xpos[:, seg["humerus.L"]] + xpos[:, seg["humerus.R"]])
    d = centre - sh
    return {"lateral": lat * d[:, 0], "forward": -d[:, 1], "above": d[:, 2],
            "half_width": lat * (centre[:, 0] - mid[:, 0])}


def compute(model, xpos, xmat, joints: dict, surface_z=None, names=None, plane_min_elevation_deg=20.0,
            extra=()) -> dict:
    """measure name (with .L/.R for sided ones) -> (B,) values, degrees or H.

    ``names``: only these measures (all when None). ``extra``: the opt-in measures
    (skeleton.OPT_IN_MEASURES) to compute besides the default ones."""
    B = xpos.shape[0]
    seg = model.segments
    H = model.profile.stature_m
    want = (lambda k: True) if names is None else (lambda k: k in names)
    out = {}

    def pos(s):
        return xpos[:, seg[s]]

    def R(s):
        return xmat[:, seg[s]].reshape(B, 3, 3)

    def J(k):
        return np.asarray(joints[k], float)

    if want("trunk_incl"):
        out["trunk_incl"] = _sag_incl(pos("head") - pos("thorax"))
    if want("pelvis_tilt"):
        out["pelvis_tilt"] = _sag_incl(R("pelvis")[:, :, 2])
    if want("lumbar_flex"):
        out["lumbar_flex"] = J("lumbar_flex")
    if want("cervical_flex"):
        out["cervical_flex"] = J("cervical_flex")
    for m in ("lumbar_lat_bend", "lumbar_axial_rot", "thoracic_flex", *skeleton.SPINE_TURNS):
        if m in extra and m not in out and want(m):
            out[m] = J(m)
    for m in sorted(set(extra) & set(skeleton.SITE_MEASURES)):
        site, axis = skeleton.SITE_MEASURES[m]
        for s in (None,) if site in model.sites else SIDES:
            name = m if s is None else f"{m}.{s}"
            if not want(name):
                continue
            sid = model.sites[site if s is None else f"{site}.{s}"]
            b = int(model.mj.site_bodyid[sid])
            p = xpos[:, b] + xmat[:, b].reshape(B, 3, 3) @ model.mj.site_pos[sid]
            out[name] = {"height": p[:, 2], "forward": -p[:, 1], "lateral": p[:, 0] * (-1.0 if s == "R" else 1.0)}[axis] / H
    if want("body_incl"):
        ankle_mid = 0.5 * (pos("talus.L") + pos("talus.R"))
        sh_mid = 0.5 * (pos("humerus.L") + pos("humerus.R"))
        v = sh_mid - ankle_mid
        out["body_incl"] = np.degrees(np.arctan2(v[:, 2], np.linalg.norm(v[:, :2], axis=1)))
    if want("hip_height"):
        out["hip_height"] = 0.5 * (pos("femur.L")[:, 2] + pos("femur.R")[:, 2]) / H
    if want("chest_clearance"):
        low = None
        for body, a, b, r in chest_capsules(model):
            Rt = xmat[:, body].reshape(B, 3, 3)
            za = (xpos[:, body] + Rt @ a)[:, 2]
            zb = (xpos[:, body] + Rt @ b)[:, 2]
            z = np.minimum(za, zb) - r
            low = z if low is None else np.minimum(low, z)
        s = np.zeros(B) if surface_z is None else np.asarray(surface_z, float)
        out["chest_clearance"] = (low - s) / H
    pelvis_R = R("pelvis")
    thorax_R = R("thorax")
    for s in SIDES:
        lat = 1.0 if s == "L" else -1.0
        for name, val in ((f"hip_flex.{s}", lambda: J(f"hip_flex.{s}")),
                          (f"hip_ext.{s}", lambda: -J(f"hip_flex.{s}")),
                          (f"hip_abd.{s}", lambda: -J(f"hip_add.{s}")),
                          (f"knee_flex.{s}", lambda: J(f"knee_flex.{s}")),
                          (f"ankle_dorsi.{s}", lambda: J(f"ankle_dorsi.{s}")),
                          (f"mtp_ext.{s}", lambda: J(f"mtp_ext.{s}")),
                          (f"elbow_flex.{s}", lambda: J(f"elbow_flex.{s}")),
                          (f"forearm_pro.{s}", lambda: J(f"forearm_pro.{s}")),
                          (f"wrist_flex.{s}", lambda: J(f"wrist_flex.{s}")),
                          (f"wrist_ext.{s}", lambda: -J(f"wrist_flex.{s}")),
                          (f"wrist_ulnar_dev.{s}", lambda: J(f"wrist_dev.{s}")),
                          (f"scap_elev.{s}", lambda: J(f"scap_elevation.{s}")),
                          (f"scap_retract.{s}", lambda: -J(f"scap_abduction.{s}")),
                          # clinical humeral rotation (external +): the plane-of-elevation and axial
                          # Euler angles both turn the arm about its long axis, so neutral is
                          # axial = -plane
                          (f"shoulder_rot.{s}", lambda: -(J(f"gh_plane_of_elevation.{s}") + J(f"gh_axial_rot.{s}"))),
                          (f"shin_incl.{s}", lambda: _sag_incl(pos(f"tibia.{s}") - pos(f"talus.{s}"))),
                          (f"forearm_incl.{s}", lambda: _from_up(pos(f"hand.{s}") - pos(f"ulna.{s}")))):
            if want(name):
                out[name] = val()
        for m in ("hip_rot", "subtalar_inv"):
            if m in extra and want(f"{m}.{s}"):
                out[f"{m}.{s}"] = J(f"{m}.{s}")
        if want(f"knee_valgus.{s}"):
            # frontal-plane projection angle (hip-knee-ankle) in the frontal plane of the pelvis
            # (its medio-lateral axis and the vertical). Undefined (NaN, not judged) when the
            # thigh or shank projection is shorter than VALGUS_MIN_PROJECTION of its length or
            # the thigh or the shin does not point down: a 2-D projection angle has no meaning when the
            # thigh points at the viewer (deep hip flexion).
            hip, knee, ank = pos(f"femur.{s}"), pos(f"tibia.{s}"), pos(f"talus.{s}")
            ml = pelvis_R[:, :, 0].copy()
            ml[:, 2] = 0.0
            nml = np.linalg.norm(ml, axis=1)
            ok = nml >= 1e-6
            ml = ml / np.where(ok, nml, 1.0)[:, None]
            t3, s3 = knee - hip, ank - knee
            th = np.stack([np.sum(t3 * ml, axis=1), t3[:, 2]], axis=1)
            sh = np.stack([np.sum(s3 * ml, axis=1), s3[:, 2]], axis=1)
            ok &= np.linalg.norm(th, axis=1) >= VALGUS_MIN_PROJECTION * np.linalg.norm(t3, axis=1)
            ok &= np.linalg.norm(sh, axis=1) >= VALGUS_MIN_PROJECTION * np.linalg.norm(s3, axis=1)
            ok &= (th[:, 1] < 0) & (sh[:, 1] < 0)          # a shin pointing up reads about 180 deg
            ang = np.degrees(np.arctan2(th[:, 0] * sh[:, 1] - th[:, 1] * sh[:, 0], np.sum(th * sh, axis=1)))
            # thigh then shank turning toward lateral = knee medial = valgus
            out[f"knee_valgus.{s}"] = np.where(ok, ang * lat, np.nan)
        if want(f"knee_over_foot.{s}"):
            # the shank's angle out of the vertical plane through the foot's own direction. Undefined
            # with the foot steeper than 60 deg: it points nowhere on the floor
            def foot(name):
                sid = model.sites[f"{name}.{s}"]
                b = int(model.mj.site_bodyid[sid])
                return xpos[:, b] + xmat[:, b].reshape(B, 3, 3) @ model.mj.site_pos[sid]
            d = 0.5 * (foot("mt1_head") + foot("mt5_head")) - foot("heel")
            flat = np.linalg.norm(d[:, :2], axis=1)
            side = np.stack([-d[:, 1], d[:, 0]], axis=1) / np.maximum(flat, 1e-9)[:, None] * lat    # to its lateral side
            shank = pos(f"tibia.{s}") - pos(f"talus.{s}")
            off = np.sum(shank[:, :2] * side, axis=1) / np.linalg.norm(shank, axis=1)
            out[f"knee_over_foot.{s}"] = np.where(flat >= 0.5 * np.linalg.norm(d, axis=1),
                                                  -np.degrees(np.arcsin(np.clip(off, -1.0, 1.0))), np.nan)
        sh_names = [f"shoulder_{k}.{s}" for k in ("flex", "ext", "abd", "plane")]
        if any(want(k) for k in sh_names):
            # humerothoracic angles, humerus = elbow - glenohumeral centre in the thorax frame
            h = np.einsum("bji,bj->bi", thorax_R, pos(f"ulna.{s}") - pos(f"humerus.{s}"))
            h = h / np.linalg.norm(h, axis=1, keepdims=True)
            fl = np.degrees(np.arctan2(-h[:, 1], -h[:, 2]))
            ab = np.degrees(np.arccos(np.clip(-h[:, 2], -1.0, 1.0)))
            pl = np.where(ab >= plane_min_elevation_deg, np.degrees(np.arctan2(-h[:, 1], lat * h[:, 0])), np.nan)
            for k, v in zip(sh_names, (fl, -fl, ab, pl)):
                if want(k):
                    out[k] = v
    return out
