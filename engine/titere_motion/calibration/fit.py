"""Fit the canonical skeleton's geometry to a measured MPFB2 human (design section 5.1).

Input: the measurement JSON per subject (``tools/mpfb2_measure.py``, metres, Blender frame).
Output: the calibrated anthropometry table (``anthropometry_mpfb@N``), a full table in the
shape of ``anthropometry@2`` that the model reads unchanged, plus two blocks only a calibrated
table has (``geometry.joint_pivots``, ``geometry.sites``).

What changes (fractions of stature H, per sex) and from what:

* segment lengths (thigh, shank, upper arm, forearm, hand: rig joint to rig joint; foot: heel to
  toe tip of the skin), written as the de Leva rows' ``length_mm`` at the rows' reference
  stature, so the model scales them as before; masses, centres of mass and radii of gyration
  stay de Leva's, applied to the new lengths;
* the trunk: the cervical joint above the mid-hip at the rig's neck joint; the lower, middle
  and upper trunk rows keep de Leva's proportions inside that distance; the head row is the rest
  of the stature;
* widths and heights the model estimated: hip and shoulder half widths, the shoulder joint below
  the cervical joint, the ankle height, the sternoclavicular joint;
* the foot (ankle, metatarsophalangeal line, heel and metatarsal-head support points, from the
  skin's footprint and the rig's toe joints) and the palm's depth;
* where the lumbar, thoracic and cervical joints turn (``joint_pivots``: the rig's spine at the
  height of each joint, which lies behind the trunk axis);
* the contact sites a body lies on (``sites``: sacrum, upper back, occiput), at the skin.

Rest alignment. The canonical rest stands with the trunk upright and the shoulder joints over
the hip joints. MPFB2's rest leans a little; the measurement is turned about the medio-lateral
axis through the mid-hip until its shoulder joints are over its hip joints (``trunk_rest_deg``,
recorded; a retarget applies the same rest rotation). Limb directions do not matter (MPFB2's
rest is an A-pose): limbs are compared by length.

Pure function of (measurement, base table): ``table_bytes`` is what ``fit --check`` compares
with the committed table.

Which joints. The design keeps the anatomical ISB skeleton as the truth and MPFB2 as the
calibrated skin (sections 2, 4 and 5.1). An anatomical set (``"joints": "anatomical"`` in its
manifest, mpfb2@2) gives every Subject the anatomical joint centres of ``anatomy.joints`` in place
of the rig's (``Subject.from_doc(doc, override=...)``), and ``calibrated_table`` records each
joint's method and the per-joint offset that corrects the rig (``calibration.rig_offsets``).
Without them the fit follows the rig's bone heads (mpfb2@1, superseded: its residual gate passed
by construction and its joints were not anatomical).
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from titere_motion.paths import DATA

CAL_DIR = DATA / "calibration"
SEXES = ("male", "female")
ROUND_H = 1e-5
MEASUREMENT_FORMAT = "titere.mpfb2-measurement/1"
MEASUREMENT_FORMAT_2 = "titere.mpfb2-measurement/2"     # format 1 plus the anatomical facts and envelopes
MEASUREMENT_FORMATS = (MEASUREMENT_FORMAT, MEASUREMENT_FORMAT_2)
TRUNK_ROWS = ("lower_trunk", "middle_trunk", "upper_trunk")
# patches of the contact sites, as in the model (fractions of H): half widths and half heights
UPPER_BACK_PATCH = {"half_x_H": 0.05, "half_z_H": 0.04}
SACRUM_PATCH = {"half_x_H": 0.03, "z_from_midh_H": (0.0, 0.05)}
OCCIPUT_REGION = {"half_x_H": 0.03, "from_cervicale": 0.2}
BAR_PATCH = {"half_x_H": 0.05, "above_shoulder_H": 0.015, "z_tol_H": 0.004}
HEEL_BAND_FL = (0.03, 0.13)
MT_BAND_FL = 0.03


def rh(x: float) -> float:
    v = round(float(x) / ROUND_H) * ROUND_H
    v = float(f"{v:.5f}")
    return 0.0 if v == 0 else v


def load_measurement(path) -> dict:
    doc = json.loads(Path(path).read_text())
    if doc.get("format") not in MEASUREMENT_FORMATS:
        raise ValueError(f"{path}: not a {' or '.join(MEASUREMENT_FORMATS)} file")
    if doc.get("subject") not in SEXES:
        raise ValueError(f"{path}: unknown subject {doc.get('subject')!r}")
    return doc


def rot_x(phi: float) -> np.ndarray:
    c, s = math.cos(phi), math.sin(phi)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


@dataclass
class Subject:
    """A measured human in the canonical frame: x from the midline, y from the mid-hip, z from
    the floor (the lowest skin point), all over stature H, the trunk turned to the canonical
    rest (shoulder joints over the hip joints)."""

    sex: str
    H: float                 # skin height, m
    floor: float             # z of the lowest skin point, m
    midh_raw: np.ndarray     # mid-hip, raw frame, m
    phi: float               # rest rotation about +x through the mid-hip (rad); -phi > 0: turned backward
    meas: dict               # the measurement block
    override: dict | None = None   # joint -> left-side point (m, raw frame) replacing the rig's joint

    @classmethod
    def from_doc(cls, doc: dict, override: dict | None = None) -> "Subject":
        """The subject with the rig's joints, or with ``override`` (anatomical joint centres,
        left side, mirrored for the right) in place of the rig's where it names a joint."""
        m = doc["measurement"]
        floor = m["skin"]["z_min_m"]
        H = m["skin"]["z_max_m"] - floor
        ov = {k: np.asarray(v, float) for k, v in (override or {}).items()}

        def pair(k):
            if k in ov:
                return ov[k], ov[k] * np.array([-1.0, 1.0, 1.0])
            return np.array(m["joints"][f"{k}.L"]), np.array(m["joints"][f"{k}.R"])

        midh = 0.5 * sum(pair("hjc"))
        sh = 0.5 * sum(pair("sjc")) - midh
        phi = math.atan2(sh[1], sh[2])        # turning by phi about +x brings the shoulders over the hips
        return cls(doc["subject"], float(H), float(floor), midh, phi, m, ov or None)

    def canon(self, p) -> np.ndarray:
        """Raw point (m) -> canonical frame (H): turned about the mid-hip, then shifted."""
        q = rot_x(self.phi) @ (np.asarray(p, float) - self.midh_raw)
        return np.array([q[0], q[1], q[2] + self.midh_raw[2] - self.floor]) / self.H

    def joint(self, name: str) -> np.ndarray:
        """A sided joint (left), averaged with the mirrored right side; the override's point
        when it names the joint."""
        if self.override is not None and name in self.override:
            return self.canon(self.override[name])
        L = self.canon(self.meas["joints"][f"{name}.L"])
        R = self.canon(self.meas["joints"][f"{name}.R"]) * np.array([-1.0, 1.0, 1.0])
        return 0.5 * (L + R)

    def rig_joint(self, name: str) -> np.ndarray:
        """The rig's joint (left, averaged with the mirrored right), whatever the override."""
        L = self.canon(self.meas["joints"][f"{name}.L"])
        R = self.canon(self.meas["joints"][f"{name}.R"]) * np.array([-1.0, 1.0, 1.0])
        return 0.5 * (L + R)

    def spine(self) -> np.ndarray:
        """The rig's spine and neck joints, pelvis to skull (canonical frame)."""
        return np.array([self.canon(e["head"]) for e in self.meas["spine"] if "head" in e])

    def spine_bone(self, bone: str) -> np.ndarray:
        for e in self.meas["spine"]:
            if e["bone"] == bone and "head" in e:
                return self.canon(e["head"])
        raise KeyError(bone)

    def spine_y_at(self, z: float) -> float:
        """y of the rig's spine polyline at height z (canonical frame), linear between joints."""
        s = self.spine()
        for a, b in zip(s[:-1], s[1:]):
            if min(a[2], b[2]) <= z <= max(a[2], b[2]) and b[2] != a[2]:
                t = (z - a[2]) / (b[2] - a[2])
                return float(a[1] + t * (b[1] - a[1]))
        raise ValueError(f"height {z:.4f} H is outside the rig's spine")

    def posterior_points(self) -> np.ndarray:
        """Cells of the posterior height map as canonical points (|x| at the cell's inner edge,
        the cell's largest y, its middle z), turned to the canonical rest."""
        g = self.meas["posterior"]
        pts = []
        for i, row in enumerate(g["max_y"]):
            z = g["z0_m"] + (i + 0.5) * g["z_bin_m"]
            for jx, y in enumerate(row):
                if y is not None:
                    pts.append(self.canon([jx * g["lateral_bin_m"], y, z]))
        return np.array(pts)

    def posterior_max(self, half_x: float, z0: float, z1: float) -> tuple[float, float]:
        """(largest y, its z) of the skin with |x| < half_x and z in [z0, z1] (canonical, H)."""
        p = self.posterior_points()
        m = (p[:, 0] < half_x) & (p[:, 2] >= z0) & (p[:, 2] <= z1)
        if not m.any():
            raise ValueError("no skin in the region")
        k = int(np.argmax(np.where(m, p[:, 1], -np.inf)))
        return float(p[k, 1]), float(p[k, 2])


def fitted_geometry(sub: Subject) -> dict:
    """Every fitted quantity of one subject (fractions of H unless named otherwise)."""
    J = sub.joint
    L = lambda a, b: float(np.linalg.norm(J(a) - J(b)))  # noqa: E731
    foot = sub.meas["foot"]
    FL = foot["length_m"]
    loc = foot["local"]
    out = {
        "thigh": L("hjc", "kjc"), "shank": L("kjc", "ajc"), "upper_arm": L("sjc", "ejc"),
        "forearm": L("ejc", "wjc"), "hand": L("wjc", "met3"), "foot": FL / sub.H,
        "ankle_height": loc["ankle"][2] / sub.H,
        "hip_half_width": float(J("hjc")[0]),
        "shoulder_half_width": float(J("sjc")[0]),
    }
    # vertical stack of the canonical rest: legs straight under the hips
    z_hjc = out["ankle_height"] + out["shank"] + out["thigh"]
    cerv = sub.spine_bone("neck01")
    out["trunk"] = float(cerv[2] - J("hjc")[2])            # mid-hip to the cervical joint
    z_cerv = z_hjc + out["trunk"]
    out["head"] = 1.0 - z_cerv
    out["shoulder_below_cervicale"] = float(cerv[2] - J("sjc")[2])
    sc = J("sc")
    out["sc_lateral"] = float(sc[0])
    out["sc_anterior"] = float(-sc[1])
    out["sc_above_shoulder"] = float(sc[2] - J("sjc")[2])
    out["z_hjc"] = z_hjc
    out["z_cerv"] = z_cerv
    out["cervical_pivot_posterior"] = float(cerv[1])
    out["trunk_rest_deg"] = math.degrees(-sub.phi)
    # foot, in fractions of its length; lateral from the line through the ankle
    a_lat = loc["ankle"][1]
    out["ankle_from_heel_FL"] = loc["ankle"][0] / FL
    out["mtp_from_heel_FL"] = 0.5 * (loc["mtp1"][0] + loc["mtp5"][0]) / FL
    rows = np.array(foot["footprint"]["rows"], float)

    def band(lo, hi):
        m = (rows[:, 0] >= lo * FL) & (rows[:, 0] < hi * FL)
        if not m.any():
            raise ValueError(f"no footprint between {lo} and {hi} FL")
        return rows[m]

    h = band(*HEEL_BAND_FL)
    out["heel_half_spread_FL"] = (h[:, 2].max() - h[:, 1].min()) / 2.0 / FL
    out["heel_centre_lateral_FL"] = ((h[:, 2].max() + h[:, 1].min()) / 2.0 - a_lat) / FL
    for k, edge in (("mt1", "min"), ("mt5", "max")):
        f = loc["mtp1" if k == "mt1" else "mtp5"][0] / FL
        b = band(f - MT_BAND_FL, f + MT_BAND_FL)
        lat = b[:, 1].min() if edge == "min" else b[:, 2].max()
        out[f"{k}_from_heel_FL"] = f
        out[f"{k}_lateral_FL"] = (lat - a_lat) / FL
    palm = sub.meas["palm"]
    out["palm_center_palmar"] = palm["palmar_m"] / palm["hand_length_m"]
    return out


def trunk_split(base: dict, sex: str) -> tuple[float, float, float]:
    """de Leva's lower, middle and upper trunk rows as fractions of their sum."""
    seg = base["segments"]
    v = [seg[r][sex]["length_mm"] for r in TRUNK_ROWS]
    s = sum(v)
    return tuple(x / s for x in v)


def subject_fit(sub: Subject, base: dict) -> dict:
    """fitted_geometry plus the quantities that need the trunk split: pivots and sites."""
    g = fitted_geometry(sub)
    lo, mid, _ = trunk_split(base, sub.sex)
    z_omph = g["z_hjc"] + lo * g["trunk"]
    z_xyph = z_omph + mid * g["trunk"]
    z_sjc = g["z_cerv"] - g["shoulder_below_cervicale"]
    hj = sub.joint("hjc")[2]                      # the measured hip height (legs apart)
    to_meas = hj - g["z_hjc"]                     # canonical height -> measured height
    g["lumbar_pivot_posterior"] = sub.spine_y_at(z_omph + to_meas)
    g["thoracic_pivot_posterior"] = sub.spine_y_at(z_xyph + to_meas)
    # sites: the skin a flat pad touches, around the site's patch
    zu = 0.5 * (z_xyph + z_sjc)
    y, _ = sub.posterior_max(UPPER_BACK_PATCH["half_x_H"], zu + to_meas - UPPER_BACK_PATCH["half_z_H"],
                             zu + to_meas + UPPER_BACK_PATCH["half_z_H"])
    g["upper_back_posterior"] = y
    z0, z1 = SACRUM_PATCH["z_from_midh_H"]
    y, _ = sub.posterior_max(SACRUM_PATCH["half_x_H"], hj + z0, hj + z1)
    g["sacrum_posterior"] = y
    # where a barbell rests on the upper back: the skin over the upper trapezius at the model's
    # bar patch (|x| = 0.05 H, 0.015 H above the shoulder joints)
    zb = z_sjc + BAR_PATCH["above_shoulder_H"] + to_meas
    p = sub.posterior_points()
    dx = sub.meas["posterior"]["lateral_bin_m"] / sub.H
    x = BAR_PATCH["half_x_H"]
    sel = (p[:, 0] <= x) & (x < p[:, 0] + dx) & (np.abs(p[:, 2] - zb) <= BAR_PATCH["z_tol_H"])
    if not sel.any():
        raise ValueError("no skin under the bar patch")
    g["bar_behind_shoulder"] = float(p[sel, 1].max())
    head = g["head"]
    y, z = sub.posterior_max(OCCIPUT_REGION["half_x_H"], g["z_cerv"] + to_meas + OCCIPUT_REGION["from_cervicale"] * head,
                             1.0)
    g["occiput_posterior"] = y
    g["occiput_from_cervicale"] = (z - to_meas - g["z_cerv"]) / head
    return g


def calibrated_table(base: dict, subjects: dict, measurement_sha: dict, name: str, version: int,
                     calibration: str, anatomical: dict | None = None) -> dict:
    """The calibrated anthropometry table from the base table and one Subject per sex.

    ``anatomical`` (sex -> ``anatomy.joints``): the subjects carry those anatomical joint
    centres (``Subject.from_doc(doc, override=...)``); the table records each joint's method and
    the per-joint offset of the rig a retarget applies (``calibration.rig_offsets``). Without it
    the table follows the rig's joints (calibration mpfb2@1)."""
    t = _calibrated_table(base, subjects, measurement_sha, name, version, calibration)
    if anatomical is not None:
        _anatomical_blocks(t, base, subjects, anatomical, calibration)
    return t


def _anatomical_blocks(t: dict, base: dict, subjects: dict, anatomical: dict, calibration: str) -> None:
    from titere_motion.calibration import anatomy, landmarks
    t["description"] = t["description"].replace(
        "segment lengths (length_mm at the rows' reference stature) measured on the MPFB2 rig and skin",
        "segment lengths (length_mm at the rows' reference stature) between the anatomical joint centres "
        "estimated on the MPFB2 skin and rig (calibration.joint_methods)")
    geo = t["geometry"]
    note = f"anatomical joint centres of the MPFB2 athletes, calibration {calibration}"
    geo["hip_half_width_H"]["note"] = note + ": the base table's anatomical estimate (the skin has no pelvic landmarks), checked against the skin's lateral tissue (calibration.hip_check)"
    geo["shoulder_half_width_H"]["note"] = note + ": centres of the deltoid caps"
    geo["shoulder_below_cervicale_H"]["note"] = note + ": the deltoid caps' centres below the rig's lowest neck joint"
    for row in t["segments"].values():
        row["length_note"] = ("length between the anatomical joint centres estimated on the MPFB2 athletes "
                              "(calibration), scaled to the reference stature; the other values are the source's")
    bones = dict(landmarks.SIDED_JOINTS)
    offs, methods, hip = {}, {}, {}
    for sex, jts in sorted(anatomical.items()):
        H = anatomy.skin_height(subjects[sex].meas)
        o = anatomy.offsets(jts)
        offs[sex] = {k: {"bone": f"{bones[k]}.L", "offset_m": landmarks.r(o[k]), "offset_H": [rh(x / H) for x in o[k]]}
                     for k in sorted(o) if float(np.linalg.norm(o[k])) > 0.0}
        methods[sex] = {k: jts[k]["method"] for k in sorted(jts)}
        est, rig = anatomy.hip_check(subjects[sex].meas, jts["hjc"]["point"][0]), \
            anatomy.hip_check(subjects[sex].meas, jts["hjc"]["rig"][0])
        hip[sex] = {"anatomical": {k: (rh(v) if isinstance(v, float) else v) for k, v in est.items()},
                    "rig": {k: (rh(v) if isinstance(v, float) else v) for k, v in rig.items()}}
    cal = t["calibration"]
    cal["joints"] = "anatomical"
    cal["joint_methods"] = methods
    cal["rig_offsets"] = offs
    cal["hip_check"] = hip
    cal["mpfb2_skin_height_m"] = {sex: landmarks.r(anatomy.skin_height(subjects[sex].meas)) for sex in sorted(subjects)}
    cal["note"] = cal["note"] + (
        "; joints: the canonical joints are anatomical joint centres estimated on the MPFB2 skin and rig "
        "(joint_methods); rig_offsets: per joint, the anatomical centre minus the rig's bone head (left side, "
        "MPFB2 rest frame, metres at the MPFB2 skin height mpfb2_skin_height_m, and in H; the right side is the "
        "x-mirror); a retarget moves every rig bone end at that joint by it before copying rotations; "
        "hip_check: soft tissue and bone lateral of the hip joint centre at its height (skin x minus joint x, "
        f"in H), which must hold the greater trochanter (at least {anatomy.GT_LATERAL_MIN_H} H)")


def _calibrated_table(base: dict, subjects: dict, measurement_sha: dict, name: str, version: int,
                      calibration: str) -> dict:
    t = copy.deepcopy(base)
    fits = {sex: subject_fit(sub, base) for sex, sub in subjects.items()}
    t["table"] = name
    t["version"] = version
    t["description"] = (
        "Calibrated anthropometry of the canonical skeleton against the MPFB2 athletes "
        f"(calibration {calibration}; design section 5.1), opt-in: the model reads it only when the "
        "calibration switch selects it. Built by titere_motion.calibration.fit from the measurement "
        f"files listed in 'calibration' and {base['table']}@{base['version']}, which it copies except: "
        "segment lengths (length_mm at the rows' reference stature) measured on the MPFB2 rig and "
        "skin; the trunk rows keep de Leva's proportions inside the measured mid-hip to cervical "
        "distance and the head row is the rest of the stature; masses, centres of mass and radii of "
        "gyration stay de Leva's on the new lengths; the geometry entries marked 'mpfb2' are "
        "measured; joint_pivots and sites are only in calibrated tables. Fractions of stature H.")
    rs = t["reference_subjects"]
    seg = t["segments"]
    for sex, g in fits.items():
        ref_mm = rs[sex]["stature_m"] * 1000.0
        lengths = {"thigh": g["thigh"], "shank": g["shank"], "upper_arm": g["upper_arm"],
                   "forearm": g["forearm"], "hand": g["hand"], "foot": g["foot"], "head": g["head"]}
        split = trunk_split(base, sex)
        for row, frac in zip(TRUNK_ROWS, split):
            lengths[row] = frac * g["trunk"]
        for row, val in lengths.items():
            seg[row][sex]["length_mm"] = round(val * ref_mm, 2)
    for row in seg.values():
        row["length_basis"] = "own"
        row["length_note"] = ("length measured on the MPFB2 athletes (calibration), scaled to the "
                              "reference stature; the other values are the source's")
    geo = t["geometry"]
    note = f"measured on the MPFB2 athletes, calibration {calibration}"

    def per_sex(key, fmt=rh):
        return {sex: fmt(fits[sex][key]) for sex in SEXES}

    geo["thigh_to_shank"] = {"male": None, "female": None, "basis": "own",
                             "note": "null: the thigh and shank rows carry the measured lengths"}
    geo["ankle_height_H"] = {**per_sex("ankle_height"), "basis": "own", "note": note + ": rig ankle joint above the lowest skin point"}
    geo["hip_half_width_H"] = {**per_sex("hip_half_width"), "basis": "own", "note": note + ": rig hip joints"}
    geo["shoulder_half_width_H"] = {**per_sex("shoulder_half_width"), "basis": "own", "note": note + ": rig shoulder joints"}
    geo["shoulder_below_cervicale_H"] = {**per_sex("shoulder_below_cervicale"), "basis": "own",
                                         "note": note + ": rig shoulder joints below the rig's lowest neck joint"}
    sc = geo["sternoclavicular"]
    for k, key in (("lateral_H", "sc_lateral"), ("anterior_H", "sc_anterior"), ("above_shoulder_H", "sc_above_shoulder")):
        sc[k] = per_sex(key)
    sc["note"] = sc["note"] + "; " + note + ": rig clavicle joint (values per sex)"
    f = geo["foot"]
    for k in ("ankle_from_heel_FL", "mtp_from_heel_FL"):
        f[k] = per_sex(k)
    f["heel_points"] = {"from_heel_FL": f["heel_points"]["from_heel_FL"], "half_spread_FL": per_sex("heel_half_spread_FL")}
    f["mt1_head"] = {"from_heel_FL": per_sex("mt1_from_heel_FL"), "lateral_FL": per_sex("mt1_lateral_FL")}
    f["mt5_head"] = {"from_heel_FL": per_sex("mt5_from_heel_FL"), "lateral_FL": per_sex("mt5_lateral_FL")}
    f["note"] = f["note"] + "; " + note + " (values per sex): ankle and metatarsophalangeal joints of the rig, heel points and metatarsal heads at the edges of the skin's footprint (within 5 mm of the floor)"
    geo["hand"]["palm_center_palmar"] = per_sex("palm_center_palmar")
    geo["hand"]["note"] = geo["hand"]["note"] + "; palm_center_palmar " + note + " (per sex): the palmar skin's distance from the wrist-to-third-knuckle axis"
    geo["joint_pivots"] = {
        "basis": "own",
        "note": note + ". Where the spine's joints turn: offsets (lateral, posterior, up) in H from the joint's landmark (lumbar: omphalion level, thoracic: xiphion level, cervical: the cervical joint), the rig's spine at that height. Only calibrated tables have this block; without it every joint turns at its landmark.",
        "lumbar": {sex: [0.0, rh(fits[sex]["lumbar_pivot_posterior"]), 0.0] for sex in SEXES},
        "thoracic": {sex: [0.0, rh(fits[sex]["thoracic_pivot_posterior"]), 0.0] for sex in SEXES},
        "cervical": {sex: [0.0, rh(fits[sex]["cervical_pivot_posterior"]), 0.0] for sex in SEXES},
    }
    geo["sites"] = {
        "basis": "own",
        "note": note + ". Contact sites a body lies on, at the skin: the most posterior skin within the site's patch (sacrum: |x| < 0.03 H, from the mid-hip to 0.05 H above; upper back: |x| < 0.05 H, +-0.04 H about the site's height), and for the occiput the most posterior point of the skull, its height as a fraction of the cervical joint to vertex distance. Only calibrated tables have this block; without it the model's own estimates apply (sacrum 0.06 H behind and 0.025 H above the mid-hip, upper back 0.065 H, occiput 0.045 H behind at 0.45).",
        "sacrum": {"posterior_H": per_sex("sacrum_posterior"), "above_midh_H": {s: 0.025 for s in SEXES}},
        "upper_back": {"posterior_H": per_sex("upper_back_posterior")},
        "occiput": {"posterior_H": per_sex("occiput_posterior"), "from_cervicale": per_sex("occiput_from_cervicale")},
        "upper_back_bar": {"half_x_H": BAR_PATCH["half_x_H"], "above_shoulder_H": BAR_PATCH["above_shoulder_H"],
                           "behind_shoulder_H": per_sex("bar_behind_shoulder"),
                           "note": "where a barbell rests on the upper back (replaces model_geometry contact_patches.upper_back_bar): two points at +-half_x_H, above_shoulder_H above the shoulder joints and behind them at the skin (the most posterior skin in the measurement's 1 cm column holding that |x|, within 0.004 H of that height)"},
    }
    t["calibration"] = {
        "name": calibration,
        "base_table": f"{base['table']}@{base['version']}",
        "measurements": measurement_sha,
        "trunk_rest_deg": per_sex("trunk_rest_deg", lambda x: round(float(x), 3)),
        "note": "trunk_rest_deg: the rest rotation (about the medio-lateral axis through the mid-hip, positive = the trunk turned backward) that brings the MPFB2 rest's shoulder joints over its hip joints; a retarget applies it to the MPFB2 rest",
    }
    return t


def table_bytes(table: dict) -> bytes:
    """Committed form of a calibrated table: sorted keys, two-space indent, ASCII, newline."""
    return (json.dumps(table, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("ascii")
