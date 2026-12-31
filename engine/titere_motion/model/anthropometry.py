"""Subject profiles: segment lengths, masses, centres of mass and inertia from data tables.

A profile is a sex ('male' | 'female', which picks the de Leva 1996 rows and the
own width estimates) plus a stature H and a body mass. Everything is computed in
the standing anatomical pose: world +Z up, the subject faces -Y, its left is +X,
arms hanging with the thumbs forward, feet flat under the hips.

Landmarks are the de Leva endpoints (vert, cerv, xyph, omph, midh, sjc, ejc, wjc,
met3, hjc, kjc, ajc, heel, ttip) plus the model's own (mtp, sc, ac). Sided
landmarks are returned for the left side; the right side is the x-mirror.
"""

from __future__ import annotations

import dataclasses
from functools import lru_cache

import numpy as np

from titere_motion import tables

SEXES = ("male", "female")


@dataclasses.dataclass(frozen=True)
class Profile:
    name: str            # profile id written into compiled motions and reports
    sex: str
    stature_m: float
    mass_kg: float

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


def profile(name: str, stature_m: float | None = None, mass_kg: float | None = None) -> Profile:
    """The table default for 'male' / 'female', optionally with another stature or mass."""
    if name not in SEXES:
        raise ValueError(f"unknown profile {name!r}; expected one of {SEXES}")
    d = tables.load("anthropometry")["profiles"][name]
    h = float(d["stature_m"] if stature_m is None else stature_m)
    m = float(d["mass_kg"] if mass_kg is None else mass_kg)
    if not (1.0 < h < 2.5 and 20.0 < m < 250.0):
        raise ValueError(f"profile outside the model's range: stature {h} m, mass {m} kg")
    return Profile(name, name, h, m)


@dataclasses.dataclass(frozen=True)
class Inertial:
    mass: float
    com: np.ndarray          # world, rest pose
    diag: np.ndarray         # principal moments about world X (medio-lateral), Y (antero-posterior), Z


@dataclasses.dataclass(frozen=True)
class Anthropometry:
    profile: Profile
    landmarks: dict          # name -> np.ndarray (left side for sided landmarks)
    lengths: dict            # segment row -> model length (m)
    inertials: dict          # model body (left side for sided) -> Inertial
    foot: dict               # sole points etc., left side, world
    hand: dict               # palm centre and patch, left side, world

    @property
    def H(self) -> float:
        return self.profile.stature_m


def _row(seg: dict, sex: str) -> dict:
    return seg[sex]


def _inertial(mass, com, length, r_pct, long_axis: str) -> Inertial:
    """de Leva radii (sagittal = about the antero-posterior axis, transverse = about the
    medio-lateral axis, longitudinal = about the segment axis) as world-aligned moments."""
    rs, rt, rl = (mass * (p / 100.0 * length) ** 2 for p in r_pct)
    if long_axis == "z":
        diag = (rt, rs, rl)          # X = medio-lateral, Y = antero-posterior
    elif long_axis == "y":           # foot: long axis antero-posterior; vertical gets sagittal
        diag = (rt, rl, rs)
    else:
        raise ValueError(long_axis)
    return Inertial(float(mass), np.asarray(com, float), np.asarray(diag, float))


def _sx(value, sex: str):
    """A geometry value that is either one number or a per-sex map (calibrated tables)."""
    return value[sex] if isinstance(value, dict) else value


def anthropometry(prof: Profile) -> Anthropometry:
    """The profile's anthropometry from the anthropometry table in force (the calibration
    switch may replace it, so the cache is keyed by the switch too)."""
    from titere_motion.calibration import switch
    return _anthropometry(prof, switch.active())


@lru_cache(maxsize=16)
def _anthropometry(prof: Profile, calibration: str | None) -> Anthropometry:
    return anthropometry_from_table(tables.load("anthropometry"), prof)


def anthropometry_from_table(t: dict, prof: Profile) -> Anthropometry:
    """The profile's anthropometry from an explicit anthropometry table (the calibration fit
    builds the calibrated skeleton before its table is committed)."""
    seg, geo = t["segments"], t["geometry"]
    sex, H, M = prof.sex, prof.stature_m, prof.mass_kg
    ref = t["reference_subjects"][sex]["stature_m"]
    s = H / ref

    def L(name):
        return _row(seg[name], sex)["length_mm"] / 1000.0 * s

    # thigh and shank: the rows as printed, or their hip-to-ankle length split at the knee
    # with the table's thigh-to-shank ratio (geometry.thigh_to_shank)
    ratio = geo["thigh_to_shank"][sex]
    if ratio is None:
        thigh, shank = L("thigh"), L("shank")
    else:
        leg = L("thigh") + L("shank")
        thigh, shank = leg * ratio / (1.0 + ratio), leg / (1.0 + ratio)

    # ---- vertical stack
    z_ajc = geo["ankle_height_H"][sex] * H
    z_kjc = z_ajc + shank
    z_hjc = z_kjc + thigh
    trunk = [L("lower_trunk"), L("middle_trunk"), L("upper_trunk"), L("head")]
    k = (H - z_hjc) / sum(trunk)
    z_omph = z_hjc + k * trunk[0]
    z_xyph = z_omph + k * trunk[1]
    z_cerv = z_xyph + k * trunk[2]
    z_vert = z_cerv + k * trunk[3]
    z_sjc = z_cerv - geo["shoulder_below_cervicale_H"][sex] * H

    x_hip = geo["hip_half_width_H"][sex] * H
    x_sjc = geo["shoulder_half_width_H"][sex] * H
    ua, fa, ha = L("upper_arm"), L("forearm"), L("hand")

    fl = L("foot")
    f = geo["foot"]
    y_heel = _sx(f["ankle_from_heel_FL"], sex) * fl           # heel is behind (+Y) the ankle
    y_mtp = y_heel - _sx(f["mtp_from_heel_FL"], sex) * fl
    y_ttip = y_heel - fl

    P = lambda x, y, z: np.array([x, y, z], float)  # noqa: E731
    lm = {
        "vert": P(0, 0, z_vert), "cerv": P(0, 0, z_cerv), "xyph": P(0, 0, z_xyph),
        "omph": P(0, 0, z_omph), "midh": P(0, 0, z_hjc),
        "sjc": P(x_sjc, 0, z_sjc), "ejc": P(x_sjc, 0, z_sjc - ua), "wjc": P(x_sjc, 0, z_sjc - ua - fa),
        "met3": P(x_sjc, 0, z_sjc - ua - fa - ha),
        "hjc": P(x_hip, 0, z_hjc), "kjc": P(x_hip, 0, z_kjc), "ajc": P(x_hip, 0, z_ajc),
        "heel": P(x_hip, y_heel, 0), "mtp": P(x_hip, y_mtp, 0), "ttip": P(x_hip, y_ttip, 0),
    }
    sc = geo["sternoclavicular"]
    lm["sc"] = P(_sx(sc["lateral_H"], sex) * H, -_sx(sc["anterior_H"], sex) * H,
                 z_sjc + _sx(sc["above_shoulder_H"], sex) * H)
    lm["ac"] = P(x_sjc, 0, z_sjc + _sx(geo["acromioclavicular"]["above_shoulder_H"], sex) * H)
    lm["mtp_joint"] = lm["mtp"] + P(0, 0, 0.013 * H)

    # ---- foot contact points (left foot; +x lateral)
    def foot_pt(from_heel, lateral):
        return P(x_hip + lateral * fl, y_heel - from_heel * fl, 0.0)
    hp = f["heel_points"]
    foot = {
        "heel_med": foot_pt(_sx(hp["from_heel_FL"], sex), -_sx(hp["half_spread_FL"], sex)),
        "heel_lat": foot_pt(_sx(hp["from_heel_FL"], sex), _sx(hp["half_spread_FL"], sex)),
        "mt1_head": foot_pt(_sx(f["mt1_head"]["from_heel_FL"], sex), _sx(f["mt1_head"]["lateral_FL"], sex)),
        "mt5_head": foot_pt(_sx(f["mt5_head"]["from_heel_FL"], sex), _sx(f["mt5_head"]["lateral_FL"], sex)),
        "toe_tip": lm["ttip"].copy(),
        "length": fl,
    }
    foot["heel"] = 0.5 * (foot["heel_med"] + foot["heel_lat"])
    foot["midfoot"] = P(x_hip, y_heel - 0.5 * fl, 0.0)      # half the heel-to-toe length, on the sole
    foot["sole"] = np.mean([foot[k] for k in ("heel_med", "heel_lat", "mt1_head", "mt5_head")], axis=0)

    # ---- hand (left: thumb forward, palm faces medially, i.e. -X)
    hg = geo["hand"]
    palmar = P(-1, 0, 0)
    pc = lm["wjc"] + P(0, 0, -_sx(hg["palm_center_distal"], sex) * ha) + palmar * _sx(hg["palm_center_palmar"], sex) * ha
    patch = [pc + P(0, a * _sx(hg["palm_patch_half_width"], sex) * ha, b * _sx(hg["palm_patch_half_length"], sex) * ha)
             for a in (-1, 1) for b in (-1, 1)]
    hand = {"palm_center": pc, "palm_normal": palmar, "grip_axis": P(0, 1, 0), "patch": patch,
            "length": ha}

    # ---- inertials
    inert = {}

    def along(a, b, pct):
        return lm[a] + pct / 100.0 * (lm[b] - lm[a])

    def put(body, row, a, b, long_axis="z", frac=1.0, com=None):
        r = _row(seg[row], sex)
        length = float(np.linalg.norm(lm[b] - lm[a]))
        c = along(a, b, r["com_pct"]) if com is None else com
        rp = (r["r_sagittal_pct"], r["r_transverse_pct"], r["r_longitudinal_pct"])
        inert[body] = _inertial(frac * r["mass_pct"] / 100.0 * M, c, length, rp, long_axis)

    ms = geo["mass_split"]
    put("head", "head", "vert", "cerv")
    put("pelvis", "lower_trunk", "omph", "midh")
    put("lumbar", "middle_trunk", "xyph", "omph")
    # thorax and the two scapulae share the upper-trunk row; the row's centre of mass is kept
    up = _row(seg["upper_trunk"], sex)
    up_mass = up["mass_pct"] / 100.0 * M
    up_com = along("cerv", "xyph", up["com_pct"])
    sc_mass = ms["upper_trunk"]["scapula_each"] * up_mass
    sc_com_l = 0.5 * (lm["sc"] + lm["ac"])
    sc_com_r = sc_com_l * np.array([-1, 1, 1])
    th_mass = ms["upper_trunk"]["thorax"] * up_mass
    th_com = (up_mass * up_com - sc_mass * (sc_com_l + sc_com_r)) / th_mass
    put("thorax", "upper_trunk", "cerv", "xyph", frac=ms["upper_trunk"]["thorax"], com=th_com)
    inert["scapula"] = Inertial(sc_mass, sc_com_l, np.full(3, sc_mass * (0.03 * H) ** 2))
    put("humerus", "upper_arm", "sjc", "ejc")
    put("ulna", "forearm", "ejc", "wjc", frac=0.5)
    put("radius", "forearm", "ejc", "wjc", frac=0.5)
    put("hand", "hand", "wjc", "met3")
    put("femur", "thigh", "hjc", "kjc")
    put("tibia", "shank", "kjc", "ajc")
    fr = _row(seg["foot"], sex)
    f_mass = fr["mass_pct"] / 100.0 * M
    f_com = along("heel", "ttip", fr["com_pct"]) + P(0, 0, _sx(f["com_height_of_ankle"], sex) * z_ajc)
    split = ms["foot"]
    ta_com = lm["ajc"].copy()
    to_com = 0.5 * (lm["mtp"] + lm["ttip"]) + P(0, 0, 0.006 * H)
    ca_com = (f_mass * f_com - split["talus"] * f_mass * ta_com - split["toes"] * f_mass * to_com) \
        / (split["calcaneus"] * f_mass)
    put("calcaneus", "foot", "heel", "ttip", long_axis="y", frac=split["calcaneus"], com=ca_com)
    for body, c in (("talus", ta_com), ("toes", to_com)):
        mb = split[body] * f_mass
        inert[body] = Inertial(mb, c, np.full(3, mb * (0.02 * H) ** 2))

    # Normalise to the profile mass exactly (the female rows add up to 99.99 %).
    total = sum(i.mass * (2 if b in SIDED_BODIES else 1) for b, i in inert.items())
    f_norm = M / total
    inert = {b: Inertial(i.mass * f_norm, i.com, i.diag * f_norm) for b, i in inert.items()}

    lengths = {"upper_arm": ua, "forearm": fa, "hand": ha, "thigh": thigh, "shank": shank,
               "foot": fl, "trunk_scale": k}
    return Anthropometry(prof, lm, lengths, inert, foot, hand)


SIDED_BODIES = ("scapula", "humerus", "ulna", "radius", "hand", "femur", "tibia", "talus", "calcaneus", "toes")


def mirror(v) -> np.ndarray:
    """Left-side point or vector to the right side (x-mirror)."""
    return np.asarray(v, float) * np.array([-1.0, 1.0, 1.0])
