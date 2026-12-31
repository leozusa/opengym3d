"""Anatomical joint centres of an MPFB2 human, estimated from its measured skin and rig.

The canonical skeleton is the anatomical (ISB) one (design sections 2, 4 option C and 5.1);
MPFB2's rig is the skin's pivot, and its joints are not all anatomical. This module turns a
format-2 measurement (``landmarks.measure_v2``) into one anatomical joint centre per canonical
joint, in the measurement's frame (Blender world, metres, left side), each with the method it
came from. ``fit`` builds the calibrated skeleton from these centres, and the difference to
the rig's joints is the per-joint offset a retarget applies to the rig (``rig_offsets``).

Per joint (the MPFB2 skin is smooth: it has no epicondylar, malleolar or pelvic bony relief, so
landmark methods that need those cannot run; where they cannot, that is recorded):

* glenohumeral (``sjc``): from the humeral head and the acromion. Across the arm, the centre of
  the deltoid cap: the deltoid drapes over the humeral head, so its cap is close to a sphere
  about the head (``landmarks.deltoid_sphere``). Its height: below the skin over the acromion by
  the skin, the acromion, the acromiohumeral interval and the humeral head's radius
  (``ACROMION_TO_GH_H``). The sphere's own centre sits lower (the deltoid is thicker laterally
  than the tissue over the acromion), so only its horizontal position is used.
* hip (``hjc``): pelvic-landmark regressions (Bell et al. 1990, Harrington et al. 2007) need the
  anterior and posterior superior iliac spines, which this skin does not show. The medio-lateral
  position is the engine's anatomical estimate (``hip_half_width_H`` of the base table, the
  reference skeleton); height and depth are the rig's. The skin is the check: the soft tissue and
  bone lateral of the hip joint centre must hold the greater trochanter
  (``GT_LATERAL_MIN_H``); ``hip_check`` reports it for the estimate and for the rig.
* knee, ankle, elbow (``kjc``, ``ajc``, ``ejc``): the midpoint of the epicondyles / malleoli
  (ISB) where the skin shows them as a width maximum near the joint (``landmarks.prominence``);
  otherwise the rig's joint (MakeHuman's joint cube sits in the joint).
* wrist (``wjc``): the centre of rotation of the wrist lies in the head of the capitate
  (Youm et al. 1978), proximal to the third metacarpal's base by the capitate's length, about
  ``CAPITATE_TO_MC3`` of the third metacarpal's length. MPFB2's third metacarpal bone is where
  the bone is; its wrist bone starts at the end of the forearm, proximal to the carpus.
* third knuckle (``met3``), sternoclavicular joint (``sc``), metatarsophalangeal joints and the
  spine: the rig's (its finger, clavicle, toe and spine bones sit where those joints are).
"""

from __future__ import annotations

import numpy as np

# capitate length / third metacarpal length: about 22 mm / 65 mm in adults (own estimate from
# typical bone lengths); the wrist's centre of rotation is in the capitate's head (Youm 1978)
CAPITATE_TO_MC3 = 0.34
# the femoral head centre to the lateral surface of the greater trochanter: the femoral offset
# (about 41 mm) plus the trochanter beyond the shaft axis (about 18 mm), 59 mm at 1.75 m (own
# estimate from typical adult values); skin lateral of a hip joint centre closer than this cuts
# through the trochanter
GT_LATERAL_MIN_H = 0.034
# the skin over the acromion to the glenohumeral centre: skin and subcutaneous tissue (about
# 5 mm), the acromion (8 mm), the acromiohumeral interval (9 mm) and the humeral head's radius
# (24 mm): 46 mm at 1.75 m (own estimate from typical adult values)
ACROMION_TO_GH_H = 0.026
RIG_JOINTS = ("sc", "met3", "mtp1", "mtp5")
JOINTS = ("hjc", "kjc", "ajc", "sjc", "ejc", "wjc", "met3", "sc", "mtp1", "mtp5")
PROMINENT = {"kjc": "knee", "ajc": "ankle", "ejc": "elbow"}


def skin_height(meas: dict) -> float:
    return meas["skin"]["z_max_m"] - meas["skin"]["z_min_m"]


def hip_lateral_skin(meas: dict) -> float:
    """Largest x of the skin at the rig's hip joint height (m)."""
    rows = {round(dz, 5): x for dz, x in meas["anatomical"]["hip_lateral_skin"]["rows"]}
    return float(rows[0.0])


def hip_check(meas: dict, hjc_x: float) -> dict:
    """Lateral tissue (skin x minus joint x, in H) of a hip joint centre at x = hjc_x, and whether
    it holds the greater trochanter."""
    H = skin_height(meas)
    lat = (hip_lateral_skin(meas) - hjc_x) / H
    return {"lateral_tissue_H": lat, "min_H": GT_LATERAL_MIN_H, "verdict": "PASS" if lat >= GT_LATERAL_MIN_H else "FAIL"}


def joints(doc: dict, base: dict) -> dict:
    """{joint: {"point": left-side point (m, measurement frame), "rig": the rig's point, "method":
    text}} for every canonical joint the calibration places."""
    meas = doc["measurement"]
    if "anatomical" not in meas:
        raise ValueError("the measurement has no anatomical block (format 2 is needed)")
    sex = doc["subject"]
    a = meas["anatomical"]
    H = skin_height(meas)
    rig = {k: np.asarray(meas["joints"][f"{k}.L"], float) for k in JOINTS}
    out = {}
    for k in RIG_JOINTS:
        out[k] = {"point": rig[k], "method": "rig joint"}
    gh = a["glenohumeral"]
    c = np.asarray(gh["centre"], float)
    top = float(gh["acromion"]["point"][2])
    out["sjc"] = {"point": np.array([c[0], c[1], top - ACROMION_TO_GH_H * H]),
                  "method": f"across: the centre of the deltoid cap's sphere (radius {gh['radius_m']:.4f} m, rms "
                            f"{gh['rms_m']:.4f} m, {gh['points']} skin points); height: {ACROMION_TO_GH_H} H below the "
                            f"skin over the acromion"}
    mc = a["metacarpal3"]
    b0, b1 = np.asarray(mc["base"], float), np.asarray(mc["head"], float)
    out["wjc"] = {"point": b0 - CAPITATE_TO_MC3 * (b1 - b0),
                  "method": f"head of the capitate: the rig's third metacarpal base, proximal by {CAPITATE_TO_MC3} of its length"}
    hw = base["geometry"]["hip_half_width_H"][sex] * H
    out["hjc"] = {"point": np.array([hw, rig["hjc"][1], rig["hjc"][2]]),
                  "method": f"medio-lateral: the anatomical estimate hip_half_width_H of {base['table']}@{base['version']} "
                            "(no pelvic bony landmarks on this skin); height and depth: the rig's"}
    for k, name in PROMINENT.items():
        p = a["prominences"][name]
        res = p["result"]
        if res["found"]:
            u = np.asarray(p["axis_to"], float) - np.asarray(p["axis_from"], float)
            u /= np.linalg.norm(u)
            out[k] = {"point": rig[k] + res["offset_m"] * u,
                      "method": f"level of the skin's {name} prominence (width maximum {res['width_m']:.4f} m), on the rig's axis"}
        else:
            out[k] = {"point": rig[k],
                      "method": f"rig joint: no {name} prominence on the skin within {p['band_m']} m of it "
                                f"(width profile without a maximum of {p['min_prominence_m']} m)"}
    for k in out:
        out[k]["rig"] = rig[k]
    return out


def offsets(jts: dict) -> dict:
    """{joint: anatomical point - rig point} (m, left side; the right side is the x-mirror)."""
    return {k: v["point"] - v["rig"] for k, v in jts.items()}
