"""Collision proxies fitted to the measured MPFB2 skin (owner policy T4: the bar can never pass
through the knees). The calibrated capsules contain the skin that is drawn; the default ones
leave the rendered thigh several centimetres outside, so a bar could sink into the drawn knee
while the collision gate passed."""

import mujoco
import numpy as np
import pytest

from titere_motion import tables
from titere_motion.calibration import __main__ as cli
from titere_motion.calibration import proxies, switch
from titere_motion.model import build_model, profile
from titere_motion.model.anthropometry import anthropometry_from_table

SET = "mpfb2@2"
PROFILES = ("male", "female")
CONTAINED = ("femur", "pelvis", "lumbar", "thorax", "head", "humerus", "ulna")


@pytest.fixture(scope="module")
def subjects():
    return cli.subjects(SET)


def skin_on(table, sex, subjects):
    """The measured skin (canonical rest, metres, left side and trunk) on a skeleton table."""
    prof = profile(sex)
    H = prof.stature_m
    lm = {k: v / H for k, v in anthropometry_from_table(table, prof).landmarks.items()}
    s = subjects[sex]
    return {k: v * H for k, v in proxies.canonical_skin(s["doc"], s["subject"], s["joints"], lm).items()}


def model_capsules(m):
    """[(segment, a, b, radius)] of a model's body proxies at rest (world, m)."""
    d = m.forward(m.rest_qpos(), d=mujoco.MjData(m.mj))
    out = []
    for g, seg in m.body_geoms:
        R = d.geom_xmat[g].reshape(3, 3)
        c = d.geom_xpos[g]
        if m.mj.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
            out.append((seg, c, None, float(m.mj.geom_size[g][0])))
        else:
            h = float(m.mj.geom_size[g][1])
            out.append((seg, c - h * R[:, 2], c + h * R[:, 2], float(m.mj.geom_size[g][0])))
    return out


def outside(points, caps):
    return proxies.outside_depth(points, [(s, "", a, b, r) for s, a, b, r in caps])


@pytest.mark.parametrize("prof", PROFILES)
def test_the_calibrated_model_contains_the_measured_skin(prof, subjects, monkeypatch):
    """Every measured skin point of the thighs, trunk, head and arms lies inside a capsule of the
    calibrated MuJoCo model (to 1 mm), and the shank skin within 8 cm of the knee too."""
    monkeypatch.setenv(switch.ENV, SET)
    m = build_model(profile(prof))
    skin = skin_on(tables.load("anthropometry"), prof, subjects)
    caps = model_capsules(m)
    for body in CONTAINED:
        assert outside(skin[body], caps).max() <= 0.001, body
    knee = m.anth.landmarks["kjc"]
    shank = skin["tibia"][np.abs(skin["tibia"][:, 2] - knee[2]) < 0.08]
    assert len(shank) > 50 and outside(shank, caps).max() <= 0.001


@pytest.mark.parametrize("prof", PROFILES)
def test_the_default_capsules_leave_the_drawn_thigh_outside(prof, subjects, monkeypatch):
    """The same skin on the default skeleton: the default thigh capsules leave it 4-6 cm outside."""
    monkeypatch.delenv(switch.ENV, raising=False)
    m = build_model(profile(prof))
    skin = skin_on(tables.load("anthropometry", 2), prof, subjects)
    assert outside(skin["femur"], model_capsules(m)).max() > 0.04


def bar_at_the_knee(m, skin, depth):
    """The barbell across the front of the knees, its surface ``depth`` m inside the drawn skin at
    the most anterior skin point within 3 cm of the knee joint's height."""
    knee = m.anth.landmarks["kjc"]
    pts = np.vstack([skin["femur"], skin["tibia"]])
    near = pts[np.abs(pts[:, 2] - knee[2]) < 0.03]
    front = near[np.argmin(near[:, 1])]
    r = m.props["bar"].data["geoms"][0][3]
    centre = np.array([0.0, front[1] - r + depth, front[2]])
    d = m.forward(m.rest_qpos(), {"bar": (centre, np.array([1.0, 0.0, 0.0, 0.0]))}, d=mujoco.MjData(m.mj))
    shaft = m.props["bar"].geoms["shaft"]
    ft = np.zeros(6)
    legs = [g for g, seg in m.body_geoms if seg.split(".")[0] in ("femur", "tibia")]
    return min(mujoco.mj_geomDistance(m.mj, d, shaft, g, 0.2, ft) for g in legs)


@pytest.mark.parametrize("prof", PROFILES)
def test_a_bar_at_the_drawn_knee_hits_the_calibrated_proxies_only(prof, subjects, monkeypatch):
    """T4: a bar touching the drawn knee already overlaps the calibrated leg capsules (the gate
    allows a barbell no overlap with a leg), and they stand less than 4 cm proud of the knee's
    skin. With the default capsules the same bar sunk 5 mm into the drawn knee is still clear of
    every leg proxy: the gate would have passed a bar through the knees."""
    props = {"bar": {"kind": "barbell", "mass_kg": 20.0}}
    monkeypatch.setenv(switch.ENV, SET)
    cal = build_model(profile(prof), props)
    skin = skin_on(tables.load("anthropometry"), prof, subjects)
    assert bar_at_the_knee(cal, skin, 0.0) < 0.0
    assert bar_at_the_knee(cal, skin, -0.04) > 0.0
    monkeypatch.delenv(switch.ENV)
    ref = build_model(profile(prof), props)
    assert bar_at_the_knee(ref, skin_on(tables.load("anthropometry", 2), prof, subjects), 0.005) > 0.0


def test_capsule_radii_and_offsets_are_per_sex_and_the_trunk_is_banded(monkeypatch):
    monkeypatch.setenv(switch.ENV, SET)
    g = tables.load("model_geometry")
    assert g["table"] == "model_geometry_mpfb"
    caps = g["proxies"]["capsules"]
    assert [c["name"] for c in caps["thorax"]] == ["chest1", "chest2", "chest3"]
    assert [c["name"] for c in caps["femur"]] == [f"thigh_{p}{i}" for p in ("prox", "dist") for i in (1, 2, 3)]
    thigh = caps["femur"][0]
    assert set(thigh["radius"]) == {"male", "female"} and thigh["radius"]["male"] > 0.05
    assert caps["calcaneus"][0]["radius"] == 0.013                     # rests on the sole: not refitted
    cov = g["calibration"]["coverage"]
    assert cov["male"]["femur"]["max_H"] <= 0.0 and cov["male"]["calcaneus"]["max_H"] > 0.0


def test_the_allow_list_review_measures_overlaps_from_the_rest_pose():
    base = {"table": "collision_allowlist", "version": 9, "self": [
        {"pair": ["thorax", "humerus"], "max_overlap_m": 0.04, "basis": "own", "reason": "r"},
        {"pair": ["pelvis", "lumbar"], "max_overlap_m": None, "basis": "own", "reason": "r"}], "prop": []}
    ov = {"male": ({("humerus", "thorax", False): 0.1, ("lumbar", "pelvis", False): 0.2,
                    ("femur", "femur", False): 0.012, ("ulna", "pelvis", False): 0.002}, 1.0)}
    t = proxies.calibrated_allowlist(base, ov, 0.01, "collision_allowlist_test", 1, "t@1")
    by = {tuple(sorted(e["pair"])): e for e in t["self"]}
    assert by[("humerus", "thorax")]["max_overlap_m"] == pytest.approx(0.14)
    assert by[("lumbar", "pelvis")]["max_overlap_m"] is None
    assert by[("femur", "femur")]["max_overlap_m"] == pytest.approx(0.03)
    assert ("pelvis", "ulna") not in by
    assert base["self"][0]["max_overlap_m"] == 0.04                     # the base is not modified


def test_segment_distance():
    z = np.zeros(3)
    x = np.array([1.0, 0.0, 0.0])
    assert proxies.segment_distance(z, x, np.array([0.5, 1.0, 0.0]), np.array([0.5, 2.0, 0.0])) == pytest.approx(1.0)
    assert proxies.segment_distance(z, x, np.array([2.0, 0.0, 0.0]), None) == pytest.approx(1.0)
    assert proxies.segment_distance(z, x, np.array([0.5, -1.0, 1.0]), np.array([0.5, 1.0, 1.0])) == pytest.approx(1.0)
