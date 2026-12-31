"""Anatomical joint centres of the MPFB2 athletes (design sections 2, 4 option C, 5.1): the
canonical skeleton keeps anatomical joints, estimated from the measured skin and rig, and the
rig is corrected to them. These tests pin what the skin shows and what each estimate is."""

import json

import numpy as np
import pytest

from titere_motion import tables
from titere_motion.calibration import anatomy, fit, landmarks, switch

SET = "mpfb2@2"
BASE = tables.load("anthropometry", 2)


def doc(sex):
    return json.loads((fit.CAL_DIR / switch.manifest(SET)["measurements"][sex]).read_text())


@pytest.fixture(scope="module", params=fit.SEXES)
def subject(request):
    d = doc(request.param)
    return request.param, d, anatomy.joints(d, BASE)


def test_the_skin_shows_no_epicondyles_malleoli_or_elbow_relief(subject):
    """The MPFB2 skin is smooth: around the knee, the ankle and the elbow its medio-lateral width
    has no maximum of 2 mm or more (the bony prominences an ISB landmark method needs), so those
    joints stay at the rig's joint cubes, and the method says so."""
    sex, d, jts = subject
    prom = d["measurement"]["anatomical"]["prominences"]
    for joint, name in (("kjc", "knee"), ("ajc", "ankle"), ("ejc", "elbow")):
        p = prom[name]
        assert len(p["profile"]) >= 15
        assert p["result"] == {"found": False}
        assert np.allclose(jts[joint]["point"], jts[joint]["rig"])
        assert f"no {name} prominence" in jts[joint]["method"]


def test_the_knee_width_narrows_steadily_from_thigh_to_shank(subject):
    """Finding behind the knee: no epicondylar widening anywhere within 8 cm of the rig's knee."""
    _, d, _ = subject
    w = np.array([p[1] for p in d["measurement"]["anatomical"]["prominences"]["knee"]["profile"]])
    assert w[0] > w[-1]
    assert np.all(np.diff(w) < 0.002)


def test_glenohumeral_centre_from_the_deltoid_cap_and_the_acromion(subject):
    sex, d, jts = subject
    gh = d["measurement"]["anatomical"]["glenohumeral"]
    H = anatomy.skin_height(d["measurement"])
    p = jts["sjc"]["point"]
    assert p[0] == pytest.approx(gh["centre"][0]) and p[1] == pytest.approx(gh["centre"][1])
    assert p[2] == pytest.approx(gh["acromion"]["point"][2] - anatomy.ACROMION_TO_GH_H * H)
    assert gh["rms_m"] < 0.005                   # the cap is close to a sphere
    assert 0.05 < gh["radius_m"] < 0.075
    assert gh["centre"][2] < p[2]                # the sphere's own centre sits lower: not used for height


def test_wrist_centre_is_the_head_of_the_capitate(subject):
    """The rig's wrist bone starts at the end of the forearm, proximal to the carpus: the wrist's
    centre of rotation is 1.8-2.8 cm distal to it, a capitate's length short of the third
    metacarpal's base."""
    _, d, jts = subject
    mc = d["measurement"]["anatomical"]["metacarpal3"]
    b0, b1 = np.array(mc["base"]), np.array(mc["head"])
    assert np.allclose(jts["wjc"]["point"], b0 - anatomy.CAPITATE_TO_MC3 * (b1 - b0))
    fore = jts["wjc"]["rig"] - jts["ejc"]["rig"]
    ahead = float((jts["wjc"]["point"] - jts["wjc"]["rig"]) @ fore / np.linalg.norm(fore))
    assert 0.015 < ahead < 0.028


def test_hip_joint_centre_is_anatomical_and_its_skin_holds_the_trochanter(subject):
    sex, d, jts = subject
    H = anatomy.skin_height(d["measurement"])
    assert jts["hjc"]["point"][0] == pytest.approx(BASE["geometry"]["hip_half_width_H"][sex] * H)
    assert np.allclose(jts["hjc"]["point"][1:], jts["hjc"]["rig"][1:])
    assert anatomy.hip_check(d["measurement"], jts["hjc"]["point"][0])["verdict"] == "PASS"


def test_the_male_rigs_hip_joint_is_too_lateral_for_its_own_skin():
    """MPFB2's male hip joint cube leaves 0.029 H (5.1 cm) of tissue lateral of it at its height,
    less than the femoral head to the lateral greater trochanter alone (0.034 H): not an
    anatomical hip joint centre. The female rig's passes the same check."""
    d = doc("male")
    jts = anatomy.joints(d, BASE)
    rig = anatomy.hip_check(d["measurement"], jts["hjc"]["rig"][0])
    assert rig["verdict"] == "FAIL" and rig["lateral_tissue_H"] == pytest.approx(0.0293, abs=0.0005)
    d = doc("female")
    jts = anatomy.joints(d, BASE)
    assert anatomy.hip_check(d["measurement"], jts["hjc"]["rig"][0])["verdict"] == "PASS"


def test_only_hip_shoulder_and_wrist_move_off_the_rig(subject):
    _, _, jts = subject
    moved = {k for k, v in anatomy.offsets(jts).items() if np.linalg.norm(v) > 0.0}
    assert moved == {"hjc", "sjc", "wjc"}


def test_a_format_1_measurement_has_no_anatomical_facts():
    d = json.loads((fit.CAL_DIR / switch.manifest("mpfb2@1")["measurements"]["male"]).read_text())
    with pytest.raises(ValueError):
        anatomy.joints(d, BASE)


def test_the_glenohumeral_sphere_fit_finds_a_known_sphere():
    rng = np.random.default_rng(1)
    c = np.array([0.2, -0.01, 1.37])
    d = rng.normal(size=(400, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    centre, rad, rms = landmarks.sphere_fit(c + 0.06 * d)
    assert np.allclose(centre, c, atol=1e-9) and rad == pytest.approx(0.06) and rms < 1e-9
