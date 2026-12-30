"""The calibrated canonical skeleton (TITERE_CALIBRATION=mpfb2@2): anatomical joint centres of the
measured MPFB2 athletes; against the rig corrected by the set's per-joint offsets it passes the
residual gate, and it stays a sound model (mass, stature, flat feet, rigid bones, no unexpected
overlaps at rest beyond the reviewed allow-list)."""

import json

import mujoco
import numpy as np
import pytest

from handbuilt import custom
from titere_motion import tables
from titere_motion.calibration import fit, residual, switch
from titere_motion.gates import collision, geometry
from titere_motion.gates.context import Context
from titere_motion.model import build_model, profile

SET = "mpfb2@2"
PROFILES = ("male", "female")


@pytest.fixture(autouse=True)
def calibrated(monkeypatch):
    monkeypatch.setenv(switch.ENV, SET)
    yield


def doc(sex):
    return fit.load_measurement(fit.CAL_DIR / switch.manifest(SET)["measurements"][sex])


def subject(sex):
    """The measured rig as it is."""
    return fit.Subject.from_doc(doc(sex))


def corrected(sex):
    """The measured rig corrected by the calibrated table's per-joint offsets."""
    return residual.offset_subject(doc(sex), residual.rig_offsets(sex))


@pytest.mark.parametrize("prof", PROFILES)
def test_every_joint_is_within_the_residual_gate_of_the_corrected_mpfb2_rig(prof):
    limit = switch.manifest(SET)["gate"]["joint_residual_max_m"]["value"]
    assert limit == 0.015                                              # design 5.1
    res = residual.residuals(build_model(prof), corrected(prof))
    assert set(res) == set(residual.JOINT_ORDER)
    for k, v in res.items():
        assert v["residual_m"] <= limit, (k, v["residual_m"])
    assert residual.gate(res, limit)["verdict"] == "PASS"


@pytest.mark.parametrize("prof", PROFILES)
def test_the_default_skeleton_fails_the_same_gate(prof, monkeypatch):
    """The gate has teeth: the uncalibrated (de Leva + own estimates) skeleton misses the MPFB2
    joints by several centimetres."""
    monkeypatch.delenv(switch.ENV)
    res = residual.residuals(build_model(prof), subject(prof))
    g = residual.gate(res, 0.015)
    assert g["verdict"] == "FAIL" and g["worst_m"] > 0.05


@pytest.mark.parametrize("prof", PROFILES)
def test_segment_lengths_are_the_corrected_rig_lengths(prof):
    for k, v in residual.lengths(build_model(prof), corrected(prof)).items():
        assert v["ratio"] == pytest.approx(1.0, abs=1e-4), k


@pytest.mark.parametrize("prof", PROFILES)
def test_mass_and_stature_are_the_profiles(prof):
    m = build_model(prof)
    p = profile(prof)
    assert m.body_mass == pytest.approx(p.mass_kg, abs=1e-6)
    assert m.anth.landmarks["vert"][2] == pytest.approx(p.stature_m, abs=1e-9)


@pytest.mark.parametrize("prof", PROFILES)
def test_rest_pose_soles_are_flat_on_the_floor(prof):
    m = build_model(prof)
    d = m.forward(m.rest_qpos())
    for side in ("L", "R"):
        z = [m.world(d, b, p)[2] for b, p in m.patch(f"sole.{side}")]
        assert max(abs(v) for v in z) < 1e-9


@pytest.mark.parametrize("prof", PROFILES)
def test_rest_pose_proxies_only_overlap_where_the_allow_list_says(prof):
    m = build_model(prof)
    d = m.forward(m.rest_qpos(), d=mujoco.MjData(m.mj))
    ft = np.zeros(6)
    bg = m.body_geoms
    bad = []
    for a in range(len(bg)):
        for b in range(a + 1, len(bg)):
            (g1, s1), (g2, s2) = bg[a], bg[b]
            if s1 == s2:
                continue
            dist = mujoco.mj_geomDistance(m.mj, d, g1, g2, 0.05, ft)
            allowed, mx = collision.self_allowance(s1, s2)
            limit = (np.inf if mx is None else mx) if allowed else 0.01
            if -dist > limit:
                bad.append((m.mj.geom(g1).name, m.mj.geom(g2).name, round(dist, 4)))
    assert not bad


@pytest.mark.parametrize("prof", PROFILES)
def test_spine_turns_behind_its_landmarks_where_the_rig_bends(prof):
    m = build_model(prof)
    H = m.profile.stature_m
    piv = tables.load("anthropometry")["geometry"]["joint_pivots"]
    for joint, key in (("lumbar_flex", "lumbar"), ("thoracic_flex", "thoracic"), ("cervical_flex", "cervical")):
        pos = m.mj.jnt_pos[m.mj.joint(joint).id]
        assert pos == pytest.approx(np.array(piv[key][prof]) * H, abs=1e-9)
        assert pos[1] > 0                                     # behind the trunk axis


@pytest.mark.parametrize("prof", PROFILES)
def test_bone_lengths_stay_rigid_when_the_spine_turns_about_offset_pivots(prof):
    """Joint centres are where the joints turn: a spine flexed about pivots behind the body
    origins keeps every bone length (the geometry gate measures joint centres, not origins)."""
    frames = [{"lumbar_flex": 30.0 * k, "thoracic_flex": 20.0 * k, "cervical_flex": -20.0 * k}
              for k in np.linspace(0.0, 1.0, 10)]
    mo = custom(prof, frames)
    chk = geometry.run(Context(mo))["checks"]["bone_length"]
    assert chk["status"] == "PASS", chk.get("worst")
    assert chk["worst"] < 1e-9


def test_the_sites_a_body_lies_on_are_at_the_skin():
    """Calibrated sites: the occiput rests closer to the upper back's plane than the model's own
    estimate (0.02 H); the bar patch lies on the skin over the upper trapezius."""
    for prof in PROFILES:
        m = build_model(prof)
        H = m.profile.stature_m
        d = m.forward(m.rest_qpos())
        ub = d.site_xpos[m.sites["upper_back"]]
        oc = d.site_xpos[m.sites["occiput"]]
        gap = (ub[1] - oc[1]) / H
        assert 0.0 < gap < 0.02
        sjc = m.anth.landmarks["sjc"]
        bar = np.array([m.world(d, b, p) for b, p in m.patch("upper_back", bearing=True)])
        cal = tables.load("anthropometry")["geometry"]["sites"]["upper_back_bar"]
        assert np.allclose(bar[:, 1] - sjc[1], cal["behind_shoulder_H"][prof] * H)
        assert np.allclose(bar[:, 2] - sjc[2], 0.015 * H)


def test_measurement_files_are_what_the_table_names():
    t = tables.load("anthropometry")
    from titere_motion import hashing
    for sex, e in t["calibration"]["measurements"].items():
        p = fit.CAL_DIR / e["file"]
        assert hashing.sha256_hex(p.read_bytes()) == e["sha256"]
        doc = json.loads(p.read_text())
        assert doc["subject"] == sex and doc["format"] == fit.MEASUREMENT_FORMAT_2
