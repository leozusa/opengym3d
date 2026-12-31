"""What the residual gate of the superseded mpfb2@1 does and does not show (kept: a motion
compiled under it can still be checked, and its tables rebuilt).

mpfb2@1 takes the canonical joints from the MPFB2 rig, so its residual gate passes by
construction (zero at every copied joint). The anatomical plausibility check compares the
calibrated skeleton with the engine's anatomical skeleton (the default tables: de Leva 1996
segment lengths, the model's own ISB joint estimates), so the calibration report is not only
self-referential. These tests pin the measured facts: the anatomical skeleton misses the rig by
6-8 cm, and the rig-following skeleton is anatomically implausible where it follows the rig.
The set also records the open blockers that keep it opt-in (T4)."""

import pytest

from titere_motion.calibration import __main__ as cli
from titere_motion.calibration import fit, residual, switch
from titere_motion.model import build_model, profile

SET = "mpfb2@1"
PROFILES = ("male", "female")


def subject(sex):
    man = switch.manifest(SET)
    return fit.Subject.from_doc(fit.load_measurement(fit.CAL_DIR / man["measurements"][sex]))


def models(monkeypatch, sex):
    monkeypatch.delenv(switch.ENV, raising=False)
    ref = build_model(profile(sex))
    monkeypatch.setenv(switch.ENV, SET)
    cal = build_model(profile(sex))
    return ref, cal


def test_the_set_declares_the_plausibility_band_as_policy():
    p = switch.manifest(SET)["gate"]["anatomical_plausibility"]
    assert p["rel_tol"] == 0.10 and p["basis"] == "policy"
    assert set(p["quantities"]) == set(residual.PLAUSIBILITY) - {"thigh_to_shank"}


@pytest.mark.parametrize("prof", PROFILES)
def test_the_residual_gate_passes_because_the_table_copies_the_rig(prof, monkeypatch):
    """Every joint but the MTP line is copied from the rig (residual 0 by construction); the
    anatomical skeleton misses the same joints by 6-8 cm at worst."""
    ref, cal = models(monkeypatch, prof)
    sub = subject(prof)
    after = residual.residuals(cal, sub)
    copied = [k for k in residual.JOINT_ORDER if k != "mtp"]
    assert all(after[k]["residual_m"] < 5e-5 for k in copied)
    before = residual.gate(residual.residuals(ref, sub), 0.015)
    assert before["verdict"] == "FAIL"
    assert 0.06 <= before["worst_m"] <= 0.081


def test_the_reference_skeleton_is_plausible_against_itself(monkeypatch):
    monkeypatch.delenv(switch.ENV, raising=False)
    m = build_model(profile("male"))
    p = residual.plausibility(m, m, 0.10)
    assert p["verdict"] == "PASS"
    assert all(abs(q["rel_dev"]) < 1e-12 for q in p["quantities"].values())


def test_the_rig_following_male_is_anatomically_implausible(monkeypatch):
    """MPFB2 male athlete: hip joints 22.4 cm apart (+25 %), shoulder joints 42.0 cm (+17 %),
    hand 31 % longer for its forearm than de Leva's, upper arm 10 % shorter."""
    ref, cal = models(monkeypatch, "male")
    p = residual.plausibility(cal, ref, 0.10)
    q = p["quantities"]
    assert p["verdict"] == "FAIL"
    assert q["hip_joint_separation"]["value_m"] == pytest.approx(0.224, abs=0.001)
    assert q["shoulder_joint_separation"]["value_m"] == pytest.approx(0.420, abs=0.001)
    assert q["hip_joint_separation"]["rel_dev"] > 0.2
    assert q["shoulder_joint_separation"]["rel_dev"] > 0.15
    assert q["hand_to_forearm"]["rel_dev"] > 0.25
    assert q["upper_arm"]["rel_dev"] < -0.09
    fails = {k for k, v in q.items() if v["verdict"] == "FAIL"}
    assert {"hip_joint_separation", "shoulder_joint_separation", "hand", "hand_to_forearm"} <= fails


def test_the_rig_following_female_is_implausible_in_the_hand_and_forearm(monkeypatch):
    """MPFB2 female athlete: widths within the band, but the forearm 3 cm (12 %) shorter and the
    hand 40 % longer for its forearm."""
    ref, cal = models(monkeypatch, "female")
    p = residual.plausibility(cal, ref, 0.10)
    q = p["quantities"]
    assert p["verdict"] == "FAIL"
    assert q["hip_joint_separation"]["verdict"] == "PASS"
    assert q["shoulder_joint_separation"]["verdict"] == "PASS"
    assert q["forearm"]["rel_dev"] < -0.10 and q["forearm"]["verdict"] == "FAIL"
    assert q["hand_to_forearm"]["rel_dev"] > 0.35


def test_the_gate_command_reports_both_and_exits_5_on_implausible_anatomy(tmp_path, capsys):
    """Residual gate PASS (by construction) and plausibility FAIL: exit 5, not 0."""
    out = tmp_path / "gate.json"
    code = cli.main(["gate", "--set", SET, "--json", str(out)])
    text = capsys.readouterr().out
    assert code == 5
    assert "plausibility after: FAIL" in text
    assert "residual gate passes by construction" in text
    import json
    rep = json.loads(out.read_text())
    for sex in PROFILES:
        row = rep["profiles"][sex]
        assert row["after"]["gate"]["verdict"] == "PASS"
        assert row["after"]["plausibility"]["verdict"] == "FAIL"
        assert row["before"]["plausibility"]["verdict"] == "PASS"


def test_the_collision_proxy_gap_blocks_the_default_and_the_render_acceptance():
    """T4: the capsules are not fitted to the MPFB2 skin (male thigh skin about 3 cm outside the
    capsule), so the collision gate can pass while the rendered bar or leg interpenetrates."""
    b = {x["id"]: x for x in switch.open_blockers(SET)}
    cp = b["collision_proxies_not_fitted_to_skin"]
    assert set(cp["blocks"]) >= {"default_on", "f2_render_acceptance"}
    assert "anatomical_or_rig_joints" in b                     # the owner's choice, before F3 too
    assert set(b["anatomical_or_rig_joints"]["blocks"]) >= {"default_on", "f3_muscle_mapping"}
