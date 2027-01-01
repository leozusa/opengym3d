"""The anatomical calibration set mpfb2@2 (design sections 2, 4 option C and 5.1).

The canonical skeleton keeps anatomical joint centres estimated on the MPFB2 skin; the rig's
joints are corrected to them by per-joint offsets; the gated residual is the canonical skeleton
against the corrected rig. The anatomical plausibility screen is a hard check on the canonical
side (gate exit 5), now with the thigh-to-shank ratio under the engine's F1a bound."""

import json

import numpy as np
import pytest

from titere_motion import tables
from titere_motion.calibration import __main__ as cli
from titere_motion.calibration import anatomy, fit, residual, switch
from titere_motion.model import build_model, profile

SET = "mpfb2@2"
PROFILES = ("male", "female")


def doc(sex):
    return json.loads((fit.CAL_DIR / switch.manifest(SET)["measurements"][sex]).read_text())


def models(monkeypatch, sex):
    monkeypatch.delenv(switch.ENV, raising=False)
    ref = build_model(profile(sex))
    monkeypatch.setenv(switch.ENV, SET)
    return ref, build_model(profile(sex))


def screen(monkeypatch, sex):
    ref, cal = models(monkeypatch, sex)
    p = switch.manifest(SET)["gate"]["anatomical_plausibility"]
    return residual.plausibility(cal, ref, p["rel_tol"], p["absolute"], tuple(p["quantities"]))


def test_the_set_is_anatomical_and_the_latest():
    man = switch.manifest(SET)
    assert man["joints"] == "anatomical"
    assert switch.resolve("mpfb2") == SET
    old = switch.manifest("mpfb2@1")
    assert old["status"] == "superseded" and old["superseded_by"] == SET
    assert set(man["tables"]) == {"anthropometry", "model_geometry", "collision_allowlist"}


@pytest.mark.parametrize("prof", PROFILES)
def test_the_rig_needs_its_offsets_and_with_them_meets_the_gate(prof, monkeypatch):
    """The anatomical skeleton does not copy the rig: against the rig as it is the gate fails
    (male hip joints 2.2 cm, wrists 2.4 cm; female wrists 1.9 cm). With the table's per-joint
    offsets applied to the measured rig, every joint is within 1.5 cm."""
    _, cal = models(monkeypatch, prof)
    d = doc(prof)
    limit = switch.manifest(SET)["gate"]["joint_residual_max_m"]["value"]
    raw = residual.residuals(cal, fit.Subject.from_doc(d))
    assert residual.gate(raw, limit)["verdict"] == "FAIL"
    assert raw["wjc"]["residual_m"] > 0.015
    if prof == "male":
        assert raw["hjc"]["residual_m"] == pytest.approx(0.0225, abs=0.001)
    after = residual.residuals(cal, residual.offset_subject(d, residual.rig_offsets(prof)))
    g = residual.gate(after, limit)
    assert g["verdict"] == "PASS", g
    assert g["worst"] == "mtp"                                # the structural residual (midline MTP hinge)


@pytest.mark.parametrize("prof", PROFILES)
def test_the_tables_offsets_are_the_measured_anatomical_minus_rig(prof, monkeypatch):
    monkeypatch.setenv(switch.ENV, SET)
    offs = residual.rig_offsets(prof)
    jts = anatomy.joints(doc(prof), tables.load("anthropometry", 2))
    exp = anatomy.offsets(jts)
    assert set(offs) == {"hjc", "sjc", "wjc"}
    for k, e in offs.items():
        assert np.allclose(e["offset_m"], exp[k], atol=1e-5), k
    assert offs["hjc"]["bone"] == "upperleg01.L" and offs["wjc"]["bone"] == "wrist.L"
    cal = tables.load("anthropometry")["calibration"]
    assert cal["joints"] == "anatomical"
    assert set(cal["joint_methods"][prof]) == set(anatomy.JOINTS)


def test_the_screen_bounds_the_thigh_to_shank_ratio_like_the_f1a_model_test():
    p = switch.manifest(SET)["gate"]["anatomical_plausibility"]
    assert p["absolute"]["thigh_to_shank"] == [0.92, 1.05]
    assert "thigh_to_shank" in p["quantities"] and p["rel_tol"] == 0.10
    assert set(p["quantities"]) == set(residual.PLAUSIBILITY)


@pytest.mark.parametrize("prof", PROFILES)
def test_the_reference_skeleton_passes_the_screen(prof, monkeypatch):
    monkeypatch.delenv(switch.ENV, raising=False)
    m = build_model(profile(prof))
    p = switch.manifest(SET)["gate"]["anatomical_plausibility"]
    assert residual.plausibility(m, m, p["rel_tol"], p["absolute"])["verdict"] == "PASS"


def test_the_male_athletes_proportions_fail_the_screen(monkeypatch):
    """Anatomical hip joints (17.9 cm apart, the reference) and an anatomical wrist; what remains
    is the skin's build: glenohumeral centres 43.2 cm apart (+21 %), a short upper arm for its
    forearm (-15 %) and a long hand (+12 %)."""
    q = screen(monkeypatch, "male")["quantities"]
    assert q["hip_joint_separation"]["value_m"] == pytest.approx(0.179, abs=0.001)
    assert q["hip_joint_separation"]["verdict"] == "PASS"
    assert q["shoulder_joint_separation"]["rel_dev"] > 0.18
    assert q["upper_arm_to_forearm"]["rel_dev"] < -0.14
    assert q["hand"]["rel_dev"] > 0.10
    fails = {k for k, v in q.items() if v["verdict"] == "FAIL"}
    assert fails == {"shoulder_joint_separation", "upper_arm_to_forearm", "hand"}


def test_the_female_thigh_to_shank_ratio_stays_outside_the_f1a_bound(monkeypatch):
    """Finding 4: with anatomical joints the female thigh is still 3.8 cm shorter than her shank
    (0.911, F1a bound 0.92-1.05): the knee is the rig's joint cube because the skin has no
    epicondylar relief to place it otherwise, and the hip is at the rig's height. Her widths and
    arm segments pass; her hand is long for her forearm (+12 %)."""
    q = screen(monkeypatch, "female")["quantities"]
    t = q["thigh_to_shank"]
    assert t["value"] == pytest.approx(0.911, abs=0.002)
    assert t["verdict"] == "FAIL" and t["bounds"] == [0.92, 1.05]
    fails = {k for k, v in q.items() if v["verdict"] == "FAIL"}
    assert fails == {"thigh_to_shank", "hand_to_forearm"}


def test_the_gate_command_exits_5_on_the_failed_screen(tmp_path, capsys):
    out = tmp_path / "gate.json"
    assert cli.main(["gate", "--set", SET, "--json", str(out)]) == 5
    text = capsys.readouterr().out
    assert "canonical joints: anatomical" in text and "plausibility after: FAIL" in text
    assert "by construction" not in text
    rep = json.loads(out.read_text())
    for sex in PROFILES:
        row = rep["profiles"][sex]
        assert row["before"]["gate"]["verdict"] == "FAIL"
        assert row["rig"]["gate"]["verdict"] == "FAIL"
        assert row["after"]["gate"]["verdict"] == "PASS"
        assert row["after"]["plausibility"]["verdict"] == "FAIL"


def test_the_set_records_what_blocks_the_default():
    b = {x["id"]: x for x in switch.open_blockers(SET)}
    assert set(b["anatomical_plausibility_fails"]["blocks"]) >= {"default_on", "f3_muscle_mapping"}
    assert "default_on" in b["proxy_coverage_gaps"]["blocks"]
    assert "anatomical_or_rig_joints" not in b and "collision_proxies_not_fitted_to_skin" not in b


# ------------------------------------------------------------------ on the current tables


def test_the_set_is_built_on_the_engines_current_tables():
    """A set built on an older table lacks what the newer one added: every spec then failed to build."""
    for name, ref in switch.manifest(SET)["base_tables"].items():
        assert ref == f"{name}@{tables.load(name, max(tables._versions(name)))['version']}", name
    base, cal = tables.load("model_geometry"), tables.load("model_geometry_mpfb")
    assert set(cal) >= set(base) and set(cal["contact_sites"]["sites"]) == set(base["contact_sites"]["sites"])
    assert cal["props"] == base["props"] and cal["contact_outward"] == base["contact_outward"]
    assert tables.load("collision_allowlist_mpfb")["prop"] == tables.load("collision_allowlist")["prop"]


@pytest.mark.parametrize("slug", ["example_back_squat", "example_bird_dog", "example_box_squat", "example_sit_up"])
def test_specs_build_and_place_their_contacts_under_the_set(slug, monkeypatch):
    from titere_motion import paths, resolve
    from titere_motion.solver import problem as pm
    from titere_motion.solver.solve import Solver
    monkeypatch.setenv(switch.ENV, SET)
    for prof in PROFILES:
        s = Solver(pm.build(resolve.resolve_slug(slug, paths.discover(None, env={})), prof))
        assert s.model.calibration == SET and s.limits


@pytest.mark.parametrize("prof", PROFILES)
def test_contact_patches_lie_on_the_fitted_proxies_as_on_the_default_ones(prof, monkeypatch):
    from titere_motion import skeleton
    from titere_motion.calibration.proxies import _surface_distance

    def off(m):
        d = m.forward(m.rest_qpos())
        H, out = m.profile.stature_m, {}
        for name, e in skeleton.contact_sites().items():
            full = f"{name}.L" if e["sided"] else name
            caps = []
            for g, seg in m.body_geoms:
                if seg == m.site_segment(full):
                    h, R = m.mj.geom_size[g][1], d.geom_xmat[g].reshape(3, 3)
                    ends = (d.geom_xpos[g] - h * R[:, 2], d.geom_xpos[g] + h * R[:, 2]) if m.mj.geom_type[g] == 3 \
                        else (d.geom_xpos[g], None)
                    caps.append((seg, "", *ends, m.mj.geom_size[g][0]))
            dist = [_surface_distance(m.world(d, b, p), caps) / H for b, p in m.patch(full)]
            out[name] = (min(dist), max(dist))
        return out

    ref, cal = models(monkeypatch, prof)
    was, now = off(ref), off(cal)
    lying = {k for k, e in skeleton.contact_sites().items() if "level_with" in e}
    assert lying == {"tailbone", "lower_back"}
    for name in set(was) - lying:
        # the patch moves as one flat piece: no point deeper in the segment than by default, the
        # farthest at most 2.5 cm further out (a forearm that tapers under it)
        assert now[name][0] > was[name][0] - 0.001, (name, was[name], now[name])
        assert now[name][1] < was[name][1] + 0.015, (name, was[name], now[name])
    d = cal.forward(cal.rest_qpos())
    back = {k: np.mean([cal.world(d, b, p)[1] for b, p in cal.patch(k)]) for k in ("sacrum", "tailbone", "lower_back", "upper_back")}
    assert back["tailbone"] == pytest.approx(back["sacrum"], abs=0.002)
    lo, hi = sorted((back["sacrum"], back["upper_back"]))
    assert lo - 0.005 < back["lower_back"] < hi + 0.005
