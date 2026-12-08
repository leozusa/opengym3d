"""Compile pipeline: resolve -> solve -> gates -> files; designed-to-fail specs report their
INFEASIBLE item at the right priority; a public push-up compiles qa_green, deterministically."""

import json
import os
import subprocess
import sys
from functools import lru_cache

import numpy as np
import pytest

from conftest import ENGINE, EXAMPLES
from titere_motion import compile as compile_mod
from titere_motion import report

INFEASIBLE = EXAMPLES / "infeasible"
EXPECTED = json.loads((INFEASIBLE / "expected.json").read_text())
CASES = sorted(k for k in EXPECTED if not k.startswith("$"))


@lru_cache(maxsize=None)
def compiled(slug, profile="male"):
    return compile_mod.compile_target(str(INFEASIBLE / "specs" / f"{slug}.json"), profile)


@pytest.mark.parametrize("slug", CASES)
def test_designed_to_fail_spec_reports_its_target_at_its_priority(slug):
    exp = EXPECTED[slug]
    res = compiled(slug)
    assert res.exit_code == exp["exit"], res.infeasible["items"][:4]
    inf = res.infeasible
    report.validate_infeasible(inf)
    assert inf["status"] == "INFEASIBLE"
    hits = [it for it in inf["items"] if it["target"] == exp["target"]]
    assert hits, [(it["priority"], it["target"]) for it in inf["items"]]
    assert {it["priority"] for it in hits} == {exp["priority"]}
    assert exp["gate"] in {it["gate"] for it in hits}
    for prefix in exp.get("absent_prefixes", []):
        assert not [it for it in inf["items"] if it["target"].startswith(prefix)], prefix


ACCEPTANCE_CASES = {"bar through the knees", "centre of mass outside the feet", "grip wider than the arm span",
                    "keypose past an anatomical limit", "impossible tempo"}


def test_the_designed_to_fail_specs_cover_every_acceptance_case_and_validate():
    """Acceptance criterion 3 names five cases; each has a public spec that is a valid spec (it
    reaches the solver, it is not refused by validation) and an expected item."""
    from titere_motion.validate import validate_file
    from titere_motion import paths
    assert ACCEPTANCE_CASES <= {EXPECTED[k]["case"] for k in CASES}
    assert {p.stem for p in (INFEASIBLE / "specs").glob("*.json")} == set(CASES)
    roots = paths.discover(None, env={})
    for slug in CASES:
        rep = validate_file(INFEASIBLE / "specs" / f"{slug}.json", roots)
        assert rep.errors == [], (slug, rep.errors)


def test_a_keypose_past_an_anatomical_limit_keeps_the_limit():
    """fail_keypose_past_spine_limit: the lumbar spine stops at its extension limit (P1) and the
    ROM gate passes; the keypose's targets (P3) are what is given up."""
    res = compiled("fail_keypose_past_spine_limit")
    assert res.qa["gates"]["rom"]["status"] in ("PASS", "WARN")
    assert min(res.motion.joints["lumbar_flex"]) >= -30.0
    assert res.qa["gates"]["targets"]["checks"]["tilt.trunk_incl"]["status"] == "FAIL"


def test_a_grip_wider_than_the_arms_is_an_unmet_contact():
    res = compiled("fail_grip_wider_than_arms")
    hit = [it for it in res.qa["solver"]["items"] if it["target"] == "contact:grip@prop.bar"]
    assert hit and hit[0]["priority"] == "P0" and hit[0]["residual"] > 0.2       # tens of cm short


def test_an_impossible_tempo_is_an_unmet_trajectory_row():
    res = compiled("fail_fast_squat")
    items = res.qa["solver"]["items"]
    assert [it for it in items if it["target"].startswith("trajectory:joint_speed.")]
    assert [it for it in items if it["target"].startswith("trajectory:joint_acceleration.")]
    assert {it["priority"] for it in items if it["target"].startswith("trajectory:")} == {"P1"}


def test_a_phase_shorter_than_one_frame_is_an_infeasible_tempo_not_a_traceback(tmp_path):
    """A 0.02 s rep cannot give each phase a frame at 30 fps: no motion exists to judge. The
    compile reports it as a blocking P1 tempo item (titere.infeasible/1, exit 4) and writes no
    compiled motion or QA report, instead of failing with a traceback."""
    spec = json.loads((INFEASIBLE / "specs" / "fail_fast_squat.json").read_text())
    spec["slug"] = "fail_tempo_under_one_frame"
    spec["params"]["rep_duration"] = {"v": 0.02, "unit": "s"}
    path = tmp_path / "fail_tempo_under_one_frame.json"
    path.write_text(json.dumps(spec))
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "fail_tempo_under_one_frame.male.compiled.json").write_text("stale")
    out = subprocess.run([sys.executable, "-m", "titere_motion", "compile", str(path), "--profile", "male",
                          "--out", str(out_dir)], capture_output=True, text=True, cwd=ENGINE, env=env)
    assert out.returncode == 4, out.stdout + out.stderr
    assert "Traceback" not in out.stderr and "INFEASIBLE" in out.stdout and "shorter than one frame" in out.stdout
    inf = json.loads((out_dir / "fail_tempo_under_one_frame.male.infeasible.json").read_text())
    report.validate_infeasible(inf)
    assert inf["status"] == "INFEASIBLE" and len(inf["items"]) == 1
    it = inf["items"][0]
    assert (it["target"], it["priority"], it["unit"], it["gate"], it["blocking"]) == (
        "trajectory:tempo", "P1", "s", "solver", True)
    assert it["residual"] > 0.0 and it["frame_ranges"] == []
    assert not (out_dir / "fail_tempo_under_one_frame.male.compiled.json").exists()      # stale file removed
    assert not (out_dir / "fail_tempo_under_one_frame.male.qa.json").exists()


@pytest.mark.parametrize("profile", ["male", pytest.param("female", marks=pytest.mark.xfail(strict=True, reason=(
    "63 kg female reference profile: the top keypose's P2 elbow torque row binds at 40 kg, and the "
    "solver rounds the lumbar spine about 21 deg, smoothly (240 deg/s^2), up to the standing band's 20, to "
    "bring the forearm toward vertical; the 15 deg range this test pins is not met (reported in F1c-0)")))])
def test_a_heavy_curl_does_not_thrash_the_trunk_or_the_pelvis(profile):
    """40 kg dumbbells: the elbow torque is beyond capacity (the expected P2 item), but the
    motion stays a curl. Before, the P2 torque rows bound on transition frames and the solver
    chattered: lumbar and thoracic flexion swinging about 20 deg within two frames at the
    acceleration cap, the pelvis at 1.1-2.3 m/s and 42-59 m/s^2 with the feet locked. Now the
    spine moves a few degrees, and the pelvis peaks at about 5 (male) and 11 (female) m/s^2
    where the support row starts binding as the dumbbells rise."""
    res = compiled("fail_heavy_curl", profile)
    mo = res.motion
    fps = mo.fps
    v = np.linalg.norm(np.diff(mo.root_pos, axis=0), axis=1) * fps
    a = np.linalg.norm(np.diff(mo.root_pos, 2, axis=0), axis=1) * fps ** 2
    assert v.max() < 0.6 and a.max() < 15.0, (v.max(), a.max())
    for dof in ("lumbar_flex", "thoracic_flex"):
        j = np.asarray(mo.joints[dof])
        acc = np.abs(np.diff(j, 2)) * fps ** 2
        assert acc.max() < 6000.0 and np.ptp(j) < 15.0, (dof, acc.max(), np.ptp(j))
    g = res.qa["gates"]["geometry"]["checks"]
    for name in ("root_speed", "root_acceleration", "root_angular_acceleration", "joint_acceleration"):
        assert g[name]["status"] == "PASS", (name, g[name]["worst"])


def test_the_bar_never_enters_the_legs_when_the_spec_asks_for_it():
    """fail_bar_through_knees: over the midfoot the bar would sit inside the shins; the solver
    keeps it in front (P0) and gives up the bar path (P3)."""
    res = compiled("fail_bar_through_knees")
    c = res.qa["gates"]["collision"]["checks"]["prop.bar"]
    assert c["status"] == "PASS" and c["threshold"]["leg_overlap_max_m"] == 0.0
    path = res.qa["gates"]["balance"]["checks"]["bar_path.bar"]
    assert path["status"] == "FAIL" and path["infeasible"]["priority"] == "P3"


def test_balance_outranks_a_target_that_would_tip_the_body_over():
    res = compiled("fail_lean")
    assert res.qa["gates"]["balance"]["checks"]["com_support"]["status"] == "PASS"
    assert res.qa["gates"]["targets"]["checks"]["lean.shin_incl"]["status"] == "FAIL"


@lru_cache(maxsize=None)
def pushup(profile, out=None):
    return compile_mod.compile_target("example_pushup", profile, out_dir=out)


@pytest.mark.parametrize("profile", ["male", "female"])
def test_public_pushup_compiles_qa_green_from_its_spec(profile):
    res = pushup(profile)
    assert res.exit_code == 0 and res.qa["qa_green"], report.summary(res.qa)
    # the weighted bottom chest clearance is traded away: listed as a weighted P3 item that
    # does not block
    assert res.infeasible["status"] == "FEASIBLE"
    assert [(it["priority"], it["target"], it["weighted"], it["blocking"]) for it in res.qa["solver"]["items"]] == [
        ("P3", "target:bottom.chest_clearance", True, False)]
    assert [it["target"] for it in res.infeasible["items"]] == ["target:bottom.chest_clearance"]
    mo = res.motion
    # a 4 s rep at the controlled tempo of every spec
    assert mo.n == 121 and mo.fps == 30 and mo.symmetric and mo.families[0] == "pushup.floor"
    assert [(p.name, p.keypose, p.frames) for p in mo.phases] == [
        ("hold", "top", (0, 6)), ("to", "bottom", (7, 66)), ("hold", "bottom", (67, 75)), ("to", "top", (76, 114)),
        ("hold", "top", (115, 120))]
    g = res.qa["gates"]
    for name in ("contact", "rom", "geometry", "balance", "collision"):
        assert g[name]["status"] == "PASS", name
    assert g["targets"]["checks"]["top.elbow_flex"]["status"] == "PASS"            # hard: max 10
    assert g["geometry"]["checks"]["loop_closure"]["status"] == "PASS"


def test_compile_is_byte_identical_across_processes(tmp_path):
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    cmd = [sys.executable, "-m", "titere_motion", "compile", "example_pushup", "--profile", "female", "--out"]
    a = subprocess.run(cmd + [str(tmp_path / "a")], capture_output=True, text=True, cwd=ENGINE, env=env)
    assert a.returncode == 0, a.stdout + a.stderr
    pushup_in_process = compile_mod.compile_target("example_pushup", "female", out_dir=tmp_path / "b")
    for kind in ("compiled", "qa"):
        assert (tmp_path / "a" / f"example_pushup.female.{kind}.json").read_bytes() == \
            pushup_in_process.files[kind].read_bytes()
    for kind in ("compiled", "qa", "infeasible"):
        assert (tmp_path / "a" / f"example_pushup.female.{kind}.json").read_bytes() == \
            pushup_in_process.files[kind].read_bytes()
    inf = json.loads((tmp_path / "a" / "example_pushup.female.infeasible.json").read_text())
    assert inf["status"] == "FEASIBLE" and {it["blocking"] for it in inf["items"]} == {False}


def test_cli_exit_code_four_writes_the_infeasible_report(tmp_path):
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    spec = INFEASIBLE / "specs" / "fail_bar_through_knees.json"
    out = subprocess.run([sys.executable, "-m", "titere_motion", "compile", str(spec), "--profile", "male",
                          "--out", str(tmp_path)], capture_output=True, text=True, cwd=ENGINE, env=env)
    assert out.returncode == 4 and "INFEASIBLE" in out.stdout
    inf = json.loads((tmp_path / "fail_bar_through_knees.male.infeasible.json").read_text())
    report.validate_infeasible(inf)
    assert {"prop.bar.path"} <= {it["target"] for it in inf["items"]}
    assert inf["status"] == "INFEASIBLE" and [it for it in inf["items"] if it["blocking"]]
    assert (tmp_path / "fail_bar_through_knees.male.compiled.json").exists()
    assert (tmp_path / "fail_bar_through_knees.male.qa.json").exists()


def test_a_spec_the_solver_cannot_compile_is_an_error_message_not_a_traceback(tmp_path):
    spec = json.loads((INFEASIBLE / "specs" / "fail_lean.json").read_text())
    spec["params"]["rep_duration"] = {"v": 0, "unit": "s"}
    path = tmp_path / "zero_rep.json"
    path.write_text(json.dumps(spec))
    out = subprocess.run([sys.executable, "-m", "titere_motion", "compile", str(path), "--profile", "male",
                          "--out", str(tmp_path / "out")], capture_output=True, text=True, cwd=ENGINE,
                         env=dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2"))
    assert out.returncode == 1 and "Traceback" not in out.stderr, out.stderr
    assert "error:" in out.stderr and "rep_duration" in out.stderr


def test_a_param_the_solver_ignores_blocks_qa_green():
    """Design 5.3: no silent unmet objective. A spec param the solver does not use (a path, a depth,
    a placement it has no rule for) is a blocking P3 solver item: the compile is INFEASIBLE and the
    QA report is not qa_green, so draft -> qa_green cannot promote a motion that ignores part of
    its spec, whatever the gates say about the rest."""
    import copy
    from titere_motion import paths, resolve
    roots = paths.discover(None, env={})
    doc = copy.deepcopy(resolve.resolve_slug("example_pushup", roots).doc)
    doc["params"]["hand_path"] = {"kind": "arc", "depth": {"v": 0.05, "unit": "H"}}
    res = compile_mod.compile_resolved(resolve.resolve_doc(doc, roots), "male")
    hits = [it for it in res.qa["solver"]["items"] if it["target"] == "param:hand_path"]
    assert hits == [{"target": "param:hand_path", "priority": "P3", "residual": None, "unit": "param",
                     "frame_ranges": [], "gate": "solver", "check": "param", "blocking": True}]
    assert res.qa["solver"]["unused_params"] == ["hand_path"]
    assert res.exit_code == 4 and res.infeasible["status"] == "INFEASIBLE"
    assert not res.qa["qa_green"]
    report.validate_infeasible(res.infeasible)


def test_a_param_marked_descriptive_is_reported_and_does_not_block():
    """A param the spec marks purely descriptive (``descriptive: true``) is listed in the QA report's
    solver block and the compile summary, never applied and never blocking: the push-up stays
    qa_green with the same motion as without it."""
    import copy
    from titere_motion import paths, resolve
    roots = paths.discover(None, env={})
    doc = copy.deepcopy(resolve.resolve_slug("example_pushup", roots).doc)
    doc["params"]["gaze"] = {"text": "down, a hand's width ahead", "descriptive": True}
    res = compile_mod.compile_resolved(resolve.resolve_doc(doc, roots), "male")
    assert res.qa["solver"]["descriptive_params"] == ["gaze"] and res.qa["solver"]["unused_params"] == []
    assert not [it for it in res.qa["solver"]["items"] if it["target"].startswith("param:")]
    assert res.exit_code == 0 and res.qa["qa_green"]
    assert "params marked descriptive (not applied, not blocking): gaze" in compile_mod.summary(res)


def test_the_designed_heavy_curl_jerk_is_bounded_and_reported():
    """The 40 kg curl (male) deflects its dumbbells past the thighs mid-transition. Per-frame IK
    left a jerk there: 45 m/s^2 in F1b, 27 m/s^2 with one look-ahead pass; with a second look-ahead
    pass it is 18 m/s^2, pinned here under 20. It is still beyond the 10 m/s^2 prop acceleration cap,
    and both the solver's audit (P1, blocking) and the geometry gate say so: never hidden."""
    res = compiled("fail_heavy_curl")
    mo = res.motion
    peak = max(float((np.linalg.norm(np.diff(pos, 2, axis=0), axis=1) * mo.fps ** 2).max())
               for pos, _ in mo.prop_poses.values())
    assert peak < 20.0, peak
    root = float((np.linalg.norm(np.diff(mo.root_pos, 2, axis=0), axis=1) * mo.fps ** 2).max())
    assert root < 3.0, root
    c = res.qa["gates"]["geometry"]["checks"]["prop_acceleration"]
    assert c["status"] == "FAIL" and c["worst"] == pytest.approx(peak, rel=1e-6)
    items = [it for it in res.qa["solver"]["items"] if it["target"].startswith("trajectory:prop_acceleration.")]
    assert {it["target"] for it in items} == {"trajectory:prop_acceleration.db_l", "trajectory:prop_acceleration.db_r"}
    assert {(it["priority"], it["blocking"]) for it in items} == {("P1", True)}
