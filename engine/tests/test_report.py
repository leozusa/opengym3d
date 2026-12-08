"""QA report: verdict, INFEASIBLE report for the solver, text summary, byte determinism."""

import copy
import json
import os
import subprocess
import sys

import jsonschema
import pytest

import handbuilt as hb
from conftest import ENGINE, EXAMPLES
from titere_motion import report
from titere_motion.motion import load

MOTIONS = EXAMPLES / "motions"


def test_clean_motion_is_qa_green_and_feasible():
    rep = report.evaluate(hb.squat("female"))
    assert rep["verdict"] == "PASS" and rep["qa_green"] is True
    assert set(rep["gates"]) == {"contact", "rom", "geometry", "balance", "collision", "dynamics", "targets"}
    assert rep["infeasible"] == {"schema": "titere.infeasible/1", "motion_key": "", "slug": "squat",
                                 "profile": "female", "status": "FEASIBLE", "items": []}
    assert rep["model"]["model_key"] == hb.build_model("female").key


def test_warnings_keep_qa_green():
    rep = report.evaluate(hb.squat("male", hip=75.0, knee=70.0, ankle=20.0))
    assert rep["verdict"] == "WARN" and rep["qa_green"] is True and rep["infeasible"]["status"] == "FEASIBLE"


def test_designed_failures_produce_an_ordered_infeasible_report():
    mo = hb.hang("male", offset=(0.0, 0.08, 0.0))     # bar pushed into the thighs, off the palms
    rep = report.evaluate(mo)
    inf = rep["infeasible"]
    assert rep["verdict"] == "FAIL" and not rep["qa_green"] and inf["status"] == "INFEASIBLE"
    prios = [it["priority"] for it in inf["items"]]
    assert prios == sorted(prios) and prios[0] == "P0"
    targets = {it["target"] for it in inf["items"]}
    assert "contact:palm_center.L@prop.bar.shaft" in targets
    assert any(t.startswith("collision:prop.bar") for t in targets)
    grip = next(it for it in inf["items"] if it["target"] == "contact:palm_center.L@prop.bar.shaft")
    assert grip["frame_ranges"] == [[0, 9]] and grip["unit"] == "m" and grip["residual"] > 0.05


def test_infeasible_schema_rejects_malformed_reports():
    good = report.evaluate(hb.lean("male"))["infeasible"]
    assert good["items"][0]["priority"] == "P2"
    report.validate_infeasible(good)
    bad = copy.deepcopy(good)
    bad["items"][0]["priority"] = "P9"
    with pytest.raises(jsonschema.ValidationError):
        report.validate_infeasible(bad)
    bad = copy.deepcopy(good)
    del bad["items"][0]["frame_ranges"]
    with pytest.raises(jsonschema.ValidationError):
        report.validate_infeasible(bad)


def test_infeasible_items_say_whether_they_block_and_only_a_weighted_target_does_not():
    """A weighted keypose target (w < 1) is a P3 target like the design's trunk_incl {v, w}: an
    unmet one is listed at P3 with weighted true and does not block; every other item blocks.
    There is no priority below P4 style."""
    good = report.evaluate(hb.lean("male"))["infeasible"]
    assert {it["blocking"] for it in good["items"]} == {True}
    assert "P5" not in report.PRIORITY_ORDER
    doc = copy.deepcopy(good)
    doc["items"].append({"target": "target:top.body_incl", "priority": "P3", "weighted": True, "residual": 4.8,
                         "unit": "deg", "frame_ranges": [[0, 5]], "gate": "solver", "check": "target",
                         "blocking": False})
    report.validate_infeasible(doc)
    for field, value in (("blocking", True), ("priority", "P5"), ("priority", "P4")):
        bad = copy.deepcopy(doc)
        bad["items"][-1][field] = value
        with pytest.raises(jsonschema.ValidationError):
            report.validate_infeasible(bad)
    bad = copy.deepcopy(doc)
    del bad["items"][-1]["weighted"]                 # a non-blocking item must say it is weighted
    with pytest.raises(jsonschema.ValidationError):
        report.validate_infeasible(bad)
    bad = copy.deepcopy(good)
    del bad["items"][0]["blocking"]
    with pytest.raises(jsonschema.ValidationError):
        report.validate_infeasible(bad)
    only_weighted = copy.deepcopy(doc)
    only_weighted["items"] = only_weighted["items"][-1:]
    only_weighted["status"] = "FEASIBLE"
    report.validate_infeasible(only_weighted)
    only_weighted["status"] = "INFEASIBLE"
    with pytest.raises(jsonschema.ValidationError):
        report.validate_infeasible(only_weighted)


def test_summary_lists_each_gate_and_every_non_pass_check():
    text = report.summary(report.evaluate(hb.lean("male")))
    lines = text.splitlines()
    assert lines[0].startswith("lean [male] 8 frames @ 30 fps: FAIL")
    assert sum(1 for ln in lines if ln.split()[0] in report.GATES) == len(report.GATES) == 7
    assert any("FAIL balance.com_support" in ln for ln in lines)
    assert lines[-1].startswith("  INFEASIBLE: 3 item(s)")


def test_report_bytes_are_identical_across_processes():
    path = MOTIONS / "squat_male.json"
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    outs = [subprocess.run([sys.executable, "-m", "titere_motion", "check", str(path), "--json"],
                           capture_output=True, text=True, cwd=ENGINE, env=env) for _ in range(2)]
    assert all(o.returncode == 0 for o in outs), outs[0].stderr
    assert outs[0].stdout == outs[1].stdout
    assert outs[0].stdout == report.dumps(report.evaluate(load(path))) + "\n"
    assert json.loads(outs[0].stdout)["verdict"] == "PASS"


def test_cli_exit_codes_and_infeasible_file(tmp_path):
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    out = subprocess.run([sys.executable, "-m", "titere_motion", "check", str(MOTIONS / "lean_male.json"),
                          "--out", str(tmp_path / "r.json"), "--infeasible", str(tmp_path / "i.json")],
                         capture_output=True, text=True, cwd=ENGINE, env=env)
    assert out.returncode == 2 and "INFEASIBLE" in out.stdout
    inf = json.loads((tmp_path / "i.json").read_text())
    report.validate_infeasible(inf)
    assert inf["status"] == "INFEASIBLE" and json.loads((tmp_path / "r.json").read_text())["verdict"] == "FAIL"


def test_example_motions_regenerate_to_the_same_bytes(tmp_path):
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    out = subprocess.run([sys.executable, str(EXAMPLES / "make_motions.py"), str(tmp_path)],
                         capture_output=True, text=True, cwd=ENGINE, env=env)
    assert out.returncode == 0, out.stderr
    for p in sorted(MOTIONS.glob("*.json")):
        assert (tmp_path / p.name).read_bytes() == p.read_bytes(), p.name
