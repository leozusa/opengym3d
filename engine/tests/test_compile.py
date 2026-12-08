"""Compile pipeline: resolve -> solve -> gates -> files; designed-to-fail specs report their
INFEASIBLE item at the right priority; a public push-up compiles qa_green, deterministically."""

import json
import os
import subprocess
import sys
from functools import lru_cache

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
    # the weighted bottom chest clearance is traded away: listed as a non-blocking P5 item
    assert res.infeasible["status"] == "FEASIBLE"
    assert [(it["priority"], it["target"], it["blocking"]) for it in res.qa["solver"]["items"]] == [
        ("P5", "target:bottom.chest_clearance", False)]
    assert [it["target"] for it in res.infeasible["items"]] == ["target:bottom.chest_clearance"]
    mo = res.motion
    assert mo.n == 91 and mo.fps == 30 and mo.symmetric and mo.families[0] == "pushup.floor"
    assert [(p.name, p.keypose, p.frames) for p in mo.phases] == [
        ("hold", "top", (0, 5)), ("to", "bottom", (6, 45)), ("hold", "bottom", (46, 52)), ("to", "top", (53, 85)),
        ("hold", "top", (86, 90))]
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
