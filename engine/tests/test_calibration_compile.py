"""Compiling with the calibration switch on, and a keypose whose measured value is undefined.

A compiled motion records the calibration set it was compiled under; checking it on another
skeleton (the switch changed in between) is an error, never a verdict on the wrong body. The QA
report of a calibrated compile names the set and the set's open blockers."""

import json
import math
import os
import subprocess
import sys

import pytest

from conftest import ENGINE
from titere_motion import compile as compile_mod
from titere_motion.calibration import switch
from titere_motion.motion import load

SET = "mpfb2@2"
SLUG = "example_lateral_raise"


def test_an_undefined_measure_is_left_out_of_the_reported_keypose_values():
    """The plane of elevation is undefined with the arm below 20 deg (NaN): the QA report lists
    the keypose values that exist instead of failing to write (canonical JSON refuses NaN)."""
    out = compile_mod.measured_report({"bottom": {"shoulder_plane.L": math.nan, "shoulder_abd.L": 12.3456789},
                                       "top": {"shoulder_plane.L": 30.0000001}})
    assert out == {"bottom": {"shoulder_abd.L": 12.345679}, "top": {"shoulder_plane.L": 30.0}}


@pytest.fixture(scope="module")
def calibrated_compile(tmp_path_factory):
    """example_lateral_raise (male) compiled once with TITERE_CALIBRATION=mpfb2@2."""
    out = tmp_path_factory.mktemp("calibrated")
    saved = os.environ.get(switch.ENV)
    os.environ[switch.ENV] = SET
    try:
        res = compile_mod.compile_target(SLUG, "male", out_dir=out)
        text = compile_mod.summary(res)
    finally:
        if saved is None:
            os.environ.pop(switch.ENV, None)
        else:
            os.environ[switch.ENV] = saved
    return res, out, text


def test_calibrated_lateral_raise_compiles_with_the_arms_hanging_below_the_plane_threshold(calibrated_compile):
    res, out, _ = calibrated_compile
    assert res.exit_code in (compile_mod.EXIT_GREEN, compile_mod.EXIT_NOT_GREEN, compile_mod.EXIT_INFEASIBLE)
    assert (out / f"{SLUG}.male.qa.json").exists()
    assert res.qa["model"]["tables"]["anthropometry"].startswith("anthropometry_mpfb@2:")


def test_the_compiled_motion_names_the_calibration_set_it_was_compiled_under(calibrated_compile):
    _, out, _ = calibrated_compile
    path = out / f"{SLUG}.male.compiled.json"
    assert json.loads(path.read_text())["calibration"] == SET
    assert load(path).calibration == SET


def test_the_qa_report_names_the_set_and_its_open_blockers(calibrated_compile):
    """The set's open blockers (the hands and feet outside their proxies, among others): a
    calibrated QA report lists them, and the compile summary prints them, whatever the verdict."""
    res, out, text = calibrated_compile
    cal = json.loads((out / f"{SLUG}.male.qa.json").read_text())["calibration"]
    assert cal["set"] == SET
    ids = [b["id"] for b in cal["open_blockers"]]
    assert "proxy_coverage_gaps" in ids and "anatomical_plausibility_fails" in ids
    assert f"calibration {SET}" in text and "proxy_coverage_gaps" in text


def _check(path, calibration):
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    env.pop(switch.ENV, None)
    if calibration is not None:
        env[switch.ENV] = calibration
    return subprocess.run([sys.executable, "-m", "titere_motion", "check", str(path)],
                          capture_output=True, text=True, cwd=ENGINE, env=env)


def test_checking_a_calibrated_motion_with_the_switch_off_is_an_error(calibrated_compile):
    """T4: the gates must judge the skeleton the motion was solved on. With the switch off the
    default skeleton would put the palm 5 cm off the bar and the sacrum off the pad: a wrong
    FAIL (or, with looser contacts, a wrong PASS). The check refuses instead."""
    _, out, _ = calibrated_compile
    r = _check(out / f"{SLUG}.male.compiled.json", None)
    assert r.returncode == 1, r.stdout
    assert "error:" in r.stderr and SET in r.stderr and switch.ENV in r.stderr
    assert "PASS" not in r.stdout and "FAIL" not in r.stdout


def test_checking_a_calibrated_motion_with_its_switch_judges_it(calibrated_compile):
    res, out, _ = calibrated_compile
    r = _check(out / f"{SLUG}.male.compiled.json", SET)
    assert r.returncode in (0, 2), r.stderr
    assert r.returncode == (0 if res.qa["qa_green"] else 2)
