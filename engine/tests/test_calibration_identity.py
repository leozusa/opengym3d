"""The calibration set travels with a compiled motion (T4: a motion is judged on the skeleton
it was solved on). Off: nothing is written, the default bytes do not change."""

import pytest

import handbuilt as hb
from titere_motion import report
from titere_motion.calibration import switch
from titere_motion.errors import CalibrationMismatch, MotionError
from titere_motion.gates.context import Context
from titere_motion.model import build_model
from titere_motion.motion.format import CompiledMotion, MotionFormatError

SET = "mpfb2@1"


def frames(n=4):
    return [{"knee_flex.L": 5.0 * i, "knee_flex.R": 5.0 * i} for i in range(n)]


def test_a_model_knows_the_set_it_was_built_with(monkeypatch):
    monkeypatch.delenv(switch.ENV, raising=False)
    assert build_model("male").calibration is None
    monkeypatch.setenv(switch.ENV, SET)
    assert build_model("male").calibration == SET


def test_a_default_motion_writes_no_calibration_field(monkeypatch):
    monkeypatch.delenv(switch.ENV, raising=False)
    mo = hb.custom("male", frames())
    assert mo.calibration is None
    assert "calibration" not in mo.to_dict()          # default compiled bytes are unchanged


def test_a_motion_built_under_the_switch_records_the_set_and_keeps_it(monkeypatch):
    monkeypatch.setenv(switch.ENV, SET)
    mo = hb.custom("male", frames())
    assert mo.calibration == SET
    doc = mo.to_dict()
    assert doc["calibration"] == SET
    assert CompiledMotion.from_dict(doc).calibration == SET


@pytest.mark.parametrize("bad", [7, "", ["mpfb2@1"]])
def test_a_malformed_calibration_field_is_refused(monkeypatch, bad):
    monkeypatch.delenv(switch.ENV, raising=False)
    doc = hb.custom("male", frames()).to_dict()
    doc["calibration"] = bad
    with pytest.raises(MotionFormatError):
        CompiledMotion.from_dict(doc)


def test_a_calibrated_motion_judged_with_the_switch_off_is_refused(monkeypatch):
    monkeypatch.setenv(switch.ENV, SET)
    mo = hb.custom("male", frames())
    monkeypatch.delenv(switch.ENV)
    with pytest.raises(CalibrationMismatch) as e:
        report.evaluate(mo)
    assert isinstance(e.value, MotionError)
    assert SET in str(e.value) and switch.ENV in str(e.value)


def test_a_default_motion_judged_with_the_switch_on_is_refused(monkeypatch):
    monkeypatch.delenv(switch.ENV, raising=False)
    mo = hb.custom("male", frames())
    monkeypatch.setenv(switch.ENV, SET)
    with pytest.raises(CalibrationMismatch):
        Context(mo)


def test_an_explicit_model_of_another_skeleton_is_refused(monkeypatch):
    monkeypatch.delenv(switch.ENV, raising=False)
    mo = hb.custom("male", frames())
    monkeypatch.setenv(switch.ENV, SET)
    other = build_model("male")
    monkeypatch.delenv(switch.ENV)
    with pytest.raises(CalibrationMismatch):
        report.evaluate(mo, model=other)


def test_matching_skeletons_are_judged_as_before(monkeypatch):
    for value in (None, SET):
        if value is None:
            monkeypatch.delenv(switch.ENV, raising=False)
        else:
            monkeypatch.setenv(switch.ENV, value)
        rep = report.evaluate(hb.custom("male", frames()))
        assert rep["verdict"] in ("PASS", "WARN", "FAIL")
