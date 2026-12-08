"""Targets gate: the spec's keypose targets measured from the frames; hard targets FAIL (P3,
INFEASIBLE), weighted ones WARN with their residual."""

import pytest

import handbuilt as hb
from titere_motion.gates import Context, targets
from titere_motion.motion import dumps, loads
from titere_motion.motion.format import MotionFormatError


def squat_with(tg):
    mo = loads(dumps(hb.squat("male")))      # knee 100 at the bottom keypose (frame 45)
    mo.targets = tg
    return mo


def run(mo):
    return targets.run(Context(mo))


def test_a_hard_value_within_two_degrees_passes_and_beyond_fails_as_p3():
    ok = run(squat_with({"bottom": {"knee_flex": {"unit": "deg", "v": 101.5}}}))["checks"]["bottom.knee_flex"]
    assert ok["status"] == "PASS"
    bad = run(squat_with({"bottom": {"knee_flex": {"unit": "deg", "v": 104.0}}}))["checks"]["bottom.knee_flex"]
    assert bad["status"] == "FAIL" and bad["infeasible"] == {
        "target": "target:bottom.knee_flex", "priority": "P3", "residual": pytest.approx(2.0, abs=1e-3),
        "unit": "deg"}
    assert bad["fail_frames"] == [[45, 45]]


def test_a_weighted_value_beyond_the_tolerance_only_warns_with_its_residual():
    c = run(squat_with({"bottom": {"knee_flex": {"unit": "deg", "v": 110.0, "w": 0.5}}}))["checks"]["bottom.knee_flex"]
    assert c["status"] == "WARN" and "infeasible" not in c
    assert c["detail"]["residual"] == pytest.approx(10.0, abs=1e-3)


def test_bounds_are_hard_and_judged_on_both_sides():
    c = run(squat_with({"bottom": {"knee_flex": {"unit": "deg", "max": 90}}}))["checks"]["bottom.knee_flex"]
    assert c["status"] == "FAIL" and c["infeasible"]["residual"] == pytest.approx(8.0, abs=1e-3)
    c = run(squat_with({"top": {"knee_flex": {"unit": "deg", "max": 5}}}))["checks"]["top.knee_flex"]
    assert c["status"] == "PASS"


def test_a_length_target_is_in_stature_fractions():
    mo = squat_with({"top": {"hip_height": {"unit": "H", "v": 0.534}}})
    assert run(mo)["checks"]["top.hip_height"]["status"] == "PASS"       # male hip joint centre 0.534 H
    mo = squat_with({"top": {"hip_height": {"unit": "H", "v": 0.55}}})
    assert run(mo)["checks"]["top.hip_height"]["status"] == "FAIL"


def test_a_motion_without_targets_is_not_judged():
    g = run(hb.squat("male"))
    assert g["status"] == "PASS" and g["not_applicable"]


def test_targets_round_trip_and_must_name_a_keypose_of_the_motion():
    mo = squat_with({"bottom": {"knee_flex": {"unit": "deg", "v": 100.0}}})
    assert loads(dumps(mo)).targets == mo.targets
    mo.targets = {"nowhere": {"knee_flex": {"unit": "deg", "v": 1.0}}}
    with pytest.raises(MotionFormatError, match="no phase holds or reaches"):
        loads(dumps(mo))
    mo.targets = {"bottom": {"knee_flex": {"unit": "furlong", "v": 1.0}}}
    with pytest.raises(MotionFormatError, match="needs a unit"):
        loads(dumps(mo))


def test_the_bound_of_a_weighted_target_is_hard():
    """{v, w < 1, max}: the value is a preference the solver may trade (WARN), the bound is not
    (FAIL beyond it, P3). F1c-0 judged the whole target as weighted, so a floor pull with the trunk
    10 deg past its declared max only warned."""
    c = run(squat_with({"bottom": {"knee_flex": {"unit": "deg", "v": 110.0, "w": 0.5, "max": 95}}}))
    c = c["checks"]["bottom.knee_flex"]
    assert c["status"] == "FAIL" and c["infeasible"]["residual"] == pytest.approx(3.0, abs=1e-3)
    assert c["threshold"]["hard"] is False and c["threshold"]["max"] == 95
    c = run(squat_with({"bottom": {"knee_flex": {"unit": "deg", "v": 110.0, "w": 0.5, "max": 105}}}))
    c = c["checks"]["bottom.knee_flex"]
    assert c["status"] == "WARN" and c["detail"]["residual"] == pytest.approx(10.0, abs=1e-3)
