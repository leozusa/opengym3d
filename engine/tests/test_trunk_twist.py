"""The trunk bent to a side or turned where the spec never said so (gates/trunk.py), and how a spec holds it."""

import copy

import numpy as np
import pytest

import handbuilt as hb
from titere_motion import compile as compile_mod
from titere_motion import paths, resolve
from titere_motion.gates import Context, geometry
from titere_motion.motion import dumps, loads

ROOTS = paths.discover(None, env={})


def squat_with(joint, deg, asked=None):
    mo = loads(dumps(hb.squat("male")))
    mo.symmetric = False
    mo.joints[joint] = np.full(mo.n, float(deg))
    mo.targets = {"bottom": {"knee_flex": {"unit": "deg", "v": 100.0}, **(asked or {})}}
    return geometry.run(Context(mo))["checks"]


@pytest.mark.parametrize("joint", ["thoracic_lat_bend", "thoracic_axial_rot", "lumbar_lat_bend", "lumbar_axial_rot"])
@pytest.mark.parametrize("deg, status", [(6.0, "PASS"), (-11.0, "WARN"), (24.0, "FAIL")])
def test_an_unasked_side_bend_or_turn_is_seen(joint, deg, status):
    c = squat_with(joint, deg)[f"twist.{joint}"]
    assert c["status"] == status and c["worst"] == pytest.approx(deg, abs=1e-6)
    assert ("infeasible" in c) == (status == "FAIL")


def test_what_the_spec_asks_moves_the_window():
    turn = {"thoracic_axial_rot": {"unit": "deg", "v": 24.0, "w": 0.5}}
    c = squat_with("thoracic_axial_rot", 24.0, turn)
    assert c["twist.thoracic_axial_rot"]["status"] == "PASS"
    # to the other side it is as unasked as before, and a bound around zero asks for nothing
    assert squat_with("thoracic_axial_rot", -24.0, turn)["twist.thoracic_axial_rot"]["status"] == "FAIL"
    held = {"thoracic_axial_rot": {"unit": "deg", "min": -30.0, "max": 30.0}}
    assert squat_with("thoracic_axial_rot", 24.0, held)["twist.thoracic_axial_rot"]["status"] == "FAIL"


def test_a_spec_can_hold_the_upper_back_square_against_a_pull_on_one_side():
    """One-arm row: the ribs bent 9 deg to the side and the waist turned 10 until the spec bounded them."""
    doc = copy.deepcopy(resolve.resolve_slug("example_band_one_arm_row", ROOTS).doc)
    square = {f"{level}_{turn}": {"v": 0, "w": 0.8, "min": -4, "max": 4}
              for level in ("lumbar", "thoracic") for turn in ("lat_bend", "axial_rot")}
    for kp in doc["keyposes"].values():
        kp["targets"].update(square)
    res = compile_mod.compile_resolved(resolve.resolve_doc(doc, ROOTS), "male")
    assert res.exit_code == 0, [it["target"] for it in res.infeasible["items"]][:6]
    checks = res.qa["gates"]["geometry"]["checks"]
    for name in square:
        assert checks[f"twist.{name}"]["status"] == "PASS" and abs(checks[f"twist.{name}"]["worst"]) < 6, name


def test_half_a_limit_in_each_level_is_a_bent_trunk():
    mo = loads(dumps(hb.squat("male")))
    mo.symmetric = False
    for level in ("lumbar", "thoracic"):
        mo.joints[f"{level}_lat_bend"] = np.full(mo.n, 14.0)
    mo.targets = {"bottom": {"knee_flex": {"unit": "deg", "v": 100.0}}}
    c = geometry.run(Context(mo))["checks"]
    assert c["twist.lumbar_lat_bend"]["status"] == "WARN" and c["twist.trunk_lat_bend"]["status"] == "FAIL"
    # asked of the two levels in one keypose, the sum is asked too
    mo.targets["bottom"].update({f"{level}_lat_bend": {"unit": "deg", "v": 14.0} for level in ("lumbar", "thoracic")})
    assert geometry.run(Context(mo))["checks"]["twist.trunk_lat_bend"]["status"] == "PASS"


@pytest.mark.parametrize("joint, deg, status", [("cervical_lat_bend", 20.0, "WARN"), ("cervical_lat_bend", 40.0, "FAIL"),
                                                ("cervical_axial_rot", -40.0, "FAIL"), ("cervical_axial_rot", 8.0, "PASS")])
def test_an_unasked_turn_of_the_neck_is_seen(joint, deg, status):
    assert squat_with(joint, deg)[f"twist.{joint}"]["status"] == status
    asked = {joint: {"unit": "deg", "v": deg}}
    assert squat_with(joint, deg, asked)[f"twist.{joint}"]["status"] == "PASS"


@pytest.mark.parametrize("asked, turns", [({"v": 0.0, "min": -3.0, "max": 3.0}, False), ({"v": 0.0}, False),
                                          ({"v": 20.0}, True), ({"min": 5.0}, True)])
def test_a_trunk_asked_to_stay_square_keeps_the_bar_square(asked, turns):
    """Any target on the trunk's turn, zero too, took the bar's own check away: it turned 5 deg, green."""
    from titere_motion.gates import balance
    from titere_motion.solver.equipment_rows import turned_on_purpose
    from titere_motion.solver.problem import Target
    t = Target("thoracic_axial_rot", "deg", v=asked.get("v"), lo=asked.get("min"), hi=asked.get("max"))
    assert turned_on_purpose({"bottom": {"thoracic_axial_rot": t}}) is turns
    assert not turned_on_purpose({"bottom": {"cervical_axial_rot": Target("cervical_axial_rot", "deg", v=30.0)}})
    mo = loads(dumps(hb.hang("male")))
    mo.targets = {"bottom": {"thoracic_axial_rot": {"unit": "deg", **asked}}}
    checks = balance.run(Context(mo))["checks"]
    assert any(k.startswith("bar_turn.") for k in checks) is not turns


def test_an_arm_given_a_flexion_alone_does_not_work_out_to_the_side():
    """Shoulder flexion is an angle in the sagittal plane: a row at 75 deg of it had the arm 59 deg out."""
    from titere_motion import skeleton
    assert skeleton.flexed_only({"shoulder_flex.L", "elbow_flex"}) == ("L",)
    assert skeleton.flexed_only({"shoulder_flex", "shoulder_plane.R"}) == ("L",)
    assert skeleton.flexed_only({"elbow_flex"}) == ()
    mo = loads(dumps(hb.squat("male")))
    mo.targets = {"bottom": {"shoulder_flex": {"unit": "deg", "v": 0.0}}}
    for s in ("L", "R"):
        mo.joints[f"gh_plane_of_elevation.{s}"] = np.zeros(mo.n)
        mo.joints[f"gh_elevation.{s}"] = np.full(mo.n, 70.0)
    c = geometry.run(Context(mo))["checks"]
    assert c["arm_out.L"]["status"] == c["arm_out.R"]["status"] == "FAIL"
    mo.targets["bottom"]["shoulder_abd"] = {"unit": "deg", "v": 70.0}
    assert not any(k.startswith("arm_out") for k in geometry.run(Context(mo))["checks"])
