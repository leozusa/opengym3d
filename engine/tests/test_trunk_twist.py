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
