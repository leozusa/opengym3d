"""An arm pulled from in front of the body to behind it goes there in the sagittal plane, and arrives."""

import copy
from functools import lru_cache

import numpy as np
import pytest

import handbuilt as hb
from titere_motion import compile as compile_mod
from titere_motion import paths, resolve, skeleton
from titere_motion.gates import Context, dynamics, geometry
from titere_motion.model import build_model
from titere_motion.motion import compose
from titere_motion.motion.format import Phase
from titere_motion.solver import poses
from titere_motion.solver import problem as pm
from titere_motion.solver import run
from titere_motion.solver.solve import Solver

ROOTS = paths.discover(None, env={})
PROFILES = ("male", "female")


def row(posture="stance"):
    """The public one-arm band row, 50 deg in front to 10 behind, in a posture with a start."""
    doc = copy.deepcopy(resolve.resolve_slug("example_band_one_arm_row", ROOTS).doc)
    doc["params"]["posture"] = posture
    return resolve.resolve_doc(doc, ROOTS)


def floor_row():
    """Sitting on the floor, a bar with neutral handles pulled by a low cable."""
    def q(v, unit):
        return {"v": v, "unit": unit}
    pull = {"knee_flex": {"v": 30, "w": 0.5}, "trunk_incl": {"v": -5, "w": 0.6}, "lumbar_flex": {"v": 5, "w": 0.5},
            "scap_elev": {"max": 8}}
    doc = copy.deepcopy(resolve.resolve_slug("example_seated_cable_row", ROOTS).doc)
    doc.pop("extends")
    doc["params"] = {"rep_duration": q(4.0, "s"), "posture": "floor_seated",
                     "grip": {"type": "neutral", "half_width": q(0.95, "shoulder_half")}}
    doc["props"] = {"cable": {"kind": "cable", "load": q(12, "kg"), "attachment": "bar", "grip_angle": q(90, "deg"),
                              "anchor": {"height": q(0.35, "m"), "forward": q(1.6, "m")}}}
    doc["contacts"] = [
        {"site": "ischia", "on": "floor", "lock": "position", "phase": "all"},
        {"site": ["heel.L", "heel.R"], "on": "floor", "lock": "position", "phase": "all",
         "at": {"lateral": q(0.5, "hip_width")}},
        {"site": ["palm_center.L", "palm_center.R"], "on": "prop.cable.shaft", "lock": "full", "phase": "all"}]
    doc["keyposes"] = {
        "out": {"targets": {**pull, "elbow_flex": {"v": 12, "w": 0.6}, "shoulder_flex": {"v": 55, "w": 0.6}}},
        "in": {"targets": {**pull, "elbow_flex": {"v": 95, "w": 0.6}, "shoulder_flex": {"v": -10, "w": 0.6}}}}
    doc["phases"] = [{"hold": "out", "dur": 0.05}, {"to": "in", "dur": 0.325, "ease": "concentric_drive"},
                     {"hold": "in", "dur": 0.075}, {"to": "out", "dur": 0.5, "ease": "eccentric_ctl"},
                     {"hold": "out", "dur": 0.05}]
    doc["balance"] = {"com_over": "base_of_support"}
    return resolve.resolve_doc(doc, ROOTS)


@lru_cache(maxsize=None)
def compiled(name, profile):
    return compile_mod.compile_resolved({"row": row, "floor_row": floor_row}[name](), profile)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("name", ["row", "floor_row"])
def test_a_row_reaches_behind_the_body_without_swinging_the_elbow_out(name, profile):
    res = compiled(name, profile)
    assert res.exit_code == 0, [it["target"] for it in res.infeasible["items"]][:6]
    ctx = Context(res.motion)
    i = res.motion.keypose_frames()["in"][0]
    m = ctx.measures()
    assert m["shoulder_flex.L"][i] == pytest.approx(-10.0, abs=2.0)
    checks = res.qa["gates"]["geometry"]["checks"]
    assert checks["arm_path.L"]["status"] == checks["arm_path.R"]["status"] == "PASS"
    # the upper arm in the sagittal plane all the way: what it is raised is what it is raised forward or back
    assert np.max(np.abs(m["shoulder_abd.L"] - np.abs(m["shoulder_flex.L"]))) < 6.0


def swing(joints_from, joints_to, n=30):
    m = build_model("male")
    a, b = ({**compose.zero_joints(), **hb.both(**j)} for j in (joints_from, joints_to))
    t = np.linspace(0.0, 1.0, n)
    frames = [{k: (1 - x) * a[k] + x * b[k] for k in a} for x in 0.5 - 0.5 * np.cos(np.pi * t)]
    mo = hb.custom("male", [(j, compose.feet_anchor(m, j)) for j in frames],
                   phases=[Phase("hold", "out", (0, 0)), Phase("to", "in", (1, n - 1))])
    return Context(mo)


FRONT = dict(gh_plane_of_elevation=90.0, gh_elevation=50.0, gh_axial_rot=-90.0, elbow_flex=20.0)


def test_the_gate_sees_an_elbow_swung_out_between_two_keyposes():
    """The same two ends: with the arm's place behind the body written in the plane behind it, a blend of the
    joints turns the plane half a circle on the way."""
    out = geometry.run(swing(FRONT, dict(gh_plane_of_elevation=-90.0, gh_elevation=10.0, gh_axial_rot=90.0, elbow_flex=90.0)))
    straight = geometry.run(swing(FRONT, dict(gh_plane_of_elevation=90.0, gh_elevation=-10.0, gh_axial_rot=-90.0,
                                              elbow_flex=90.0)))
    assert out["checks"]["arm_path.L"]["status"] == "WARN" and out["checks"]["arm_path.L"]["worst"] > 0.2
    assert straight["checks"]["arm_path.L"]["status"] == "PASS" and straight["checks"]["arm_path.L"]["worst"] < 0.01


def test_the_elevation_goes_below_its_stop_in_the_sagittal_plane_only():
    m = build_model("male")
    assert m.low_stop("gh_elevation.L", -10.0, 90.0) == -45.0
    assert m.low_stop("gh_elevation.L", -10.0, 0.0) == m.low_stop("gh_elevation.L", 20.0, 90.0) == -5.0
    assert m.low_stop("elbow_flex.L", -10.0, 90.0) == m.range_deg["elbow_flex.L"][0]
    for plane, status in ((90.0, "PASS"), (0.0, "FAIL")):
        ctx = swing(FRONT, dict(gh_plane_of_elevation=plane, gh_elevation=-12.0, gh_axial_rot=-90.0))
        assert dynamics.run(ctx)["checks"]["end_stops"]["status"] == status


def test_which_arms_swing_from_the_front_to_behind():
    p = pm.build(row(), "male")
    assert poses.sagittal_arms(p) == {"L"}
    assert poses.sagittal_arms(pm.build(row("standing"), "male")) == frozenset()       # its own seed, unchanged
    dip = pm.build(resolve.resolve_slug("example_bench_dip", ROOTS), "male")
    assert poses.sagittal_arms(dip) == frozenset()                                     # behind the body all the time


def test_the_gate_sees_an_arm_at_the_side_in_a_keypose_that_asks_a_flexion():
    """A fly says where the arms are when they are open and, over the chest, only their flexion: an angle in the sagittal
    plane, 85 deg of it read with the arms lying at the sides. Judged on that keypose alone."""
    wide, up = dict(gh_plane_of_elevation=5.0, gh_elevation=80.0), dict(gh_plane_of_elevation=90.0, gh_elevation=85.0)
    opened = {"shoulder_abd": {"v": 75.0, "w": 0.7, "unit": "deg"}}
    flexed = {"shoulder_flex": {"v": 85.0, "w": 0.7, "unit": "deg"}}
    for top, status in ((wide, "FAIL"), (up, "PASS")):
        ctx = swing(wide, top)
        ctx.motion.targets = {"out": opened, "in": flexed}
        got = geometry.run(ctx)["checks"]
        assert got["arm_out.L"]["status"] == got["arm_out.R"]["status"] == status
        ctx.motion.targets = {"out": opened, "in": {**flexed, "shoulder_plane": {"v": 90.0, "w": 0.7, "unit": "deg"}}}
        assert "arm_out.L" not in geometry.run(ctx)["checks"]


def test_the_movement_between_two_such_keyposes_is_judged_too():
    """Out to the side on the way between two keyposes that give a flexion alone; with more said in either, it is a way."""
    flexed = {"shoulder_flex": {"v": 85.0, "w": 0.7, "unit": "deg"}}
    both, one = {"out": flexed, "in": flexed, "other": {"shoulder_abd": {"v": 75.0, "unit": "deg"}}}, None
    assert skeleton.flexed_between(both, "out", "in") == ("L", "R")
    assert skeleton.flexed_between(both, "in", "other") == ()
    one = {**both, "in": {**flexed, "shoulder_plane.L": {"v": 90.0, "unit": "deg"}}}
    assert skeleton.flexed_between(one, "out", "in") == ("R",)


@pytest.mark.parametrize("profile", ("male", "female"))
def test_a_press_that_asks_its_top_for_a_flexion_ends_over_the_shoulders(profile):
    """Its arms, 55 deg out at the bottom, were 86 deg out at the top: 85 deg of flexion read at the sides. Solved again
    from the plane where that flexion is all there is to say, and the bottom after it still meets its own targets."""
    res = copy.deepcopy(resolve.resolve_slug("example_decline_dumbbell_fly", ROOTS))
    res.doc["params"] = {k: v for k, v in res.doc["params"].items() if k in ("rep_duration", "posture", "grip")}
    res.doc.pop("technique", None)
    res.doc["keyposes"] = {
        "top": {"targets": {"shoulder_flex": {"v": 85, "w": 0.6}, "elbow_flex": {"v": 8, "w": 0.6}}},
        "open": {"targets": {"shoulder_abd": {"v": 55, "w": 0.6}, "shoulder_plane": {"v": 5, "w": 0.5}, "elbow_flex": {"v": 95, "w": 0.6}}}}
    solver = Solver(pm.build(res, profile))
    Q = run.solve_keyposes(solver)

    def out(kp):
        b = solver.kin.batch(Q[kp], perturb=False)
        arm = b.xpos[0, solver.model.segments["ulna.L"]] - b.xpos[0, solver.model.segments["humerus.L"]]
        return float(np.degrees(np.arcsin(arm[0] / np.linalg.norm(arm)))), solver.measures(b)

    assert abs(out("top")[0]) < 20.0
    low, meas = out("open")
    assert low > 45.0 and abs(float(meas["shoulder_abd.L"][0]) - 55.0) < 5.0


@pytest.mark.parametrize("profile", PROFILES)
def test_an_arm_nobody_asked_for_is_measured_where_it_ends(profile):
    """A press whose bottom has the arms out and whose top asks only for the elbow: the arms stay out in a cross, each load at the
    end of a level arm, and no gate said so. A spec as short whose loads do end over the shoulders stays green."""
    from supported import changed
    def short(doc):
        doc["keyposes"] = {"top": {"targets": {"shoulder_abd": {"v": 80, "w": 0.6}, "shoulder_plane": {"v": 0, "w": 0.5},
                                               "elbow_flex": {"v": 95, "w": 0.6}, "forearm_incl": {"max": 14}}},
                           "open": {"targets": {"elbow_flex": {"v": 8, "w": 0.6}}}}
    got = changed("example_decline_dumbbell_fly", short, profile)
    for s in "LR":
        c = got.qa["gates"]["geometry"]["checks"][f"arm_unasked.{s}"]
        assert c["status"] == "FAIL" and c["worst"] > 60.0
    assert not got.qa["qa_green"]
    checks = geometry.run(Context(compile_mod.compile_target("example_seated_dumbbell_press", profile).motion))["checks"]
    assert all(checks[f"arm_unasked.{s}"]["worst"] < 15.0 and checks[f"arm_unasked.{s}"]["status"] == "PASS" for s in "LR")


def test_what_places_the_arm_is_not_asked_twice():
    """Named by its shoulder or its forearm, or with the elbow on a pad, an arm is not judged; a cable's hand neither."""
    mo = copy.deepcopy(compile_mod.compile_target("example_seated_dumbbell_press", "male").motion)
    model = Context(mo).model
    low, high = {"shoulder_abd": {"v": 60.0}, "elbow_flex": {"v": 100.0}}, {"elbow_flex": {"v": 8.0}}
    kps = list(mo.keypose_frames())
    asked = lambda top: set(geometry.unasked_arms(_with(mo, {kps[0]: low, kps[1]: top}), model))
    assert asked(high) == {"L", "R"}
    assert asked({**high, "shoulder_flex.L": {"v": 170.0}}) == {"R"}
    assert asked({**high, "shoulder_rot": {"v": 0.0}, "shoulder_plane": {"v": 90.0}}) == {"L", "R"}         # neither places it
    assert asked({**high, "forearm_incl": {"v": 0.0}}) == set() and asked({"knee_flex": {"v": 5.0}}) == set()


def _with(mo, targets):
    out = copy.deepcopy(mo)
    out.targets = targets
    return out


def test_an_arm_that_rests_on_a_pad_is_where_the_pad_is():
    """A preacher curl straightens its elbow with the load 50 deg off the shoulder's vertical: the pad holds the arm there."""
    mo = copy.deepcopy(compile_mod.compile_target("example_preacher_curl", "male").motion)
    for t in mo.targets.values():
        for n in [n for n in t if n.startswith("shoulder")]:
            del t[n]
    assert not geometry.unasked_arms(mo, Context(mo).model)
