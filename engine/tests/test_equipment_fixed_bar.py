"""A body carried by its hands on a static bar: hanging, pulling up, raising the legs, dips."""

import copy
import dataclasses
from functools import lru_cache

import numpy as np
import pytest

from titere_motion import compile as compile_mod
from titere_motion import paths, resolve
from titere_motion.gates import Context, balance, contact
from titere_motion.gates import dynamics as dynamics_gate
from titere_motion.model import equipment
from titere_motion.model.mjcf import prop_geometry
from titere_motion.solver import problem as pm

ROOTS = paths.discover(None, env={})
PROFILES = ("male", "female")
EXAMPLES = ("example_dead_hang", "example_pull_up", "example_hanging_leg_raise", "example_dip")
G = 9.81


@lru_cache(maxsize=None)
def compiled(slug, profile):
    return compile_mod.compile_target(slug, profile)


def test_one_bar_across_the_body_or_two_along_it():
    one = prop_geometry("rig", {"kind": "fixed_bar"})
    assert not one["movable"] and [g[0] for g in one["geoms"]] == ["bar"]
    assert all(np.allclose(one["holds"][s][1], [1, 0, 0]) for s in "LR")
    two = prop_geometry("rig", {"kind": "fixed_bar", "layout": "parallel", "spacing_m": 0.6})
    assert [g[0] for g in two["geoms"]] == ["bar.L", "bar.R"]
    assert np.allclose(two["holds"]["L"][0], [0.3, 0, 0]) and np.allclose(two["holds"]["L"][1], [0, 1, 0])
    for bad in ({"layout": "ring"}, {"height_m": 0.0}):
        with pytest.raises(ValueError):
            prop_geometry("rig", {"kind": "fixed_bar", **bad})


def test_a_wrapped_hand_passes_a_moment_about_the_bar_only_by_friction():
    """The bar pushes the hand out from its own axis: without friction its forces have no moment about it."""
    pts = equipment.grip_contacts(np.zeros(3), np.array([1.0, 0, 0]), 0.016, 0.04)
    for p, n in pts:
        assert n[2] > 0 and np.linalg.norm(n) == pytest.approx(1.0)       # it carries the hand from below
        assert np.cross(p, n)[0] == pytest.approx(0.0, abs=1e-12)
        assert np.hypot(p[1], p[2]) == pytest.approx(0.016)
    assert {round(p[0], 3) for p, _ in pts} == {-0.04, 0.04}


@pytest.mark.parametrize("change, match", [
    ({"site": "sole.L", "on": "prop.rig.bar", "lock": "full", "phase": "all"}, "gripped by the palms"),
])
def test_only_the_palms_grip_a_fixed_bar(change, match):
    res = copy.deepcopy(resolve.resolve_slug("example_dead_hang", ROOTS))
    res.doc["contacts"].append(change)
    with pytest.raises(pm.ProblemError, match=match):
        pm.build(res, "male")


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("slug", EXAMPLES)
def test_fixed_bar_example_compiles_qa_green_with_the_feet_free(slug, profile):
    res = compiled(slug, profile)
    assert res.exit_code == 0 and res.qa["qa_green"], [it["target"] for it in res.infeasible["items"]][:6]
    assert not [c for c in res.motion.contacts if c.on == "floor"]
    checks = res.qa["gates"]["contact"]["checks"]
    assert set(k.split(".")[0] for k in checks) == {"static_grip", "hang_clearance", "free"}
    assert all(c["status"] == "PASS" for k, c in checks.items() if k.startswith("free."))      # feet and knees in the air
    assert checks["hang_clearance"]["status"] == "PASS"
    ctx = Context(res.motion)
    r = dynamics_gate.inverse(ctx)
    # the hands carry the whole weight, and the held frames need no residual
    assert r["support_force"][0] == pytest.approx(ctx.model.body_mass * G, rel=1e-3)
    assert r["residual_moment"][0] < 0.5
    toes = min(ctx.site(f"toe_tip.{s}")[:, 2].min() for s in "LR")
    assert toes > 0.05


@pytest.mark.parametrize("profile", PROFILES)
def test_a_pull_up_brings_the_chin_to_the_bar_under_which_the_body_stays(profile):
    mo = compiled("example_pull_up", profile).motion
    ctx = Context(mo)
    bar = mo.prop_poses["rig"][0][0, 2]
    top = mo.keypose_frames()["top"][0]
    chin = ctx.body_pos("head")[:, 2]                         # the head's origin is the base of the neck
    assert ctx.site("palm_center.L")[top, 2] == pytest.approx(bar, abs=0.01)
    assert chin[top] - chin[0] > 0.25 * ctx.H
    skull = ctx.model.mj.geom("head:skull").id
    d = ctx.data(top)
    assert d.geom_xpos[skull][2] > bar - 0.02
    c = compiled("example_pull_up", profile).qa["gates"]["balance"]["checks"]["com_hang"]
    assert c["status"] == "PASS" and "com_support" not in compiled("example_pull_up", profile).qa["gates"]["balance"]["checks"]
    assert ctx.measures()["elbow_flex.L"][top] > 115.0


@pytest.mark.parametrize("profile", PROFILES)
def test_raising_the_legs_draws_the_hips_back(profile):
    mo = compiled("example_hanging_leg_raise", profile).motion
    ctx = Context(mo)
    up = mo.keypose_frames()["raised"][0]
    assert ctx.measures()["hip_flex.L"][up] > 75.0 and np.nanmax(ctx.measures()["knee_flex.L"]) < 10.0
    assert mo.root_pos[up, 1] - mo.root_pos[0, 1] > 0.1


def moved(mo, dy):
    return dataclasses.replace(mo, root_pos=mo.root_pos + np.array([0.0, dy, 0.0]))


def test_the_gates_reject_a_hang_that_is_not_under_its_bar_or_not_on_it():
    """The same dead hang with the whole body tipped about the bar, or shifted off it."""
    mo = compiled("example_dead_hang", "male").motion
    assert contact.run(Context(mo))["status"] == "PASS" and balance.run(Context(mo))["status"] == "PASS"
    off = Context(moved(mo, 0.03))
    checks = contact.run(off)["checks"]
    assert all(c["status"] == "FAIL" for k, c in checks.items() if k.startswith("static_grip"))
    assert dynamics_gate.inverse(off)["residual_force"].max() > 500.0           # nothing holds the body
    # tipped 6 deg about the bar: the hands still hold it, the bar cannot pass the moment
    from titere_motion.motion import compose
    a = np.radians(6.0)
    R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    hands = mo.prop_poses["rig"][0][0]
    q = compose.axis_angle_quat((1.0, 0.0, 0.0), 6.0)
    tipped = dataclasses.replace(mo, root_pos=(mo.root_pos - hands) @ R.T + hands,
                                 root_quat=np.array([compose.quat_mul(q, r) for r in mo.root_quat]))
    ctx = Context(tipped)
    assert balance.run(ctx)["checks"]["com_hang"]["status"] == "FAIL"
    assert dynamics_gate.run(ctx)["checks"]["residual_moment"]["status"] == "FAIL"


def test_the_grip_type_says_where_the_palms_face():
    ctx = Context(compiled("example_dead_hang", "male").motion)
    normal = -ctx.body_R("hand.L", 0)[:, 0]                                      # out of the left palm
    assert normal[1] < -0.5                                                       # pronated: forward, -Y
    res = copy.deepcopy(resolve.resolve_slug("example_dead_hang", ROOTS))
    res.doc["params"]["grip"]["type"] = "mixed"
    with pytest.raises(pm.ProblemError, match="mixed"):
        pm.build(res, "male")


@pytest.mark.parametrize("lowered, status", [(0.0, "PASS"), (0.25, "FAIL")])
def test_a_body_that_reaches_the_floor_does_not_hang(lowered, status):
    """A bar too low: the feet touch the floor, which carries them though no contact says so."""
    mo = compiled("example_dead_hang", "male").motion
    props, poses = copy.deepcopy(mo.props), dict(mo.prop_poses)
    ctx = Context(mo)
    foot = min(ctx.site(f"{s}.L")[:, 2].min() for s in ("toe_tip", "heel_med", "sole"))
    down = 0.0 if not lowered else foot + 0.005
    props["rig"]["height_m"] -= down
    poses["rig"] = (poses["rig"][0] - [0.0, 0.0, down], poses["rig"][1])
    low = dataclasses.replace(mo, props=props, prop_poses=poses, root_pos=mo.root_pos - [0.0, 0.0, down])
    c = contact.run(Context(low))["checks"]["hang_clearance"]
    assert c["status"] == status and c["detail"]["lowest_segment"].split(".")[0] in ("toes", "talus", "calcaneus")


def pull_up_behind_the_neck():
    """A wide pull-up to the nape from a long hang: its hang lies on a limit the way down meets from the other side."""
    res = copy.deepcopy(resolve.resolve_slug("example_pull_up", ROOTS))
    doc = res.doc
    doc["params"] = {"rep_duration": {"v": 4.5, "unit": "s"}, "posture": "hanging",
                     "grip": {"type": "pronated", "half_width": {"v": 2.0, "unit": "shoulder_half"}}}
    spine = {"lumbar_flex": {"v": 0, "w": 0.5, "min": -6, "max": 6}, "thoracic_flex": {"v": 0, "w": 0.5, "min": -8, "max": 6}}
    legs = {"ankle_dorsi": {"v": -26, "w": 0.6}, "hip_flex": {"v": 0, "w": 0.6}, "knee_flex": {"v": 2, "w": 0.6}}
    hang = {**legs, "elbow_flex": {"v": 5, "w": 0.6}, "scap_elev": {"v": 14, "w": 0.5},
            "cervical_flex": {"v": 0, "w": 0.3, "min": -10, "max": 10},
            "lumbar_flex": {"v": -3, "w": 0.6, "min": -6, "max": 6}, "thoracic_flex": {"v": -3, "w": 0.6, "min": -8, "max": 6}}
    top = {**legs, **spine, "elbow_flex": {"v": 102, "w": 0.6}, "shoulder_plane": {"v": 2, "w": 0.5}, "scap_elev": {"v": 0, "w": 0.5},
           "scap_retract": {"v": 16, "w": 0.5}, "trunk_incl": {"v": 8, "w": 0.5}, "forearm_incl": {"v": 10, "w": 0.4},
           "cervical_flex": {"v": 16, "w": 0.5, "min": -5, "max": 22}}
    doc["keyposes"] = {"hang": {"targets": hang}, "top": {"targets": top}}
    doc["phases"] = [{"hold": "hang", "dur": 0.055556}, {"to": "top", "dur": 0.333333, "ease": "concentric_drive"},
                     {"hold": "top", "dur": 0.066667}, {"to": "hang", "dur": 0.488889, "ease": "eccentric_ctl"},
                     {"hold": "hang", "dur": 0.055555}]
    return res


def test_a_hanging_body_ends_on_its_keypose_and_not_with_a_jump():
    """Its last frames stayed 1.5 deg of spine short of the hang, behind a limit that bends, and the keypose came in one
    frame: 374 N no contact explained. Started from the blend they end where the hang is (in the second solve, the one
    a motion that came out red gets)."""
    from titere_motion import solver
    mo = solver.compile_resolved(pull_up_behind_the_neck(), "male", closer=True)[0]
    end = next(ph.frames[1] for ph in mo.phases if ph.name == "to" and ph.keypose == "hang")
    jump = max(abs(v[end] - 2.0 * v[end - 1] + v[end - 2]) for v in (np.asarray(x, float) for x in mo.joints.values()))
    assert jump < 0.1
    res = dynamics_gate.inverse(Context(mo))
    assert res["residual_force"][end - 3:end + 2].max() < 5.0
