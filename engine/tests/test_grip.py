"""How each hand grips: the way its palm faces (solved) and how it closes (drawn)."""

import copy
import dataclasses
import json
from functools import lru_cache

import numpy as np
import pytest

from titere_motion import compile as compile_mod
from titere_motion import grip, paths, resolve, semantic
from titere_motion.gates import Context
from titere_motion.gates import geometry as geometry_gate
from titere_motion.motion import format as motion_format
from titere_motion.solver import problem as pm
from titere_motion.solver import run
from titere_motion.solver.solve import Solver

ROOTS = paths.discover(None, env={})
PROFILES = ("male", "female")
MIXED = "example_mixed_grip_deadlift"


@lru_cache(maxsize=None)
def compiled(slug, profile):
    return compile_mod.compile_target(slug, profile)


def with_grip(slug, **fields):
    res = copy.deepcopy(resolve.resolve_slug(slug, ROOTS))
    res.doc["params"].setdefault("grip", {}).update(fields)
    return res


# ---------------------------------------------------------------- the field

def test_a_grip_is_one_name_or_one_per_hand():
    assert grip.types({"grip": {"type": "mixed"}}) == {"L": "pronated", "R": "supinated"}
    assert grip.types({"grip": {"type": {"L": "supinated", "R": "pronated"}}}) == {"L": "supinated", "R": "pronated"}
    assert grip.types({"grip": {"type": "neutral"}}) == {"L": "neutral", "R": "neutral"} and not grip.differ({"grip": {"type": "neutral"}})
    assert grip.types({}) == {"L": None, "R": None} and grip.styles({}) == {}
    assert grip.styles({"grip": {"style": "hook"}}) == {"L": "hook", "R": "hook"}
    assert grip.styles({"grip": {"style": {"R": "straps"}}}) == {"R": "straps"}


@pytest.mark.parametrize("fields, words", [
    ({"style": "crush"}, "'crush' is not one of full, hook, thumbless, straps, open, relaxed"),
    ({"style": {"L": "hook", "R": "mixed"}}, "params.grip.style.R"),
    ({"type": "sideways"}, "params.grip.type"),
    ({"type": {"L": "mixed", "R": "pronated"}}, "params.grip.type.L"),
    ({"type": {"L": "pronated"}}, "expected one name, or {L, R}"),
])
def test_an_unknown_grip_is_refused_by_validate_and_by_the_solver(fields, words):
    res = with_grip("example_deadlift", **fields)
    assert any(words in e for e in semantic.check(res.doc, res.families).errors)
    with pytest.raises(pm.ProblemError, match="params.grip"):
        pm.build(res, "male")


def test_the_style_is_applied_as_a_drawing_and_reported_by_nobody():
    p = pm.build(with_grip("example_deadlift", style="hook"), "male")
    assert "grip.style" not in p.unused_params and p.unused_params == pm.build(with_grip("example_deadlift"), "male").unused_params


def test_the_style_changes_nothing_of_the_motion():
    plain = compiled("example_dumbbell_curl", "male").motion
    hooked = compile_mod.compile_resolved(with_grip("example_dumbbell_curl", style={"L": "hook", "R": "thumbless"}), "male").motion
    a, b = plain.to_dict(), hooked.to_dict()
    assert b.pop("grip") == {"style": {"L": "hook", "R": "thumbless"}} and "grip" not in a
    assert a.pop("motion_key") != b.pop("motion_key")                  # the spec says something else
    assert a == b
    again = motion_format.loads(motion_format.dumps(hooked))
    assert again.grip == hooked.grip and not again.arms_differ


def test_a_malformed_grip_in_a_motion_is_refused():
    doc = json.loads(motion_format.dumps(compiled(MIXED, "male").motion))
    for bad in ({}, {"style": "hook"}, {"type": {"L": "pronated"}}, {"style": {"L": "crush"}}):
        with pytest.raises(motion_format.MotionFormatError, match="grip"):
            motion_format.CompiledMotion.from_dict({**doc, "grip": bad})


# ---------------------------------------------------------------- a mixed grip on one bar

@pytest.mark.parametrize("profile", PROFILES)
def test_a_mixed_grip_deadlift_is_green_and_only_the_arms_differ(profile):
    res = compiled(MIXED, profile)
    assert res.exit_code == 0 and res.qa["qa_green"], [it["target"] for it in res.infeasible["items"]][:6]
    mo = res.motion
    assert mo.symmetric and mo.arms_differ and mo.grip == {"type": {"L": "pronated", "R": "supinated"}}
    checks = {k: c for g in res.qa["gates"].values() for k, c in g["checks"].items()}
    assert checks["symmetry"]["status"] == "PASS" and set(checks["symmetry"]["detail"]["not_compared"]) == set(grip.ARM_DOFS)
    assert checks["prop_equilibrium.bar.force"]["status"] == checks["prop_equilibrium.bar.moment"]["status"] == "PASS"
    apart = {k[:-2]: np.abs(mo.joints[k] - mo.joints[k[:-2] + ".R"]).max() for k in mo.joints if k.endswith(".L")}
    for dof, d in apart.items():
        assert dof in grip.ARM_DOFS or d < 0.05, (dof, d)              # legs, feet and shoulder blades mirror
    central = [k for k in mo.joints if "lat_bend" in k or ("axial_rot" in k and "." not in k)]
    assert len(central) == 6 and max(np.abs(mo.joints[k]).max() for k in central) < 0.05
    # the palms face opposite ways on every frame, by the forearm and what it cannot give by the shoulder
    ctx = Context(mo)
    facing = [sg * ctx.xmat[:, ctx.model.segments[f"hand.{s}"]].reshape(-1, 3, 3)[:, :, 0] for s, sg in (("L", -1.0), ("R", 1.0))]
    assert (facing[0][:, 1] > 0.8).all() and (facing[1][:, 1] < -0.8).all()          # toward the lifter, away from them
    assert mo.joints["forearm_pro.L"].min() > 48.0 and mo.joints["forearm_pro.R"].max() < -50.0


@pytest.mark.parametrize("profile", PROFILES)
def test_the_mixed_grip_bar_moves_as_with_an_ordinary_one(profile):
    """The bar stays level and centred, and neither hand slides on it or rolls about it."""
    mo = compiled(MIXED, profile).motion
    pos, _ = mo.prop_poses["bar"]
    assert np.abs(pos[:, 0]).max() < 0.002
    ctx = Context(mo)
    pl, pr = ctx.site("palm_center.L"), ctx.site("palm_center.R")
    assert np.abs(pl[:, 2] - pr[:, 2]).max() < 0.002 and np.abs(pl[:, 1] - pr[:, 1]).max() < 0.002
    assert np.ptp(pl[:, 0] - pr[:, 0]) < 0.002


def test_the_symmetry_gate_still_sees_a_leg_out_of_place_under_a_mixed_grip():
    mo = compiled(MIXED, "male").motion
    joints = dict(mo.joints)
    joints["knee_flex.R"] = joints["knee_flex.R"] + 8.0
    bad = geometry_gate.run(Context(dataclasses.replace(mo, joints=joints)))["checks"]["symmetry"]
    assert bad["status"] == "FAIL" and bad["detail"]["worst_dof"] == "knee_flex"
    plain = geometry_gate.run(Context(dataclasses.replace(mo, grip=None)))["checks"]["symmetry"]
    assert plain["status"] == "FAIL"                                   # undeclared, unlike arms are a fault


def test_the_mixed_grip_can_be_the_other_way_round():
    p = pm.build(with_grip(MIXED, type={"L": "supinated", "R": "pronated"}), "male")
    assert p.arms_differ and p.symmetric
    from titere_motion.solver import mixed_grip
    assert mixed_grip.applies(p)
    q = Context(compiled(MIXED, "male").motion).qpos[0]
    sv = Solver(p)
    base = q.copy()                                                    # both hands overhand, then the left turned
    for d in grip.ARM_DOFS:
        base[sv.model.qadr[f"{d}.R"]] = q[sv.model.qadr[f"{d}.L"]]
    out = mixed_grip.turn_arm(sv, [base], "L", "supinated")[0]
    mirror = [np.degrees(out[sv.model.qadr[f"{d}.L"]] - q[sv.model.qadr[f"{d}.R"]]) for d in grip.ARM_DOFS]
    assert np.abs(mirror).max() < 0.5


def test_a_fixed_bar_refuses_a_mixed_grip_and_says_why():
    with pytest.raises(pm.ProblemError, match="two mirrored arms"):
        pm.build(with_grip("example_dead_hang", type="mixed"), "male")


def test_a_grip_per_hand_on_two_dumbbells_is_refused_and_says_why():
    with pytest.raises(pm.ProblemError, match="both hands on one barbell"):
        pm.build(with_grip("example_dumbbell_curl", type={"L": "supinated", "R": "pronated"}), "male")


def test_the_width_of_a_grip_means_nothing_with_a_prop_in_each_hand():
    wide = {"half_width": {"v": 0.3, "unit": "m"}}
    assert "grip.half_width" in pm.build(with_grip("example_dumbbell_curl", **wide), "male").unused_params
    assert "grip.half_width" not in pm.build(with_grip(MIXED, **wide), "male").unused_params


def test_an_underhand_bar_hanging_in_front_is_held_underhand():
    """The bar's axis lies across the palm whichever way it faces: started from the overhand preset, the
    keypose stayed on that side, the shoulders turned in and the forearms near neutral."""
    p = pm.build(with_grip("example_deadlift", type="supinated"), "male")
    sv = Solver(p)
    Q = run.solve_keyposes(sv)
    for q in Q.values():
        assert np.degrees(q[sv.model.qadr["forearm_pro.L"]]) < -45.0
        d = sv.model.forward(q)
        assert -d.xmat[sv.model.segments["hand.L"]].reshape(3, 3)[1, 0] < -0.8                    # the palm away from the lifter
