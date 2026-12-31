"""Kettlebells: goblet, rack and hanging holds, the centre of mass below the handle."""

import copy
from functools import lru_cache

import numpy as np
import pytest

from titere_motion import compile as compile_mod
from titere_motion import paths, resolve
from titere_motion.gates import Context
from titere_motion.gates import dynamics as dynamics_gate
from titere_motion.model.mjcf import prop_geometry
from titere_motion.solver import problem as pm

ROOTS = paths.discover(None, env={})
PROFILES = ("male", "female")
EXAMPLES = ("example_goblet_squat", "example_kettlebell_one_arm_press", "example_kettlebell_suitcase_deadlift")
G = 9.81


@lru_cache(maxsize=None)
def compiled(slug, profile):
    return compile_mod.compile_target(slug, profile)


def kb(**cfg):
    return prop_geometry("kb", {"kind": "kettlebell", "mass_kg": 16, "hands": "R", **cfg})


def ball(g):
    return next((np.array(w), r) for p, t, w, r in g["geoms"] if t == "sphere")


def test_the_centre_of_mass_hangs_below_the_handle():
    g = kb()
    c, r = ball(g)
    assert c[2] < -(r + 0.04) and np.allclose(c[:2], 0.0)
    assert 0.8 < g["com"][2] / c[2] < 1.0                       # between the handle and the ball, near the ball
    assert 0.07 < r < 0.11                                      # a 16 kg cast-iron bell
    assert ball(kb(mass_kg=32))[1] > r
    assert ball(kb(ball_radius_m=0.105))[1] == 0.105


def test_the_hold_sets_the_hands_and_where_the_ball_goes():
    goblet = kb(hold="goblet", hands="LR")
    for s, sg in (("L", 1.0), ("R", -1.0)):
        p, a = goblet["grips"][s]
        assert np.allclose(p, [sg * goblet["grip_half_width_m"], 0, 0]) and np.allclose(a, [0, 0, 1])
    assert goblet["com"][2] < 0
    left, right = (ball(kb(hold="rack", hands=s))[0] for s in "LR")
    assert left[2] > 0 and np.allclose(left, right * [1, -1, 1])   # toward the wrist, out on the back of each hand
    for bad in ({"hold": "goblet"}, {"hold": "rack", "hands": "LR"}, {"hold": "upside_down"}, {"mass_kg": 0}):
        with pytest.raises(ValueError):
            kb(**bad)


def test_the_goblet_hold_sets_the_hands_width():
    res = copy.deepcopy(resolve.resolve_slug("example_goblet_squat", ROOTS))
    assert pm.build(res, "male").grip_half_width_m == pytest.approx(0.07)
    res.doc["params"]["grip"]["half_width"] = {"v": 1.0, "unit": "shoulder_half"}
    with pytest.raises(pm.ProblemError, match="sets where the hands are"):
        pm.build(res, "male")


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("slug", EXAMPLES)
def test_kettlebell_example_compiles_qa_green(slug, profile):
    res = compiled(slug, profile)
    assert res.exit_code == 0 and res.qa["qa_green"], [it["target"] for it in res.infeasible["items"]][:6]


@pytest.mark.parametrize("profile", PROFILES)
def test_the_hands_carry_the_bell_and_the_moment_of_its_low_centre_of_mass(profile):
    mo = compiled("example_goblet_squat", profile).motion
    ctx = Context(mo)
    res = dynamics_gate.inverse(ctx)
    p = ctx.model.props["kb"]
    com = ctx.prop_com("kb")
    f = res["loads"][0]["kb"]["force_on_body"]
    total = sum(np.array(v) for v in f.values())
    assert total == pytest.approx([0, 0, -p.mass_kg * G], abs=1e-6)
    # force and moment on the bell balance about its own centre of mass
    m = sum(np.cross(ctx.site("palm_center." + s)[0] - com[0], -np.array(f[f"palm_center.{s}"])) for s in "LR") \
        - sum(np.array(v) for v in res["loads"][0]["kb"]["moment_on_body"].values())
    assert np.allclose(m, 0.0, atol=1e-6)
    assert com[0, 2] < mo.prop_poses["kb"][0][0, 2] - 0.05


@pytest.mark.parametrize("profile", PROFILES)
def test_a_bell_free_to_swing_hangs_plumb_while_the_arm_inclines(profile):
    mo = compiled("example_kettlebell_suitcase_deadlift", profile).motion
    ctx = Context(mo)
    d = mo.prop_poses["kb"][0] - ctx.prop_com("kb")
    handle = ctx.xmat[:, ctx.model.props["kb"].body].reshape(-1, 3, 3)[:, :, 0]
    # the hand sets the handle's direction and the bell hangs across it, as low as it can
    plumb = np.array([0.0, 0.0, 1.0]) - handle[:, 2:3] * handle
    plumb /= np.linalg.norm(plumb, axis=1, keepdims=True)
    assert np.allclose(d / np.linalg.norm(d, axis=1, keepdims=True), plumb, atol=1e-6)
    assert np.ptp(ctx.measures()["trunk_incl"]) > 40.0
    assert ctx.measures()["lumbar_flex"].max() < 10.0            # a hinge at the hips
    # the load is off the midline and the feet still balance it
    assert compiled("example_kettlebell_suitcase_deadlift", profile).qa["gates"]["balance"]["status"] == "PASS"


def test_a_goblet_squat_reaches_depth_with_the_bell_in_front_of_the_chest():
    for profile in PROFILES:
        ctx = Context(compiled("example_goblet_squat", profile).motion)
        assert np.nanmax(ctx.measures()["knee_flex.L"]) > 100.0
        gap = ctx.body_pos("thorax")[:, 1] - ctx.prop_com("kb")[:, 1]
        assert (gap > 0.1).all()
