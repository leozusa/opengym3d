"""A guided bar (Smith machine): a barbell that only moves along its rail."""

import copy
import dataclasses
import json
from functools import lru_cache

import jsonschema
import numpy as np
import pytest

from titere_motion import compile as compile_mod
from titere_motion import paths, resolve, scene
from titere_motion.gates import Context, balance, contact
from titere_motion.gates import dynamics as dynamics_gate
from titere_motion.model.mjcf import prop_geometry
from titere_motion.solver import problem as pm

ROOTS = paths.discover(None, env={})
PROFILES = ("male", "female")
SLUG = "example_guided_squat"
G = 9.81


@lru_cache(maxsize=None)
def compiled(profile):
    return compile_mod.compile_target(SLUG, profile)


def test_a_rail_adds_a_guide_and_changes_nothing_else_of_the_bar():
    plain = prop_geometry("bar", {"kind": "barbell", "mass_kg": 50.0})
    guided = prop_geometry("bar", {"kind": "barbell", "mass_kg": 50.0, "guide_y_m": 0.1, "guide_tilt_deg": 7.0})
    point, normal = guided.pop("guide")
    assert repr(plain) == repr(guided)
    assert np.allclose(point, [0.0, 0.1, 0.0])
    along = np.array([0.0, -np.sin(np.radians(7.0)), np.cos(np.radians(7.0))])       # the top forward, -Y
    assert normal @ along == pytest.approx(0.0, abs=1e-12) and np.linalg.norm(normal) == pytest.approx(1.0)


@pytest.mark.parametrize("rail", [{"tilt": {"v": 5, "unit": "deg"}}, {"forward": {"v": 0, "unit": "m"}, "width": 3},
                                  {"forward": {"v": 0, "unit": "m"}, "tilt": {"v": 60, "unit": "deg"}}])
def test_a_rail_the_model_cannot_place_is_refused(rail):
    res = copy.deepcopy(resolve.resolve_slug(SLUG, ROOTS))
    res.doc["props"]["bar"]["rail"] = rail
    with pytest.raises(pm.ProblemError, match="rail"):
        pm.build(res, "male")


@pytest.mark.parametrize("profile", PROFILES)
def test_guided_squat_compiles_qa_green_on_its_rail(profile):
    res = compiled(profile)
    assert res.exit_code == 0 and res.qa["qa_green"], [it["target"] for it in res.infeasible["items"]][:6]
    assert res.qa["gates"]["contact"]["checks"]["guide.bar"]["status"] == "PASS"
    ctx = Context(res.motion)
    bar = res.motion.prop_poses["bar"][0]
    assert np.ptp(bar[:, 1]) < 0.005 < 0.3 < np.ptp(bar[:, 2])
    feet = 0.5 * (ctx.site("midfoot.L") + ctx.site("midfoot.R"))
    assert np.all(feet[:, 1] < bar[:, 1] - 0.1)                               # the feet ahead of the bar
    assert ctx.measures()["knee_flex.L"][res.motion.keypose_frames()["bottom"][0]] > 95.0


@pytest.mark.parametrize("profile", PROFILES)
def test_the_rail_supplies_the_horizontal_reaction_the_feet_answer(profile):
    """Statics of a held frame about the midfoot: the bar's and the body's weight behind the feet are held
    by the rail's push forward, taken at the bar's height."""
    mo = compiled(profile).motion
    ctx = Context(mo)
    r = dynamics_gate.inverse(ctx)
    weight = G * (ctx.model.body_mass + ctx.model.props["bar"].mass_kg)
    push = r["loads"][0]["bar"]["guide_N"]
    assert r["residual_force"][0] < 1.0 and r["residual_moment"][0] < 1.0
    # the pressure under the feet is where the weight and the rail's push meet the floor
    n = ctx.model.props["bar"].data["guide"][1]
    com, z = balance.system_com(ctx, 0), mo.prop_poses["bar"][0][0, 2]
    pressure = com[1] + push * n[1] * z / weight
    toe, heel = ctx.site("toe_tip.L")[0, 1], ctx.site("heel_med.L")[0, 1]
    assert toe < pressure < heel < com[1] + 0.05
    assert abs(push) < 0.2 * weight


def test_without_its_rail_the_same_lift_falls_backward():
    mo = compiled("male").motion
    props = copy.deepcopy(mo.props)
    for k in ("guide_y_m", "guide_tilt_deg"):
        props["bar"].pop(k, None)
    free = Context(dataclasses.replace(mo, props=props))
    assert dynamics_gate.run(free)["checks"]["residual_moment"]["status"] == "FAIL"


def test_the_gate_rejects_a_bar_off_its_rail():
    mo = compiled("male").motion
    props = copy.deepcopy(mo.props)
    props["bar"]["guide_y_m"] += 0.02
    assert contact.run(Context(dataclasses.replace(mo, props=props)))["checks"]["guide.bar"]["status"] == "FAIL"


def test_the_scene_shows_the_rail():
    mo = compiled("male").motion
    sc = scene.export_scene(mo)
    jsonschema.validate(sc, json.loads((paths.SCHEMA_DIR / "titere.scene-1.schema.json").read_text()))
    (rail,) = sc["lines"]
    assert rail["kind"] == "rail" and rail["prop"] == "bar" and "anchor" not in rail
    foot, top = rail["points"][0]
    assert foot[2] == 0.0 and top[2] > Context(mo).H and foot[1] == pytest.approx(0.1)
