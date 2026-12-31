"""A cable: a bar, a handle or a rope pulled with a constant force toward a pulley."""

import copy
import dataclasses
import json
from functools import lru_cache

import jsonschema
import numpy as np
import pytest

from titere_motion import compile as compile_mod
from titere_motion import paths, resolve, scene
from titere_motion.gates import Context, balance, collision
from titere_motion.gates import dynamics as dynamics_gate
from titere_motion.model import equipment
from titere_motion.model.mjcf import prop_geometry
from titere_motion.physics import contacts
from titere_motion.solver import problem as pm

ROOTS = paths.discover(None, env={})
PROFILES = ("male", "female")
EXAMPLES = ("example_cable_pushdown", "example_cable_one_arm_curl", "example_rope_pushdown", "example_cable_row")
G = 9.81
CABLE = {"kind": "cable", "load_kg": 10.0, "anchor_x_m": 0.0, "anchor_y_m": -0.3, "anchor_z_m": 2.0}


@lru_cache(maxsize=None)
def compiled(slug, profile):
    return compile_mod.compile_target(slug, profile)


def spec(slug, **cable):
    res = copy.deepcopy(resolve.resolve_slug(slug, ROOTS))
    res.doc["props"]["cable"].update(cable)
    return res


def test_the_tension_is_the_load_at_any_length():
    g = prop_geometry("cable", CABLE)
    lengths = np.array([0.1, 1.0, 5.0])
    assert np.allclose(equipment.tension(g, lengths), 10.0 * G)
    f = equipment.pull_force(g, np.array([0.0, -0.3, 1.0]), g["anchor"][1])
    assert np.allclose(f, [0.0, 0.0, 10.0 * G])


@pytest.mark.parametrize("change", [{"load_kg": 0.0}, {"load_kg": -3.0}, {"attachment": "sled"},
                                    {"attachment": "handle", "hands": "LR"}, {"attachment": "rope", "hands": "L"},
                                    {"anchor_z_m": None}])
def test_a_cable_the_model_cannot_hold_or_pull_is_refused(change):
    cfg = {k: v for k, v in {**CABLE, **change}.items() if v is not None}
    with pytest.raises(ValueError):
        prop_geometry("cable", cfg)


def test_each_strand_of_a_rope_pulls_its_hand_only_along_itself():
    knot = np.array([0.0, 0.0, 1.4])
    grips = [("palm_center.L", 1, np.array([0.2, 0.0, 1.0])), ("palm_center.R", 2, np.array([-0.2, 0.0, 1.0]))]
    pull = np.array([0.0, 0.0, 100.0])
    sol = contacts.distribute_rope(grips, knot, pull, np.zeros(3))
    assert sol["residual_force"] == pytest.approx(0.0, abs=1e-9)
    for _, _, p, on_prop in sol["forces"]:
        on_hand = -on_prop
        assert np.allclose(np.cross(on_hand, knot - p), 0.0, atol=1e-9)
        assert on_hand[2] == pytest.approx(50.0) and on_hand[0] * p[0] < 0.0   # up, and in toward the other hand
    # a pull across the strands' plane is one they cannot pass
    assert contacts.distribute_rope(grips, knot, np.array([0.0, 30.0, 100.0]), np.zeros(3))["residual_force"] == pytest.approx(30.0)


def test_a_pull_moves_the_point_the_floor_must_push_at():
    com = np.array([0.0, 0.0, 1.0])
    assert np.allclose(equipment.balance_point(com, 70.0, []), [0.0, 0.0])
    # 100 N forward (-Y) at 1 m, by 70 kg: the pressure goes forward by its moment over the weight
    p = equipment.balance_point(com, 70.0, [(np.array([0.0, 0.0, 1.0]), np.array([0.0, -100.0, 0.0]))])
    assert np.allclose(p, [0.0, -100.0 / (70.0 * G)])


def test_the_spec_fields_reach_the_model_and_nothing_is_dropped():
    prob = pm.build(spec("example_cable_one_arm_curl"), "male")
    d = prob.model.props["cable"].data
    assert d["hands"] == "L" and d["attachment"] == "handle"
    assert np.allclose(d["anchor"][1], [0.2, -0.6, 0.12])                    # left +X, forward -Y
    assert d["pull"]["force_N"] == pytest.approx(9 * G)
    with pytest.raises(pm.ProblemError, match="stack"):
        pm.build(spec("example_cable_one_arm_curl", stack=3), "male")
    res = spec("example_cable_one_arm_curl")
    del res.doc["props"]["cable"]["anchor"]
    with pytest.raises(pm.ProblemError, match="anchor"):
        pm.build(res, "male")


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("slug", EXAMPLES)
def test_cable_example_compiles_qa_green_and_the_hands_hold_the_tension(slug, profile):
    res = compiled(slug, profile)
    assert res.exit_code == 0 and res.qa["qa_green"], [it["target"] for it in res.infeasible["items"]][:6]
    assert res.qa["gates"]["collision"]["checks"]["line.cable"]["status"] == "PASS"
    ctx = Context(res.motion)
    data = ctx.model.props["cable"].data
    load = data["pull"]["force_N"]
    r = dynamics_gate.inverse(ctx)
    for i in (0, ctx.motion.n // 2):
        held = r["loads"][i]["cable"]
        assert held["tension_N"] == pytest.approx([load], rel=1e-6)
        # nothing else holds the attachment: the hands feel the tension, less its small weight and inertia
        total = np.linalg.norm(np.sum(list(held["force_on_body"].values()), axis=0))
        assert abs(total - load) < 0.1 * load + 2.0 * G * ctx.model.props["cable"].mass_kg


def test_the_pull_loads_the_joints_it_should():
    """A pushdown: the elbows extend against the cable; without it their torque nearly vanishes."""
    mo = compiled("example_cable_pushdown", "male").motion
    ctx = Context(mo)
    k = ctx.model.dof_names.index("elbow_flex.L") + 6
    with_pull = dynamics_gate.inverse(ctx)["tau"][0, k]
    props = copy.deepcopy(mo.props)
    props["cable"]["load_kg"] = 0.5
    light = Context(dataclasses.replace(mo, props=props))
    without = dynamics_gate.inverse(light)["tau"][0, k]
    forearm = 0.25
    assert with_pull < 0 < without + 5.0                                     # extension
    assert without - with_pull > 0.5 * 0.5 * 14 * G * forearm


def test_the_balance_gate_counts_the_pull():
    """The row leans back against the cable: with the load gone the same pose has its weight behind."""
    mo = compiled("example_cable_row", "male").motion
    now = Context(mo)
    point, com = balance.balance_point(now, 0), balance.system_com(now, 0)
    assert point[1] < com[1] - 0.05                                          # pressure ahead of the mass (-Y)
    assert balance.run(now)["checks"]["com_support"]["status"] == "PASS"


def test_a_line_through_the_body_fails_the_gate():
    mo = compiled("example_cable_row", "male").motion
    props = copy.deepcopy(mo.props)
    props["cable"]["anchor_y_m"] = 1.5                                        # the pulley behind the back
    ctx = Context(dataclasses.replace(mo, props=props))
    assert collision.run(ctx)["checks"]["line.cable"]["status"] == "FAIL"


def test_a_line_between_the_thighs_into_the_groin_fails_the_gate():
    """The proxies leave a gap under the pelvis between the thighs, through which a pulley behind the hips
    pulled a bar in front of them; under the crotch a line is free to pass (a pull-through)."""
    mo = compiled("example_cable_row", "male").motion
    ctx = Context(mo)
    hip = 0.5 * (ctx.body_pos("femur.L")[0] + ctx.body_pos("femur.R")[0])
    held = ctx.held_pull

    def through(z):
        a, b = np.array([0.0, hip[1] - 0.3, z]), np.array([0.0, hip[1] + 0.3, z])
        ctx.held_pull = lambda name, i: {**held(name, i), "lines": [("line", a, b)]}
        return collision._lines(ctx, "cable")[0][0]

    assert through(hip[2] - 0.05) > 0.0
    assert through(hip[2] - 0.16) == 0.0


@pytest.mark.parametrize("slug, names", [("example_cable_pushdown", ["line"]),
                                         ("example_rope_pushdown", ["line", "strand.L", "strand.R"])])
def test_the_scene_shows_the_cable_and_its_pulley(slug, names):
    mo = compiled(slug, "male").motion
    sc = scene.export_scene(mo)
    jsonschema.validate(sc, json.loads((paths.SCHEMA_DIR / "titere.scene-1.schema.json").read_text()))
    assert [e["name"] for e in sc["lines"]] == names
    line = sc["lines"][0]
    assert line["kind"] == "cable" and line["anchor"] == "pulley" and len(line["points"]) == mo.n
    data = Context(mo).model.props["cable"].data
    assert all(np.allclose(p[1], data["anchor"][1], atol=1e-4) for p in line["points"])
    assert np.allclose(line["tension_N"], data["pull"]["force_N"], atol=0.01)


def test_a_motion_without_lines_exports_the_bundle_it_always_did():
    assert "lines" not in scene.export_scene(compiled("example_ez_bar_curl", "male").motion)


def test_neutral_handles_end_a_cable_bar():
    """An attachment with its hand sections across it has nothing beyond them; an EZ one goes on."""
    ends = {a: [g[0] for g in prop_geometry("cable", {**CABLE, "grip_angle_deg": a, "grip_half_width_m": 0.15})["geoms"]]
            for a in (90.0, 25.0)}
    assert ends[90.0] == ["shaft", "grip.L", "grip.R"]
    assert ends[25.0] == ["shaft", "grip.L", "outer.L", "grip.R", "outer.R"]
