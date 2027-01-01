"""An elastic band: tension by its stretch, anchored at a point or held down by the feet."""

import copy
import dataclasses
import json
from functools import lru_cache

import jsonschema
import numpy as np
import pytest

from titere_motion import compile as compile_mod
from titere_motion import paths, report, resolve, scene
from titere_motion.gates import Context, balance
from titere_motion.gates import dynamics as dynamics_gate
from titere_motion.model import equipment
from titere_motion.model.mjcf import prop_geometry
from titere_motion.solver import problem as pm

ROOTS = paths.discover(None, env={})
PROFILES = ("male", "female")
EXAMPLES = ("example_band_curl", "example_band_lateral_raise", "example_band_one_arm_row", "example_band_chest_press")
G = 9.81
LOOK_AHEAD_ERROR_M = 0.01
BAND = {"kind": "band", "rest_length_m": 0.5, "stiffness_N_m": 100.0}
POINT = {"anchor_x_m": 0.0, "anchor_y_m": -1.0, "anchor_z_m": 1.0}


@lru_cache(maxsize=None)
def compiled(slug, profile):
    return compile_mod.compile_target(slug, profile)


def test_a_band_pulls_by_its_stretch_and_never_pushes():
    g = prop_geometry("band", {**BAND, **POINT, "hands": "L"})
    assert np.allclose(equipment.tension(g, np.array([0.2, 0.5, 0.6, 1.5])), [0.0, 0.0, 10.0, 100.0])


@pytest.mark.parametrize("change", [{"rest_length_m": 0.0}, {"stiffness_N_m": -1.0}, {"attachment": "rope"}])
def test_a_band_without_its_physics_is_refused(change):
    with pytest.raises(ValueError):
        prop_geometry("band", {**BAND, **POINT, **change})


def test_which_lines_a_band_runs_as():
    palms = {"L": np.array([0.2, -0.3, 1.0]), "R": np.array([-0.2, -0.3, 1.0])}
    feet = {"midfoot.L": np.array([0.1, 0.0, 0.0]), "midfoot.R": np.array([-0.1, 0.0, 0.0]),
            "heel_lat.L": np.array([0.12, 0.1, 0.0]), "mt5_head.L": np.array([0.12, -0.1, 0.0])}
    c, R = np.zeros(3) + [0.0, -0.3, 1.0], np.eye(3)

    def names(**cfg):
        out = equipment.pulls(prop_geometry("band", {**BAND, **cfg}), c, R, palms, feet.__getitem__)
        return {p.name: p for p in out}

    two = names(hands="LR", anchor_at="feet")
    assert set(two) == {"line.L", "line.R"} and two["line.L"].holds == (("midfoot.L", 1.0),)
    assert np.allclose(two["line.L"].force * [-1, 1, 1], two["line.R"].force) and two["line.L"].force[2] < 0
    tied = names(hands="LR", **POINT)
    assert np.allclose(tied["line.L"].anchor, tied["line.R"].anchor) and not tied["line.L"].holds
    one = names(hands="L", anchor_at="feet")["line"]
    assert np.allclose(one.anchor, [0.12, 0.0, 0.0]) and sum(w for _, w in one.holds) == 1.0
    assert set(names(hands="LR", attachment="bar", **POINT)) == {"line"}       # a bar is pulled at its centre


def test_the_spec_says_where_the_band_is_anchored():
    res = copy.deepcopy(resolve.resolve_slug("example_band_curl", ROOTS))
    assert pm.build(res, "male").model.props["band"].data["anchor"][0] == "sides"
    res.doc["props"]["band"]["anchor"] = "ceiling"
    with pytest.raises(pm.ProblemError, match="anchor"):
        pm.build(res, "male")


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("slug", EXAMPLES)
def test_band_example_compiles_qa_green_and_the_pull_grows_with_the_stretch(slug, profile):
    res = compiled(slug, profile)
    assert res.exit_code == 0 and res.qa["qa_green"], [it["target"] for it in res.infeasible["items"]][:6]
    assert res.qa["gates"]["collision"]["checks"]["line.band"]["status"] == "PASS"
    ctx = Context(res.motion)
    p = ctx.model.props["band"].data["pull"]
    first, turn = ctx.held_pull("band", 0), ctx.held_pull("band", ctx.motion.n // 2 - 10)
    for s in (first, turn):
        for q, t in zip(s["pulls"], s["tension"]):
            length = np.linalg.norm(q.anchor - q.attach)
            assert t == pytest.approx(p["stiffness_N_m"] * max(length - p["rest_m"], 0.0), abs=1e-6)
    assert turn["tension"][0] > first["tension"][0] + 5.0


@pytest.mark.parametrize("profile", PROFILES)
def test_the_feet_that_hold_a_band_down_feel_it_and_the_floor_does_not(profile):
    """The band is inside the system: the floor carries the weight only, and the balance is the centre
    of mass's own."""
    ctx = Context(compiled("example_band_curl", profile).motion)
    r = dynamics_gate.inverse(ctx)
    weight = G * (ctx.model.body_mass + ctx.model.props["band"].mass_kg)
    top = ctx.motion.keypose_frames()["top"][0] + 3
    load = r["loads"][top]["band"]
    assert min(load["tension_N"]) > 30.0
    assert r["support_force"][top] == pytest.approx(weight, rel=0.03)
    on = load["force_on_body"]
    assert on["palm_center.L"][2] < -25.0 < 25.0 < on["midfoot.L"][2]
    assert np.allclose(balance.balance_point(ctx, top), balance.system_com(ctx, top)[:2])


@pytest.mark.parametrize("rest_m, status", [(3.0, "FAIL"), (None, "WARN"), (0.6, "PASS")])
def test_a_band_that_does_not_stretch_is_not_green(rest_m, status):
    """Slack for the whole rep the band trains nothing (FAIL); slack for part of it, the load vanishes
    there (WARN). ``None``: a rest length between the shortest and the longest the band gets."""
    mo = compiled("example_band_curl", "male").motion
    ctx = Context(mo)
    length = [np.linalg.norm(q.anchor - q.attach) for i in range(mo.n) for q in ctx.held_pull("band", i)["pulls"]]
    rest = 0.5 * (min(length) + max(length)) if rest_m is None else rest_m
    props = copy.deepcopy(mo.props)
    props["band"]["rest_length_m"] = rest
    rep = report.evaluate(dataclasses.replace(mo, props=props), ["dynamics"])
    c = rep["gates"]["dynamics"]["checks"]["pull.band.tension"]
    assert c["status"] == status and c["worst"] == pytest.approx(150.0 * max(min(length) - rest, 0.0), abs=1e-3)
    assert rep["qa_green"] == (status != "FAIL")
    slack = [i for i in range(mo.n) if min(np.array(length).reshape(mo.n, 2)[i]) <= rest]
    frames = [i for a, b in c.get("warn_frames", []) + c["fail_frames"] for i in range(a, b + 1)]
    assert frames == slack
    if status == "FAIL":
        assert "pull:band.tension" in [it["target"] for it in rep["infeasible"]["items"]]


def test_one_slack_strand_of_two_is_not_hidden_by_the_other():
    mo = compiled("example_band_curl", "male").motion
    ctx = Context(mo)
    held = ctx.held_pull
    ctx.held_pull = lambda name, i: {**held(name, i), "tension": [80.0, 0.0]}
    assert dynamics_gate.pull_check(ctx, "band")["status"] == "FAIL"


def test_the_look_ahead_takes_the_inertia_of_the_centre_of_mass_not_of_the_pull():
    """The dynamic centre of pressure the solver looks ahead with is the one of the full inverse dynamics,
    though the band's pull changes over the rep."""
    from titere_motion.solver.run import zmp_points
    from titere_motion.solver.solve import Solver

    mo = compiled("example_band_one_arm_row", "male").motion
    ctx = Context(mo)
    sv = Solver(pm.build(resolve.resolve_slug("example_band_one_arm_row", ROOTS), "male"))
    zmp, _ = zmp_points(sv, list(ctx.qpos), mo.fps)
    off = np.abs(zmp - dynamics_gate.inverse(ctx)["pressure"])[1:-1]
    # what is left is the angular momentum of the moving arm, which a point mass does not have
    assert np.median(off) < 0.003 and off.max() < LOOK_AHEAD_ERROR_M


def test_the_scene_shows_both_strands_and_what_holds_them():
    mo = compiled("example_band_curl", "male").motion
    sc = scene.export_scene(mo)
    jsonschema.validate(sc, json.loads((paths.SCHEMA_DIR / "titere.scene-1.schema.json").read_text()))
    assert [(e["name"], e["kind"], e["anchor"]) for e in sc["lines"]] == [("line.L", "band", "feet"), ("line.R", "band", "feet")]
    assert sc["lines"][0]["points"][0][1][2] < 0.01 and max(sc["lines"][0]["tension_N"]) > min(sc["lines"][0]["tension_N"])


# ---- a band under the feet is only held down by feet that stand on it

def stepping(d):
    """The band's own foot steps: on its sole in one keypose, on its ball in the next."""
    kps = list(dict.fromkeys(ph.get("hold", ph.get("to")) for ph in d["phases"]))
    d["contacts"] = [c for c in d["contacts"] if "sole.L" not in c["site"]] + [
        {"site": "sole.R", "on": "floor", "lock": "full", "phase": "all"},
        {"site": "sole.L", "on": "floor", "lock": "full", "phase": kps[:1]},
        {"site": "forefoot.L", "on": "floor", "lock": "full", "phase": kps[1:]}]


def lifted(d):
    stepping(d)
    d["contacts"].pop()


@pytest.mark.parametrize("edit", [stepping, lifted])
def test_a_band_under_a_foot_that_leaves_the_floor_is_refused(edit):
    from titere_motion import semantic
    doc = copy.deepcopy(resolve.resolve_slug("example_band_lateral_raise", ROOTS).doc)
    assert semantic.check(doc).errors == []
    edit(doc)
    assert [e for e in semantic.check(doc).errors if "sole.L or forefoot.L" in e]
    with pytest.raises(pm.ProblemError, match="sole.L or forefoot.L"):
        pm.build(resolve.resolve_doc(doc, ROOTS), "male")


def test_a_foot_that_stays_on_its_ball_while_the_heel_lifts_still_holds_the_band():
    doc = copy.deepcopy(resolve.resolve_slug("example_band_lateral_raise", ROOTS).doc)
    stepping(doc)
    next(c for c in doc["contacts"] if c["site"] == "forefoot.L")["phase"] = "all"
    pm.build(resolve.resolve_doc(doc, ROOTS), "male")


def test_the_gate_fails_the_frames_on_which_no_foot_holds_the_band():
    from titere_motion.gates import contact
    mo = compiled("example_band_lateral_raise", "male").motion
    assert contact.run(Context(mo))["checks"]["band_foot.band.L"]["status"] == "PASS"
    up = copy.deepcopy(mo)
    c = next(c for c in up.contacts if c.site == "sole.L")
    c.frames = [[0, 9]]
    g = contact.run(Context(up))["checks"]["band_foot.band.L"]
    assert g["status"] == "FAIL" and g["fail_frames"] == [[10, mo.n - 1]]
