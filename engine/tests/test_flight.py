"""A phase in the air (phases ``flight``): gravity's parabola, angular momentum, the push before it and the landing."""

import copy
from functools import lru_cache

import numpy as np
import pytest

from titere_motion import compile as compile_mod
from titere_motion import paths, resolve, semantic
from titere_motion.gates import Context, contact, flight
from titere_motion.gates import dynamics as dynamics_gate
from titere_motion.motion import dumps, loads
from titere_motion.motion.format import CompiledMotion, MotionFormatError
from titere_motion.solver import problem as pm

ROOTS = paths.discover(None, env={})
PROFILES = ("male", "female")
EXAMPLES = ("example_squat_jump", "example_forward_back_jump", "example_jumping_jack", "example_split_jump", "example_skater")
G = 9.81


@lru_cache(maxsize=None)
def compiled(slug, profile="male"):
    return compile_mod.compile_target(slug, profile)


def copy_of(slug="example_squat_jump"):
    return loads(dumps(compiled(slug).motion))


def spec(slug):
    return copy.deepcopy(resolve.resolve_slug(slug, ROOTS))


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("slug", EXAMPLES)
def test_example_compiles_qa_green_and_falls_as_gravity_says(slug, profile):
    res = compiled(slug, profile)
    assert res.exit_code == 0 and res.qa["qa_green"], [it["target"] for it in res.infeasible["items"]][:6]
    mo, ctx = res.motion, Context(res.motion)
    com = flight.system_com(ctx)
    for a, b in flight.flights(mo):
        assert all(not mo.active_contacts(i) for i in range(a + 1, b))
        assert mo.active_contacts(a) and mo.active_contacts(b)
        acc = (com[a + 2:b + 1] - 2.0 * com[a + 1:b] + com[a:b - 1]) * mo.fps ** 2
        assert np.abs(acc - [0.0, 0.0, -G]).max() < 0.1          # m/s^2, every frame, the two at its ends included
        L = flight.angular_momentum(ctx, a, b)
        assert np.abs(L - L.mean(axis=0)).max() < 0.005 * ctx.model.body_mass * ctx.H ** 2


def test_the_declared_height_is_the_time_in_the_air_and_the_rise():
    res = compiled("example_squat_jump")
    (a, b), = flight.flights(res.motion)
    assert abs((b - a) / res.motion.fps - (8 * 0.20 / G) ** 0.5) <= 0.5 / res.motion.fps + 1e-9
    r = flight.rise(Context(res.motion), a, b)
    assert abs(0.5 * (r["rise_m"] + r["fall_m"]) - 0.20) < 0.02
    p = pm.build(spec("example_squat_jump"), "male")
    held = {sp.keypose: sp.end - sp.origin for sp in p.timing.spans if sp.keypose in ("dip", "takeoff")}
    assert held["dip"] > 1.4 * held["takeoff"]                       # the other phases keep their shares of the rest


def test_feet_neither_slide_nor_lift_while_they_push_and_land():
    for slug in EXAMPLES:
        for name, c in compiled(slug).qa["gates"]["contact"]["checks"].items():
            if name.startswith("support."):
                assert c["detail"]["drift_max_m"] < 0.002, (slug, name)


def test_a_body_that_floats_is_red():
    """The same jump with the top of its flight raised 4 cm, smoothly, or hung there."""
    mo = copy_of()
    (a, b), = flight.flights(mo)
    s = (np.arange(a, b + 1) - a) / (b - a)
    mo.root_pos[a:b + 1, 2] += 0.04 * np.sin(np.pi * s) ** 2
    c = dynamics_gate.run(Context(mo))["checks"]["flight.1.parabola"]
    assert c["status"] == "FAIL" and abs(c["worst"] - 0.04) < 0.005


def test_a_body_that_turns_itself_in_the_air_is_red():
    from titere_motion.motion import compose
    mo = copy_of()
    (a, b), = flight.flights(mo)
    for i in range(a, b + 1):
        s = (i - a) / (b - a)
        mo.root_quat[i] = compose.quat_mul(compose.axis_angle_quat((1, 0, 0), 25.0 * np.sin(np.pi * s) ** 2), mo.root_quat[i])
    assert dynamics_gate.run(Context(mo))["checks"]["flight.1.momentum"]["status"] == "FAIL"


def test_a_foot_that_slides_as_it_lands_is_red():
    mo = copy_of()
    (_, b), = flight.flights(mo)
    mo.root_pos[b + 2:, 1] -= 0.02
    checks = contact.run(Context(mo))["checks"]
    assert checks["support.forefoot.L@floor"]["status"] == "FAIL"


def test_legs_that_do_not_give_are_red_and_a_low_hop_only_warns():
    mo = copy_of()
    (a, b), = flight.flights(mo)
    for s in "LR":
        mo.joints[f"knee_flex.{s}"][b:] = np.minimum(mo.joints[f"knee_flex.{s}"][b:], 15.0)
    assert flight.landing(Context(mo), 1, a, b)["L"]["status"] == "FAIL"
    hop = copy_of("example_jumping_jack")
    a, b = flight.flights(hop)[0]
    for s in "LR":
        hop.joints[f"knee_flex.{s}"][b:] = hop.joints[f"knee_flex.{s}"][b]
    assert flight.landing(Context(hop), 1, a, b)["L"]["status"] == "WARN"


def test_the_legs_of_a_split_jump_change_places():
    mo = compiled("example_split_jump").motion
    ctx = Context(mo)
    for a, b in flight.flights(mo):
        gap = ctx.site("midfoot.L")[:, 1] - ctx.site("midfoot.R")[:, 1]
        assert gap[a] * gap[b] < 0.0 and min(abs(gap[a]), abs(gap[b])) > 0.5


@pytest.mark.parametrize("edit, words", [
    (lambda d: d["params"].pop("dynamics"), "needs params.dynamics"),
    (lambda d: d["phases"][0].update(flight=True), "nothing holds a body in the air"),
    (lambda d: d["params"]["dynamics"]["jump_height"].update(v=-0.1), "must be positive"),
])
def test_a_flight_that_makes_no_sense_is_refused(edit, words):
    res = spec("example_squat_jump")
    edit(res.doc)
    assert any(words in e for e in semantic.check(res.doc, res.families).errors)
    with pytest.raises(pm.ProblemError, match=words):
        pm.build(res, "male")


def test_a_jump_higher_than_its_rep_is_refused():
    res = spec("example_squat_jump")
    res.doc["params"]["dynamics"]["jump_height"]["v"] = 9.0
    with pytest.raises(pm.ProblemError, match="do not fit in a rep"):
        pm.build(res, "male")


def test_the_flights_travel_with_the_compiled_motion():
    mo = compiled("example_squat_jump").motion
    doc = mo.to_dict()
    assert doc["dynamics"] == {"flights": [[36, 46]]}
    assert loads(dumps(mo)).dynamics == mo.dynamics
    for bad in ({"flights": [[0, 5]]}, {"flights": [[40, 90]]}, {"flights": [[36, 46], [40, 50]]}, {"jumps": []}):
        with pytest.raises(MotionFormatError):
            CompiledMotion.from_dict({**doc, "dynamics": bad})
