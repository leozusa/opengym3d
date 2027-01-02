"""Steps: one foot at a time, in place or ahead (params.dynamics.advance): the loop closes moved forward."""

import copy
from functools import lru_cache

import numpy as np
import pytest

from titere_motion import compile as compile_mod
from titere_motion import paths, resolve, semantic
from titere_motion.gates import Context, flight, geometry
from titere_motion.motion import dumps, loads
from titere_motion.solver import dynamic_spec
from titere_motion.solver import problem as pm

ROOTS = paths.discover(None, env={})
PROFILES = ("male", "female")
AHEAD = {"example_walk": 1.24, "example_farmers_walk": 1.0, "example_walking_lunge": 1.6}
EXAMPLES = (*AHEAD, "example_run_in_place")


@lru_cache(maxsize=None)
def compiled(slug, profile="male"):
    return compile_mod.compile_target(slug, profile)


def spec(slug):
    return copy.deepcopy(resolve.resolve_slug(slug, ROOTS))


def feet(mo, i):
    return {c.site[-1] for c in mo.active_contacts(i) if c.on == "floor"}


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("slug", EXAMPLES)
def test_example_compiles_qa_green(slug, profile):
    res = compiled(slug, profile)
    assert res.exit_code == 0 and res.qa["qa_green"], [it["target"] for it in res.infeasible["items"]][:6]
    for name, c in res.qa["gates"]["contact"]["checks"].items():
        if name.startswith("support."):
            assert (c["detail"]["drift_max_m"] or 0.0) < 0.002, name


@pytest.mark.parametrize("slug", sorted(AHEAD))
def test_the_rep_ends_ahead_in_the_pose_it_began(slug):
    mo = compiled(slug).motion
    assert np.allclose(mo.root_pos[-1] - mo.root_pos[0], [0.0, -AHEAD[slug], 0.0], atol=1e-9)
    assert max(abs(v[-1] - v[0]) for v in mo.joints.values()) < 1e-9
    v = np.diff(mo.root_pos, axis=0) * mo.fps
    change = np.linalg.norm(np.diff(v, axis=0), axis=1)
    assert np.linalg.norm(v[0] - v[-1]) <= change.max()          # and at the speed it began: the seam is a frame like another
    assert feet(mo, 0) == feet(mo, mo.n - 1)
    moved = loads(dumps(mo))
    moved.dynamics = {"flights": []}
    assert geometry.run(Context(moved))["checks"]["loop_closure"]["status"] == "FAIL"


def test_walking_never_leaves_the_floor_and_stands_on_each_foot_in_turn():
    mo = compiled("example_walk").motion
    on = [feet(mo, i) for i in range(mo.n)]
    assert all(on)
    single = ["".join(x) for x in on if len(x) == 1]
    assert "L" in single and "R" in single and 0.5 < len(single) / mo.n < 0.9
    ctx = Context(mo)
    heel, ball = ctx.site("heel.R")[:, 2], ctx.site("mt1_head.R")[:, 2]
    k = mo.keypose_frames()["strike_r"][0]
    assert ball[k] - heel[k] > 0.02                               # it lands on its heel
    last = max(i for i in range(mo.n - 1) if "L" in feet(mo, i) and "L" not in feet(mo, i + 1) and i > k)
    assert ctx.site("heel.L")[last, 2] > 0.03                     # and leaves from its ball


def test_running_in_place_has_a_short_flight_between_the_feet():
    mo = compiled("example_run_in_place").motion
    fl = flight.flights(mo)
    assert len(fl) == 2 and all(0.05 < (b - a) / mo.fps < 0.2 for a, b in fl)
    assert all(len(feet(mo, a)) == 1 and feet(mo, a) != feet(mo, b) for a, b in fl)
    assert np.allclose(mo.root_pos[0], mo.root_pos[-1], atol=1e-9)


def test_a_trailing_foot_needs_no_place_of_its_own():
    """The spec places the soles; the ball of the foot left behind is where the last step put it, less the advance."""
    from titere_motion.solver import dynamic_run
    p = pm.build(spec("example_walk"), "female")
    dynamic_run.place_feet(p)
    first, last = (next(c for c in p.contacts if c.site == "forefoot.R" and c.active_in(k)) for k in ("start", "end"))
    assert p.placement[last.anchor]["y"] - p.placement[first.anchor]["y"] == pytest.approx(-AHEAD["example_walk"])


def test_an_advance_has_to_end_in_the_pose_it_began():
    res = spec("example_walk")
    res.doc["keyposes"]["end"]["targets"]["knee_flex.L"]["v"] = 40
    assert any("needs the targets of" in e for e in semantic.check(res.doc, res.families).errors)
    res = spec("example_walk")
    res.doc["phases"] = res.doc["phases"][1:]
    assert any("begin the rep with a short hold" in e for e in dynamic_spec.problems(res.doc))


def test_a_step_with_no_foot_on_the_floor_names_its_phase():
    res = spec("example_walk")
    for c in res.doc["contacts"]:
        if isinstance(c.get("phase"), list):
            c["phase"] = [k for k in c["phase"] if k not in ("mid_l", "mid_r")]
    said = dynamic_spec.problems(res.doc)
    assert any("phase 3 (to 'mid_l')" in e and "flight" in e for e in said)
    with pytest.raises(pm.ProblemError, match="mid_l"):
        pm.build(res, "male")


def test_two_poses_on_different_feet_need_a_flight_between_them():
    res = spec("example_run_in_place")
    res.doc["phases"][2].pop("flight")
    assert any("phase 3 (to 'land_r')" in e and "no contact stays" in e for e in dynamic_spec.problems(res.doc))


def test_the_last_step_of_a_run_bends_its_knee_in_the_next_rep():
    from titere_motion.gates import dynamics as dynamics_gate
    for profile in PROFILES:
        checks = dynamics_gate.run(Context(compiled("example_run_in_place", profile).motion))["checks"]
        last = [c for k, c in checks.items() if k.startswith("landing.2.")]
        assert last and all(c["detail"]["frames_to_lowest"] > 0 for c in last)


@pytest.mark.parametrize("mass,status", [(24.0, "PASS"), (130.0, "FAIL")])
def test_a_load_no_one_carries_is_red_on_the_axes_the_slow_table_leaves_out(mass, status):
    from titere_motion.gates import dynamics as dynamics_gate
    mo = loads(dumps(compiled("example_farmers_walk").motion))
    for p in ("db_l", "db_r"):
        mo.props[p]["mass_kg"] = mass
    checks = dynamics_gate.run(Context(mo))["checks"]
    assert checks["effort.axes.scap_elevation"]["status"] == status
