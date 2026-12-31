"""Outside pulls on a body carried by a seat or a bench: the balance gate takes their moments where the
supports answer them, and says what the full inverse dynamics says."""

import copy
import dataclasses
from functools import lru_cache

import numpy as np
import pytest

from titere_motion import compile as compile_mod
from titere_motion.gates import Context, balance
from titere_motion.gates import dynamics as dynamics_gate
from titere_motion.model import equipment
from titere_motion.motion import compose

PROFILES = ("male", "female")
G = 9.81


@lru_cache(maxsize=None)
def compiled(slug, profile):
    return compile_mod.compile_target(slug, profile)


def still(mo, k=0, n=4):
    """Frame ``k`` held still for ``n`` frames."""
    def t(a):
        return np.repeat(np.asarray(a)[k:k + 1], n, 0)

    return dataclasses.replace(
        mo, root_pos=t(mo.root_pos), root_quat=t(mo.root_quat), joints={a: t(v) for a, v in mo.joints.items()},
        prop_poses={a: (t(p), t(q)) for a, (p, q) in mo.prop_poses.items()}, phases=[],
        contacts=[dataclasses.replace(c, frames=[[0, n - 1]]) for c in mo.contacts if c.active(k)])


def with_cables(mo, forward_m, height_m, kg):
    """The motion with a cable handle in each hand instead of its dumbbells."""
    props, poses = copy.deepcopy(mo.props), dict(mo.prop_poses)
    side = {c.prop: c.site[-1] for c in mo.contacts if c.site.startswith("palm_center.")}
    for name, s in side.items():
        props[name] = {"kind": "cable", "load_kg": kg, "attachment": "handle", "hands": s,
                       "anchor_x_m": 0.2 if s == "L" else -0.2, "anchor_y_m": -forward_m, "anchor_z_m": height_m}
    tmp = dataclasses.replace(mo, props=props, dumbbell_path=None)
    ctx = Context(tmp)
    for name in side:
        pq = [compose.held_prop(ctx.model, q, name) for q in ctx.qpos]
        poses[name] = (np.array([p for p, _ in pq]), np.array([r for _, r in pq]))
    return dataclasses.replace(tmp, prop_poses=poses)


@pytest.mark.parametrize("forward", [-2.0, 2.0])
@pytest.mark.parametrize("kg", [1.0, 10.0, 20.0])
def test_seated_the_balance_point_is_where_the_inverse_dynamics_puts_the_pressure(forward, kg):
    """Sitting against a backrest, a cable in each hand from in front or from behind, held still."""
    ctx = Context(with_cables(still(compiled("example_seated_dumbbell_press", "male").motion), forward, 1.2, kg))
    r = dynamics_gate.inverse(ctx)
    checks = dynamics_gate.run(ctx)["checks"]
    carried = checks["residual_force"]["status"] == checks["residual_moment"]["status"] == "PASS"
    point = balance.balance_point(ctx, 1)
    com_support = balance.run(ctx)["checks"]["com_support"]
    if carried:
        assert np.allclose(point, r["pressure"][1], atol=0.005)
        assert com_support["status"] == "PASS"
    else:                                          # nothing the supports can do holds it
        assert com_support["status"] == "FAIL"


def test_a_pull_the_seat_and_the_backrest_cannot_hold_is_out_of_balance():
    ctx = Context(with_cables(still(compiled("example_seated_dumbbell_press", "male").motion), 2.0, 1.6, 60.0))
    assert balance.run(ctx)["checks"]["com_support"]["status"] == "FAIL"


def test_the_backrest_answers_a_pull_from_behind_at_its_own_height():
    """The pull leans the body on the backrest, which pushes it forward: about the floor the same pull
    would tip it half a metre back."""
    ctx = Context(with_cables(still(compiled("example_seated_dumbbell_press", "male").motion), -2.0, 1.2, 20.0))
    held = [ctx.held_pull(n, 1)["pulls"][0] for n in ("db_l", "db_r")]
    com, mass = balance.system_com(ctx, 1), ctx.model.body_mass + 1.0
    forces = [(q.attach, q.force) for q in held]
    about_floor = equipment.balance_point(com, mass, forces)
    assert about_floor[1] - balance.balance_point(ctx, 1)[1] > 0.3


def test_on_the_floor_nothing_changes():
    ctx = Context(compiled("example_cable_row", "male").motion)
    assert balance.support_level(ctx, 0, ctx.com[0], 80.0, [])[0] == 0.0


def test_a_rail_on_a_bench_is_allowed_only_its_height_over_the_bench():
    """The rail pushes at the bar and the bench answers at its own height: that lever, not the bar's height
    over the floor, is what the allowance may move the balance by."""
    mo = still(compiled("example_bench_press", "male").motion)
    props = copy.deepcopy(mo.props)
    bar = next(n for n, c in props.items() if c["kind"] == "barbell")
    props[bar].update(guide_y_m=float(mo.prop_poses[bar][0][0, 1]), guide_tilt_deg=0.0)
    ctx = Context(dataclasses.replace(mo, props=props))
    com = balance.system_com(ctx, 0)
    moved = balance.balance_point(ctx, 0, com[:2] + [0.0, 5.0])[1] - com[1]
    z = ctx.xpos[0, ctx.model.props[bar].body][2]
    assert 0.2 * (z - 0.45) - 0.01 < moved < 0.2 * (z - 0.25)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("slug, off_floor", [("example_seated_cable_row", 0.005), ("example_seated_cable_press", 0.08)])
def test_seated_cable_examples_are_green_and_balanced_where_the_supports_push(slug, off_floor, profile):
    res = compiled(slug, profile)
    assert res.exit_code == 0 and res.qa["qa_green"], [it["target"] for it in res.infeasible["items"]][:6]
    ctx = Context(res.motion)
    r = dynamics_gate.inverse(ctx)
    k = res.motion.phases[2].frames                                   # the middle of the turn's hold
    i = (k[0] + k[1]) // 2
    point = balance.balance_point(ctx, i)
    assert np.allclose(point, r["pressure"][i], atol=0.01)
    names = [n for n, p in ctx.model.props.items() if "pull" in p.data]
    forces = [(q.attach, q.force) for n in names for q in ctx.held_pull(n, i)["pulls"]]
    mass = ctx.model.body_mass + sum(ctx.model.props[n].mass_kg for n in names)
    about_floor = equipment.balance_point(balance.system_com(ctx, i), mass, forces)
    assert abs(about_floor[1] - point[1]) > off_floor                 # moments about the floor put it elsewhere
