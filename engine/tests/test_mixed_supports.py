"""Motions that cross pieces: a machine beside a ball, straps or a hold, a cable on a ball. There is one balance for
them, gates.supports.region with the machine's load in it, and it agrees with the machines' own where both can judge."""

import copy

import mujoco
import numpy as np
import pytest
from supported import PROFILES, context

from titere_motion import compile as compile_mod
from titere_motion import paths, resolve
from titere_motion.gates import Context, balance, dynamics, machines
from titere_motion.gates import supports as gate
from titere_motion.gates.common import th
from titere_motion.physics import contacts
from titere_motion.physics import machines as machine_physics
from titere_motion.physics import supports as physics

ROOTS = paths.discover(None, env={})


def spec(slug, change):
    res = copy.deepcopy(resolve.resolve_slug(slug, ROOTS))
    change(res.doc)
    return res


def m(v, **by_profile):
    return {"v": v, "unit": "m", **({"by_profile": by_profile} if by_profile else {})}


def w(v, weight=None):
    return {"v": v, "unit": "deg", **({} if weight is None else {"w": weight})}


# ------------------------------------------------------------------ one balance


@pytest.mark.parametrize("slug", ["example_lying_leg_curl", "example_machine_hip_abduction"])
def test_the_region_says_of_a_machine_what_still_says(slug):
    """With nothing but a machine both judges hold: the same forces at a pose, and a centre of mass inside the region by
    the margin that ``still`` shifts it."""
    ctx = context(slug, "male")
    i, model = ctx.motion.n // 2, ctx.model
    d = mujoco.MjData(model.mj)
    model.forward(ctx.qpos[i], ctx.motion.prop_pose(i), d=d)
    zero = np.zeros(model.mj.nv)
    b, mu = contacts.inverse_dynamics(model.mj, d, ctx.qpos[i], zero, zero), th("dynamics", "friction_mu")
    pts, loads, hands = gate.points(ctx, i), machine_physics.loads(ctx, i, still=True), machine_physics.held(ctx, i)
    ours = physics.distribute(model.mj, d, pts, mu, b, None, {}, loads, hands)
    theirs = machine_physics.distribute(model.mj, d, [(p.body, p.at, p.normal, p.cost, p.mu) for p in pts], mu, b, None, loads, hands)
    assert np.allclose(ours["generalized"], theirs["generalized"], atol=1e-6)
    assert machines.still(ctx)["status"] == "PASS"
    assert min(balance.held_still(ctx, k) for k in range(0, ctx.motion.n, 20)) > th("balance", "com_margin_m")


def press_on_a_ball(load):
    def change(doc):
        del doc["props"]["seat"]
        doc["props"]["ball"] = {"kind": "ball", "diameter": m(0.6, male=0.6, female=0.55)}
        doc["props"]["arm"]["load"] = {"v": load, "unit": "kg"}
        doc["props"]["arm"]["axis"]["height"] = {"v": 1.16, "unit": "H"}
        doc["contacts"] = [{"site": "ischia", "on": "prop.ball.shell", "lock": "position", "phase": "all",
                            "at": {"forward": m(0.03)}}] + [c for c in doc["contacts"] if ".seat." not in c["on"]]
        for k in doc["keyposes"].values():
            k["targets"].update(trunk_incl=w(5, 0.6), knee_flex=w(80, 0.5))
    return spec("example_machine_chest_press", change)


def test_a_stack_moves_where_a_body_on_a_ball_can_be():
    """Sitting on a ball with nothing behind the back: pressing 4 kg away, upright is well inside; at 32 kg on the
    same frames the push back leaves the body only places far ahead of the ball, and upright falls."""
    res = compile_mod.compile_resolved(press_on_a_ball(4), "male")
    assert res.qa["qa_green"], [it["target"] for it in res.infeasible["items"]][:6]
    checks = res.qa["gates"]["balance"]["checks"]
    assert "still" not in checks and checks["com_support"]["status"] == "PASS"
    heavy = copy.deepcopy(res.motion)
    heavy.props["arm"]["load_kg"] = 32.0
    ctx = Context(heavy)
    got = balance.run(ctx)["checks"]
    assert set(got) & {"still", "com_support"} == {"com_support"} and got["com_support"]["status"] == "FAIL"
    assert dynamics.run(ctx)["checks"]["residual_moment"]["status"] == "FAIL"
    i = 0
    assert gate.region(ctx, i, ctx.model.body_mass, [])[:, 1].max() < gate.region(Context(res.motion), i, ctx.model.body_mass, [])[:, 1].max() - 0.1


# ------------------------------------------------------------------ crossings that hold


def crunch_with_the_feet_held(doc):
    doc["params"] = {"rep_duration": {"v": 4.0, "unit": "s"}, "posture": "machine_seated", "stance_width": {"v": 1.2, "unit": "hip_width"}}
    doc["props"] = {"seat": {"kind": "bench", "pad_height": m(0.46, male=0.46, female=0.42), "pad_length": m(0.4), "pad_width": m(0.4)},
                    "anchor": {"kind": "foot_hold"},
                    "arm": {"kind": "lever", "turns": "sagittal", "joint": "lumbar",
                            "load": {"v": 25, "unit": "kg", "by_profile": {"male": 25, "female": 14}}}}
    doc["contacts"] = [{"site": "ischia", "on": "prop.seat.pad", "lock": "full", "phase": "all"},
                       {"site": ["sole.L", "sole.R"], "on": "floor", "lock": "full", "phase": "all"},
                       {"site": ["instep.L", "instep.R"], "on": "prop.anchor.roller", "lock": "position", "phase": "all"},
                       {"site": "chest", "on": "prop.arm.roller", "lock": "none", "phase": "all"}]
    still = {"knee_flex": w(85, 0.5), "shoulder_flex": w(20, 0.4), "elbow_flex": w(90, 0.4)}
    doc["keyposes"] = {"in": {"targets": {**still, "lumbar_flex": w(0), "thoracic_flex": w(5, 0.5), "trunk_incl": w(0, 0.4)}},
                       "out": {"targets": {**still, "lumbar_flex": w(35), "thoracic_flex": w(22, 0.5)}}}


def heels_on_a_ball(doc):
    del doc["props"]["box"]
    doc["props"]["ball"] = {"kind": "ball", "diameter": m(0.55), "forward": m(1.05, male=1.05, female=0.98)}
    doc["props"]["rig"]["height"] = m(1.12, male=1.12, female=1.07)
    next(c for c in doc["contacts"] if "heel_back.L" in c["site"])["on"] = "prop.ball.shell"


def fly_with_cables(doc):
    for s, side in (("l", 1.0), ("r", -1.0)):
        del doc["props"][f"db_{s}"]
        doc["props"][f"c_{s}"] = {"kind": "cable", "attachment": "handle", "load": {"v": 7, "unit": "kg", "by_profile": {"male": 7, "female": 4}},
                                  "anchor": {"height": m(0.25), "forward": m(0.0), "left": m(1.1 * side)}}
        next(c for c in doc["contacts"] if c["on"] == f"prop.db_{s}.handle")["on"] = f"prop.c_{s}.handle"
    doc["keyposes"]["top"]["targets"]["elbow_flex"] = w(18, 0.6)
    low = doc["keyposes"]["bottom"]["targets"]
    low.update(shoulder_abd=w(75, 0.6), elbow_flex=w(25, 0.6))
    del low["forearm_incl"]


def sit_up_against_cables(doc):
    doc["params"]["grip"] = {"type": "neutral"}
    for s, side in (("l", 1.0), ("r", -1.0)):
        doc["props"][f"c_{s}"] = {"kind": "cable", "attachment": "handle", "load": {"v": 4, "unit": "kg", "by_profile": {"male": 4, "female": 2.5}},
                                  "anchor": {"height": m(0.3), "forward": m(-1.5), "left": m(0.35 * side)}}
        doc["contacts"].append({"site": f"palm_center.{s.upper()}", "on": f"prop.c_{s}.handle", "lock": "full", "phase": "all"})
    doc["params"]["rep_duration"]["v"] = 7.0
    for k in doc["keyposes"].values():
        k["targets"].update(shoulder_flex=w(35, 0.6), shoulder_plane=w(80, 0.4), elbow_flex=w(125, 0.6))


CROSSED = (("example_machine_chest_press", crunch_with_the_feet_held), ("example_decline_sit_up", sit_up_against_cables),
           ("example_inverted_row_heels_raised", heels_on_a_ball), ("example_ball_dumbbell_press", fly_with_cables))


# the row with the heels on a ball asks a female lifter for 69 N m of each shoulder, more than the reference population gives
@pytest.mark.parametrize("slug, change, profile", [(s, c, p) for s, c in CROSSED for p in PROFILES if (c, p) != (heels_on_a_ball, "female")],
                         ids=lambda v: getattr(v, "__name__", v if v in PROFILES else ""))
def test_crossed_pieces_hold(slug, change, profile):
    res = compile_mod.compile_resolved(spec(slug, change), profile)
    assert res.qa["qa_green"], [it["target"] for it in res.infeasible["items"]][:6]
    g = res.qa["gates"]
    assert g["geometry"]["checks"]["joint_acceleration"]["worst"] < 2500.0
    assert g["balance"]["checks"]["com_support"]["status"] == "PASS" and "still" not in g["balance"]["checks"]
    if change is crunch_with_the_feet_held:
        assert g["dynamics"]["checks"]["machine.arm.force"]["status"] == "PASS"


def test_the_lower_leg_has_one_definition():
    from titere_motion import skeleton
    from titere_motion.model import machines as machine_model
    from titere_motion.model import supports
    assert not set(machine_model.sites()) & set(supports.sites())
    assert {"shin", "shank_back", "thigh_inner", "knee_back"} <= set(skeleton.special_sites())


def test_every_kind_of_support_is_in_each_list():
    from titere_motion import semantic
    from titere_motion.gates import context as gate_context
    from titere_motion.solver import problem
    assert set(problem.STATIC_PAD_KINDS) == set(gate_context.SUPPORT_KINDS) == {
        "mat", "bench", "adjustable_bench", "box", "preacher_bench", "decline_bench", "pad"}
    assert {"pad", "ball"} <= semantic.SUPPORT_PROP_KINDS and {"lever", "plate"} <= set(gate_context.GRIP_KINDS)


def test_on_a_machine_the_trunk_sinks_as_little_into_a_decline_bench():
    from titere_motion.model import machines as machine_model
    most = machine_model.threshold("trunk_overlap_max_m")
    assert machines.part_limit("decline_bench", "pad", {}, "pelvis", True) == machines.part_limit("bench", "pad", {}, "pelvis", True) == most
    assert machines.part_limit("decline_bench", "pad", {}, "pelvis", False) == np.inf
