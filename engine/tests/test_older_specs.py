"""What the supports of model.supports and the machines brought to the solver stays with them: a spec with neither is solved as
it was before them."""

import copy
import json

import numpy as np
import pytest
from supported import PROFILES, ROOTS, spec

from titere_motion import resolve
from titere_motion.gates import Context, contact
from titere_motion.gates import supports as gate
from titere_motion.model import machines, supports
from titere_motion.solver import problem, run
from titere_motion.solver.solve import Solver


def kinds(doc):
    return {p["kind"] for p in doc.get("props", {}).values()}


def test_the_examples_on_older_props_take_no_step_of_the_new_supports():
    """Their own balance and friction, the closer way and the second look at the arms. A chest on an incline bench turned
    to face it was taken for a trunk lying head down, and its row for a motion on a slippery slope."""
    from conftest import ENGINE
    old = 0
    for path in sorted((ENGINE / "examples" / "specs").glob("*.json")):
        res = resolve.resolve_slug(path.stem, ROOTS)
        new = kinds(res.doc)
        solver = Solver(problem.build(res, "male"))
        assert solver.special == bool(new & set(supports.KINDS)), path.stem
        if new & {*supports.KINDS, *machines.KINDS, "plate"}:
            continue
        old += 1
        q = np.zeros(solver.model.mj.nq)
        assert run._arms_in(solver, {}, {}, q, True)[0] is q and not solver.machines and not solver.newer, path.stem
        for c in solver.p.contacts:
            assert supports.pad_friction(solver.model, c, 0.8, solver.stands) == 0.8, (path.stem, c.site)
    assert old > 60


def test_what_came_with_the_new_props_waits_for_an_older_spec_to_be_red():
    """A disc's hands that do not turn on it reached a kettlebell held by both, and moved a published squat by 3 deg."""
    import dataclasses

    from solved import problem as solved_problem
    for closer in (False, True):
        solver = Solver(dataclasses.replace(solved_problem("example_goblet_squat"), closer=closer))
        solver.close_hands(solver.model.qpos(np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0, 0.0]), {}))
        assert solver.closer_differs and solver.grip_rolls_held() == closer
        # an arm that one keypose gives a flexion alone, and another more
        flexed = {"shoulder_flex": None}
        asked = {"a": flexed, "b": {**flexed, "shoulder_plane": None}}
        solver = Solver(dataclasses.replace(solved_problem("example_goblet_squat"), closer=closer, keyposes=asked))
        assert solver.flexed_only({"kp": "a"}) == (("L", "R") if closer else ()) and solver.closer_differs
        assert solver.flexed_only({"kp": "b"}) == ()


def test_the_slope_of_a_bench_is_the_one_it_has_in_the_world():
    """Turned half round, the back of an incline bench rises toward the head of who lies on it face down."""
    from solved import problem as solved_problem
    solver = Solver(solved_problem("example_chest_supported_row"))
    chest = next(c for c in solver.p.contacts if c.site == "chest")
    assert not supports.head_down(solver.model, chest, solver.stands)
    assert supports.head_down(solver.model, chest, lambda _: np.eye(3))              # face down with the head at its foot
    assert not supports.leans(solver.model, chest, lambda _: np.eye(3))              # the gate says so; the solver stays


def test_a_pad_turned_round_leans_the_other_way():
    from titere_motion.solver import support_props
    doc = spec("example_decline_dumbbell_fly")
    doc["props"]["bench"] = {"kind": "pad", "height": {"v": 0.6, "unit": "m"}, "tilt": {"v": 30, "unit": "deg"}}
    doc["contacts"] = [{"site": ["chest", "abdomen"], "on": "prop.bench.top", "lock": "full", "phase": "all"}]
    assert not support_props.lean_problems(doc)
    doc["props"]["bench"]["turn"] = {"v": 180, "unit": "deg"}
    assert support_props.lean_problems(doc)


@pytest.mark.parametrize("profile", PROFILES)
def test_the_arm_of_a_one_arm_cable_row_does_not_turn_over(profile):
    """Its elbow goes behind the body with the arm close to it, where the plane of elevation means little: looked for again
    from its own targets, the upper arm came back turned half round (170 deg of plane from one keypose to the next)."""
    res = copy.deepcopy(resolve.resolve_slug("example_band_one_arm_row", ROOTS))
    doc = res.doc
    del doc["props"]["band"]
    doc["props"]["cable"] = {"kind": "cable", "attachment": "handle", "load": {"v": 12 if profile == "male" else 7, "unit": "kg"},
                             "anchor": {"height": {"v": 0.9, "unit": "m"}, "forward": {"v": 1.4, "unit": "m"}, "left": {"v": 0.15, "unit": "m"}}}
    doc = json.loads(json.dumps(doc).replace("prop.band.grip", "prop.cable.handle"))
    doc["keyposes"]["out"]["targets"]["shoulder_rot.L"] = {"v": 0, "unit": "deg", "w": 0.6}
    doc["keyposes"]["in"]["targets"]["shoulder_rot.L"] = {"v": 0, "unit": "deg", "w": 0.6}
    doc["keyposes"]["in"]["targets"]["shoulder_flex.L"]["v"] = -20
    res.doc.clear()
    res.doc.update(doc)
    solver = Solver(problem.build(res, profile))
    plane = {k: np.degrees(q[solver.model.qadr["gh_plane_of_elevation.L"]]) for k, q in run.solve_keyposes(solver).items()}
    assert abs(plane["in"] - plane["out"]) < 90.0


def test_a_prone_row_is_judged_as_before():
    from supported import context
    ctx = context("example_chest_supported_row", "male")
    assert not gate.uses(ctx) and "legs_held" not in contact.run(ctx)["checks"]
