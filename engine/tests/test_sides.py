"""Two keyposes on either side of a limb (solver/sides.py)."""

import copy

import numpy as np
import pytest

from titere_motion import compile as compile_mod
from titere_motion import paths, resolve
from titere_motion.gates import Context
from titere_motion.solver import problem as pm
from titere_motion.solver import run, settings, sides
from titere_motion.solver.solve import Solver

ROOTS = paths.discover(None, env={})


def q(v, unit):
    return {"v": v, "unit": unit}


def w(v, weight):
    return {"v": v, "w": weight}


def soles_together():
    """Sitting with the soles together and the knees out, the hands at the feet; the trunk folds over them."""
    doc = copy.deepcopy(resolve.resolve_slug("example_seated_forward_fold", ROOTS).doc)
    doc["contacts"] = [
        {"site": "ischia", "on": "floor", "lock": "position", "phase": "all"},
        {"site": ["foot_side.L", "foot_side.R"], "on": "floor", "lock": "position", "phase": "all",
         "at": {"forward": q(0.24, "H"), "lateral": q(0.3, "hip_width")}}]
    legs = {"knee_flex": w(115, 0.5), "hip_abd": w(38, 0.6), "hip_rot": w(-40, 0.6), "elbow_flex": w(14, 0.4)}
    doc["keyposes"] = {
        "upright": {"targets": {**legs, "trunk_incl": w(0, 0.6), "shoulder_flex": w(44, 0.6)}},
        "fold": {"targets": {**legs, "trunk_incl": w(27, 0.7), "lumbar_flex": w(25, 0.5), "thoracic_flex": w(16, 0.4),
                             "shoulder_flex": w(70, 0.6)}}}
    return doc


@pytest.mark.parametrize("profile", ["male", "female"])
def test_the_arms_stay_on_their_side_of_the_shins(profile, monkeypatch):
    p = pm.build(resolve.resolve_doc(soles_together(), ROOTS), profile)
    s = Solver(p)
    Q = run.solve_keyposes(s)
    assert sides.crossing(s, Q["upright"], Q["fold"]) < 0.005
    # left to themselves the two keyposes pass the shins on different sides
    monkeypatch.setattr(settings, "CROSS_DEPTH_M", 1.0)
    s = Solver(pm.build(resolve.resolve_doc(soles_together(), ROOTS), profile))
    Q = run.solve_keyposes(s)
    assert sides.crossing(s, Q["upright"], Q["fold"]) > 0.03


def test_a_fold_over_the_shins_moves_without_a_hop():
    res = compile_mod.compile_resolved(resolve.resolve_doc(soles_together(), ROOTS), "male")
    assert res.exit_code == 0, [it["target"] for it in res.infeasible["items"]][:6]
    ctx = Context(res.motion)
    for name in ("gh_elevation.L", "elbow_flex.L", "thoracic_flex"):
        d = np.diff(ctx.joint_deg(name))
        assert np.abs(d[1:-1] - 0.5 * (d[:-2] + d[2:])).max() < 0.3, name                 # 3.3 deg before
    assert res.qa["gates"]["dynamics"]["checks"]["residual_moment"]["worst"] < 30           # 205 N m before
