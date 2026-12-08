"""P2 torque within capacity: the solver's quasi-static joint torque, and what it keeps."""

from functools import lru_cache

import numpy as np
import pytest

import solved
from titere_motion import paths, resolve
from titere_motion.gates import Context
from titere_motion.gates import dynamics as dyn_gate
from titere_motion.solver import problem as pm
from titere_motion.solver import run
from titere_motion.solver.solve import Solution, Solver

ROOTS = paths.discover(None, env={})
CURL = "examples/infeasible/specs/fail_heavy_curl.json"


@lru_cache(maxsize=None)
def curl_problem(profile="male"):
    from conftest import ENGINE
    return pm.build(resolve.resolve_file(ENGINE / CURL, ROOTS), profile)


def gate_active(problem, solver, q, n=5):
    """The dynamics gate's active torque on a motion holding pose q still (n frames)."""
    sol = Solution(frames=[q.copy() for _ in range(n)], keyposes={}, anchors={}, measured={}, items=[],
                   diagnostics={})
    ctx = Context(run.emit(problem, sol))
    dyn_gate.run(ctx)
    return ctx.dynamics["active"][n // 2]


def curled(problem, solver, elbow):
    q = run.seed(solver)
    for s in ("L", "R"):
        q[problem.model.qadr[f"elbow_flex.{s}"]] = np.radians(elbow)
    return q


def test_quasi_static_torque_equals_the_dynamics_gate_on_a_still_plank():
    p, sol = solved.problem("example_pushup"), solved.solution("example_pushup")
    s = Solver(p)
    q = sol.keyposes["top"]
    ours = s.torque.active(q)
    theirs = gate_active(p, s, q)
    assert np.abs(ours - theirs).max() < 1e-6 * max(1.0, np.abs(theirs).max())
    assert np.abs(ours).max() > 10.0          # the joints hold the plank up


def test_quasi_static_torque_equals_the_dynamics_gate_with_dumbbells_in_the_hands():
    p = curl_problem()
    s = Solver(p)
    q = curled(p, s, 90.0)
    ours = s.torque.active(q)
    theirs = gate_active(p, s, q)
    assert np.abs(ours - theirs).max() < 1e-6 * max(1.0, np.abs(theirs).max())
    el = p.model.dadr["elbow_flex.L"]
    assert ours[el] > 100.0                   # 40 kg on a horizontal forearm


def test_the_torque_rows_keep_a_keypose_under_the_capacity_line():
    """Held at 90 deg the 40 kg dumbbell needs about 130 N m of elbow flexion, far above the
    male fail line (50.9 + 2 x 13.6 N m). Solved from there, the pose ends with every judged
    torque at or under 95 % of its fail line (P2 outranks the weighted elbow target)."""
    p = curl_problem()
    s = Solver(p)
    q0 = curled(p, s, 90.0)
    ent = s.torque.entries
    k = next(i for i, e in enumerate(ent) if e[0] == "torque:elbow_flex.L:elbow flexion")
    before = s.torque.values(s.torque.active(q0))[k]
    line = s.torque.fail_lines(q0)[k]
    assert before > 1.5 * line
    v = p.keyposes["top"]["elbow_flex"].v
    t = p.keyposes["top"]["elbow_flex"]
    mode = {"kp": "top", "targets": [("elbow_flex", t, v, False)], "prior": q0.copy(), "prior_weight": 0.005}
    q = s.solve_pose(q0.copy(), mode, 160)
    vals = s.torque.values(s.torque.active(q))
    lines = s.torque.fail_lines(q)
    assert (vals <= 0.95 * lines + 0.5).all(), [(e[0], a, b) for e, a, b in zip(ent, vals, lines) if a > 0.95 * b]


def test_the_audit_lists_torque_beyond_the_fail_line():
    p = curl_problem()
    s = Solver(p)
    q = curled(p, s, 90.0)
    s.anchors, s.placing = {}, True
    s.fix_anchors(q)
    items = run.audit(s, Solution(frames=[q] * 3, keyposes={}, anchors=dict(s.anchors), measured={}, items=[],
                                  diagnostics={}))
    hit = [it for it in items if it["target"] == "torque:elbow_flex.L:elbow flexion"]
    assert hit and hit[0]["priority"] == "P2" and hit[0]["blocking"] and hit[0]["unit"] == "N m"
    assert hit[0]["residual"] == pytest.approx(s.torque.values(s.torque.active(q))[
        [e[0] for e in s.torque.entries].index("torque:elbow_flex.L:elbow flexion")] - (50.9 + 2 * 13.6), abs=1e-3)


def test_torque_rows_are_keypose_rows_only():
    """On a transition frame the torque rows are left out. Bound there, with the frame's speed
    and acceleration rows above them, they made the 40 kg curl chatter (the spine swinging about
    20 deg within two frames at the acceleration cap, the pelvis at 42-59 m/s^2). Keyposes keep
    the torque within capacity where they can; the audit and the dynamics gate judge every frame."""
    p = curl_problem()
    s = Solver(p)
    q0 = curled(p, s, 90.0)
    s.fix_anchors(q0)
    s._sel = {}
    on_keypose = {r.name for r in s.rows(q0, {"kp": "top", "targets": [], "prior": q0.copy()})}
    assert "torque" in on_keypose
    s._sel = {}
    frame = {"targets": [], "prior": q0.copy(), "prev": q0.copy(), "prev2": q0.copy(), "bounds": False}
    assert "torque" not in {r.name for r in s.rows(q0, frame)}
