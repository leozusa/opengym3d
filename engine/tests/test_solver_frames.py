"""Per-frame solve: keypose targets interpolated in target space by the phase's ease, each
transition frame warm-started from the previous frame's solution."""

import numpy as np

import solved
from titere_motion.solver import run, settings
from titere_motion.solver.solve import Solver

SLUG = "example_pushup"


def transition_frames(tm):
    return [i for i in range(tm.n) if 0.0 < tm.frame(i)[2] < 1.0]


def hard_rows(problem, a, b, measured):
    """Measured rows that are hard on a transition from keypose a to b (hard in either)."""
    ta, tb = problem.keyposes.get(a, {}), problem.keyposes.get(b, {})
    out = []
    for row in sorted(set(measured[a]) & set(measured[b])):
        base = run._target_of(row, ta, tb)
        if base and any(t.hard for t in base):
            out.append((row, base))
    return out


def test_hard_targets_follow_the_eased_interpolation_of_the_keypose_values_on_every_transition_frame():
    p, sol = solved.problem(SLUG), solved.solution(SLUG)
    s = Solver(p)
    tm = p.timing
    frames = transition_frames(tm)
    assert len(frames) > 60
    checked = eased_closer = 0
    for i in frames:
        a, b, alpha, sp = tm.frame(i)
        rows = hard_rows(p, a, b, sol.measured)
        assert rows, (i, a, b)
        bt = s.kin.batch(sol.frames[i], perturb=False)
        meas = s.measures(bt)
        linear = (i - sp.origin) / (sp.end - sp.origin)
        for row, base in rows:
            got = dict(s.target_values(bt, meas, base[0].name))[row][0]
            va, vb = sol.measured[a][row], sol.measured[b][row]
            want = (1.0 - alpha) * va + alpha * vb
            band = 0.5 * s.target_tolerance(base[0].name, base[0])
            assert abs(got - want) <= band + 1e-6, (i, row, got, want)
            checked += 1
            lin = (1.0 - linear) * va + linear * vb
            if abs(lin - want) > 3.0 * band:
                assert abs(got - want) < abs(got - lin), (i, row)      # the ease, not a linear blend
                eased_closer += 1
    assert checked >= 2 * len(frames) and eased_closer > 10


def test_keypose_and_hold_frames_are_the_solved_keyposes_exactly():
    p, sol = solved.problem(SLUG), solved.solution(SLUG)
    for i in range(p.timing.n):
        a, b, alpha, _ = p.timing.frame(i)
        if alpha >= 1.0:
            assert np.array_equal(sol.frames[i], sol.keyposes[b]), i
        elif alpha <= 0.0:
            assert np.array_equal(sol.frames[i], sol.keyposes[a]), i


def test_each_transition_frame_starts_from_the_previous_frame(monkeypatch):
    """Warm start: the per-frame solve begins at the previous frame's solution (and is told it
    as the previous frame for the joint speed rows), for a fixed number of iterations."""
    p = solved.problem(SLUG)
    calls = []
    original = Solver.solve_pose

    def recording(self, q, mode, iters):
        out = original(self, q, mode, iters)
        if "prev" in mode:
            calls.append((q.copy(), mode["prev"].copy(), iters, out.copy()))
        return out

    monkeypatch.setattr(Solver, "solve_pose", recording)
    sol = run.solve(p)
    frames = transition_frames(p.timing)
    assert len(calls) == len(frames)
    for i, (q0, prev, iters, out) in zip(frames, calls):
        assert np.array_equal(q0, sol.frames[i - 1]), i
        assert np.array_equal(prev, sol.frames[i - 1]), i
        assert iters == settings.FRAME_ITERS
        assert np.array_equal(out, sol.frames[i]), i


def test_a_frame_starting_from_rest_moves_no_faster_than_the_acceleration_cap_allows():
    """From rest (the two frames before are the same pose) toward an elbow target 40 deg away:
    the joint speed row alone would let a hinge move 18 deg in one frame (0.9 x 600 deg/s);
    the P1 acceleration row keeps every hinge within 0.9 x 10 000 deg/s^2 / 30^2 = 10 deg."""
    from titere_motion.gates.common import th
    from titere_motion.solver.problem import Target

    p, sol = solved.problem(SLUG), solved.solution(SLUG)
    s = Solver(p)
    s.anchors, s.placing = dict(sol.anchors), False
    top = sol.keyposes["top"]
    v = sol.measured["top"]["elbow_flex.L"] + 40.0
    mode = {"targets": [("elbow_flex", Target("elbow_flex", "deg", v=v), v, True)], "prior": top.copy(),
            "prev": top.copy(), "prev2": top.copy(), "bounds": False, "prior_weight": settings.FRAME_PRIOR_WEIGHT}
    q = s.solve_pose(top.copy(), mode, settings.FRAME_ITERS)
    step = np.degrees(np.abs(q[s.hinge_q] - top[s.hinge_q])).max()
    cap = 0.9 * th("geometry", "joint_acceleration_max_deg_s2") / p.timing.fps ** 2
    assert 0.5 * cap < step <= cap + 0.05, step
