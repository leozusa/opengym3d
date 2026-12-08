"""Per-frame solve: keypose targets interpolated in target space by the phase's ease, each
transition frame warm-started from the previous frame's solution."""

import copy
from functools import lru_cache

import numpy as np

import solved
from titere_motion import resolve
from titere_motion.solver import problem as pm
from titere_motion.solver import run, settings
from titere_motion.solver.solve import Solver

SLUG = "example_pushup"


def transition_frames(tm):
    return [i for i in range(tm.n) if 0.0 < tm.frame(i)[2] < 1.0]


def hard_rows(problem, a, b, measured):
    """Measured rows that are hard on a transition from keypose a to b: a hard value (v without
    a weight below 1) in either keypose."""
    ta, tb = problem.keyposes.get(a, {}), problem.keyposes.get(b, {})
    out = []
    for row in sorted(set(measured[a]) & set(measured[b])):
        base = run._target_of(row, ta, tb)
        if base and any(t.v is not None and t.hard for t in base):
            out.append((row, base))
    return out


@lru_cache(maxsize=None)
def hard_pushup():
    """The public push-up with its weighted lumbar and bottom elbow targets made hard values."""
    res = resolve.resolve_slug(SLUG, solved.ROOTS)
    doc = copy.deepcopy(res.doc)
    for kp in ("top", "bottom"):
        doc["keyposes"][kp]["targets"]["lumbar_flex"] = {"v": 0}
    doc["keyposes"]["bottom"]["targets"]["elbow_flex"] = {"v": 95}
    p = pm.build(resolve.resolve_doc(doc, solved.ROOTS), "male")
    return p, run.solve(p)


def test_hard_targets_follow_the_eased_interpolation_of_the_keypose_values_on_every_transition_frame():
    p, sol = hard_pushup()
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


def test_bounds_only_targets_keep_their_envelope_and_are_not_interpolated():
    """A target that is only a bound (min/max) in both keyposes is a limit of each keypose: on a
    transition frame the solver keeps the envelope of the two bounds, never a hard path through
    the measured values (that tied coupled measures, a knee's flexion and its valgus, to
    straight lines no posture can follow); a bound in only one keypose is that keypose's."""
    p, sol = solved.problem(SLUG), solved.solution(SLUG)
    s = Solver(p)
    modes = run.frame_modes(s, sol.keyposes, sol.measured)
    i = transition_frames(p.timing)[10]
    rows = {row: (t, v, hard) for row, t, v, hard in modes[i]["targets"]}
    # elbow_flex: max 10 at the top (a bound) and v 95 w 0.4 at the bottom (weighted): the
    # interpolation is a weighted target of the frame, not a hard path
    t, v, hard = rows["elbow_flex.L"]
    assert not hard and t.w == 0.4 and t.lo is None and t.hi is None
    import copy as cp
    from titere_motion.solver.problem import Target
    p2 = cp.copy(p)
    p2.keyposes = {kp: dict(ts) for kp, ts in p.keyposes.items()}
    p2.keyposes["bottom"]["elbow_flex"] = Target("elbow_flex", "deg", lo=80.0, hi=110.0)
    rows2 = {row: (t, v, hard) for row, t, v, hard in run.frame_modes(Solver(p2), sol.keyposes, sol.measured)[i]["targets"]}
    t, v, hard = rows2["elbow_flex.L"]
    assert hard and v is None and t.lo is None and t.hi == 110.0       # envelope of max 10 and [80, 110]


def test_each_transition_frame_starts_from_the_previous_frame(monkeypatch):
    """Warm start: the per-frame solve begins at the previous frame's solution (and is told it
    as the previous frame for the joint speed rows), for a fixed number of iterations, in each
    pass (the first toward the blend, each next one toward the look-ahead priors of the pass
    before: 2 + settings.LOOK_AHEAD_EXTRA_PASSES passes)."""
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
    passes = 2 + settings.LOOK_AHEAD_EXTRA_PASSES
    assert passes == 3 and len(calls) == passes * len(frames)
    for k in range(passes):
        done = {i: out for i, (_, _, _, out) in zip(frames, calls[k * len(frames):(k + 1) * len(frames)])}
        for i, (q0, prev, iters, out) in zip(frames, calls[k * len(frames):(k + 1) * len(frames)]):
            start = done.get(i - 1, sol.frames[i - 1])         # a keypose frame is the same in all
            assert np.array_equal(q0, start) and np.array_equal(prev, start), (k, i)
            assert iters == settings.FRAME_ITERS
            if k == passes - 1:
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
