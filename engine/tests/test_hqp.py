"""Hierarchical least squares with inequalities: priorities hold, inequalities are exact."""

import numpy as np
import pytest

from titere_motion.solver import hqp

NV = 3


def lv(A=None, b=None, G=None, h=None, max_step=np.inf):
    A = np.zeros((0, NV)) if A is None else np.atleast_2d(np.asarray(A, float))
    G = np.zeros((0, NV)) if G is None else np.atleast_2d(np.asarray(G, float))
    return hqp.Level(A, np.zeros(A.shape[0]) if b is None else np.asarray(b, float), G,
                     np.zeros(G.shape[0]) if h is None else np.asarray(h, float), max_step)


def test_lower_level_works_only_in_the_null_space_of_a_higher_equality():
    dq = hqp.solve([lv([1, 0, 0], [1.0]), lv([1, 1, 0], [0.0])], NV, lam=1e-9)
    assert dq[0] == pytest.approx(1.0) and dq[0] + dq[1] == pytest.approx(0.0, abs=1e-6)


def test_conflicting_lower_objective_cannot_move_a_higher_one():
    dq = hqp.solve([lv([1, 0, 0], [1.0]), lv([1, 0, 0], [5.0])], NV, lam=1e-9)
    assert dq[0] == pytest.approx(1.0)


def test_inequality_bounds_a_lower_objective_exactly():
    # level 0: x0 <= 0.2 ; level 1: x0 = 1
    dq = hqp.solve([lv(G=[1, 0, 0], h=[0.2]), lv([1, 0, 0], [1.0])], NV, lam=1e-9)
    assert dq[0] == pytest.approx(0.2, abs=1e-6)


def test_an_inequality_at_its_bound_still_lets_the_step_move_back_inside():
    # x0 <= 0 is active (h = 0); the objective wants x0 = -1: allowed, the bound is one-sided
    dq = hqp.solve([lv(G=[1, 0, 0], h=[0.0]), lv([1, 0, 0], [-1.0])], NV, lam=1e-9)
    assert dq[0] == pytest.approx(-1.0, abs=1e-6)


def test_an_unmeetable_inequality_keeps_its_best_slack_for_the_levels_below():
    # level 0: x0 >= 2 and x0 <= 1 cannot both hold; it ends between them; level 1 wants x0 = 5
    # but may not make level 0's violation worse
    top = lv(G=[[-1, 0, 0], [1, 0, 0]], h=[-2.0, 1.0])
    dq = hqp.solve([top, lv([1, 0, 0], [5.0])], NV, lam=1e-9)
    assert 1.0 <= dq[0] <= 2.0
    viol = np.maximum(top.G @ dq - top.h, 0.0).sum()
    assert viol == pytest.approx(1.0, abs=1e-4)


def test_step_cap_of_a_level_scales_only_its_own_part():
    dq = hqp.solve([lv([1, 0, 0], [1.0]), lv([0, 1, 0], [10.0], max_step=0.5)], NV, lam=1e-9)
    assert dq[0] == pytest.approx(1.0) and dq[1] == pytest.approx(0.5)


def test_lsi_matches_a_known_constrained_least_squares():
    # min (x - 3)^2 + (y - 3)^2  s.t. x + y <= 2  ->  (1, 1)
    x = hqp.lsi(np.eye(2), np.array([3.0, 3.0]), np.array([[-1.0, -1.0]]), np.array([-2.0]))
    assert x == pytest.approx([1.0, 1.0], abs=1e-9)


def test_solution_is_deterministic():
    rng = np.random.default_rng(7)
    levels = [lv(rng.normal(size=(2, NV)), rng.normal(size=2), rng.normal(size=(2, NV)), rng.normal(size=2)),
              lv(rng.normal(size=(3, NV)), rng.normal(size=3))]
    a, b = hqp.solve(levels, NV), hqp.solve(levels, NV)
    assert a.tobytes() == b.tobytes()
