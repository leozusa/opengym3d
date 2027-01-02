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


def test_a_held_inequality_is_never_asked_to_improve_on_where_it_stands():
    """A level below may not make a held inequality worse; it is not asked to make it better.
    Roundoff in the steps of the levels between can leave a held row a few 1e-12 past its frozen
    bound, in a direction no lower level can move (its row in the null space is zero): asking
    for C z >= d with d > 0 on a zero row is infeasible, the LSI gives up and the level took no
    step at all (the weighted targets of a loaded squat were never pursued)."""
    E = np.eye(2)
    C = np.array([[0.0, 0.0], [1.0, 0.0]])
    assert hqp.lsi(E, np.array([1.0, 1.0]), C, np.array([6e-12, -1.0])) is None        # the hazard
    G = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    rhs = hqp.held_rhs(G, np.array([1.0 + 6e-12, 0.5, 0.0]), np.array([1.0, 1.0]))
    assert np.all(rhs <= 0.0) and rhs[1] == pytest.approx(-0.5)


def test_back_off_keeps_every_inequality_and_goes_as_far_as_it_can():
    C = np.array([[-1.0, 0.0], [0.0, 1.0]])           # x <= 1, y >= -0.5
    d = np.array([-1.0, -0.5])
    x = hqp.back_off(np.zeros(2), np.array([4.0, -2.0]), C, d)
    assert np.all(C @ x - d >= -1e-12)
    assert x == pytest.approx([1.0, -0.5])                     # both rows bind at alpha 0.25
    assert hqp.back_off(np.zeros(2), np.array([0.5, 0.0]), C, d) == pytest.approx([0.5, 0.0])


def test_a_level_whose_reduction_falls_short_still_moves_inside_the_levels_above():
    """When the LSI reduction ends a hair outside the held inequalities, the level backs off
    toward its feasible start instead of taking no step at all."""
    calls = []
    real = hqp.lsi

    def flaky(E, f, C, d, candidate=None):
        x = real(E, f, C, d)
        if C.shape[0] and candidate is not None and not calls:
            calls.append(1)
            candidate.append(x * 1.001)                # just outside, as a numerical NNLS ends
            return None
        return x
    hqp.lsi = flaky
    try:
        dq = hqp.solve([lv(G=[1, 0, 0], h=[0.2]), lv([1, 0, 0], [1.0])], NV, lam=1e-9)
    finally:
        hqp.lsi = real
    assert calls and 0.19 < dq[0] <= 0.2 + 1e-9


def test_an_svd_that_does_not_converge_falls_back_to_the_other_lapack_driver(monkeypatch):
    """LAPACK's divide-and-conquer SVD (numpy's) can fail to converge on a finite, badly scaled
    matrix: a deadlift frame stopped the compile with 'SVD did not converge'. The solver then uses
    the QR-iteration driver, which gives the same factorization."""
    E = np.array([[2.0, 0.0, 0.0], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
    U, S, Vt = hqp.svd(E)
    calls = []

    def fails(*a, **k):
        calls.append(1)
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(np.linalg, "svd", fails)
    U2, S2, Vt2 = hqp.svd(E)
    assert calls and np.allclose(S2, S) and np.allclose((U2 * S2) @ Vt2, E)
    dq = hqp.solve([lv([1, 0, 0], [1.0]), lv([1, 1, 0], [0.0])], NV, lam=1e-9)
    assert dq[0] == pytest.approx(1.0)


def test_a_least_squares_fit_that_does_not_converge_falls_back_too(monkeypatch):
    """The first guess of a keypose is a least-squares fit, by the same LAPACK driver: on a finite, well conditioned
    matrix (138 x 51, condition 550) it stopped a one-arm press on a ball with 'SVD did not converge in Linear Least
    Squares'."""
    M, y = np.array([[2.0, 0.0], [1.0, 1.0], [0.0, 3.0]]), np.array([1.0, 2.0, 3.0])
    want = hqp.lstsq(M, y)

    def fails(*a, **k):
        raise np.linalg.LinAlgError("SVD did not converge in Linear Least Squares")

    monkeypatch.setattr(np.linalg, "lstsq", fails)
    assert np.allclose(hqp.lstsq(M, y), want) and np.allclose(M.T @ (M @ want - y), 0.0)


def test_a_compile_that_does_not_converge_is_an_error_and_not_a_traceback(monkeypatch, tmp_path, capsys):
    from titere_motion import cli, solver

    def fails(*a, **k):
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(solver, "compile_resolved", fails)
    assert cli.main(["compile", "example_ball_crunch", "--profile", "male", "--out", str(tmp_path)]) == 1
    assert "did not converge" in capsys.readouterr().err
