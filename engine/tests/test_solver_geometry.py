"""Distances the solver's rows are built on."""

import numpy as np
import pytest

from titere_motion.solver.geometry import seg_dist, seg_dist_any


def sampled(p1, q1, p2, q2, n=300):
    t = np.linspace(0.0, 1.0, n)[:, None]
    return float(np.min(np.linalg.norm((p1 + (q1 - p1) * t)[:, None] - (p2 + (q2 - p2) * t)[None], axis=-1)))


def test_a_bar_against_a_point_beside_its_middle():
    a, b, p = np.array([[-1.0, 0, 0]]), np.array([[1.0, 0, 0]]), np.array([[0.5, 0.3, 0]])
    assert seg_dist(a, b, p, p) == pytest.approx(0.3) and seg_dist(p, p, a, b) == pytest.approx(0.3)


@pytest.mark.parametrize("degenerate", [(), (0,), (1,), (0, 1)])
def test_segment_distance_is_the_least_over_both_segments(degenerate):
    rng = np.random.default_rng(3)
    for _ in range(60):
        p1, q1, p2, q2 = rng.normal(size=(4, 3))
        q1, q2 = p1 if 0 in degenerate else q1, p2 if 1 in degenerate else q2
        d = float(seg_dist(p1, q1, p2, q2))
        assert d == pytest.approx(sampled(p1, q1, p2, q2), abs=5e-3)
        assert d == pytest.approx(float(seg_dist_any(p1, q1, p2, q2)), abs=1e-9)
