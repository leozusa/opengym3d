"""Contact distribution and residual, moved from the S0 spike: a rigid box on 4 points."""

import mujoco
import numpy as np
import pytest

from titere_motion.physics import contacts

BOX = """
<mujoco>
  <option gravity="0 0 -9.81"/>
  <worldbody>
    <body name="box" pos="0 0 0.1">
      <freejoint/>
      <geom type="box" size="0.2 0.1 0.1" mass="10"/>
    </body>
  </worldbody>
</mujoco>
"""
MU = 0.8
G = 9.81
UP = np.array([0.0, 0.0, 1.0])


@pytest.fixture()
def box():
    m = mujoco.MjModel.from_xml_string(BOX)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def corners(m, d, xs=(-0.2, 0.2), ys=(-0.1, 0.1)):
    b = m.body("box").id
    return [(b, d.xpos[b] + np.array([x, y, -0.1]), UP) for x in xs for y in ys]


def solve(m, d, points, ext=()):
    qfrc = contacts.inverse_dynamics(m, d, d.qpos.copy(), np.zeros(m.nv), np.zeros(m.nv))
    b = qfrc - sum((contacts.generalized_force(m, d, body, p, f) for body, p, f in ext), np.zeros(m.nv))
    return contacts.distribute(m, d, points, MU, b)


def test_pyramid_edges_lie_on_the_friction_cone():
    E = contacts.pyramid(MU)
    assert E.shape == (4, 3)
    for e in E:
        assert np.linalg.norm(e[:2]) / e[2] == pytest.approx(MU)
    tilted = contacts.pyramid(MU, (0.0, 1.0, 1.0))
    n = np.array([0.0, 1.0, 1.0]) / np.sqrt(2)
    for e in tilted:
        assert np.degrees(np.arccos(e @ n)) == pytest.approx(np.degrees(np.arctan(MU)))


def test_balanced_box_needs_no_residual_and_shares_the_load(box):
    m, d = box
    sol = solve(m, d, corners(m, d))
    assert sol["residual_force"] < 1e-6 and sol["residual_moment"] < 1e-6
    assert sol["forces"][:, 2].sum() == pytest.approx(10 * G, rel=1e-6)
    # minimum-norm tie-break: the four symmetric corners carry equal load
    assert np.allclose(sol["forces"][:, 2], 10 * G / 4, rtol=1e-4)


def test_com_outside_the_support_leaves_a_moment_residual(box):
    m, d = box
    sol = solve(m, d, corners(m, d, xs=(0.15, 0.2)))
    assert sol["residual_moment"] > 1.0


def test_push_beyond_friction_leaves_the_distance_to_the_cone(box):
    m, d = box
    b = m.body("box").id
    sol = solve(m, d, corners(m, d), ext=[(b, d.xpos[b].copy(), np.array([1.0 * 10 * G, 0.0, 0.0]))])
    assert sol["residual_force"] == pytest.approx(0.2 * 10 * G / np.sqrt(1 + MU ** 2), rel=1e-4)


def test_push_within_friction_is_carried(box):
    m, d = box
    b = m.body("box").id
    sol = solve(m, d, corners(m, d), ext=[(b, d.xpos[b].copy(), np.array([0.5 * 10 * G, 0.0, 0.0]))])
    assert sol["residual_force"] < 1e-6


def test_no_support_leaves_the_whole_weight(box):
    m, d = box
    sol = solve(m, d, [])
    assert sol["residual_force"] == pytest.approx(10 * G, rel=1e-9)


def test_hicks_limits():
    assert contacts.hicks_limits(1000.0, 1.0, 0.05, 0.01) == (50.0, 10.0)
