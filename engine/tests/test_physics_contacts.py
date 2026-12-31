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


def test_a_resting_point_carries_only_what_balance_needs(box):
    m, d = box
    pts = corners(m, d)
    # a hand resting beside the body: the other points can balance the box, so it stays almost unloaded
    b = m.body("box").id
    hand = (b, d.xpos[b] + np.array([0.0, 0.3, -0.1]), UP, contacts.REST_COST)
    sol = solve(m, d, pts + [hand])
    assert sol["residual_force"] < 1e-6 and sol["residual_moment"] < 1e-6
    assert sol["forces"][4, 2] < 0.01 * 10 * G
    # but it is still there when the body cannot stand without it
    left = [p for p in pts if p[1][1] < d.xpos[b][1]]
    sol = solve(m, d, left + [hand])
    assert sol["residual_force"] < 1e-4 and sol["residual_moment"] < 1e-4
    assert sol["forces"][2, 2] == pytest.approx(10 * G * 0.1 / 0.4, rel=1e-3)


def test_only_an_unlocked_palm_rests():
    class C:
        def __init__(self, site, lock):
            self.site, self.lock = site, lock
    assert contacts.support_cost(C("palm_center.L", "none")) == contacts.REST_COST
    for site, lock in (("palm_center.L", "full"), ("upper_back", "none"), ("occiput", "none"), ("sole.L", "full")):
        assert contacts.support_cost(C(site, lock)) == 1.0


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


def test_a_bar_held_in_two_palms_is_shared_evenly_whatever_the_load():
    """A barbell held level in both palms needs (0, 0, m g) and no moment: each palm carries half
    the weight and no moment, with nothing left over. These palm positions (a bench press frame)
    made the tie-break of the earlier formulation (NNLS on split +-columns weighted 1e4) stop
    far from the optimum: a 156 N m moment in one palm and a residual of the same size."""
    pl = np.array([0.28639999999999993, -0.05604610021796633, 1.1035596398149747])
    pr = np.array([-0.28640000000000027, -0.05604610021796631, 1.1035596398149747])
    for mass in (20.0, 25.0, 40.0, 60.0, 100.0):
        w = np.array([0.0, 0.0, mass * G, 0.0, 0.0, 0.0])
        sol = contacts.distribute_prop(0.5 * (pl + pr), [("L", 1, pl), ("R", 2, pr)], [], MU, w)
        assert sol["residual_force"] < 1e-6 and sol["residual_moment"] < 1e-6, mass
        for _, _, _, f in sol["forces"]:
            np.testing.assert_allclose(f, [0.0, 0.0, 0.5 * mass * G], atol=1e-6)
        for _, _, tau in sol["moments"]:
            np.testing.assert_allclose(tau, 0.0, atol=1e-6)


def test_a_back_loaded_bar_is_carried_by_the_back_before_the_hands():
    """Bar on the upper back (two bearing points pushing up and back) and in both palms: the back
    carries all it can, the hands nothing, and the result is the minimum-grip solution."""
    pl, pr = np.array([0.4, 0.1, 1.45]), np.array([-0.4, 0.1, 1.45])
    c = 0.5 * (pl + pr)
    push = np.array([0.0, 0.0, 1.0])
    bearing = [("upper_back", 3, c + np.array([0.05, 0.0, -0.016]), push),
               ("upper_back", 3, c + np.array([-0.05, 0.0, -0.016]), push)]
    w = np.array([0.0, 0.0, 60 * G, 0.0, 0.0, 0.0])
    sol = contacts.distribute_prop(c, [("L", 1, pl), ("R", 2, pr)], bearing, MU, w)
    assert sol["residual_force"] < 1e-6 and sol["residual_moment"] < 1e-6
    grip = [f for s, _, _, f in sol["forces"] if s in ("L", "R")]
    assert max(np.linalg.norm(f) for f in grip) < 1e-6
    back = sum(f for s, _, _, f in sol["forces"] if s == "upper_back")
    np.testing.assert_allclose(back, [0.0, 0.0, 60 * G], atol=1e-6)
