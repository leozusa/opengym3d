"""Criterion 6, unit level: contact force distribution on a rigid box on 4 points."""

import mujoco
import numpy as np
import pytest

from s0_myofullbody import contacts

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


@pytest.fixture()
def box():
    m = mujoco.MjModel.from_xml_string(BOX)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def corners(m, xs=(-0.2, 0.2), ys=(-0.1, 0.1)):
    b = m.body("box").id
    return [contacts.ContactPoint(b, np.array([x, y, -0.1]), f"c{i}{j}")
            for i, x in enumerate(xs) for j, y in enumerate(ys)]


def solve(m, d, points, ext=()):
    qfrc = contacts.inverse_dynamics(m, d, d.qpos, np.zeros(m.nv), np.zeros(m.nv))
    b = qfrc - sum((contacts.generalized_force(m, d, body, p, f) for body, p, f in ext), np.zeros(m.nv))
    return contacts.distribute(m, d, points, MU, b)


def test_pyramid_edges_lie_on_the_friction_cone():
    E = contacts.pyramid(MU)
    assert E.shape == (4, 3)
    for e in E:
        tang = np.linalg.norm(e[:2])
        assert tang / e[2] == pytest.approx(MU)


def test_balanced_box_needs_no_residual(box):
    m, d = box
    sol = solve(m, d, corners(m))
    assert sol["residual_force"] < 1e-6
    assert sol["residual_moment"] < 1e-6
    assert sol["forces"][:, 2].sum() == pytest.approx(10 * G, rel=1e-6)


def test_com_outside_the_support_leaves_a_moment_residual(box):
    m, d = box
    pts = corners(m, xs=(0.15, 0.2))  # support entirely to one side of the CoM
    sol = solve(m, d, pts)
    assert sol["residual_moment"] > 1.0


def test_horizontal_push_beyond_friction_leaves_a_force_residual(box):
    m, d = box
    b = m.body("box").id
    push = (b, d.xpos[b].copy(), np.array([1.0 * 10 * G, 0.0, 0.0]))  # 1.0 mg > 0.8 mg
    sol = solve(m, d, corners(m), ext=[push])
    assert sol["residual_force"] > 10.0
    # NNLS leaves the minimum-norm residual: the distance from the required wrench
    # to the friction cone, (F - mu m g) / sqrt(1 + mu^2), not the tangential deficit.
    assert sol["residual_force"] == pytest.approx(0.2 * 10 * G / np.sqrt(1 + MU**2), rel=1e-4)


def test_push_within_friction_is_carried_by_the_contacts(box):
    m, d = box
    b = m.body("box").id
    push = (b, d.xpos[b].copy(), np.array([0.5 * 10 * G, 0.0, 0.0]))
    sol = solve(m, d, corners(m), ext=[push])
    assert sol["residual_force"] < 1e-6


def test_hicks_gate_thresholds():
    ok = contacts.hicks_gate(res_force=[4.9], res_moment=[0.99], ext_force=[100.0], com_height=1.0)
    assert ok["pass"]
    bad_f = contacts.hicks_gate(res_force=[5.1], res_moment=[0.0], ext_force=[100.0], com_height=1.0)
    assert not bad_f["pass"] and not bad_f["force_pass"]
    bad_m = contacts.hicks_gate(res_force=[0.0], res_moment=[1.01], ext_force=[100.0], com_height=1.0)
    assert not bad_m["pass"] and not bad_m["moment_pass"]
