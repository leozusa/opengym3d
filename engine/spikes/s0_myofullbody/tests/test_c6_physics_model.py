"""Criterion 6, model level: inverse dynamics with gravity, load and foot contacts."""

import numpy as np
import pytest

from s0_myofullbody import dynamics, poses

G = 9.81


def static(body, q, bar_mass=0.0):
    z = np.zeros(body.model.nv)
    return dynamics.frame_physics(body, q, z, z, bar_mass=bar_mass)


def test_quiet_standing_needs_body_weight_and_passes_the_residual_gate(body):
    fr = static(body, body.standing_qpos())
    weight = body.model.body_mass.sum() * G
    assert fr["required_force_N"] == pytest.approx(weight, rel=1e-3)
    gate = dynamics.gate([fr], body)
    assert gate["pass"], gate


def test_declared_barbell_load_adds_its_weight(body):
    q = poses.pose(body, {"arms": "hang"})
    fr = static(body, q, bar_mass=60.0)
    weight = (body.model.body_mass.sum() + 60.0) * G
    assert fr["required_force_N"] == pytest.approx(weight, rel=1e-3)


def test_pelvis_30cm_ahead_of_the_toes_with_feet_fixed_fails(body):
    q = dynamics.pelvis_ahead_of_toes(body, 0.30)
    assert body.point(q, "pelvis")[1] == pytest.approx(poses.toe_line_y(body) - 0.30, abs=1e-4)
    fr = static(body, q)
    gate = dynamics.gate([fr], body)
    assert not gate["pass"]
    assert not gate["moment_pass"]


def test_contact_forces_stay_inside_the_friction_pyramid(body):
    fr = static(body, poses.balanced(body, {"knee": 90.0, "hip": 90.0, "arms": "forward"}))
    f = fr["contact_forces"]
    assert np.all(f[:, 2] >= -1e-9)
    assert np.all(np.linalg.norm(f[:, :2], axis=1) <= 0.8 * f[:, 2] + 1e-6)


def test_independent_coordinates_reduce_coupled_torques_by_virtual_work(body):
    q = poses.pose(body, {"knee": 60.0, "lumbar": 20.0})
    G_, cols = dynamics.coupling_jacobian(body, q)
    dq = np.zeros(len(cols))
    dq[cols.index(body.dofadr("knee_angle_r"))] = 1e-6
    v = G_ @ dq
    q2 = q.copy()
    import mujoco
    mujoco.mj_integratePos(body.model, q2, v, 1.0)
    body.project(q2)
    assert body.coupling_error(q2) < 1e-9
    assert abs(q2[body.qadr("knee_angle_rotation3_r")] - q[body.qadr("knee_angle_rotation3_r")]
               - v[body.dofadr("knee_angle_rotation3_r")]) < 1e-11
