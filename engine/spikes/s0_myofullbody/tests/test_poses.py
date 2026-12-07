"""Pose builder: feet flat and fixed, ankle solved, sign conventions."""

import numpy as np
import pytest

from s0_myofullbody import poses, spine


def test_feet_stay_flat_and_fixed_when_the_knees_bend(body):
    ref = body.standing_qpos()
    q = poses.pose(body, {"knee": 60.0, "hip": 40.0})
    for side in ("r", "l"):
        err = poses.foot_error(body, q, ref, side)
        assert err["pos_m"] < 1e-6
        assert err["rot_deg"] < 1e-4


def test_knee_flexion_lowers_the_hip(body):
    q0 = poses.pose(body, {})
    q1 = poses.pose(body, {"knee": 40.0})
    assert body.point(q1, "femur_r")[2] < body.point(q0, "femur_r")[2] - 0.03


def test_lumbar_flexion_moves_t1_forward(body):
    q0 = poses.pose(body, {})
    q1 = poses.pose(body, {"lumbar": 30.0})
    assert body.point(q1, "torso", spine.T1_LOCAL)[1] < body.point(q0, "torso", spine.T1_LOCAL)[1] - 0.05


def test_ankle_dorsiflexion_moves_the_knee_forward(body):
    q0 = poses.pose(body, {})
    q1 = poses.pose(body, {"ankle": 15.0})
    assert body.point(q1, "tibia_r")[1] < body.point(q0, "tibia_r")[1] - 0.05


def test_balance_puts_the_com_over_the_midfoot(body):
    q = poses.balanced(body, {"knee": 90.0, "hip": 90.0, "lumbar": 10.0})
    com = poses.system_com(body, q)
    assert com[1] == pytest.approx(poses.midfoot(body)[1], abs=1e-4)


def test_hanging_arms_are_vertical(body):
    q = poses.balanced(body, {"knee": 60.0, "hip": 80.0, "arms": "hang"})
    for side in ("r", "l"):
        u = body.point(q, f"ulna_{side}") - body.point(q, f"humerus_{side}")
        u /= np.linalg.norm(u)
        assert u[2] < -0.999


def test_contact_points_are_on_the_sole(body):
    pts = poses.foot_contact_points(body)
    assert len(pts) == 8
    d = body.kinematics(body.standing_qpos())
    from s0_myofullbody.contacts import world_point
    z = [world_point(d, p)[2] for p in pts]
    assert max(z) - min(z) < 0.01
    assert abs(np.mean(z)) < 0.01
