"""Pose builder: feet flat and fixed, ankle solved, sign conventions."""

import numpy as np
import pytest

from s0_myofullbody import contacts, poses, spine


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


HANG_ANGLES = ({}, {"knee": 60.0, "hip": 80.0}, {"knee": 100.0, "hip": 115.0, "lumbar": 25.0},
               {"knee": 60.0, "hip": 80.0, "elbow": 5.0})


@pytest.mark.parametrize("angles", HANG_ANGLES)
def test_hanging_load_line_is_vertical(body, angles):
    """The line from the glenohumeral centre to the palm centre (the load line of a
    hanging load) is vertical; the humerus itself is not (elbow carrying angle)."""
    q = poses.balanced(body, dict(angles, arms="hang"))
    for side in ("r", "l"):
        u = poses.grip_point(body, q, side) - body.point(q, f"humerus_{side}")
        assert np.hypot(u[0], u[1]) < 1e-5, u


@pytest.mark.parametrize("angles", HANG_ANGLES)
def test_hanging_load_makes_no_glenohumeral_moment(body, angles):
    """30 kg hanging from each palm: its line passes through the glenohumeral centre, so
    its generalized force on the three glenohumeral joints is zero."""
    q = poses.balanced(body, dict(angles, arms="hang"))
    m = body.model
    for side in ("r", "l"):
        d = body.kinematics(q)
        f = contacts.generalized_force(m, d, m.body(f"thirdmc_{side}").id, poses.grip_point(body, q, side),
                                       [0.0, 0.0, -9.81 * 30.0])
        for j in ("elv_angle", "shoulder_elv", "shoulder_rot"):
            assert abs(f[body.dofadr(f"{j}_{side}")]) < 1e-3, (j, f[body.dofadr(f"{j}_{side}")])


@pytest.mark.parametrize("angles", HANG_ANGLES)
def test_hanging_arms_stay_inside_the_shoulder_ranges(body, angles):
    q = poses.balanced(body, dict(angles, arms="hang"))
    m = body.model
    for side in ("r", "l"):
        for j in ("elv_angle", "shoulder_elv", "shoulder_rot"):
            lo, hi = m.jnt_range[m.joint(f"{j}_{side}").id]
            assert lo + np.radians(1.0) <= q[body.qadr(f"{j}_{side}")] <= hi - np.radians(1.0), j


def test_contact_points_are_on_the_sole(body):
    pts = poses.foot_contact_points(body)
    assert len(pts) == 8
    d = body.kinematics(body.standing_qpos())
    from s0_myofullbody.contacts import world_point
    z = [world_point(d, p)[2] for p in pts]
    assert max(z) - min(z) < 0.01
    assert abs(np.mean(z)) < 0.01
