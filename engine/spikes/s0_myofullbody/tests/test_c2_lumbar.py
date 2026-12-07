"""Criterion 2: lumbar flexion is commanded through the coupled vertebrae and measured."""

import numpy as np
import pytest

from s0_myofullbody import spine


@pytest.mark.parametrize("deg", [0.0, 15.0, 30.0, 45.0])
def test_commanded_lumbar_flexion_is_measured_within_2_deg(body, deg):
    qpos = spine.with_lumbar_flexion(body, body.standing_qpos(), deg)
    got = spine.measure(body, qpos)
    assert abs(got["sacrum_lumbar1_deg"] - deg) <= 2.0
    assert abs(got["sacrum_thorax_deg"] - deg) <= 2.0


def test_positive_flexion_moves_the_upper_trunk_forward(body):
    q0 = body.standing_qpos()
    q1 = spine.with_lumbar_flexion(body, q0, 30.0)
    y0 = body.point(q0, "torso", spine.T1_LOCAL)
    y1 = body.point(q1, "torso", spine.T1_LOCAL)
    assert y1[1] < y0[1] - 0.05  # the figure faces -Y


def test_joint_ranges_allow_at_least_40_deg(body):
    rom = spine.flexion_range_within_limits(body)
    assert rom["max_flexion_deg"] >= 40.0


def test_skipping_the_coupling_projection_gives_a_wrong_angle(body):
    q = spine.with_lumbar_flexion(body, body.standing_qpos(), 30.0, project=False)
    got = spine.measure(body, q, check_couplings=False)
    assert abs(got["sacrum_lumbar1_deg"] - 30.0) > 5.0


def test_measuring_an_unprojected_pose_is_refused(body):
    q = spine.with_lumbar_flexion(body, body.standing_qpos(), 30.0, project=False)
    with pytest.raises(ValueError, match="coupl"):
        spine.measure(body, q)
