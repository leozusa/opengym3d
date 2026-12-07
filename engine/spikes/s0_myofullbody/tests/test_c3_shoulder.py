"""Criterion 3: overhead reach and scapulohumeral rhythm, measured geometrically."""

import pytest

from s0_myofullbody import shoulder


@pytest.mark.parametrize("plane", ["abduction", "flexion"])
def test_humerothoracic_elevation_of_160_deg_is_reachable_within_ranges(body, plane):
    reach = shoulder.max_elevation_within_ranges(body, plane)
    assert reach["max_elevation_deg"] >= 160.0


ABDUCTION_OFFSET = pytest.mark.xfail(
    strict=True,
    reason="finding: in the abduction plane the model's shoulder_elv reads about 2.4 deg more "
    "than the ISB humerothoracic elevation (GH centre to elbow centre); engine code must "
    "measure elevation geometrically, never read it from shoulder_elv",
)


@pytest.mark.parametrize(
    "plane,deg",
    [("flexion", 30.0), ("flexion", 90.0), ("flexion", 150.0),
     pytest.param("abduction", 30.0, marks=ABDUCTION_OFFSET),
     pytest.param("abduction", 90.0, marks=ABDUCTION_OFFSET),
     pytest.param("abduction", 150.0, marks=ABDUCTION_OFFSET)],
)
def test_commanded_elevation_matches_measured_humerothoracic_angle(body, plane, deg):
    q = shoulder.with_elevation(body, body.standing_qpos(), deg, plane)
    got = shoulder.measure(body, q)
    assert abs(got["humerothoracic_elevation_deg"] - deg) <= 2.0


def test_scapular_rhythm_does_not_depend_on_the_plane_of_elevation(body):
    """A recorded property: the scapula is a fixed function of shoulder_elv only."""
    a = shoulder.measure(body, shoulder.with_elevation(body, body.standing_qpos(), 120.0, "abduction"))
    f = shoulder.measure(body, shoulder.with_elevation(body, body.standing_qpos(), 120.0, "flexion"))
    assert abs(a["scapular_upward_rotation_deg"] - f["scapular_upward_rotation_deg"]) < 1e-6


def test_scapular_upward_rotation_at_150_deg_is_about_two_to_one(body):
    q = shoulder.with_elevation(body, body.standing_qpos(), 150.0, "abduction")
    got = shoulder.measure(body, q)
    assert 30.0 <= got["scapular_upward_rotation_deg"] <= 65.0


def test_flexion_plane_moves_the_hand_forward(body):
    q0 = body.standing_qpos()
    q = shoulder.with_elevation(body, q0, 90.0, "flexion")
    assert body.point(q, "ulna_r")[1] < body.point(q0, "ulna_r")[1] - 0.2


def test_abduction_plane_moves_the_right_elbow_to_the_right(body):
    q0 = body.standing_qpos()
    q = shoulder.with_elevation(body, q0, 90.0, "abduction")
    assert body.point(q, "ulna_r")[0] < body.point(q0, "ulna_r")[0] - 0.2  # right is -X
