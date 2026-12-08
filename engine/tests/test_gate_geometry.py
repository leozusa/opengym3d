"""Geometry gate: bone lengths, flips, symmetry, loop closure."""

import numpy as np
import pytest

import handbuilt as hb
from titere_motion.gates import Context, geometry


def run(mo):
    return geometry.run(Context(mo))


@pytest.mark.parametrize("prof", ("male", "female"))
def test_squat_passes_every_geometry_check(prof):
    g = run(hb.squat(prof))
    assert g["status"] == "PASS"
    assert set(g["checks"]) == {"bone_length", "joint_speed", "joint_acceleration", "root_speed", "root_turn",
                                "root_acceleration", "root_angular_acceleration", "symmetry", "loop_closure"}
    assert g["checks"]["root_acceleration"]["worst"] < 2.0           # far under the 30 m/s^2 cap
    assert g["checks"]["bone_length"]["worst"] < 1e-9


def test_stretched_bone_fails_the_drift_check():
    rest = np.array([0.40, 0.30])
    ok = geometry.bone_length_check(np.array([[0.40, 0.30], [0.4019, 0.30]]), rest, ["a", "b"])
    assert ok["status"] == "PASS"
    bad = geometry.bone_length_check(np.array([[0.40, 0.30], [0.40, 0.3016]]), rest, ["a", "b"])
    assert bad["status"] == "FAIL" and bad["detail"]["worst_bone"] == "b" and bad["fail_frames"] == [[1, 1]]


def test_forearm_flip_between_frames_fails_the_speed_check():
    frames = [hb.both(forearm_pro=v) for v in (0.0, 5.0, 10.0, -70.0, -65.0)]
    c = run(hb.custom("male", frames, symmetric=True))["checks"]["joint_speed"]
    assert c["status"] == "FAIL" and c["fail_frames"] == [[3, 3]]
    assert c["worst"] == pytest.approx(80.0 * 30.0)


def test_a_one_frame_pop_under_the_speed_cap_fails_the_acceleration_check():
    """8 deg for one frame and back: 240 deg/s passes the speed cap, the second difference
    (16 deg over one frame squared, 14 400 deg/s^2) does not pass the acceleration cap."""
    frames = [hb.both(forearm_pro=v) for v in (0.0, 0.0, 8.0, 0.0, 0.0)]
    g = run(hb.custom("male", frames, symmetric=True))
    assert g["checks"]["joint_speed"]["status"] == "PASS"
    c = g["checks"]["joint_acceleration"]
    assert c["status"] == "FAIL" and c["fail_frames"] == [[2, 2]]
    assert c["worst"] == pytest.approx(16.0 * 900.0) and c["threshold"]["max_deg_s2"] == 10000.0
    assert c["infeasible"]["priority"] == "P1" and c["detail"]["fastest_dof"].startswith("forearm_pro")


def test_a_smooth_squat_stays_far_under_the_acceleration_cap():
    c = run(hb.squat("male"))["checks"]["joint_acceleration"]
    assert c["status"] == "PASS" and 0.0 < c["worst"] < 1000.0


def test_asymmetric_knees_fail_symmetry():
    frames = [{**hb.squat_pose(k), "knee_flex.R": hb.squat_pose(k)["knee_flex.R"] + 8.0 * k}
              for k in np.linspace(0, 1, 6)]
    c = run(hb.custom("male", frames, symmetric=True))["checks"]["symmetry"]
    assert c["status"] == "FAIL" and c["detail"]["worst_dof"] == "knee_flex" and c["worst"] == pytest.approx(8.0)


def test_rep_that_does_not_return_fails_loop_closure():
    ks = list(np.linspace(0, 1, 5)) + list(np.linspace(1, 0.05, 5))
    c = run(hb.custom("male", [hb.squat_pose(k) for k in ks], symmetric=True))["checks"]["loop_closure"]
    assert c["status"] == "FAIL" and c["unit"] == "deg"
    assert c["detail"]["worst_dof"] == "hip_flex.L" or c["detail"]["worst_dof"].startswith(("hip", "knee"))


def _root_frames(zs, turns=None):
    """Standing frames with the root lifted by zs (m) and turned about the vertical by turns (deg)."""
    from titere_motion.motion import compose
    out = []
    for k, z in enumerate(zs):
        a = 0.0 if turns is None else turns[k]
        quat = compose.axis_angle_quat((0, 0, 1), a)
        out.append(({}, (np.array([0.0, 0.0, 0.95 + z]), quat)))
    return out


def test_a_root_pop_under_the_speed_cap_fails_the_root_acceleration_check():
    """The pelvis 2 cm up for one frame and back: 0.6 m/s passes the 2 m/s root speed cap, the
    second difference (4 cm over one frame squared, 36 m/s^2) does not pass the 30 m/s^2 cap."""
    g = run(hb.custom("male", _root_frames([0.0, 0.0, 0.02, 0.0, 0.0])))
    assert g["checks"]["root_speed"]["status"] == "PASS"
    c = g["checks"]["root_acceleration"]
    assert c["status"] == "FAIL" and c["fail_frames"] == [[2, 2]] and c["threshold"]["max_m_s2"] == 30.0
    assert c["worst"] == pytest.approx(0.04 * 900.0) and c["infeasible"]["priority"] == "P1"
    assert c["infeasible"]["target"] == "trajectory:root"
    ok = run(hb.custom("male", _root_frames([0.0, 0.0, 0.01, 0.0, 0.0])))["checks"]["root_acceleration"]
    assert ok["status"] == "PASS" and ok["worst"] == pytest.approx(18.0)


def test_a_root_twitch_fails_the_root_angular_acceleration_check():
    """The pelvis turned 8 deg about the vertical for one frame: 240 deg/s passes the turn cap,
    16 deg over one frame squared (14 400 deg/s^2) does not pass the 10 000 deg/s^2 cap."""
    g = run(hb.custom("male", _root_frames([0.0] * 5, turns=[0.0, 0.0, 8.0, 0.0, 0.0])))
    assert g["checks"]["root_turn"]["status"] == "PASS"
    c = g["checks"]["root_angular_acceleration"]
    assert c["status"] == "FAIL" and c["fail_frames"] == [[2, 2]] and c["threshold"]["max_deg_s2"] == 10000.0
    assert c["worst"] == pytest.approx(16.0 * 900.0, rel=1e-3) and c["infeasible"]["priority"] == "P1"
