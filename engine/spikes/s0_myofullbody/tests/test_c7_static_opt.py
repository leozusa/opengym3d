"""Criterion 7: static optimization (level B) on two synthetic slow reps."""

import numpy as np
import pytest

from s0_myofullbody import dynamics, muscles, poses, reps, static_opt


def test_stretched_hamstrings_carry_passive_force(body):
    names = ["bflh_r", "semimem_r", "semiten_r"]
    q_neutral = poses.pose(body, {})
    q_stretch = poses.pose(body, {"hip": 100.0, "knee": 0.0})
    t0 = static_opt.passive_tension(body, q_neutral, names)
    t1 = static_opt.passive_tension(body, q_stretch, names)
    assert np.all(t1 > 0.0)
    assert t1.sum() > t0.sum() + 10.0


def test_solver_recovers_a_torque_that_muscles_can_make(body):
    q = poses.pose(body, {"knee": 45.0, "hip": 45.0})
    z = np.zeros(body.model.nv)
    fr = dynamics.frame_physics(body, q, z, z)
    sys = static_opt.muscle_system(body, q, z)
    a_true = np.zeros(sys.nu)
    a_true[sys.index("vaslat_r")] = 0.3
    tau = sys.torque(a_true)
    sol = static_opt.solve(sys, tau)
    assert np.all(sol.activation >= 0.0) and np.all(sol.activation <= 1.0)
    assert np.sqrt(np.mean(sol.reserve**2)) <= 0.01 * np.sqrt(np.mean(tau**2))
    assert fr["residual_force_N"] < 1e3  # frame physics runs on the same pose


@pytest.fixture(scope="module")
def results(body):
    return {name: reps.run(body, reps.REPS[name]) for name in ("squat", "deadlift")}


@pytest.mark.parametrize("name", ["squat", "deadlift"])
def test_reps_have_120_frames_at_30_hz(results, name):
    assert results[name].qpos.shape[0] == 120
    assert results[name].fps == 30


@pytest.mark.parametrize("name", ["squat", "deadlift"])
def test_feet_stay_flat_through_the_rep(body, results, name):
    ref = body.standing_qpos()
    for q in results[name].qpos[::10]:
        for side in ("r", "l"):
            e = poses.foot_error(body, q, ref, side)
            assert e["pos_m"] < 1e-6 and e["rot_deg"] < 1e-4


@pytest.mark.parametrize("name", ["squat", "deadlift"])
def test_max_activation_is_at_most_one(results, name):
    assert results[name].activation.max() <= 1.0 + 1e-12
    assert results[name].activation.min() >= 0.0


LUMBAR_TOO_WEAK = pytest.mark.xfail(
    strict=True,
    reason="FINDING: the MyoBack lumbar extensors make about 175 N m (reduced coordinates) "
    "while a 60 kg deadlift from mid-shin needs about 500 N m; reserves take the rest",
)


@pytest.mark.parametrize("name", ["squat", pytest.param("deadlift", marks=LUMBAR_TOO_WEAK)])
def test_reserves_are_at_most_10_percent_of_joint_torque_rms(results, name):
    r = results[name]
    assert r.summary["reserve_rms_over_torque_rms"] <= 0.10, r.summary


@pytest.mark.parametrize("name", ["squat", "deadlift"])
def test_root_residuals_pass_the_hicks_gate(results, name):
    assert results[name].summary["hicks"]["pass"], results[name].summary["hicks"]


def test_deadlift_top4_has_3_of_the_hinge_muscles(results):
    top4 = results["deadlift"].summary["top_groups"][:4]
    hits = set(top4) & {"gluteus_maximus", "hamstrings", "erector_spinae", "quadriceps"}
    assert len(hits) >= 3, top4


@pytest.mark.xfail(
    strict=True,
    reason="FINDING: with the arms held forward the force-weighted top-4 is quadriceps, "
    "erector spinae, brachialis, rotator cuff; gluteus maximus is 5th, adductors far below",
)
def test_squat_top4_has_2_of_the_squat_muscles(results):
    top4 = results["squat"].summary["top_groups"][:4]
    hits = set(top4) & {"quadriceps", "gluteus_maximus", "hip_adductors"}
    assert len(hits) >= 2, top4


def test_group_ranking_covers_every_group(results):
    assert set(results["squat"].summary["group_force"]) == set(muscles.GROUPS)
