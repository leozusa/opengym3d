"""The solver's own audit: what it could not satisfy becomes an item, with the gates' thresholds."""

import mujoco
import numpy as np

import solved
from titere_motion.solver import run
from titere_motion.solver.solve import Solution, Solver


def pushup_solver(profile="male"):
    return Solver(solved.problem("example_pushup", profile))


def frames_of(solver, q, n=3):
    """A static solution of n frames at q with the contacts anchored where q puts them."""
    solver.anchors, solver.placing = {}, True
    solver.fix_anchors(q)
    return Solution(frames=[q.copy() for _ in range(n)], keyposes={}, anchors=dict(solver.anchors), measured={},
                    items=[], diagnostics={})


def pitched(solver, q, deg):
    """The whole pose pitched by ``deg`` about the lateral line through the palm centres."""
    b = solver.kin.batch(q, perturb=False)
    pivot = b.site_xpos[0, solver.model.sites["palm_center.L"]]
    rot = np.zeros(4)
    mujoco.mju_axisAngle2Quat(rot, np.array([1.0, 0.0, 0.0]), np.radians(deg))
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, rot)
    out = q.copy()
    out[0:3] = pivot + R.reshape(3, 3) @ (q[0:3] - pivot)
    mujoco.mju_mulQuat(out[3:7], rot, q[3:7])
    return out


def test_a_palm_tilted_from_the_start_is_an_unmet_full_lock():
    """Palms on the floor under lock 'full', the body pitched 8 deg about the palm centres from
    the first frame: no drift (the anchors are where the palms are), every corner within the
    height band, but the patch is not flat: a P0 item."""
    s = pushup_solver()
    q = solved.solution().keyposes["top"].copy()
    flat = run.audit(s, frames_of(s, q))
    assert not [it for it in flat if it["target"].startswith("contact:")], flat
    q = pitched(s, q, 8.0)
    b = s.kin.batch(q, perturb=False)
    h = np.array([b.points(body, x)[0][2] for body, x in s.model.patch("palm_center.L")])
    assert h.min() > -0.01 and h.max() < 0.015 and np.ptp(h) > 0.005
    items = run.audit(s, frames_of(s, q))
    hit = [it for it in items if it["target"] == "contact:palm_center.L@floor"]
    assert hit and hit[0]["priority"] == "P0" and hit[0]["frame_ranges"] == [[0, 2]]
    assert hit[0]["residual"] > 0.0


def test_an_unmet_weighted_target_is_a_non_blocking_p5_item():
    """The public push-up's bottom chest clearance (w 0.5, 0.04 H) is traded against the posture
    prior and ends about 1 cm beyond its tolerance: listed (P5, not blocking), never dropped."""
    items = solved.solution().items
    hit = [it for it in items if it["target"] == "target:bottom.chest_clearance"]
    assert len(hit) == 1, items
    it = hit[0]
    assert it["priority"] == "P5" and it["blocking"] is False and it["gate"] == "solver"
    assert it["unit"] == "m" and it["residual"] > 0.0
    assert all(x["blocking"] is False for x in items) and all(x["priority"] == "P5" for x in items)
    assert not [x for x in items if x["target"] == "target:bottom.elbow_flex"]      # met within tolerance


def test_a_one_frame_pop_is_an_unmet_trajectory_row():
    """An elbow popping 8 deg for one frame and back: joint speed 240 deg/s is under the cap,
    its acceleration (14 400 deg/s^2) is not: a P1 item on that frame."""
    s = pushup_solver()
    q = solved.solution().keyposes["top"].copy()
    sol = frames_of(s, q, n=5)
    for side in ("L", "R"):
        sol.frames[2][s.model.qadr[f"elbow_flex.{side}"]] += np.radians(8.0)
    items = run.audit(s, sol)
    acc = [it for it in items if it["target"] == "trajectory:joint_acceleration.elbow_flex.L"]
    assert acc and acc[0]["priority"] == "P1" and acc[0]["blocking"] and acc[0]["frame_ranges"] == [[2, 2]]
    assert abs(acc[0]["residual"] - (16.0 * 900.0 - 10000.0)) < 1.0
    assert not [it for it in items if it["target"].startswith("trajectory:joint_speed.")]
