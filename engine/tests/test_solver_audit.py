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
