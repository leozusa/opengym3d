"""The solver's own audit: what it could not satisfy becomes an item, with the gates' thresholds."""

import mujoco
import numpy as np

import solved
from titere_motion.solver import run
from titere_motion.solver.problem import Target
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


def test_an_unmet_weighted_target_is_a_non_blocking_weighted_p3_item():
    """The public push-up's bottom chest clearance (w 0.5, 0.04 H) is traded against the posture
    prior and ends about 1 cm beyond its tolerance: listed at P3 (a keypose target, as in the
    design) with weighted true and blocking false, never dropped."""
    items = solved.solution().items
    hit = [it for it in items if it["target"] == "target:bottom.chest_clearance"]
    assert len(hit) == 1, items
    it = hit[0]
    assert it["priority"] == "P3" and it["weighted"] is True and it["blocking"] is False and it["gate"] == "solver"
    assert it["unit"] == "m" and it["residual"] > 0.0
    assert all(x["blocking"] is False and x["weighted"] is True for x in items), items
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


# ------------------------------------------------------------------ every blocking row is audited

def standing_solver(profile="male"):
    """Bodyweight standing spec with the template's balance {com_over: midfoot, tol_H: 0.03}."""
    return Solver(solved.problem_file("examples/infeasible/specs/fail_lean.json", profile))


def handbuilt_frames(mo):
    from titere_motion.gates import Context
    return [q.copy() for q in Context(mo).qpos]


def test_com_away_from_the_midfoot_is_an_unmet_p2_row():
    """Upright at rest the CoM is about 7 cm behind the midfoot: inside the feet by 4 cm (the
    support row holds) but beyond the spec's 0.03 H (5.4 cm): a P2 item, as the solver row is."""
    import handbuilt as hb
    s = standing_solver()
    frames = handbuilt_frames(hb.lean("male", ankle=0.0, n=3))
    sol = frames_of(s, frames[0])
    sol.frames = frames
    items = run.audit(s, sol)
    hit = [it for it in items if it["target"] == "balance:com_over_midfoot"]
    assert hit and hit[0]["priority"] == "P2" and hit[0]["blocking"] and hit[0]["frame_ranges"] == [[0, 2]]
    assert abs(hit[0]["residual"] - (0.0701 - 0.03 * s.H)) < 2e-3
    assert not [it for it in items if it["target"] == "balance:com_over_support"]
    lean = handbuilt_frames(hb.lean("male", ankle=4.0, n=3))
    sol = frames_of(s, lean[0])
    sol.frames = lean
    assert not [it for it in run.audit(s, sol) if it["target"].startswith("balance:")]


def test_a_pelvis_out_of_square_is_listed_and_does_not_block():
    """A posture that faces one way keeps the pelvis level and forward within 5 deg when the spec does
    not say otherwise: 20 deg of turn are listed with their residual (beyond the band and the targets
    gate's 2 deg), not blocking; 4 deg are not."""
    s = Solver(solved.problem("example_split_squat", "male"))
    square = s.p.posture_entry()["square"]
    for turn, tip in ((4.0, 0.0), (20.0, 0.0), (0.0, 12.0)):
        q = s.kin.default_q().copy() if hasattr(s.kin, "default_q") else np.array(s.model.mj.qpos0, float)
        axis, deg = ([0.0, 0.0, 1.0], turn) if turn else ([0.0, 1.0, 0.0], tip)
        rot = np.zeros(4)
        mujoco.mju_axisAngle2Quat(rot, np.array(axis), np.radians(deg))
        q0 = q[3:7].copy()
        mujoco.mju_mulQuat(q[3:7], rot, q0)
        items = {it["target"]: it for it in run.audit(s, frames_of(s, q)) if ".square." in it["target"]}
        if deg == 4.0:
            assert items == {}
            continue
        name = "turned" if turn else "tipped"
        assert set(items) == {f"posture:{s.p.posture}.square.{name}"}
        it = items[f"posture:{s.p.posture}.square.{name}"]
        assert not it["blocking"] and abs(it["residual"] - (deg - square - 2.0)) < 1e-4


def test_a_knee_bent_out_of_the_plank_band_is_an_unmet_posture_row():
    """prone_plank keeps the knees within +-5 deg (postures@1, P3): knees bent 9 deg are a
    blocking P3 posture item (beyond the band by more than the targets gate's 2 deg)."""
    s = pushup_solver()
    q = solved.solution().keyposes["top"].copy()
    assert not [it for it in run.audit(s, frames_of(s, q)) if it["target"].startswith("posture:")]
    for side in ("L", "R"):
        q[s.model.qadr[f"knee_flex.{side}"]] = np.radians(9.0)
    items = run.audit(s, frames_of(s, q))
    hit = [it for it in items if it["target"] == "posture:prone_plank.knee_flex.L"]
    assert hit and hit[0]["priority"] == "P3" and hit[0]["blocking"] and hit[0]["unit"] == "deg"
    assert abs(hit[0]["residual"] - (9.0 - 5.0 - 2.0)) < 1e-6


def test_an_asymmetric_frame_of_a_symmetric_spec_is_an_unmet_symmetry_row():
    s = pushup_solver()
    q = solved.solution().keyposes["top"].copy()
    assert not [it for it in run.audit(s, frames_of(s, q)) if it["target"].startswith("symmetry:")]
    q[s.model.qadr["elbow_flex.L"]] += np.radians(8.0)
    hit = [it for it in run.audit(s, frames_of(s, q)) if it["target"] == "symmetry:elbow_flex"]
    assert hit and hit[0]["priority"] == "P3" and hit[0]["blocking"] and abs(hit[0]["residual"] - 3.0) < 1e-6


def test_a_root_pop_is_an_unmet_root_trajectory_row():
    """The pelvis 2 cm up for one frame and back: 0.6 m/s is under the root speed cap, the
    second difference (36 m/s^2) is not under the root acceleration cap: a P1 item."""
    s = pushup_solver()
    q = solved.solution().keyposes["top"].copy()
    sol = frames_of(s, q, n=5)
    sol.frames[2][2] += 0.02
    items = run.audit(s, sol)
    acc = [it for it in items if it["target"] == "trajectory:root_acceleration"]
    assert acc and acc[0]["priority"] == "P1" and acc[0]["blocking"] and acc[0]["frame_ranges"] == [[2, 2]]
    assert abs(acc[0]["residual"] - (0.04 * 900.0 - 30.0)) < 1e-6
    assert not [it for it in items if it["target"] == "trajectory:root_speed"]
    sol.frames[2][2] += 0.08                 # 10 cm in one frame: 3 m/s
    assert [it for it in run.audit(s, sol) if it["target"] == "trajectory:root_speed"]


def test_a_root_twitch_is_an_unmet_root_turn_row():
    import mujoco
    s = pushup_solver()
    q = solved.solution().keyposes["top"].copy()
    sol = frames_of(s, q, n=5)
    rot = np.zeros(4)
    mujoco.mju_axisAngle2Quat(rot, np.array([0.0, 0.0, 1.0]), np.radians(8.0))
    mujoco.mju_mulQuat(sol.frames[2][3:7], rot, q[3:7])
    items = run.audit(s, sol)
    hit = [it for it in items if it["target"] == "trajectory:root_angular_acceleration"]
    assert hit and hit[0]["priority"] == "P1" and hit[0]["frame_ranges"] == [[2, 2]]
    assert abs(hit[0]["residual"] - (16.0 * 900.0 - 10000.0)) < 20.0


def test_a_chest_below_the_floor_is_an_unmet_floor_row():
    """The push-up's bottom pose lowered 12 cm: the chest proxy (about 8.6 cm above the floor)
    goes about 3.4 cm into it, beyond the collision gate's 1 cm: a P0 floor item."""
    s = pushup_solver()
    q = solved.solution().keyposes["bottom"].copy()
    assert not [it for it in run.audit(s, frames_of(s, q)) if it["target"].startswith("collision:")]
    sol = frames_of(s, q)
    for f in sol.frames:
        f[2] -= 0.12
    hit = [it for it in run.audit(s, sol) if it["target"].startswith("collision:floor|thorax")]
    assert hit and hit[0]["priority"] == "P0" and hit[0]["blocking"] and hit[0]["unit"] == "m"


def test_a_palm_turned_out_at_placement_is_an_unmet_orientation_row():
    """The first keypose places a flat palm with the fingers forward within 30 deg (P0): a palm
    turned 40 deg out on the first keypose's frames is a P0 contact item."""
    s = pushup_solver()
    q = solved.solution().keyposes["top"].copy()
    assert not [it for it in run.audit(s, frames_of(s, q)) if it["target"].endswith(":orient")]
    q[s.model.qadr["forearm_pro.L"]] -= np.radians(45.0)
    items = run.audit(s, frames_of(s, q))
    hit = [it for it in items if it["target"] == "contact:palm_center.L@floor:orient"]
    assert hit and hit[0]["priority"] == "P0" and hit[0]["unit"] == "deg"


def _families(solver, modes):
    out = set()
    for q, mode in modes:
        solver._sel = {}
        for r in solver.rows(q, mode):
            out.add((run.row_family(r.name, r.level), r.level))
    return out


def test_every_blocking_row_family_the_solver_builds_has_an_audit_item():
    """Every row family of solve.Solver.rows, on keyposes (placing and anchored) and on
    transition frames, for a plank on the floor, a standing barbell hold and a dumbbell curl:
    a family of a blocking level (P0-P3) must be in run.ROW_AUDIT, the audit item it becomes
    when unmet; a family left out of the audit (P4 style, the weighted objective) must say why
    in run.NOT_BLOCKING and sit below P3. A new row family without an audit fails here."""
    found = set()
    for slug in ("example_pushup", "examples/infeasible/specs/fail_bar_through_knees.json",
                 "examples/infeasible/specs/fail_heavy_curl.json"):
        p = solved.problem(slug) if not slug.endswith(".json") else solved.problem_file(slug)
        s = Solver(p)
        q0 = run.seed(s)
        kp = p.timing.keypose_order()[0]
        targets = [(n, t, t.v, t.hard) for n, t in p.keyposes.get(kp, {}).items()]
        found |= _families(s, [(q0, {"kp": kp, "targets": targets, "prior": q0.copy()})])
        s.fix_anchors(q0)
        found |= _families(s, [(q0, {"kp": kp, "targets": targets, "prior": q0.copy()})])
        rows = [(n, t, t.v, True) for n, t in p.keyposes.get(kp, {}).items() if t.v is not None]
        rows += [(n, Target(n, t.unit, v=t.v, w=0.5), t.v, False) for n, t in p.keyposes.get(kp, {}).items()
                 if t.v is not None]
        found |= _families(s, [(q0, {"targets": rows, "prior": q0.copy(), "prev": q0.copy(), "prev2": q0.copy(),
                                     "bounds": False})])
    blocking = {"P0", "P1", "P2", "P3a", "P3"}
    for fam, level in sorted(found):
        if level in blocking:
            assert fam in run.ROW_AUDIT, (fam, level)
        else:
            assert fam in run.NOT_BLOCKING and run.NOT_BLOCKING[fam], (fam, level)
    for fam in ("balance:com_over_midfoot", "posture", "symmetry", "trajectory:root_speed",
                "trajectory:root_acceleration", "trajectory:root_turn", "trajectory:root_angular_acceleration",
                "collision:floor", "collision:self", "contact:orient", "target:transition"):
        assert fam in {f for f, _ in found}, fam
