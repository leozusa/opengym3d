"""Loads and bodies moved by forces (params.dynamics): the centre of pressure instead of the centre of mass, caps of
their own, a rep that runs on into the next one."""

import copy
from functools import lru_cache

import numpy as np
import pytest

from titere_motion import compile as compile_mod
from titere_motion import paths, resolve, semantic, tempo
from titere_motion.gates import Context, balance, dynamic, fast_effort, geometry
from titere_motion.gates import dynamics as dynamics_gate
from titere_motion.motion import dumps, loads
from titere_motion.physics.dynamics import finite_differences
from titere_motion.solver import problem as pm
from titere_motion.solver import dynamic_spec, trajectory
from titere_motion.solver.solve import Solver

ROOTS = paths.discover(None, env={})
PROFILES = ("male", "female")
EXAMPLES = ("example_push_press", "example_thruster", "example_kettlebell_swing", "example_hang_clean", "example_hang_snatch",
            "example_march")


@lru_cache(maxsize=None)
def compiled(slug, profile="male"):
    return compile_mod.compile_target(slug, profile)


def spec(slug):
    return copy.deepcopy(resolve.resolve_slug(slug, ROOTS))


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("slug", EXAMPLES)
def test_example_compiles_qa_green(slug, profile):
    res = compiled(slug, profile)
    assert res.exit_code == 0 and res.qa["qa_green"], [it["target"] for it in res.infeasible["items"]][:6]
    bal = res.qa["gates"]["balance"]["checks"]
    assert bal["pressure_support"]["status"] == "PASS" and "com_support" not in bal
    assert res.qa["gates"]["dynamics"]["checks"]["residual_force"]["worst"] < 1.0        # N: the forces explain it


@pytest.mark.parametrize("profile", PROFILES)
def test_a_march_is_not_a_row_of_balanced_poses(profile):
    """One foot carries the body while its centre of mass stays well beside it: a slow lift would fail there."""
    mo = compiled("example_march", profile).motion
    ctx = Context(mo)
    out = []
    for i in range(mo.n):
        pts = balance.support_points(ctx, i)
        if len({c.site[-1] for c in mo.active_contacts(i)}) == 1:
            out.append(balance.signed_distance(balance.balance_point(ctx, i), balance.hull(pts[:, :2])))
    assert len(out) > 0.5 * mo.n and min(out) < -0.03


def test_the_legs_throw_the_bar_of_a_push_press():
    """The bar leaves the shoulders at its fastest before the elbows have opened a third of their way."""
    mo = compiled("example_push_press").motion
    z = mo.prop_poses["bar"][0][:, 2]
    kf = mo.keypose_frames()
    a, b = kf["dip"][0], kf["lockout"][0]
    top = a + int(np.argmax(np.diff(z[a:b + 1])))
    elbow = mo.joints["elbow_flex.L"]
    assert np.diff(z).max() * mo.fps > 0.9
    assert elbow[a] - elbow[top] < 0.5 * (elbow[a] - elbow[b])
    x = mo.prop_poses["bar"][0][:, 1]
    assert np.ptp(x) < 0.08                                     # and it goes up by the face, not around it


def test_the_bar_of_a_clean_stays_close_and_the_elbows_turn_under_it():
    mo = compiled("example_hang_clean").motion
    ctx = Context(mo)
    kf = mo.keypose_frames()
    fore = ctx.site_xpos[:, ctx.model.sites["palm_center.L"], 2] - ctx.body_pos("ulna.L")[:, 2]
    assert fore[kf["high"][0]] < 0.0 < fore[kf["catch"][0]]     # elbows over the bar, then under it
    assert np.ptp(mo.prop_poses["bar"][0][:, 1]) < 0.06


def test_the_rep_of_a_swing_runs_on_into_the_next():
    """Speed and acceleration across the seam are those of any other frame: the gates see the frames beside it."""
    res = compiled("example_kettlebell_swing")
    ctx = Context(res.motion)
    dt = 1.0 / res.motion.fps
    v, a = finite_differences(ctx.model.mj, ctx.qpos, dt, np.zeros(3))
    assert np.allclose(v[0], v[-1], atol=1e-9) and np.allclose(a[0], a[-1], atol=1e-7)
    assert np.abs(a[0]).max() > 1.0                              # the bell is being turned round there
    f = dynamics_gate.inverse(ctx)["required"][:, 2]
    assert abs(f[0] - f[-1]) < 1e-6 and f[0] > 1.1 * dynamic.weight(ctx)


def test_a_heavier_bell_in_the_same_frames_takes_the_pressure_off_the_feet():
    """A swing whose centre of pressure leaves the foot is red, whatever its poses look like."""
    mo = loads(dumps(compiled("example_kettlebell_swing").motion))
    assert balance.run(Context(mo))["checks"]["pressure_support"]["status"] == "PASS"
    mo.props["kb"]["mass_kg"] = 60.0
    c = balance.run(Context(mo))["checks"]["pressure_support"]
    assert c["status"] == "FAIL" and c["infeasible"]["priority"] == "P2" and c["worst"] < 0.0


def test_a_leg_that_swings_out_between_keyposes_is_seen():
    mo = loads(dumps(compiled("example_march").motion))
    assert geometry.run(Context(mo))["checks"]["leg_out.L"]["status"] == "PASS"
    k = mo.keypose_frames()["left_up"][0] - 5
    bump = 30.0 * np.exp(-0.5 * ((np.arange(mo.n) - k) / 1.5) ** 2)
    mo.joints["hip_add.L"] = mo.joints["hip_add.L"] - bump
    assert geometry.run(Context(mo))["checks"]["leg_out.L"]["status"] == "FAIL"


def test_a_motion_that_trembles_is_red():
    mo = loads(dumps(compiled("example_march").motion))
    c = geometry.run(Context(mo))["checks"]["shake"]
    assert c["status"] == "PASS" and c["worst"] < 0.02
    for k, name in enumerate([j for j in mo.joints if j.startswith(("gh_", "elbow", "forearm", "wrist"))]):
        mo.joints[name] = mo.joints[name] + 3.0 * np.sin(2.0 * np.pi * np.arange(mo.n) * 12 / (mo.n - 1) + k)
    assert geometry.run(Context(mo))["checks"]["shake"]["status"] == "FAIL"


def test_only_a_motion_that_says_so_gets_the_fast_caps():
    mo = loads(dumps(compiled("example_march").motion))
    assert dynamic.cap(mo, "joint_speed_max_deg_s") == 1100.0
    mo.dynamics = None
    assert dynamic.cap(mo, "joint_speed_max_deg_s") == 600.0
    checks = balance.run(Context(mo))["checks"]
    assert checks["com_support"]["status"] == "FAIL" and "pressure_support" not in checks


def test_a_fast_joint_has_less_torque_left():
    s = fast_effort.at_speed([-500.0, 0.0, 300.0, 600.0, 1200.0, 2000.0], 1200.0, 0.5)
    assert np.allclose(s, [1.0, 1.0, 0.5, 0.25, 0.0, 0.0])


@pytest.mark.parametrize("change, words", [
    ({"dynamics": {"hight": {"v": 0.2, "unit": "m"}}}, "unknown field"),
    ({"dynamics": {"jump_height": {"v": 0.2, "unit": "m"}}}, "no phase is marked flight"),
    ({"dynamics": {"heel_off": {"v": 1.4, "unit": "ratio"}}}, "0 to 1"),
    ({"dynamics": True, "posture": "standing"}, "posture stance"),
])
def test_dynamics_that_cannot_be_solved_are_refused(change, words):
    res = spec("example_march")
    res.doc["params"].update(change)
    assert any(words in e for e in semantic.check(res.doc, res.families).errors)
    with pytest.raises(pm.ProblemError, match=words):
        pm.build(res, "male")


def test_a_midfoot_balance_is_for_balanced_poses():
    res = spec("example_march")
    res.doc["balance"] = {"com_over": "midfoot", "tol_H": 0.03}
    with pytest.raises(pm.ProblemError, match="centre of pressure is judged"):
        pm.build(res, "male")


def test_the_didactic_tempo_is_not_asked_of_a_fast_motion():
    assert tempo.tempo_problems(spec("example_march").doc) == []


def solved_trajectory(slug):
    """The trajectory's system at the frames of a compiled example."""
    res = spec(slug)
    p = pm.build(res, "male")
    s = Solver(p)
    ctx = Context(compiled(slug).motion)
    kf = compiled(slug).motion.keypose_frames()
    Q = {kp: ctx.qpos[f[0]].copy() for kp, f in kf.items()}
    from titere_motion.solver import run
    for kp in p.timing.keypose_order():
        s.set_active(run.keypose_active(p, kp))
        s.fix_anchors(Q[kp], kp)
    t = trajectory.Trajectory(s, Q)
    t.force = 100.0
    return t, ctx


def test_the_solver_sees_the_forces_the_gate_judges():
    """Root wrench and joint torques of the trajectory are the dynamics gate's, and the derivatives of the wrench its own."""
    t, ctx = solved_trajectory("example_push_press")
    q = ctx.qpos[:-1].copy()
    W, J = t.wrenches(q)
    res = dynamics_gate.inverse(ctx)
    assert np.allclose(W[:, :3], res["required"][:-1, :3], atol=1e-6)
    for i in (0, 20, 27, 45):
        v, a, acc, _, _ = t.moves[i]
        t.s.set_active(t.active[i])
        assert np.allclose(t.effort.q.active(q[i], (v, a, acc)), res["active"][i], atol=1e-6)
    dq = np.random.default_rng(0).normal(size=(t.m, t.nv)) * 1e-6
    moved = np.array([t.s.kin.integrate(q[i], dq[i]) for i in range(t.m)])
    want = t.wrenches(moved, grad=False)[0] - W
    got = np.array([sum(J[i, :, k] @ dq[(i + k - 1) % t.m] for k in range(3)) for i in range(t.m)])
    assert np.linalg.norm(want - got) < 0.01 * np.linalg.norm(want)


def test_the_banded_solve_is_the_solve_of_the_looped_system():
    t, _ = solved_trajectory("example_march")
    rng = np.random.default_rng(1)
    m, nv = t.m, t.nv
    H = np.zeros((m, 3, nv, nv))
    full = np.zeros((m * nv, m * nv))
    for i in range(m):
        A = rng.normal(size=(4, 3, nv))
        t.add3(H, np.zeros((m, nv)), i, A, np.zeros(4))
        H[i, 0] += np.eye(nv)
        row = np.zeros((4, m * nv))
        for k in range(3):
            j = (i + k - 1) % m
            row[:, j * nv:(j + 1) * nv] = A[:, k]
        full += row.T @ row
    full += np.eye(m * nv)
    b = rng.normal(size=(m, nv))
    assert np.allclose(t.banded(H, b).ravel(), np.linalg.solve(full, b.ravel()), atol=1e-8)


def test_what_has_no_forces_here_is_refused():
    res = spec("example_march")
    res.doc["props"] = {"band": {"kind": "band"}}
    res.doc["contacts"].append({"site": "palm_center.L", "on": "floor", "lock": "full", "phase": "all"})
    words = "; ".join(dynamic_spec.problems(res.doc))
    assert "props.band" in words and "only the feet" in words
    res.doc["props"] = {"odd": {"kind": "a_kind_added_later"}}
    assert any("props.odd" in e for e in dynamic_spec.problems(res.doc))
    res = spec("example_push_press")
    res.doc["contacts"][1]["phase"] = ["rack", "dip"]
    assert any("held or borne through the whole rep" in e for e in dynamic_spec.problems(res.doc))
    for slug in EXAMPLES:
        assert dynamic_spec.problems(spec(slug).doc) == []


@pytest.mark.parametrize("joint,to,name", [("thoracic_flex", -15.0, "posture.thoracic_flex"), ("lumbar_flex", 22.0, "posture.lumbar_flex")])
def test_a_back_bent_where_the_spec_does_not_say_so_is_red(joint, to, name):
    mo = loads(dumps(compiled("example_march").motion))
    c = geometry.run(Context(mo))["checks"]
    assert c[name]["status"] == c["posture.pelvis"]["status"] == "PASS"
    mo.joints[joint] = np.full(mo.n, to)
    assert geometry.run(Context(mo))["checks"][name]["status"] == "FAIL"
    for t in mo.targets.values():                                # said by the spec, it is the exercise
        t[joint] = {"v": to, "unit": "deg", "w": 0.5}
    assert geometry.run(Context(mo))["checks"][name]["status"] == "PASS"


def test_a_pelvis_tucked_under_the_trunk_is_red():
    mo = loads(dumps(compiled("example_march").motion))
    mo.joints["lumbar_flex"], mo.joints["thoracic_flex"] = np.full(mo.n, 12.0), np.full(mo.n, 12.0)
    assert geometry.run(Context(mo))["checks"]["posture.pelvis"]["status"] == "FAIL"


def test_a_swing_whose_hips_do_not_move_is_red():
    """The targets gate judges a fast motion as any other: a joint that misses what it is asked by far."""
    from titere_motion.gates import targets
    mo = loads(dumps(compiled("example_kettlebell_swing").motion))
    for s in "LR":
        mo.joints[f"hip_flex.{s}"] = 1.0 + 0.03 * np.asarray(mo.joints[f"hip_flex.{s}"])
    checks = targets.run(Context(mo))["checks"]
    assert checks["travel.hip_flex"]["status"] == checks["back.hip_flex"]["status"] == "FAIL"
