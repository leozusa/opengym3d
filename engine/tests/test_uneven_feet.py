"""A barbell on uneven feet (a split stance, a lunge), free or on its rails: level, square, and where the body is."""

import copy
from functools import lru_cache

import numpy as np
import pytest

from titere_motion import paths, resolve
from titere_motion.model import equipment
from titere_motion.solver import poses
from titere_motion.solver import problem as pm
from titere_motion.solver.solve import Solver

ROOTS = paths.discover(None, env={})
PROFILES = ("male", "female")


def q(v, unit):
    return {"v": v, "unit": unit}


def split_doc(rail=None, on_back=True, grip="pronated"):
    """A split stance under a barbell: on the back, or hanging from the hands."""
    doc = copy.deepcopy(resolve.resolve_slug("example_split_squat", ROOTS).doc)
    doc["props"] = {"bar": {"kind": "barbell", "mass": q(25, "kg")}}
    if rail is not None:
        doc["props"]["bar"]["rail"] = {"forward": q(rail, "m")}
    doc["params"]["grip"] = {"type": grip, "half_width": q(1.8 if on_back else 1.3, "shoulder_half")}
    doc["contacts"].append({"site": ["palm_center.L", "palm_center.R"], "on": "prop.bar.shaft", "lock": "full", "phase": "all"})
    if on_back:
        doc["contacts"].append({"site": "upper_back", "on": "prop.bar.shaft", "lock": "full", "phase": "all"})
    return doc


def hinge_doc(grip):
    """A hip hinge with one foot half a step behind the other, the bar hanging from the hands."""
    doc = split_doc(on_back=False, grip=grip)
    doc["params"]["grip"]["half_width"] = q(1.3, "shoulder_half")
    doc["props"]["bar"]["mass"] = {"v": 40, "unit": "kg", "by_profile": {"male": 40, "female": 22}}
    at = {c["site"]: c["at"] for c in doc["contacts"] if "at" in c}
    at["sole.L"]["forward"], at["forefoot.R"]["forward"] = q(0.03, "H"), q(-0.08, "H")
    doc["keyposes"] = {
        "top": {"targets": {"knee_flex.L": {"v": 12, "w": 0.6}, "knee_flex.R": {"v": 15, "w": 0.5},
                            "trunk_incl": {"v": 5, "w": 0.6}, "elbow_flex": {"max": 15}}},
        "bottom": {"targets": {"knee_flex.L": {"v": 28, "w": 0.8}, "knee_flex.R": {"v": 40, "w": 0.7},
                               "trunk_incl": {"v": 45, "w": 0.7}, "lumbar_flex": {"v": 5, "w": 0.6},
                               "elbow_flex": {"max": 15}}}}
    return doc


def build(doc, profile="male"):
    return pm.build(resolve.resolve_doc(doc, ROOTS), profile)


def rows(solver, kp=None, **mode):
    solver.set_active([c.key for c in solver.p.contacts])
    solver._sel = {}
    q0 = np.array(solver.model.mj.qpos0, float)
    return solver.rows(q0, {"kp": kp, "targets": [], "prior": q0, "prior_weight": 1.0, **mode})


# ---- point 8: a rail and hands on a fixed bar in the balance of a posture with a start


def test_the_pressure_point_counts_what_the_rail_pushes(monkeypatch):
    s = Solver(build(split_doc(rail=0.0)))
    frames = [np.array(s.model.mj.qpos0, float) for _ in range(s.p.timing.n)]
    held = poses.pressure_points(s, frames)
    monkeypatch.setattr(type(s), "guide", lambda self: None)
    free = poses.pressure_points(s, frames)
    monkeypatch.undo()
    s.set_active([c.key for c in s.p.contacts])
    b = s.kin.batch(frames[0], perturb=False)
    reach = s.support_points(b)[:, 1].mean()
    most = equipment.threshold("guide_reaction_max_fraction") * s.grip_frame(b)[0][0, 2]
    assert abs(reach - free[0, 1]) > 0.01                       # the body does not stand over its feet here
    assert np.allclose(held[:, 0], free[:, 0])
    assert np.allclose(held[:, 1], free[:, 1] + np.clip(reach - free[:, 1], -most, most), atol=1e-6)


def test_hands_on_a_fixed_bar_are_part_of_the_support_of_a_body_on_its_feet():
    """As the balance gate counts them: the polygon the solver keeps the centre of mass in reaches the hands."""
    doc = split_doc()
    doc["props"] = {"rig": {"kind": "fixed_bar", "height": q(1.2, "m")}}
    doc["contacts"] = doc["contacts"][:2] + [
        {"site": ["palm_center.L", "palm_center.R"], "on": "prop.rig.bar", "lock": "full", "phase": "all"}]
    s = Solver(build(doc))
    s.set_active([c.key for c in s.p.contacts])
    s._sel, s._mode_com, s._mode_kp = {}, None, None
    q0 = np.array(s.model.mj.qpos0, float)
    for side in "LR":
        q0[s.model.qadr[f"gh_plane_of_elevation.{side}"]] = np.radians(90.0)
        q0[s.model.qadr[f"gh_elevation.{side}"]] = np.radians(80.0)
    b = s.kin.batch(q0)
    feet = np.concatenate([[b.points(bd, lc)[0] for bd, lc in s.model.patch(c.site)] for c in s.supports])[:, :2]
    hands = np.concatenate(s.hold_points(b))[:, :2]
    ahead = np.tile([0.0, 0.5 * (feet[:, 1].min() + hands[:, 1].min())], (b.size, 1))
    assert hands[:, 1].min() < feet[:, 1].min() - 0.1
    need = s._support_rows(b, ahead, 0.0, ahead)[0].r
    assert need.max() < 0.0, "between the toes and the hands is inside"


# ---- point 2: the bar level, square and centred


@lru_cache(maxsize=None)
def compiled(slug, profile):
    from titere_motion import compile as compile_mod
    return compile_mod.compile_target(slug, profile)


def bar_angles(motion):
    """(tilt, turn) in deg of the bar on every frame."""
    from titere_motion.gates import Context
    ctx = Context(motion)
    ax = ctx.xmat[:, ctx.model.props["bar"].body].reshape(-1, 3, 3)[:, :, 0]
    return np.degrees(np.arcsin(np.abs(ax[:, 2]))), np.degrees(np.arcsin(np.abs(ax[:, 1])))


def test_uneven_feet_give_the_bar_rows_of_its_own():
    free = {r.name: r for r in rows(Solver(build(split_doc())), kp="top")}
    assert free["bar:level"].level == "P3" and free["symmetry:arms"].level == "P3a"
    rail = {r.name: r for r in rows(Solver(build(split_doc(rail=0.0))), kp="top")}
    assert rail["contact:guide@prop.bar:level"].level == rail["contact:guide@prop.bar:side"].level == "P0"
    assert "bar:level" not in rail
    even = pm.build(resolve.resolve_slug("example_guided_squat", ROOTS), "male")
    assert not even.mirrored_arms and not any("level" in r.name or "arms" in r.name for r in rows(Solver(even), kp="top"))


def test_the_middle_of_the_bar_is_on_the_back_and_not_on_the_world_midline():
    """Over one foot the body stands beside the midline: a bar held there leaned the trunk 10 deg."""
    names = {r.name for r in rows(Solver(build(split_doc())), kp="top")}
    assert "contact:upper_back@prop.bar.shaft:centred" in names and "contact:grip@prop.bar:centre" not in names
    band = pm.build(resolve.resolve_slug("example_band_curl", ROOTS), "male")
    assert not any(r.name.endswith(":centre") for r in rows(Solver(band), kp="down"))         # two strands, no middle
    deadlift = pm.build(resolve.resolve_slug("example_deadlift", ROOTS), "male")
    assert any(r.name.endswith(":centre") for r in rows(Solver(deadlift), kp="floor"))


def test_a_target_that_turns_the_trunk_turns_the_bar():
    from titere_motion.solver.equipment_rows import turned_on_purpose
    doc = split_doc()
    doc["keyposes"]["bottom"]["targets"]["thoracic_axial_rot"] = {"v": 20, "w": 0.8}
    p = build(doc)
    assert turned_on_purpose(p.keyposes) and not turned_on_purpose(build(split_doc()).keyposes)
    r = {r.name: r for r in rows(Solver(p), kp="top")}["bar:level"]
    assert len(r.r) == 2                                       # level only: 4 with its turn


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("slug", ["example_barbell_reverse_lunge", "example_guided_split_squat"])
def test_a_bar_stays_level_and_square_over_uneven_feet(slug, profile):
    from titere_motion.gates import Context
    res = compiled(slug, profile)
    assert res.exit_code == 0, [it["target"] for it in res.infeasible["items"]][:6]
    tilt, turn = bar_angles(res.motion)
    assert tilt.max() < 0.6 and turn.max() < 0.6
    ctx = Context(res.motion)
    p = ctx.model.props["bar"]
    # the bar in the middle of the back, the arms alike
    R = ctx.body_R("thorax", 0)
    assert abs((ctx.xpos[0, p.body] - ctx.body_pos("thorax")[0]) @ R[:, 0]) < 0.003
    for dof in ("elbow_flex", "gh_elevation", "gh_axial_rot"):
        assert np.max(np.abs(np.asarray(res.motion.joints[f"{dof}.L"]) - res.motion.joints[f"{dof}.R"])) < 1.0
    if "guide" in p.data:
        for i in range(ctx.motion.n):
            ends, side = equipment.off_the_rail(p.data, ctx.xpos[i, p.body], ctx.xmat[i, p.body].reshape(3, 3)[:, 0])
            assert ends < 0.002 and side < 0.002


def test_the_gates_see_a_bar_turned_or_tipped_about_its_middle():
    from titere_motion.gates import Context, balance, contact
    from titere_motion.motion import compose
    mo = compiled("example_guided_split_squat", "male").motion

    def about(axis, deg):
        turned = copy.deepcopy(mo)
        pos, quat = turned.prop_poses["bar"]
        q0 = compose.axis_angle_quat(axis, deg)
        turned.prop_poses["bar"] = (pos, np.array([compose.quat_mul(q0, x) for x in quat]))
        return Context(turned)

    for ctx, check in ((about((0.0, 0.0, 1.0), 5.0), "bar_turn.bar"), (about((0.0, 1.0, 0.0), 1.7), None)):
        g = contact.run(ctx)["checks"]["guide.bar"]
        assert g["status"] == "FAIL" and g["detail"]["middle_max_m"] < 0.005 < g["detail"]["ends_max_m"]
        if check:
            assert balance.run(ctx)["checks"][check]["status"] == "FAIL"
    assert contact.run(Context(mo))["checks"]["guide.bar"]["status"] == "PASS"
    assert balance.run(Context(mo))["checks"]["bar_turn.bar"]["status"] == "PASS"


# ---- point 7: a mixed grip over uneven feet


def test_a_mixed_grip_over_uneven_feet_is_the_ordinary_lift_with_one_arm_turned():
    from titere_motion.solver import mixed_grip
    p = build(split_doc(on_back=False, grip="mixed"))
    assert p.mirrored_arms and mixed_grip.applies(p)
    doc = split_doc(on_back=False, grip="mixed")
    doc["keyposes"]["bottom"]["targets"]["elbow_flex.L"] = {"v": 40, "w": 0.5}
    with pytest.raises(pm.ProblemError, match="nothing asked of one arm alone"):
        build(doc)


@pytest.mark.parametrize("profile", PROFILES)
def test_a_bar_hanging_from_the_hands_stays_in_front_of_the_legs_as_the_trunk_leans(profile):
    """The bottom started with the arms along the leaning trunk, the bar inside the thighs, and came out behind."""
    from titere_motion.solver import run
    s = Solver(build(hinge_doc("pronated"), profile))
    pose = run.solve_keyposes(s)["bottom"]
    s.set_active([c.key for c in s.p.contacts])
    b = s.kin.batch(pose, perturb=False)
    bar, knee = s.grip_frame(b)[0][0], b.xpos[0, s.model.segments["tibia.L"]]
    hip = b.xpos[0, s.model.segments["femur.L"]]
    at_bar = knee[1] + (hip[1] - knee[1]) * np.clip((bar[2] - knee[2]) / (hip[2] - knee[2]), 0.0, 1.0)
    assert bar[1] < at_bar - 0.03                              # forward is -y


@pytest.mark.parametrize("profile", PROFILES)
def test_a_staggered_hinge_with_a_mixed_grip_compiles(profile):
    from titere_motion import compile as compile_mod
    res = compile_mod.compile_resolved(resolve.resolve_doc(hinge_doc("mixed"), ROOTS), profile)
    assert res.exit_code == 0, [it["target"] for it in res.infeasible["items"]][:6]
    tilt, turn = bar_angles(res.motion)
    assert tilt.max() < 0.6 and turn.max() < 0.6
    pro = {s: np.mean(res.motion.joints[f"forearm_pro.{s}"]) for s in "LR"}
    assert min(pro.values()) < 0.0 < 40.0 < max(pro.values())           # one palm each way
