"""Postures with a start of their own (solver/poses.py, postures@4) and the supports they need: contacts
placed one by one, a foot that leaves the floor and lands elsewhere, one foot, the ball of the foot, a
box, knees, forearms, the front and the side of the body, the free trunk on the floor, static holds. Each
capability is proven by a public example compiled qa_green for both profiles, with its form checked on
the frames."""

import copy
import json
from functools import lru_cache

import numpy as np
import pytest

from conftest import EXAMPLES
from titere_motion import compile as compile_mod
from titere_motion import paths, resolve, semantic, skeleton, tables
from titere_motion.gates import Context
from titere_motion.model import build_model
from titere_motion.solver import poses
from titere_motion.solver import problem as pm

PROFILES = ("male", "female")
ROOTS = paths.discover(None, env={})


@lru_cache(maxsize=None)
def compiled(slug, profile):
    return compile_mod.compile_target(slug, profile)


def spec(slug):
    return json.loads((EXAMPLES / "specs" / f"{slug}.json").read_text())


def build(slug, profile="male", edit=None):
    doc = copy.deepcopy(resolve.resolve_slug(slug, ROOTS).doc)
    if edit:
        edit(doc)
    return pm.build(resolve.resolve_doc(doc, ROOTS), profile)


def at(res, kp):
    """(context, first frame) of a keypose."""
    ctx = Context(res.motion)
    return ctx, res.motion.keypose_frames()[kp][0]


def assert_green(slug, profile):
    res = compiled(slug, profile)
    assert res.exit_code == 0 and res.qa["qa_green"], [it["target"] for it in res.infeasible["items"]][:6]
    for gate in ("contact", "geometry", "balance", "dynamics"):
        assert res.qa["gates"][gate]["status"] != "FAIL", gate
    return res


def turned(ctx, body):
    """(n, 3, 3) rotation of a body on every frame."""
    return np.stack([ctx.body_R(body, i) for i in range(ctx.motion.n)])


def meas(ctx, name, i):
    return float(ctx.measures()[name][i])


# ------------------------------------------------------------------ 1. asymmetric and on one foot


@pytest.mark.parametrize("profile", PROFILES)
def test_a_split_squat_lowers_the_back_knee_between_feet_that_stay_where_the_spec_puts_them(profile):
    res = assert_green("example_split_squat", profile)
    assert not res.motion.symmetric
    ctx, i = at(res, "bottom")
    H = ctx.H
    for site, fwd in (("sole.L", 0.22), ("forefoot.R", -0.22)):
        y = ctx.site(site)[:, 1]
        assert np.allclose(y, -fwd * H, atol=0.006), site
    assert 85 < meas(ctx, "knee_flex.L", i) < 105 and 80 < meas(ctx, "knee_flex.R", i) < 105
    assert abs(meas(ctx, "trunk_incl", i)) < 15
    # the pelvis level and facing forward, the back knee near the floor
    ml = ctx.body_R("pelvis", i)[:, 0]
    assert np.degrees(np.arccos(ml[0])) < 8
    assert 0.02 * H < ctx.body_pos("tibia.R")[i, 2] < 0.10 * H


@pytest.mark.parametrize("profile", PROFILES)
def test_a_reverse_lunge_steps_back_on_one_foot_and_returns(profile):
    res = assert_green("example_reverse_lunge", profile)
    mo = res.motion
    ctx = Context(mo)
    back = [c for c in mo.contacts if c.site in ("sole.R", "forefoot.R")]
    air = [i for i in range(mo.n) if not any(c.active(i) for c in back)]
    assert len(air) > 0.3 * mo.n                                    # the foot flies both ways
    # clear of the floor in mid-swing, and the trunk upright seen from the front all along
    heights = np.array([min(p[2] for p in ctx.patch_points("sole.R", i)) for i in air])
    assert heights.max() > 0.03
    R = ctx.xmat[:, ctx.model.segments["thorax"]].reshape(-1, 3, 3)
    assert np.degrees(np.abs(np.arctan2(R[:, 0, 2], R[:, 2, 2]))).max() < 10
    # and nearly upright from the side too, standing on one foot included (the spec asked 32 deg of it once)
    assert np.asarray(ctx.measures()["trunk_incl"]).max() < 20
    assert np.allclose(mo.root_pos[0], mo.root_pos[-1], atol=0.005)


@pytest.mark.parametrize("profile", PROFILES)
def test_a_single_leg_deadlift_balances_on_one_foot_with_the_free_leg_in_line_with_the_trunk(profile):
    res = assert_green("example_single_leg_deadlift", profile)
    assert {c.site for c in res.motion.contacts} == {"sole.L"}
    ctx, i = at(res, "bottom")
    assert meas(ctx, "trunk_incl", i) > 55
    thigh = ctx.body_pos("tibia.R")[i] - ctx.body_pos("femur.R")[i]
    trunk = ctx.body_pos("pelvis")[i] - ctx.body_pos("head")[i]
    cos = thigh @ trunk / np.linalg.norm(thigh) / np.linalg.norm(trunk)
    assert np.degrees(np.arccos(cos)) < 25
    # the arms swing forward, not out to the sides, on the way
    m = ctx.measures()
    for s in "LR":
        pl = m[f"shoulder_plane.{s}"]
        assert np.nanmin(pl) > 45, s


def test_contacts_place_themselves_and_one_site_may_have_several_places():
    p = build("example_reverse_lunge")
    H = p.model.profile.stature_m
    hip = 2 * abs(p.model.anth.landmarks["hjc"][0])
    assert p.placement["forefoot.R"]["y"] == pytest.approx(0.36 * H)
    assert p.placement["sole.L"] == {"x": pytest.approx(0.25 * hip), "y": 0.0}

    def twice(d):
        d["contacts"][2]["site"] = "sole.R"
    q = build("example_reverse_lunge", edit=twice)
    second = [c for c in q.contacts if c.site == "sole.R"][1]
    assert second.index == 2 and second.anchor == "sole.R#2" and second.key.endswith("#2")
    assert q.placement["sole.R#2"]["y"] == pytest.approx(0.36 * H) and q.placement["sole.R"]["y"] == 0.0

    def clash(d):
        twice(d)
        d["contacts"][2]["phase"] = "all"
    with pytest.raises(pm.ProblemError, match="two contacts on one site"):
        build("example_reverse_lunge", edit=clash)


def test_a_keypose_next_to_a_step_is_balanced_over_the_foot_that_stays():
    p = build("example_reverse_lunge")
    assert p.transition_supports("stand") == [frozenset({"sole.L@floor"})]
    assert p.transition_supports("reach") == [frozenset({"sole.L@floor"})]
    assert p.transition_supports("bottom") == []
    assert poses.swings(p) == {("stand", "reach"): [("foot", "R")], ("reach", "stand"): [("foot", "R")]}


def test_a_swing_arches_and_goes_up_before_it_goes_over_an_edge():
    flat = [poses.swing_point([0, 0, 0], [0, 1, 0], h, 0.05) for h in (0.0, 0.5, 1.0)]
    assert np.allclose(flat, [[0, 0, 0], [0, 0.5, 0.05], [0, 1, 0]])
    up = poses.swing_point([0, 0, 0], [0, 1, 0.4], 0.5, 0.0)
    down = poses.swing_point([0, 1, 0.4], [0, 0, 0], 0.5, 0.0)
    assert up[2] > 0.3 and up[1] < 0.4 and down[2] > 0.3 and down[1] < 0.4


def test_step_height_is_applied_to_a_swing_and_reported_without_one():
    h = {"v": 0.08, "unit": "H"}
    p = build("example_reverse_lunge", edit=lambda d: d["params"].update(step_height=h))
    assert p.step_height_m == pytest.approx(0.08 * p.model.profile.stature_m) and not p.unused_params
    assert build("example_split_squat", edit=lambda d: d["params"].update(step_height=h)).unused_params == ["step_height"]


def test_a_spec_is_asymmetric_when_the_sides_differ_in_time_place_or_the_spine_turns():
    assert build("example_glute_bridge").symmetric

    def when(d):
        d["contacts"][0] = {"site": "sole.L", "on": "floor", "lock": "full", "phase": "all"}
        d["contacts"].append({"site": "sole.R", "on": "floor", "lock": "full", "phase": ["bottom"]})

    def where(d):
        when(d)
        d["contacts"][-1].update(phase="all", at={"forward": {"v": 0.1, "unit": "H"}})

    def turn(d):
        d["keyposes"]["top"]["targets"]["lumbar_axial_rot"] = 8
    for edit in (when, where, turn):
        assert not build("example_glute_bridge", edit=edit).symmetric, edit.__name__


def test_a_target_wins_over_the_band_of_a_posture_with_a_start_only():
    def hard(name):
        return {name: pm.Target(name, "deg", v=30.0)}
    p = build("example_split_squat")
    assert "lumbar_flex" in p.posture_bands(hard("knee_flex.L"))
    assert "lumbar_flex" not in p.posture_bands(hard("lumbar_flex"))
    old = build("example_deadlift")
    assert "lumbar_flex" in old.posture_bands(hard("lumbar_flex"))


def test_the_units_of_a_contact_place_are_checked():
    doc = resolve.resolve_slug("example_split_squat", ROOTS).doc
    bad = copy.deepcopy(doc)
    bad["contacts"][0]["at"] = {"forward": {"v": 5, "unit": "deg"}, "turn_out": {"v": 5, "unit": "H"}}
    errors = semantic.check(bad).errors
    assert any("at.forward" in e for e in errors) and any("at.turn_out" in e for e in errors)
    assert semantic.check(doc).errors == []


def test_a_limb_in_the_air_leaves_the_floor_in_three_frames_and_keeps_off_it():
    p = build("example_reverse_lunge")
    sp = next(s for s in p.timing.spans if s.name == "to" and s.source == "stand")
    room = [poses.clearance(p, frame=i).get(("foot", "R"), 0.0) for i in range(sp.start, sp.end + 1)]
    assert np.allclose(room[:4], [0.004, 0.008, 0.012, 0.012]) and np.allclose(room[-3:], [0.008, 0.004, 0.0])
    assert ("foot", "L") not in poses.clearance(p, frame=sp.start)
    assert ("knee", "R") in poses.clearance(p, "stand")
    # a foot no contact ever puts down keeps the same height on every pose
    q = build("example_single_leg_deadlift")
    assert poses.clearance(q, "top")[("foot", "R")] == poses.clearance(q, frame=20)[("foot", "R")] == 0.012
    # and the straight line between two places starts steeply
    low = poses.swing_point([0, 0, 0], [0, 0.6, 0], 0.02, 0.07)
    assert low[2] > 0.015 and low[1] < 0.013


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("slug", ["example_reverse_lunge", "example_single_leg_deadlift", "example_step_up",
                                  "example_bird_dog"])
def test_free_feet_hands_and_knees_never_touch_the_floor(slug, profile):
    free = {k: c for k, c in assert_green(slug, profile).qa["gates"]["contact"]["checks"].items()
            if k.startswith("free.")}
    assert free and all(c["status"] == "PASS" for c in free.values())
    assert min(c["worst"] for c in free.values()) > -0.002


# ------------------------------------------------------------------ 2. heels raised


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("slug", ("example_calf_raise", "example_calf_raise_step"))
def test_a_calf_raise_turns_the_foot_about_its_ball_with_the_knees_and_hips_straight(slug, profile):
    res = assert_green(slug, profile)
    assert res.motion.symmetric
    ctx, top = at(res, "top")
    bottom = res.motion.keypose_frames()["bottom"][0]
    heel = ctx.site("heel.L")[:, 2]
    assert heel[top] - heel[bottom] > 0.05
    fore = ctx.patch_points("forefoot.L", top)[:, 2] - ctx.support_surface_z()[top]
    assert np.abs(fore).max() < 0.005                                # the ball and the toes flat
    m = ctx.measures()
    assert m["knee_flex.L"].max() < 9 and np.abs(m["hip_flex.L"]).max() < 10
    step = ctx.support_surface_z()[bottom]
    if slug.endswith("_step"):
        assert step == pytest.approx(0.15) and heel[bottom] < step - 0.01      # the heel drops below the step
    else:
        assert heel[bottom] == pytest.approx(0.0, abs=0.003)


# ------------------------------------------------------------------ 3. a box, and benches placed anywhere


def test_a_box_is_a_solid_static_support_that_stands_where_the_spec_says():
    m = build_model("male", {"b": {"kind": "box", "height_m": 0.3, "width_m": 0.6, "length_m": 0.4}})
    p = m.props["b"]
    assert not p.movable and set(p.data["pads"]) == {"top"} and p.data["pads"]["top"]["thickness_m"] == 0.3
    with pytest.raises(ValueError, match="height must be positive"):
        build_model("male", {"b": {"kind": "box", "height_m": 0.0}})
    pos, quat = pm.static_pose("b", {"forward": {"v": 0.4, "unit": "m"}, "lateral": {"v": -0.1, "unit": "m"},
                                     "turn": {"v": 90, "unit": "deg"}}, 0.3)
    assert np.allclose(pos, [-0.1, -0.4, 0.3]) and np.allclose(quat, [np.sqrt(0.5), 0, 0, np.sqrt(0.5)])

    def extra(d):
        d["props"]["box"]["colour"] = "red"
    with pytest.raises(pm.ProblemError, match="colour"):
        build("example_step_up", edit=extra)


@pytest.mark.parametrize("profile", PROFILES)
def test_a_step_up_lifts_the_other_foot_over_the_edge_onto_the_box(profile):
    from titere_motion import scene
    res = assert_green("example_step_up", profile)
    ctx, top = at(res, "top")
    assert ctx.site("sole.R")[top, 2] == pytest.approx(0.3, abs=0.005)
    assert ctx.site("forefoot.R")[0, 2] == pytest.approx(0.0, abs=0.005)
    assert meas(ctx, "knee_flex.L", top) < 10
    # the scene bundle carries the box, where the motion has it, on every frame
    s = scene.export_scene(res.motion)
    k = next(i for i, g in enumerate(s["geoms"]) if g["segment"] == "prop.box")
    assert s["geoms"][k]["kind"] == "box" and s["geoms"][k]["size"] == [0.3, 0.2, 0.15]
    assert all(np.allclose(f[k], [0.0, -0.4, 0.15]) for f in s["frames"]["pos"])


@pytest.mark.parametrize("profile", PROFILES)
def test_a_split_squat_with_the_back_foot_on_a_box_carries_its_dumbbells_at_the_sides(profile):
    res = assert_green("example_rear_foot_elevated_split_squat", profile)
    ctx, i = at(res, "bottom")
    assert ctx.site("instep.R")[i, 2] == pytest.approx(0.4, abs=0.01)
    # deep on the front leg, the back knee well below the front one
    assert 80 < meas(ctx, "knee_flex.L", i) < 105
    assert ctx.body_pos("tibia.R")[i, 2] < ctx.body_pos("tibia.L")[i, 2] - 0.05 * ctx.H
    for s, sg in (("l", 1), ("r", -1)):
        db = res.motion.prop_poses[f"db_{s}"][0]
        assert (sg * (db[:, 0] - ctx.body_pos("pelvis")[:, 0])).min() > 0.12


@pytest.mark.parametrize("profile", PROFILES)
def test_a_box_squat_touches_the_box_at_the_bottom_only(profile):
    res = assert_green("example_box_squat", profile)
    seat = next(c for c in res.motion.contacts if c.site == "ischia")
    ctx, i = at(res, "bottom")
    assert seat.active(i) and not seat.active(0) and not seat.active(i - 1)
    h = ctx.site("ischia")[:, 2] - 0.48
    assert abs(h[i]) < 0.005 and h.min() > -0.01
    assert 85 < meas(ctx, "knee_flex.L", i) < 115


@pytest.mark.parametrize("profile", PROFILES)
def test_hands_on_a_bench_across_the_body_in_front_and_behind(profile):
    res = assert_green("example_incline_pushup", profile)
    ctx, i = at(res, "bottom")
    top = res.motion.keypose_frames()["top"][0]
    assert 10 < meas(ctx, "body_incl", top) < 50 and meas(ctx, "elbow_flex.L", i) > 85
    assert np.abs(ctx.measures()["hip_flex.L"]).max() < 12
    res = assert_green("example_bench_dip", profile)
    ctx, i = at(res, "bottom")
    pelvis = ctx.body_pos("pelvis")
    assert pelvis[0, 2] - pelvis[i, 2] > 0.07 * ctx.H and np.all(pelvis[:, 1] < ctx.site("palm_center.L")[:, 1])
    assert meas(ctx, "elbow_flex.L", i) > 75
    m = ctx.measures()
    assert m["scap_elev.L"].max() < 10 and m["wrist_ext.L"].max() < 90        # no shrug, the wrists off their stop
    assert 35 < m["shoulder_ext.L"].max() < 60


# ------------------------------------------------------------------ 4. knees, forearms, the front and the side


@pytest.mark.parametrize("profile", PROFILES)
def test_kneeling_bears_on_the_knees_and_the_toes(profile):
    res = assert_green("example_kneeling_sit_back", profile)
    ctx, i = at(res, "back")
    for s in "LR":
        assert np.abs(ctx.site(f"knee.{s}")[:, 2] - 0.05).max() < 0.005         # on a low pad
        assert ctx.measures()[f"mtp_ext.{s}"].max() < 65                        # the toes off their 70 deg stop
    assert meas(ctx, "knee_flex.L", i) - meas(ctx, "knee_flex.L", 0) > 8
    pelvis = ctx.body_pos("pelvis")
    assert pelvis[i, 1] - pelvis[0, 1] > 0.05                       # the hips go back
    # the whole body weight is on these contacts: a residual within the gate's limits needs no more
    assert res.qa["gates"]["dynamics"]["checks"]["residual_force"]["status"] == "PASS"


@pytest.mark.parametrize("profile", PROFILES)
def test_a_half_kneeling_press_holds_a_load_on_one_side_with_the_trunk_upright(profile):
    res = assert_green("example_half_kneeling_press", profile)
    ctx, i = at(res, "lockout")
    m = ctx.measures()
    assert np.abs(m["trunk_incl"]).max() < 12
    assert np.degrees(np.arcsin(np.abs(turned(ctx, "pelvis")[:, 1:, 0]).max())) < 7      # the pelvis level and square
    assert m["mtp_ext.R"].max() < 65
    db = res.motion.prop_poses["db"][0]
    assert db[i, 2] - ctx.body_pos("head")[i, 2] > 0.25 * ctx.H and meas(ctx, "elbow_flex.R", i) < 14


@pytest.mark.parametrize("profile", PROFILES)
def test_a_bird_dog_lifts_a_hand_and_the_opposite_knee_and_puts_them_back(profile):
    res = assert_green("example_bird_dog", profile)
    ctx, i = at(res, "reach")
    hand, knee = ctx.site("palm_center.R"), ctx.site("knee.L")
    assert hand[i, 2] > 0.2 * ctx.H and knee[i, 2] > 0.05 * ctx.H
    assert np.allclose(hand[0], hand[-1], atol=0.005) and np.allclose(knee[0], knee[-1], atol=0.005)
    assert meas(ctx, "knee_flex.L", i) < 12
    # in line, not out to the side: the spec's 3 deg bound with the targets gate's 2 deg of tolerance
    assert abs(meas(ctx, "hip_abd.L", i)) < 5 and meas(ctx, "hip_flex.L", i) < 0
    for name in ("lumbar_flex", "trunk_incl"):
        v = ctx.measures()[name]
        assert np.ptp(v) < 15, name                                 # the trunk stays put


@pytest.mark.parametrize("profile", PROFILES)
def test_a_side_plank_is_a_straight_body_on_one_forearm_and_the_edge_of_the_foot(profile):
    res = assert_green("example_side_plank_dip", profile)
    ctx, up = at(res, "up")
    down = res.motion.keypose_frames()["down"][0]
    assert ctx.body_R("thorax", up)[2, 0] < -0.8                    # the left side faces the floor
    line = ctx.body_pos("head")[up] - ctx.body_pos("pelvis")[up]
    leg = ctx.body_pos("pelvis")[up] - ctx.body_pos("talus.L")[up]
    cos = line @ leg / np.linalg.norm(line) / np.linalg.norm(leg)
    assert np.degrees(np.arccos(cos)) < 15
    drop = ctx.body_pos("pelvis")[up, 2] - ctx.body_pos("pelvis")[down, 2]
    assert drop > 0.02 * ctx.H
    upper = ctx.body_pos("humerus.L")[up] - ctx.body_pos("ulna.L")[up]
    assert upper[2] / np.linalg.norm(upper) > 0.95                  # the shoulder over the elbow
    # the free leg lies on the lower one all the way: ankles about a foot's width apart
    apart = np.linalg.norm(ctx.body_pos("talus.R") - ctx.body_pos("talus.L"), axis=1)
    assert apart.max() < 0.11 * ctx.H and np.ptp(apart) < 0.02 * ctx.H


@pytest.mark.parametrize("profile", PROFILES)
def test_prone_on_the_floor_and_on_a_raised_backrest(profile):
    res = assert_green("example_prone_back_extension", profile)
    ctx, i = at(res, "up")
    head = ctx.body_pos("head")[:, 2]
    assert head[i] - head[0] > 0.05 * ctx.H
    assert np.ptp(ctx.body_pos("pelvis")[:, 2]) < 0.01
    res = assert_green("example_chest_supported_row", profile)
    ctx, i = at(res, "top")
    c = res.qa["gates"]["contact"]["checks"]["support.chest@prop.bench.back"]
    assert c["status"] == "PASS" and c["detail"]["drift_max_m"] <= 0.005
    db = res.motion.prop_poses["db_l"][0][:, 2]
    assert db[i] - db[0] > 0.12 * ctx.H and meas(ctx, "elbow_flex.L", i) > 80
    # hanging arms are vertical
    arm = ctx.body_pos("humerus.L")[0] - ctx.site("palm_center.L")[0]
    assert arm[2] / np.linalg.norm(arm) > 0.93


def test_a_palm_about_to_lift_keeps_the_wrist_inside_the_limit_of_a_free_hand():
    from titere_motion.solver.run import keypose_active
    from titere_motion.solver.solve import Solver
    p = build("example_bird_dog")
    s = Solver(p)
    s.set_active(keypose_active(p, "all_fours"), p.transition_supports("all_fours"))
    lim = {nm: hi for nm, _, hi in s.limits}
    assert lim["wrist_ext.R"] == 70 and lim["wrist_ext.L"] > 85


# ------------------------------------------------------------------ 5. the trunk on the floor


@pytest.mark.parametrize("profile", PROFILES)
def test_a_crunch_lifts_the_shoulder_blades_and_leaves_the_lower_back_down(profile):
    res = assert_green("example_crunch", profile)
    ctx, i = at(res, "up")
    assert ctx.site("upper_back")[i, 2] - ctx.site("upper_back")[0, 2] > 0.05
    assert np.ptp(ctx.site("lower_back")[:, 2]) < 0.012 and np.ptp(ctx.body_pos("pelvis")[:, 2]) < 0.003
    # nothing jumps when the head and the shoulders leave the floor
    for name in ("lumbar_flex", "thoracic_flex", "cervical_flex"):
        assert np.abs(np.diff(ctx.measures()[name], 2)).max() < 0.8, name


@pytest.mark.parametrize("profile", PROFILES)
def test_a_sit_up_rolls_from_the_back_onto_the_sitting_bones(profile):
    res = assert_green("example_sit_up", profile)
    ctx, up = at(res, "up")
    pelvis, thorax = turned(ctx, "pelvis"), turned(ctx, "thorax")
    assert abs(pelvis[0, 2, 2]) < 0.1 and thorax[0, 2, 2] < 0.15       # lying
    assert pelvis[up, 2, 2] > 0.6 and thorax[up, 2, 2] > 0.9           # sitting up
    heel = ctx.site("heel_back.L")
    assert np.ptp(heel, axis=0).max() < 0.01
    # the thorax is well off the floor before the pelvis turns
    k = res.motion.keypose_frames()["crunch"][0]
    assert thorax[k, 2, 2] > 0.4 and abs(pelvis[k, 2, 2]) < 0.1


@pytest.mark.parametrize("profile", PROFILES)
def test_a_leg_raise_moves_the_legs_alone(profile):
    res = assert_green("example_leg_raise", profile)
    ctx, i = at(res, "up")
    assert meas(ctx, "hip_flex.L", i) > 75 and meas(ctx, "hip_flex.L", 0) < 15
    assert ctx.measures()["knee_flex.L"].max() < 12
    assert np.ptp(ctx.measures()["lumbar_flex"]) < 2


@pytest.mark.parametrize("profile", PROFILES)
def test_a_dead_bug_alternates_opposite_limbs_in_one_rep(profile):
    res = assert_green("example_dead_bug", profile)
    ctx, i = at(res, "left_leg")
    j = res.motion.keypose_frames()["right_leg"][0]
    for a, k in (("L", i), ("R", j)):
        b = "R" if a == "L" else "L"
        assert meas(ctx, f"hip_flex.{a}", k) < 20 and meas(ctx, f"hip_flex.{b}", k) > 85
        assert meas(ctx, f"shoulder_flex.{b}", k) > 150 and meas(ctx, f"shoulder_flex.{a}", k) < 95
        # the lowered limbs stay off the floor
        assert ctx.site(f"heel_back.{a}")[k, 2] > 0.02 and ctx.site(f"palm_center.{b}")[k, 2] > 0.02


@pytest.mark.parametrize("profile", PROFILES)
def test_a_seated_rotation_turns_the_trunk_over_a_still_pelvis(profile):
    res = assert_green("example_seated_trunk_rotation", profile)
    ctx, left = at(res, "left")
    right = res.motion.keypose_frames()["right"][0]
    turn, pelvis = (np.degrees(np.arctan2(R[:, 1, 0], R[:, 0, 0]))
                    for R in (turned(ctx, "thorax"), turned(ctx, "pelvis")))
    assert turn[left] > 25 and turn[right] < -25
    assert np.abs(pelvis).max() < 6


# ------------------------------------------------------------------ 6. static holds


def assert_still(res, kp, seconds):
    """The body does not move while the keypose is held, for the seconds the spec asks for."""
    ctx = Context(res.motion)
    fr = list(res.motion.keypose_frames()[kp])
    assert len(fr) >= seconds * res.motion.fps
    for body in ("pelvis", "thorax", "head", "hand.L", "calcaneus.R"):
        assert np.ptp(ctx.body_pos(body)[fr], axis=0).max() < 0.002, body
    return ctx, fr[0]


@pytest.mark.parametrize("profile", PROFILES)
def test_a_forearm_plank_is_held_straight_off_the_knees(profile):
    res = assert_green("example_forearm_plank", profile)
    ctx, i = assert_still(res, "plank", 5.0)
    p = {k: ctx.body_pos(k)[i] for k in ("humerus.L", "femur.L", "talus.L")}
    a, b = p["humerus.L"] - p["femur.L"], p["femur.L"] - p["talus.L"]
    assert np.degrees(np.arccos(a[1:] @ b[1:] / np.linalg.norm(a[1:]) / np.linalg.norm(b[1:]))) < 15
    assert ctx.site("knee.L")[i, 2] > 0.04 * ctx.H and abs(ctx.site("knee.L")[0, 2]) < 0.006
    assert np.ptp(ctx.site("forearm.L"), axis=0).max() < 0.006


@pytest.mark.parametrize("profile", PROFILES)
def test_stretches_are_held_at_their_joint_angles(profile):
    res = assert_green("example_half_kneeling_stretch", profile)
    ctx, i = assert_still(res, "stretch", 5.0)
    assert meas(ctx, "hip_flex.R", i) < -22 and abs(meas(ctx, "trunk_incl", i)) < 8
    assert meas(ctx, "hip_flex.R", 0) - meas(ctx, "hip_flex.R", i) > 18
    # the stretch is in the hip, not in a pelvis that tips back or turns away
    assert abs(meas(ctx, "pelvis_tilt", i)) < 7
    assert np.degrees(np.arcsin(np.abs(turned(ctx, "pelvis")[i, 1:, 0]).max())) < 8
    assert ctx.body_pos("pelvis")[0, 1] - ctx.body_pos("pelvis")[i, 1] > 0.03 * ctx.H      # carried forward
    res = assert_green("example_seated_forward_fold", profile)
    ctx, i = assert_still(res, "fold", 5.0)
    assert meas(ctx, "trunk_incl", i) > 40 and meas(ctx, "knee_flex.L", i) < 12


# ------------------------------------------------------------------ what a contact lets in, and which side it is on


class _On:
    def __init__(self, site, on="floor"):
        self.site, self.on = site, on


@pytest.mark.parametrize("slug, profile", [("example_prone_back_extension", "male"), ("example_prone_back_extension", "female"),
                                           ("example_rear_foot_elevated_split_squat", "male")])
def test_the_toes_of_a_foot_on_its_top_lie_on_the_surface_and_not_in_it(slug, profile):
    """Nothing said how the ball of the foot bends and the toes hung 12 to 13 mm into the floor or the box."""
    from titere_motion.gates.collision import contact_allowance
    for kind in ("floor", "mat", "box", "bench", "adjustable_bench"):
        assert contact_allowance(build_model("male", {}), kind, [_On("instep.R")], "toes.R") <= 0.008, kind
    res = assert_green(slug, profile)
    ctx = Context(res.motion)
    c = next(c for c in res.motion.contacts if c.site == "instep.R")
    top = ctx.surface_height(c, 0, np.zeros(3))                                     # minus the surface's height
    body, mj = ctx.model.segments["toes.R"], ctx.model.mj
    for g in (g for g in range(mj.ngeom) if mj.geom_bodyid[g] == body):
        for i in range(0, res.motion.n, 5):
            d = ctx.model.forward(ctx.qpos[i])
            end = mj.geom_size[g][1] * d.geom_xmat[g].reshape(3, 3)[2, 2]
            assert d.geom_xpos[g][2] - abs(end) - mj.geom_size[g][0] + top > -0.0085, (slug, i)


def test_the_foot_on_its_top_may_not_go_through_what_it_lies_on():
    from titere_motion.gates.collision import contact_allowance
    m = build_model("male", {})
    assert contact_allowance(m, "floor", [_On("sole.R")], "toes.R") == np.inf          # as before version 4
    for kind in ("floor", "mat", "box", "bench"):
        for seg in ("toes.R", "calcaneus.R"):
            assert contact_allowance(m, kind, [_On("instep.R")], seg) <= 0.02, (kind, seg)
    assert contact_allowance(m, "floor", [_On("instep.R")], "toes.L") is None
    assert contact_allowance(m, "floor", [_On("instep.R"), _On("toe_tip.R")], "toes.R") == np.inf
    # every entry version 4 added says how deep
    old = tables.load("collision_allowlist", 3)["prop"]
    assert all(e["max_overlap_m"] <= 0.03 for e in tables.load("collision_allowlist")["prop"] if e not in old)
    assert len(m.patch("instep.R")) == 4


@pytest.mark.parametrize("profile", PROFILES)
def test_every_support_site_faces_out_of_the_body(profile):
    m = build_model(profile, {})
    d = m.forward(m.rest_qpos())
    for name in m.sites:
        base = name.partition(".")[0]
        if base in ("grip_axis", "heel_med", "heel_lat", "midfoot"):
            continue
        body, out = m.outward(name)
        assert np.isclose(np.linalg.norm(out), 1.0)
        w = d.xmat[body].reshape(3, 3) @ out
        inner = d.xipos[body]                       # out of the body: away from the segment's own middle
        if base not in ("ischia", "palm_center"):
            assert (np.mean([m.world(d, b, p) for b, p in m.patch(name)], axis=0) - inner) @ w > 0.0, name


def test_a_pivoting_contact_with_its_back_to_the_surface_fails():
    """A kneeling body with its toes tucked under, declared as lying on the top of its feet."""
    from titere_motion import report
    from titere_motion.motion.format import Contact
    mo = copy.deepcopy(compiled("example_kneeling_sit_back", "male").motion)
    mo.contacts = [c for c in mo.contacts if c.site.startswith("knee")] + \
        [Contact(f"instep.{s}", "floor", "position", [(0, mo.n - 1)]) for s in "LR"]
    c = report.evaluate(mo, ["contact"])["gates"]["contact"]["checks"]["support.instep.L@floor"]
    assert c["status"] == "FAIL" and c["detail"]["facing_frames"] == mo.n and c["detail"]["facing_max_deg"] > 90


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("slug", ["example_half_kneeling_stretch", "example_bird_dog",
                                  "example_rear_foot_elevated_split_squat"])
def test_a_pointed_foot_lies_on_its_top(slug, profile):
    res = assert_green(slug, profile)
    pairs = res.qa["gates"]["collision"]["checks"]["allowance"]["detail"]["pairs"]
    assert all(v["worst_m"] <= 0.015 for k, v in pairs.items() if "toes" in k or "calcaneus" in k)
    c = next(v for k, v in res.qa["gates"]["contact"]["checks"].items() if k.startswith("support.instep.R@"))
    assert c["status"] == "PASS" and c["detail"]["facing_max_deg"] < 58


# ------------------------------------------------------------------ tables and vocabulary


def test_the_posture_table_is_cited_or_own_and_every_start_names_model_joints():
    m = build_model("male", {})
    for name, e in tables.load("postures")["postures"].items():
        for d, bd in {**e["bands"], **e.get("style", {})}.items():
            assert (bd.get("basis") == "own" or bd.get("source")) and bd["min"] < bd["max"], (name, d)
        for d in e.get("start", {}).get("joints", {}):
            assert d in m.dadr or f"{d}.L" in m.dadr, (name, d)


def test_older_postures_are_as_they_were():
    new, old = tables.load("postures")["postures"], tables.load("postures", 3)["postures"]
    assert {k: new[k] for k in old} == old
    g, g3 = tables.load("model_geometry"), tables.load("model_geometry", 3)
    for k in ("proxies", "joint_ranges", "contact_patches"):
        assert g[k] == g3[k], k
    assert {k: g["props"][k] for k in g3["props"]} == g3["props"]
    c, c3 = tables.load("collision_allowlist"), tables.load("collision_allowlist", 3)
    assert c["self"] == c3["self"]
    for now, then in zip(c["prop"], c3["prop"]):
        if (then["prop"], then["segment"]) == ("barbell", "thorax"):       # the bar's new places, with a depth of its own
            assert now["prop"] == "barbell" and now["segment"] == "thorax" and now["max_overlap_m"] == 0.02
        else:
            assert now == then


@pytest.mark.parametrize("profile", PROFILES)
def test_every_data_defined_site_is_in_the_vocabulary_on_its_segment_and_mirrored(profile):
    m = build_model(profile, {})
    d = m.forward(m.rest_qpos())
    for name, e in skeleton.contact_sites().items():
        for s in ("L", "R") if e["sided"] else (None,):
            full = f"{name}.{s}" if s else name
            assert skeleton.SITES[full].segment == m.site_segment(full)
            pts = np.array([m.world(d, b, p) for b, p in m.patch(full)])
            assert np.linalg.norm(pts.mean(axis=0) - d.site_xpos[m.sites[full]]) < 0.06 * m.profile.stature_m, full
        if e["sided"]:
            left, right = d.site_xpos[m.sites[f"{name}.L"]], d.site_xpos[m.sites[f"{name}.R"]]
            assert np.allclose(left * [-1, 1, 1], right), name


def test_site_measures_are_opt_in_and_measure_the_site():
    assert skeleton.MEASURES["sole_height"]["unit"] == "H" and "sole_height" in skeleton.OPT_IN_MEASURES
    assert "chest_height" in skeleton.UNSIDED_MEASURES and "knee_height" not in skeleton.UNSIDED_MEASURES
    res = compiled("example_split_squat", "male")
    ctx = Context(res.motion)
    got = ctx.measures()["knee_height.R"]
    assert np.allclose(got, ctx.site("knee.R")[:, 2] / ctx.H, atol=1e-9)
    assert "sole_height.L" not in ctx.measures()


def test_the_pressure_point_counts_an_outside_pull():
    """A pull on the body shifts where the floor must answer: by z Fx / N for a horizontal force at
    height z, and away from a pull upward. The one place the pulls come from is Solver.outside_forces (poses.outside_forces), [(point (B, 3), force (B, 3))]."""
    from titere_motion.solver.solve import Solver
    p = build("example_split_squat")
    s = Solver(p)
    q = np.array(s.model.mj.qpos0, float)
    frames = [q.copy() for _ in range(p.timing.n)]
    alone = poses.pressure_points(s, frames)
    weight = 9.81 * s.kin.total_mass
    at_ = np.array([0.1, -0.3, 1.2])

    def pulled(force):
        s.outside_forces = lambda b: [(np.tile(at_, (len(b.xpos), 1)), np.tile(np.array(force, float), (len(b.xpos), 1)))]
        return poses.pressure_points(s, frames) - alone
    assert np.allclose(pulled([0.0, 0.0, 0.0]), 0.0)
    # held back by the floor: the centre of pressure moves the way the force pushes the top of the body
    assert np.allclose(pulled([0.0, -60.0, 0.0]), [0.0, -60.0 * 1.2 / weight], atol=1e-6)
    assert np.allclose(pulled([40.0, 0.0, 0.0]), [40.0 * 1.2 / weight, 0.0], atol=1e-6)
    # a cable from above carries part of the weight at its own place
    up = 200.0
    expected = (weight * alone - up * at_[:2]) / (weight - up) - alone
    assert np.allclose(pulled([0.0, 0.0, up]), expected, atol=1e-6)


def test_a_segment_its_own_flat_contact_places_has_no_depth_row_of_its_own():
    """A full lock fixes how deep a palm's proxy sits in the pad: a row for the same depth only steered
    the way to the pose (an incline push-up left the solution its frames could follow). The gate judges it."""
    from titere_motion.gates.collision import contact_allowance
    from titere_motion.solver.solve import Solver
    p = build("example_incline_pushup")
    s = Solver(p)
    s.set_active([c.key for c in p.contacts])
    allow = dict(zip([seg for _, seg in s.geoms], s.pad_allowance("bench")))
    assert np.isinf(allow["hand.L"]) and np.isfinite(allow["ulna.L"])
    assert contact_allowance(s.model, "bench", [_On("palm_center.L", "prop.bench.pad")], "hand.L") == 0.02
    # a contact that pivots leaves the depth of its segment open: the row stays
    p = build("example_rear_foot_elevated_split_squat")
    s = Solver(p)
    s.set_active([c.key for c in p.contacts])
    assert np.isfinite(dict(zip([seg for _, seg in s.geoms], s.pad_allowance("box")))["toes.R"])


def test_a_posture_with_a_start_keeps_the_centre_of_mass_over_the_midfoot_as_a_standing_one_does():
    from titere_motion.solver.solve import Solver

    def edit(d):
        d["contacts"] = [{"site": ["sole.L", "sole.R"], "on": "floor", "lock": "full", "phase": "all"}]
        d["params"]["stance_width"] = {"v": 1.3, "unit": "hip_width"}
        d["balance"] = {"com_over": "midfoot", "tol_H": 0.015}
    s = Solver(build("example_split_squat", edit=edit))
    s.set_active([c.key for c in s.p.contacts])
    b = s.kin.batch(np.array(s.model.mj.qpos0, float))
    s._sel, s._mode_com, s._mode_kp = {}, None, "top"
    rows = {r.name: r for r in s._balance_rows(b)}
    mid = 0.5 * sum(b.site_xpos[0, s.model.sites[f"midfoot.{x}"]] for x in "LR")[:2]
    off = float(np.linalg.norm(s.balance_com(b)[0, :2] - mid))
    r = rows["balance:com_over_midfoot"]
    assert r.level == "P2" and r.kind == "le"
    # a standing body leans on its heels here: past the tolerance the row says how far
    assert off > 0.015 * s.H and r.r.max() > 0
