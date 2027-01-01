"""A barbell clear of the head, close to the place it rests on, and a spec's words about it judged on the frames."""

import copy

import numpy as np
import pytest

import handbuilt as hb
from titere_motion import compile as compile_mod
from titere_motion import paths, resolve, semantic, tables
from titere_motion.gates import Context, collision, contact, rom
from titere_motion.motion import compose
from titere_motion.motion.format import CompiledMotion, Contact
from titere_motion.solver import bar_props
from titere_motion.solver import problem as pm

ROOTS = paths.discover(None, env={})
R_BAR = 0.014


def spec(slug, **params):
    res = copy.deepcopy(resolve.resolve_slug(slug, ROOTS))
    res.doc["params"].update(params)
    return res


# ------------------------------------------------------------------------------ the head and the trunk

def bar_at_the_head(gap):
    """Standing, a bar behind the skull ``gap`` (m) from it."""
    m = hb.build_model("male", hb.BAR60)
    root = compose.feet_anchor(m, compose.zero_joints())
    d = m.forward(m.qpos(*root, compose.zero_joints()))
    g = m.mj.geom("head:skull").id
    pos = d.geom_xpos[g] + np.array([0.0, m.mj.geom_size[g][0] + R_BAR + gap, 0.0])
    return hb.custom("male", [({}, root, {"bar": (pos, compose.IDENTITY)})] * 3, props=hb.BAR60)


@pytest.mark.parametrize("gap, status", [(0.002, "PASS"), (-0.005, "FAIL")])
def test_a_bar_may_not_enter_the_head_at_all(gap, status):
    """5 mm into the skull passed as any prop's overlap does (1 cm), and a press was solved and held there."""
    c = collision.run(Context(bar_at_the_head(gap)))["checks"]["prop.bar"]
    assert c["status"] == status
    if status == "FAIL":
        assert "head:skull" in c["detail"]["worst_pair"] and c["worst"] == pytest.approx(-gap, abs=5e-4)


def test_the_solver_keeps_the_bar_out_of_the_head_as_the_gate_does():
    from titere_motion.solver.solve import Solver
    s = Solver(pm.build(spec("example_front_squat"), "male"))
    b = s.kin.batch(s.model.rest_qpos(), perturb=False)
    lim = s.prop_limits(s.held_parts(b))
    head = [k for k, (_, seg) in enumerate(s.geoms) if seg == "head"]
    assert head and (lim[:, head] == 0.0).all()
    assert collision.prop_overlap_limit("barbell", "head") == (0.0, False)
    assert collision.prop_overlap_limit("dumbbell", "head")[0] == 0.01


def test_a_bar_on_the_shoulders_has_a_depth_it_may_not_pass():
    for name in ("collision_allowlist", "collision_allowlist_mpfb"):
        e = next(e for e in tables.load(name)["prop"] if (e["prop"], e["segment"]) == ("barbell", "thorax"))
        assert e["basis"] == "own" and e["max_overlap_m"] == 0.02


# -------------------------------------------------------------------------------- close to its place

def bar_on(site, gap, turned):
    """Standing, a bar ``gap`` (m) from a place, ``turned`` (deg) round it from the place's normal to the front."""
    m = hb.build_model("male", hb.BAR60)
    root = compose.feet_anchor(m, compose.zero_joints())
    d = m.forward(m.qpos(*root, compose.zero_joints()))
    pts = np.array([m.world(d, b, x) for b, x in m.patch(site, bearing=True)])
    up = d.xmat[m.segments["thorax"]].reshape(3, 3) @ m.bar_normal(site)
    a = np.radians(turned)
    way = np.array([0.0, up[1] * np.cos(a) - up[2] * np.sin(a), up[1] * np.sin(a) + up[2] * np.cos(a)])
    pos = pts.mean(axis=0) + (R_BAR + gap) * way
    return hb.custom("male", [({}, root, {"bar": (pos, compose.IDENTITY)})] * 3, props=hb.BAR60,
                     contacts=[Contact(site, "prop.bar.shaft", "full", [[0, 2]])])


@pytest.mark.parametrize("site, gap, turned, status", [
    ("front_shoulders", 0.003, 0.0, "PASS"), ("front_shoulders", 0.003, 10.0, "PASS"),
    ("front_shoulders", 0.0088, 0.0, "FAIL"), ("front_shoulders", 0.003, 46.0, "FAIL"),
    ("rear_shoulders", 0.0106, 0.0, "FAIL"), ("upper_back", 0.0088, 0.0, "PASS")])
def test_a_bar_rests_on_its_place_by_distance_and_by_angle(site, gap, turned, status):
    """9 to 11 mm off the front of the shoulders and 46 deg round it passed: the control was a height."""
    g = contact.run(Context(bar_on(site, gap, turned)))["checks"][f"prop_contact.{site}@prop.bar.shaft"]
    assert g["status"] == status, g


# ------------------------------------------------------------- what the spec says, on the frames

def said(mo, **words):
    return Context(CompiledMotion.from_dict({**mo.to_dict(), "declared": words}))


def test_a_squat_is_not_a_sumo_because_its_spec_says_so():
    """The word alone loosened the knee's bound with the feet at hip width; now it only tightens one."""
    plain, g = rom.run(Context(hb.squat("male")))["checks"], rom.run(said(hb.squat("male"), stance="sumo"))["checks"]
    assert g["declared.stance"]["status"] == "FAIL"
    assert g["anatomical.knee_valgus.L"]["threshold"] == plain["anatomical.knee_valgus.L"]["threshold"]
    assert g["anatomical.knee_over_foot.L"]["threshold"]["max"] <= plain["anatomical.knee_over_foot.L"]["threshold"]["max"]


def test_elbows_that_stay_in_front_are_not_behind_the_trunk():
    g = rom.run(said(hb.squat("male"), elbows="behind_trunk"))["checks"]["declared.elbows"]
    assert g["status"] == "FAIL" and g["threshold"]["extension_min_deg"] == 25


@pytest.mark.parametrize("back, status", [(0.0, "FAIL"), (0.35, "PASS")])
def test_a_bar_in_front_of_the_thighs_is_not_behind_the_body(back, status):
    g = rom.run(said(hb.hang("male", offset=(0.0, back, 0.0)), bar_position="behind_body"))["checks"]
    assert g["declared.bar_position"]["status"] == status


def test_the_plane_of_a_low_arm_needs_no_word():
    """anatomical_limits opens it by the arm's own elevation: the same target with and without the word."""
    for params in ({}, {"elbows": "behind_trunk"}):
        doc = spec("example_drag_curl").doc
        doc["params"].pop("elbows")
        doc["params"].update(params)
        doc["keyposes"]["top"]["targets"]["shoulder_plane"] = {"v": -80, "w": 0.3}
        assert not [e for e in semantic.check(doc).errors if "shoulder_plane" in e]


REFUSED = {
    "a narrow sumo": ("example_back_squat", {"stance": "sumo"}, "stance_width of at least 2.5"),
    "a sumo with the feet straight": ("example_sumo_deadlift", {"toe_out": {"v": 5, "unit": "deg"}}, "toe_out of at least 15"),
    "behind the body on a bench": ("example_bench_press", {"bar_position": "behind_body"}, "behind_body is for a body standing"),
    "elbows behind the trunk on a bench": ("example_bench_press", {"elbows": "behind_trunk"}, "is for a body standing"),
    "one palm each way behind the legs": (
        "example_hack_squat", {"grip": {"type": {"L": "pronated", "R": "supinated"}, "half_width": {"v": 1.25, "unit": "shoulder_half"}}},
        "different grip in each hand"),
    "one palm each way round the head": (
        "example_behind_neck_press", {"grip": {"type": "mixed", "half_width": {"v": 2.0, "unit": "shoulder_half"}}},
        "different grip in each hand"),
}


@pytest.mark.parametrize("case", sorted(REFUSED))
def test_a_word_the_posture_cannot_show_is_refused(case):
    slug, params, message = REFUSED[case]
    res = spec(slug, **params)
    assert any(message in e for e in semantic.check(res.doc).errors)
    with pytest.raises(pm.ProblemError, match=message):
        pm.build(res, "male")


@pytest.mark.parametrize("word, value", [("arm_start", "targets"), ("elbows", "behind_trunk")])
def test_a_word_about_the_arms_does_nothing_to_a_bar_on_the_back(word, value):
    for slug in ("example_back_squat", "example_front_squat", "example_low_bar_squat"):
        assert word in pm.build(spec(slug, **{word: value}), "male").unused_params
    assert "arm_start" not in pm.build(spec("example_overhead_squat"), "male").unused_params


def test_a_posture_with_its_own_start_uses_none_of_the_words():
    p = pm.build(spec("example_overhead_squat"), "male")
    words = {"arm_start": "targets", "elbows": "behind_trunk", "bar_position": "behind_body", "stance": "sumo"}
    assert bar_props.used({**p.params, **words, "posture": "standing"}, p.contacts, p.props) == set(words)
    assert bar_props.used({**p.params, **words, "posture": "stance"}, p.contacts, p.props) == set()


@pytest.mark.parametrize("bad", ["rack_", ["rack"], "lockout"])
def test_the_side_of_the_head_is_a_keypose_of_the_spec(bad):
    path = {"kind": "around_head", "behind": bad, **({"in_front": "lockout"} if bad == "lockout" else {})}
    with pytest.raises(pm.ProblemError, match="bar_path"):
        pm.build(spec("example_behind_neck_press", bar_path=path), "male")


def test_a_sumo_pull_takes_one_palm_each_way():
    """The turned forearm jumped between two shares of the same turn (819 deg/s)."""
    res = spec("example_sumo_deadlift")
    res.doc["params"]["grip"]["type"] = {"L": "pronated", "R": "supinated"}
    out = compile_mod.compile_resolved(res, "male")
    assert out.exit_code == 0 and out.qa["qa_green"]
    pro = np.asarray(out.motion.joints["forearm_pro.R"])
    assert np.abs(np.diff(pro)).max() < 3.0 and pro.max() < -45.0
