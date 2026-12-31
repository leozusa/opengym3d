"""Where a barbell rests on the body and how the arms meet it: places, refusals, starts, the way round the head."""

import copy
from functools import lru_cache

import numpy as np
import pytest

from titere_motion import compile as compile_mod
from titere_motion import paths, resolve, semantic, skeleton
from titere_motion.gates import Context
from titere_motion.model import bar_places
from titere_motion.motion import format as motion_format
from titere_motion.solver import bar_head_path, bar_props
from titere_motion.solver import problem as pm

ROOTS = paths.discover(None, env={})
PROFILES = ("male", "female")
PALMS = {"site": ["palm_center.L", "palm_center.R"], "on": "prop.bar.shaft", "lock": "full", "phase": "all"}


def spec(slug, edit=None):
    res = copy.deepcopy(resolve.resolve_slug(slug, ROOTS))
    if edit:
        edit(res.doc)
    return res


def on_shaft(site, **k):
    return {"site": site, "on": "prop.bar.shaft", "lock": "full", "phase": "all", **k}


# ------------------------------------------------------------------------------------ the places

def test_every_place_is_a_site_and_lies_on_the_body_it_names():
    p = pm.build(spec("example_front_squat"), "male")
    places = bar_places.rest_points(p.model.anth)
    sh, hip = p.model.anth.landmarks["sjc"], p.model.anth.landmarks["midh"]
    for site, (segment, pts, normal) in places.items():
        assert skeleton.SITES[site].segment == segment
        assert np.linalg.norm(normal) == pytest.approx(1.0)
        if site[-2:] not in (".L", ".R"):
            assert np.allclose(sorted(q[0] for q in pts), sorted(-q[0] for q in pts))     # square to the midline
    y = {s: np.mean([q[1] for q in pts]) for s, (_, pts, _) in places.items()}           # +y is behind
    assert y["front_shoulders"] < sh[1] - 0.05 and y["rear_shoulders"] > sh[1] + 0.05
    assert y["hip_crease"] < hip[1] - 0.05
    high = p.model.patch("upper_back", bearing=True)
    low = p.model.patch("rear_shoulders", bearing=True)
    assert np.mean([q[2] for _, q in low]) < np.mean([q[2] for _, q in high]) - 0.01


def test_a_low_bar_moves_the_contact_of_a_back_squat():
    p = pm.build(spec("example_low_bar_squat"), "male")
    assert "rear_shoulders" in {c.site for c in p.contacts} and "upper_back" not in {c.site for c in p.contacts}
    assert "bar_position" not in p.unused_params


# -------------------------------------------------------------------- nothing ignored in silence

def contacts(*new):
    def edit(d):
        d["contacts"] = [c for c in d["contacts"] if not c["on"].startswith("prop.bar")] + list(new)
    return edit


def params(**k):
    return lambda d: d["params"].update(k)


REFUSED = {
    "one palm": ("example_front_squat", contacts(on_shaft("front_shoulders"), on_shaft("palm_center.L")), "both palms or by none"),
    "a low bar without hands": ("example_front_squat", contacts(on_shaft("rear_shoulders")), "needs both palms"),
    "two places": ("example_front_squat", contacts(PALMS, on_shaft("front_shoulders"), on_shaft("hip_crease")), "rests on one place"),
    "palms and crooks": ("example_zercher_squat", contacts(PALMS, on_shaft(["elbow_crook.L", "elbow_crook.R"])), "out of the reach"),
    "one crook": ("example_zercher_squat", contacts(on_shaft("elbow_crook.L")), "needs both"),
    "part of the rep": ("example_front_squat", contacts(PALMS, on_shaft("front_shoulders", phase=["top"])), "whole rep"),
    "elbows": ("example_drag_curl", params(elbows="wide"), "params.elbows"),
    "stance": ("example_sumo_deadlift", params(stance="split"), "params.stance"),
    "arm_start": ("example_overhead_squat", params(arm_start="hanging"), "params.arm_start"),
    "behind the body on the shoulders": ("example_front_squat", params(bar_position="behind_body"), "behind_body"),
    "too oblique": ("example_drag_curl", lambda d: d["params"]["grip"].update(oblique={"v": 40, "unit": "deg"}), "grip.oblique"),
}


@pytest.mark.parametrize("case", sorted(REFUSED))
def test_what_the_solver_cannot_do_is_refused_by_validate_and_by_compile(case):
    slug, edit, message = REFUSED[case]
    res = spec(slug, edit)
    assert any(message in e for e in bar_props.problems(res.doc))
    assert any(message in e for e in semantic.check(res.doc).errors)
    with pytest.raises(pm.ProblemError, match=message):
        pm.build(res, "male")


UNUSED = {
    "a front rack without its contact": ("example_deadlift", params(bar_position="front_rack"), "bar_position"),
    "elbows without a bar in the hands": ("example_zercher_squat", params(elbows="behind_trunk"), "elbows"),
    "arm_start without a barbell": ("example_dumbbell_curl", params(arm_start="targets"), "arm_start"),
    "around the head with the bar on the back": ("example_back_squat", params(bar_path={"kind": "around_head"}), "bar_path"),
    "a field around the head has not": ("example_behind_neck_press",
                                        params(bar_path={"kind": "around_head", "over": "midfoot"}), "bar_path.over"),
}


@pytest.mark.parametrize("case", sorted(UNUSED))
def test_what_does_not_apply_is_reported_as_not_used(case):
    slug, edit, name = UNUSED[case]
    assert name in pm.build(spec(slug, edit), "male").unused_params


def test_a_bar_path_runs_only_so_far_from_the_midfoot():
    def ahead(m):
        return params(bar_path={"kind": "vertical", "over": "midfoot", "forward_of_midfoot": {"v": m, "unit": "H"}})
    p = pm.build(spec("example_front_squat", ahead(0.02)), "male")
    assert p.bar_path["forward_of_midfoot_m"] == pytest.approx(0.02 * p.model.profile.stature_m)
    with pytest.raises(pm.ProblemError, match="forward_of_midfoot"):
        pm.build(spec("example_front_squat", ahead(0.2)), "male")


@pytest.mark.parametrize("flag", ["arms_behind", "sumo"])
def test_the_flags_the_rom_gate_reads_are_written_only_when_true(flag):
    from conftest import EXAMPLES
    mo = motion_format.load(EXAMPLES / "motions" / "squat_male.json")
    doc = mo.to_dict()
    assert flag not in doc and getattr(mo, flag) is False
    again = motion_format.CompiledMotion.from_dict({**doc, flag: True})
    assert getattr(again, flag) is True and again.to_dict()[flag] is True
    with pytest.raises(motion_format.MotionFormatError):
        motion_format.CompiledMotion.from_dict({**doc, flag: "yes"})


# -------------------------------------------------------------------------- the way round the head

HEAD = np.array([[0.0, 0.0, 0.1]])


def test_the_way_round_the_head_is_the_short_one_over_it():
    front, back = np.array([-0.2, -0.05]), np.array([0.15, 0.0])
    way = bar_head_path.way_round(front, back, HEAD)
    assert np.allclose(way[0], front) and np.allclose(way[-1], back)
    assert way[:, 1].max() == pytest.approx(0.1, abs=0.002)                   # over the top, touching it
    up = bar_head_path.way_round(np.array([0.11, -0.05]), np.array([-0.12, 0.45]), HEAD)
    assert up[:, 0].min() > -0.121 and up[1:-1, 0].min() > 0.0                # up behind the head, then over
    pts = bar_head_path._along(way, np.linspace(0, 1, 50))
    assert np.linalg.norm(pts, axis=1).min() > 0.1 - 0.001


def test_a_clear_line_needs_no_way_round():
    assert bar_head_path.way_round(np.array([-0.2, 0.0]), np.array([-0.15, 0.5]), HEAD) is None


def test_the_envelope_opens_to_the_via_poses():
    assert bar_head_path.widened(10.0, 80.0, [95.0, np.nan, None, 5.0]) == (5.0, 95.0)
    assert bar_head_path.widened(None, 80.0, [60.0]) == (None, 80.0)


# ------------------------------------------------------------------------- the examples, their form

@lru_cache(maxsize=None)
def compiled(slug, profile):
    return compile_mod.compile_target(slug, profile)


class Form:
    """Measures of a compiled example at its keyposes: ``f(name, kp)`` in deg, the bar relative to the body in m."""

    def __init__(self, slug, profile):
        res = compiled(slug, profile)
        assert res.exit_code == 0 and res.qa["qa_green"], [it["target"] for it in res.infeasible["items"]][:6]
        self.mo, self.ctx = res.motion, Context(res.motion)
        self.m = self.ctx.measures()
        self.bar = self.mo.prop_poses["bar"][0]
        self.H = self.ctx.model.profile.stature_m

    def at(self, kp):
        return next(ph.frames[0] for ph in self.mo.phases if ph.name == "hold" and ph.keypose == kp)

    def __call__(self, name, kp):
        return float(self.m[name if name in self.m else f"{name}.L"][self.at(kp)])

    def ahead(self, body, kp):
        """How far the bar is ahead of (+) or behind a body's origin."""
        return float((self.ctx.body_pos(body)[:, 1] - self.bar[:, 1])[self.at(kp)])

    def above(self, body, kp):
        return float((self.bar[:, 2] - self.ctx.body_pos(body)[:, 2])[self.at(kp)])


def front_squat(f):
    assert f("knee_flex", "bottom") > 100 and f("trunk_incl", "bottom") < 28
    assert f("shoulder_flex", "bottom") > 45                                  # the elbows forward
    assert 0.02 < f.ahead("humerus.L", "top") < 0.09 and f.above("humerus.L", "top") > 0.02


def front_squat_no_hands(f):
    assert f("knee_flex", "bottom") > 98 and f("trunk_incl", "bottom") < 28
    assert f("elbow_flex", "bottom") < 15 and f("shoulder_flex", "bottom") > 75


def low_bar_squat(f):
    assert f("knee_flex", "bottom") > 98 and 32 < f("trunk_incl", "bottom") < 50
    assert f.ahead("humerus.L", "top") < -0.01


def zercher_squat(f):
    assert f("knee_flex", "bottom") > 98 and f("trunk_incl", "bottom") < 34
    assert 90 < f("elbow_flex", "top") < 125 and f.ahead("ulna.L", "top") < 0.12


def barbell_glute_bridge(f):
    assert f("hip_flex", "bottom") > 35 and f("hip_flex", "top") < 5


def barbell_hip_thrust(f):
    assert abs(f("hip_flex", "top")) < 8 and 75 < f("knee_flex", "top") < 100  # level hips, upright shins
    assert f("hip_flex", "bottom") > 50 and abs(f("lumbar_flex", "bottom")) < 12  # the trunk pivots, not the back
    assert f("trunk_incl", "bottom") - f("trunk_incl", "top") > 25


def hack_squat(f):
    assert 90 < f("knee_flex", "bottom") and f("trunk_incl", "bottom") < 45
    assert f.ahead("femur.L", "top") < -0.03                                   # behind the hips standing
    assert f.ahead("tibia.L", "bottom") < -0.2 and f.above("femur.L", "bottom") < 0.0   # under them, behind the knees
    assert f("elbow_flex", "top") < 12 and f("elbow_flex", "bottom") < 12


def seated_barbell_press(f):
    assert f("elbow_flex", "lockout") < 12 and f("elbow_flex", "rack") > 115
    assert abs(f.ahead("humerus.L", "lockout")) < 0.08


def seated_good_morning(f):
    assert f("trunk_incl", "bottom") - f("trunk_incl", "top") > 20
    assert abs(f("lumbar_flex", "bottom")) < 14 and f("hip_flex", "bottom") < 121


def reverse_grip_incline_press(f):
    assert f("elbow_flex", "bottom") > 85 and f("elbow_flex", "top") < 12
    assert f("forearm_pro", "bottom") < -20                                    # the palms turned up


def drag_curl(f):
    assert f("elbow_flex", "top") > 100 and f("shoulder_flex", "top") < -25    # the elbows go back
    assert np.ptp(f.bar[:, 1]) < 0.05                                          # the bar goes straight up


def sumo_deadlift(f):
    assert f("hip_abd", "floor") > 25 and f("trunk_incl", "floor") < 60
    assert f("knee_flex", "floor") > 85 and f("hip_flex", "lockout") < 8


def overhead_squat(f):
    assert f("knee_flex", "bottom") > 98 and f("trunk_incl", "bottom") < 18 and f("elbow_flex", "bottom") < 10


def clear_of_the_head(f):
    """How far (m) the bar is ahead of the skull's centre, by frame; it never goes deeper into the skull than the
    collision gate lets a prop."""
    m = f.ctx.model
    g = max((g for g, seg in m.body_geoms if seg == "head"), key=lambda g: m.mj.geom_size[g][0])
    skull = np.array([m.forward(q).geom_xpos[g].copy() for q in f.ctx.qpos])
    gap = np.linalg.norm(skull[:, 1:] - f.bar[:, 1:], axis=1) - m.mj.geom_size[g][0] - 0.014
    assert gap.min() > -0.011, gap.min()
    return skull[:, 1] - f.bar[:, 1]


def behind_neck_press(f):
    ahead = clear_of_the_head(f)
    assert ahead[f.at("rack")] < -0.06 and f("elbow_flex", "lockout") < 12
    assert f("trunk_incl", "rack") < 8


def front_to_back_press(f):
    ahead = clear_of_the_head(f)
    assert ahead[f.at("front")] > 0.1 and ahead[f.at("rear")] < -0.06
    assert f.m["elbow_flex.L"].min() > 80                                      # never locked out


CHECKS = (front_squat, front_squat_no_hands, low_bar_squat, zercher_squat, barbell_glute_bridge, barbell_hip_thrust,
          hack_squat, seated_barbell_press, seated_good_morning, reverse_grip_incline_press, drag_curl, sumo_deadlift,
          overhead_squat, behind_neck_press, front_to_back_press)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("check", CHECKS, ids=lambda c: c.__name__)
def test_the_example_is_green_and_has_the_form_its_name_says(check, profile):
    check(Form(f"example_{check.__name__}", profile))
