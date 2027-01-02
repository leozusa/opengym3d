"""The decline bench: the examples are green and look like the exercise, head down with the legs hooked."""

import copy
import dataclasses

import numpy as np
import pytest
from supported import PROFILES, at, check_green_and_steady, check_valid, context, spec

from titere_motion import scene, sheet
from titere_motion.gates import dynamics
from titere_motion.model import supports
from titere_motion.physics import supports as physics

EXAMPLES = ("example_decline_bench_press", "example_decline_dumbbell_fly", "example_decline_guided_press", "example_decline_sit_up")


@pytest.mark.parametrize("slug", EXAMPLES)
def test_example_is_valid(slug):
    check_valid(slug)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("slug", EXAMPLES)
def test_example_is_green_and_steady(slug, profile):
    check_green_and_steady(slug, profile)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("slug", EXAMPLES)
def test_lies_head_down_with_the_legs_hooked(slug, profile):
    ctx = context(slug, profile)
    m, i = ctx.model, 0
    hip, neck = ctx.body_pos("femur.L")[i], ctx.body_pos("head")[i]
    knee, ankle = ctx.body_pos("tibia.L")[i], ctx.body_pos("talus.L")[i]
    drop = np.degrees(np.arctan2(hip[2] - neck[2], neck[1] - hip[1]))
    want = m.props["bench"].data["angle_deg"]
    assert abs(drop - want) < 8.0                                          # the trunk along the pad, the head low
    assert knee[2] > hip[2] and ankle[2] < knee[2] and m.props["bench"].data["shapes"]["feet"]["placed"]
    assert ctx.measures()["knee_flex.L"][i] > 55.0
    # the legs stay under their roller all along
    shin = ctx.site("shin.L")
    assert np.linalg.norm(shin - shin[0], axis=1).max() < 0.005


def test_the_bar_goes_from_over_the_shoulders_to_the_lower_chest():
    ctx = context("example_decline_bench_press", "male")
    bar = np.asarray(ctx.motion.prop_poses["bar"][0])
    top, low = at(ctx, "top"), at(ctx, "bottom")
    sh = 0.5 * (ctx.body_pos("humerus.L") + ctx.body_pos("humerus.R"))
    assert abs(bar[top, 1] - sh[top, 1]) < 0.06 and bar[low, 1] < sh[low, 1] - 0.08
    assert bar[top, 2] - bar[low, 2] > 0.3


def test_a_fly_opens_from_over_the_chest():
    ctx = context("example_decline_dumbbell_fly", "female")
    gap = ctx.site("palm_center.L")[:, 0] - ctx.site("palm_center.R")[:, 0]
    assert gap[at(ctx, "top")] < 0.55 and gap[at(ctx, "open")] > 1.1


@pytest.mark.parametrize("profile", PROFILES)
def test_a_decline_sit_up_comes_up_from_the_pad(profile):
    ctx = context("example_decline_sit_up", profile)
    trunk = ctx.measures()["trunk_incl"]
    assert trunk[at(ctx, "down")] < -95.0 and abs(trunk[at(ctx, "up")]) < 20.0
    assert dynamics.run(ctx)["checks"]["hold.bench.feet.L"]["worst"] > 50.0


def test_a_pad_through_the_floor_is_refused():
    with pytest.raises(ValueError, match="under the floor"):
        supports.geometry("b", {"kind": "decline_bench", "pad_height_m": 0.2, "angle_deg": 30.0})


def test_drawn_in_the_scene_and_on_the_sheet():
    ctx = context("example_decline_bench_press", "male")
    doc = scene.export_scene(ctx.motion)
    n = sum(1 for g in doc["geoms"] if g["role"] == "prop" and g["kind"] == "cylinder")
    rollers = [p for prop in ctx.model.props.values() for p in prop.data.get("shapes", {})]
    assert n >= len(rollers) > 0
    assert sheet.ROLLER in {sheet._geom_color(f"prop.x.{p}") for p in rollers}
    assert sheet.render(ctx.motion, frames=[0]).startswith(b"\x89PNG")


def test_a_decline_bench_without_its_roller_is_refused():
    """Head down with nothing over the legs, the friction of the back was all that held the lifter on."""
    from titere_motion.solver import support_props
    doc = spec("example_decline_bench_press")
    assert not support_props.problems(doc)
    doc["contacts"] = [c for c in doc["contacts"] if c["on"] != "prop.bench.feet"]
    assert any("nothing holds the lifter" in m for m in support_props.problems(doc))


def leaning(angle, mu):
    """The region of a back alone on a pad that drops ``angle`` deg toward the head (+y)."""
    a = np.radians(angle)
    n, along = np.array([0.0, np.sin(a), np.cos(a)]), np.array([0.0, np.cos(a), -np.sin(a)])
    back = [physics.Point(0, np.array([x, 0.0, 0.6]) + t * along, n, mu=mu) for x in (-0.1, 0.1) for t in (-0.3, 0.3)]
    return physics.region(back, 700.0, 420.0)


def test_on_a_steep_pad_the_back_does_not_hold_by_itself():
    """A pad that drops 35 deg: with the friction of a sole on the floor the back stayed up there alone."""
    m, on = context("example_decline_bench_press", "male"), lambda c: next(x for x in m.motion.contacts if x.on == c)
    def flat(_):
        return np.eye(3)
    mu = supports.pad_friction(m.model, on("prop.bench.pad"), 0.8, flat)
    assert mu == supports.threshold("leaning_pad_friction_mu") < np.tan(np.radians(35.0)) < 0.8
    assert len(leaning(35.0, 0.8)) and not len(leaning(35.0, mu)) and len(leaning(20.0, mu))
    assert supports.pad_friction(m.model, on("prop.bench.feet"), 0.8, flat) == 0.8


def test_both_sides_bear_the_back_with_that_friction():
    from titere_motion.gates import supports as gate
    ctx = context("example_decline_bench_press", "male")
    mus = {p.mu for p in gate.points(ctx, 0) if p.normal[2] > 0.9 and p.normal[1] > 0.1 and not p.hold}
    assert mus == {supports.threshold("leaning_pad_friction_mu")}


def test_a_sit_up_that_turns_stays_on_the_middle_of_its_bench():
    """With no symmetry to hold it there, the legs waited uneven for their roller and the body lay 7 cm off the bench,
    to jump aside in one frame when the upper back came off it (1400 N on one shin)."""
    import copy

    from supported import ROOTS

    from titere_motion import resolve
    from titere_motion.solver import problem as pm
    from titere_motion.solver import run
    from titere_motion.solver.solve import Solver
    res = copy.deepcopy(resolve.resolve_slug("example_decline_sit_up", ROOTS))
    for kp, lumbar, thoracic in (("roll", 3, 10), ("up", 8, 25)):
        res.doc["keyposes"][kp]["targets"].update(lumbar_axial_rot={"v": lumbar, "unit": "deg", "w": 0.6},
                                                  thoracic_axial_rot={"v": thoracic, "unit": "deg", "w": 0.7})
    solver = Solver(pm.build(res, "male"))
    assert not solver.p.symmetric
    for kp, q in run.solve_keyposes(solver).items():
        b = solver.kin.batch(q, perturb=False)
        left, right = (b.site_xpos[0, solver.model.sites[f"shin.{s}"]] for s in "LR")
        assert abs(q[0]) < 0.03, kp
        assert np.abs(left - right)[1:].max() < 0.002, kp


# ------------------------------------------------------------------ the slope decides, not the kind of the bench


def on_a_pad(doc, tilt, hold):
    """The decline fly on a flat ``pad`` tilted as much, its legs in the air or under the roller of a foot_hold."""
    res = copy.deepcopy(doc)
    res["params"]["posture"] = "supine_free"
    res["props"]["bench"] = {"kind": "pad", "height": {"v": 0.75, "unit": "m"}, "tilt": {"v": tilt, "unit": "deg"},
                             "width": {"v": 0.35, "unit": "m"}, "length": {"v": 1.1, "unit": "m"}}
    res["contacts"] = [{"site": ["upper_back", "sacrum"], "on": "prop.bench.top", "lock": "full", "phase": "all"}] + \
        [c for c in res["contacts"] if ".bench." not in c["on"]]
    if hold:
        res["props"]["anchor"] = {"kind": "foot_hold"}
        res["contacts"].append({"site": ["shin.L", "shin.R"], "on": "prop.anchor.roller", "lock": "position", "phase": "all"})
    return res


def test_a_slope_toward_the_head_without_the_legs_held_is_refused_on_any_pad():
    """By its kind alone a decline bench was refused and the same slope of a ``pad`` was green, the legs in the air."""
    from titere_motion import semantic
    from titere_motion.solver import support_props
    doc = spec("example_decline_dumbbell_fly")
    said = lambda d: [m for m in support_props.lean_problems(d) if "no contact holds a leg" in m]
    assert said(on_a_pad(doc, 30, False)) and not said(on_a_pad(doc, 30, True))
    assert any("no contact holds a leg" in m for m in semantic.check(on_a_pad(doc, 30, False)).errors)
    assert not said(on_a_pad(doc, 3, False)) and not said(on_a_pad(doc, -60, False))             # level, and a backrest
    prone = on_a_pad(doc, 30, False)
    prone["contacts"][0]["site"] = ["chest", "pelvis_front"]
    assert not said(prone)                                                                      # face down the head is the high end
    prone["props"]["bench"]["tilt"]["v"] = -30
    assert said(prone)
    sled = on_a_pad(doc, 0, False)
    sled["props"]["bench"] = {"kind": "carriage", "rail": {"tilt": {"v": 10, "unit": "deg"}}, "mass": {"v": 20, "unit": "kg"},
                              "pads": {"back": {"to_rail": {"v": 170, "unit": "deg"}}}}
    sled["contacts"][0]["on"] = "prop.bench.back"
    assert said(sled)
    sled["props"]["bench"]["pads"] = {"back": {"to_rail": {"v": -170, "unit": "deg"}}}
    assert not said(sled)


def test_the_gates_see_it_too():
    """The same frames with the bench swapped for a pad: the friction of a sole held 30 deg, and no gate asked for the legs."""
    from titere_motion.gates import Context, balance, contact
    from titere_motion.gates import supports as gate
    mo = copy.deepcopy(context("example_decline_dumbbell_fly", "male").motion)
    bench = mo.props["bench"]
    mo.props["bench"] = {"kind": "pad", "height_m": bench["pad_height_m"] if "pad_height_m" in bench else 0.62, "tilt_deg": bench["angle_deg"],
                         "width_m": 0.3, "length_m": 1.1}
    mo.contacts = [dataclasses.replace(c, on="prop.bench.top") for c in mo.contacts if c.on == "prop.bench.pad"] + \
        [c for c in mo.contacts if not c.on.startswith("prop.bench.")]
    ctx = Context(mo)
    assert contact.run(ctx)["checks"]["legs_held"]["status"] == "FAIL"
    assert gate.uses(ctx) and {p.mu for p in gate.points(ctx, 0)} == {supports.threshold("leaning_pad_friction_mu")}
    assert "com_support" in balance.run(ctx)["checks"]
    assert contact.run(context("example_decline_dumbbell_fly", "male"))["checks"]["legs_held"]["status"] == "PASS"
    assert "legs_held" not in contact.run(context("example_ball_dumbbell_press", "male"))["checks"]


def test_the_point_of_a_limb_that_touches_a_roller_does_not_hop():
    """The lowest point of the next guess was the one put on the roller: of two 0.6 mm apart it was one on a frame and the other
    on the next, the thigh jumped by as much, and a slow sit-up with a turn asked 631 N of a shin for one frame."""
    from solved import problem

    from titere_motion.solver.solve import Solver
    for closer in (False, True):
        s = Solver(dataclasses.replace(problem("example_decline_sit_up"), closer=closer))
        c = next(c for c in s.supports if c.site == "knee_back.R")
        patch = s.model.patch(c.site)
        before = np.append([0.0006, 0.0], [0.002] * (len(patch) - 1))        # the second touched on the frame before
        s.support_heights = lambda c, pts, before=before: before
        s._mode_prev = s.p.model.qpos(np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]), {})
        guess = np.append([-0.0002, 0.0001], before[2:])
        assert s._touching(c, patch, guess) == (1 if closer else 0) and s.closer_differs
        before[0] = 0.0001                                                  # both did: the lower of the two now
        s._touch_memo = (None, {})
        assert s._touching(c, patch, guess) == 0
