"""The decline bench: the examples are green and look like the exercise, head down with the legs hooked."""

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


def leaning(angle, mu, hooked):
    """The region of a back on a pad that drops ``angle`` deg toward the head (+y), with the shins under a roller or not."""
    a = np.radians(angle)
    n, along = np.array([0.0, np.sin(a), np.cos(a)]), np.array([0.0, np.cos(a), -np.sin(a)])
    back = [physics.Point(0, np.array([x, 0.0, 0.6]) + t * along, n, mu=mu) for x in (-0.1, 0.1) for t in (-0.3, 0.3)]
    legs = [physics.Point(0, np.array([x, -0.8, 0.75]), np.array([0.0, -0.5, -0.87]), mu=0.8, hold="f") for x in (-0.1, 0.1)]
    return physics.region(back + (legs if hooked else []), 700.0, 420.0)


def test_on_a_steep_pad_the_back_does_not_hold_by_itself():
    """A pad that drops 35 deg: with the friction of a sole on the floor the back stayed up there alone."""
    mu = supports.pad_friction("decline_bench", "prop.bench.pad", 0.8)
    assert mu == supports.threshold("leaning_pad_friction_mu") < np.tan(np.radians(35.0)) < 0.8
    assert len(leaning(35.0, 0.8, False)) and not len(leaning(35.0, mu, False))
    assert len(leaning(35.0, mu, True))
    assert supports.pad_friction("bench", "prop.bench.pad", 0.8) == supports.pad_friction("decline_bench", "prop.bench.feet", 0.8) == 0.8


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
