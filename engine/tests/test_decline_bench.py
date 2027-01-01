"""The decline bench: the examples are green and look like the exercise, head down with the legs hooked."""

import numpy as np
import pytest
from supported import PROFILES, at, check_green_and_steady, check_valid, context

from titere_motion import scene, sheet
from titere_motion.gates import dynamics
from titere_motion.model import supports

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
