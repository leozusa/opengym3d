"""A weight plate held by its rim in both hands: the example is green and looks like the exercise, and the plate is a solid."""

import copy

import numpy as np
import pytest
from supported import PROFILES, at, check_green_and_steady, check_valid, context

from titere_motion import scene, sheet
from titere_motion.gates import Context, collision
from titere_motion.model import plate

SLUG = "example_plate_front_raise"


def test_example_is_valid():
    check_valid(SLUG)


@pytest.mark.parametrize("profile", PROFILES)
def test_example_is_green_and_steady(profile):
    check_green_and_steady(SLUG, profile)


@pytest.mark.parametrize("profile", PROFILES)
def test_the_palms_stay_on_either_side_of_the_rim_and_it_goes_up_to_the_shoulders(profile):
    ctx = context(SLUG, profile)
    left, right = ctx.site("palm_center.L"), ctx.site("palm_center.R")
    r = 0.15 - plate.table()["plate"]["rim_in_m"]
    assert np.allclose(np.linalg.norm(left - right, axis=1), 2 * r, atol=0.005)
    c = ctx.xpos[:, ctx.model.props["disc"].body]
    assert np.allclose(c, 0.5 * (left + right), atol=0.005)
    sh = ctx.body_pos("humerus.L")[:, 2]
    low, high = at(ctx, "low"), at(ctx, "high")
    assert c[low, 2] < sh[low] - 0.3 and abs(c[high, 2] - sh[high]) < 0.12


def test_it_does_not_go_through_the_body():
    """Brought 25 cm closer, it cuts the trunk."""
    mo = copy.deepcopy(context(SLUG, "male").motion)
    mo.prop_poses["disc"][0][:, 1] += 0.25
    assert collision.run(Context(mo))["status"] == "FAIL"


@pytest.mark.parametrize("cfg, message", [
    ({"hands": "L", "mass_kg": 5.0}, "in both hands"),
    ({"hands": "LR"}, "needs its mass"),
    ({"hands": "LR", "mass_kg": 1.0, "radius_m": 0.05}, "too small for two hands"),
])
def test_what_it_cannot_be_is_refused(cfg, message):
    with pytest.raises(ValueError, match=message):
        plate.geometry("disc", {"kind": "plate", **cfg})


def test_drawn_in_the_scene_and_on_the_sheet():
    ctx = context(SLUG, "male")
    doc = scene.export_scene(ctx.motion)
    assert sum(1 for g in doc["geoms"] if g["segment"] == "prop.disc" and g["kind"] == "cylinder") == 1
    assert sheet._geom_color("prop.disc.plate") == sheet.PLATE
    assert sheet.render(ctx.motion, frames=[0]).startswith(b"\x89PNG")
