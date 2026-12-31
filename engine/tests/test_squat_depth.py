"""The bottom of a barbell squat is solved from a seed of its own (solver.run._squat_seed), and the
projected knee angle, which grows by foreshortening as the thigh nears the horizontal, does not stop
the descent."""

import json

import numpy as np
import pytest

from titere_motion import compile as compile_mod
from titere_motion import measures
from titere_motion.gates import context

SLUG = "example_back_squat"


@pytest.fixture(scope="module", params=["male", "female"])
def squat(request):
    return compile_mod.compile_target(SLUG, request.param)


def test_the_example_squat_reaches_its_depth_with_a_near_neutral_spine(squat):
    assert squat.exit_code == 0 and squat.qa["qa_green"]
    knee = np.asarray(squat.motion.joints["knee_flex.L"])
    assert knee.max() >= 105.0                                  # target 110; it stopped at 92
    for dof in ("lumbar_flex", "thoracic_flex"):
        v = np.asarray(squat.motion.joints[dof])
        assert -12.0 <= v.min() and v.max() <= 12.0, dof       # the lumbar spine used to reach 16
    assert squat.qa["gates"]["balance"]["checks"]["bar_path.bar"]["status"] == "PASS"


def test_the_descent_has_no_plateau(squat):
    """The knees used to wait at one angle for 20 frames against the projected angle's limit, then jump."""
    knee = np.asarray(squat.motion.joints["knee_flex.L"])
    bottom = int(knee.argmax())
    step = np.diff(knee[:bottom + 1])
    moving = (knee[:bottom] > 20.0) & (knee[:bottom] < 0.9 * knee.max())
    assert step[moving].min() > 0.3
    assert step.max() < 6.0


def test_the_solver_and_the_gates_stop_judging_the_projected_angle_at_the_same_depth():
    assert measures.VALGUS_MIN_PROJECTION == context.VALGUS_MIN_PROJECTION
