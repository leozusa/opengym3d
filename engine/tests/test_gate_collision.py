"""Collision gate: the bar never passes through the legs; self-penetration outside the
allow-list fails; nothing sinks into the floor without a contact."""

import numpy as np
import pytest

import handbuilt as hb
from titere_motion.gates import Context, collision
from titere_motion.motion import compose

PROFILES = ("male", "female")


def run(mo):
    return collision.run(Context(mo))


@pytest.mark.parametrize("prof", PROFILES)
def test_clean_motions_pass(prof):
    for mo in (hb.standing(prof), hb.squat(prof), hb.hang(prof), hb.plank(prof), hb.supine_on_bench(prof)):
        g = run(mo)
        assert g["status"] == "PASS", (mo.slug, {k: c["detail"]["worst_pair"] for k, c in g["checks"].items()
                                                 if c["status"] != "PASS"})


@pytest.mark.parametrize("prof", PROFILES)
def test_bar_through_the_knees_fails(prof):
    c = run(hb.bar_through_knees(prof))["checks"]["prop.bar"]
    assert c["status"] == "FAIL" and c["fail_frames"] == [[0, 4]]
    assert c["worst"] > 0.02 and "bar.shaft" in c["detail"]["worst_pair"]
    assert c["infeasible"]["priority"] == "P0"


def test_bar_pushed_into_the_thighs_fails_even_while_gripped():
    c = run(hb.hang("male", offset=(0.0, 0.08, 0.0)))["checks"]["prop.bar"]
    assert c["status"] == "FAIL" and "femur" in c["detail"]["worst_pair"]


def test_crossed_thighs_fail_self_collision():
    m = hb.build_model("male")
    root = (m.anth.landmarks["midh"], compose.IDENTITY)      # pelvis held level, both hips adduct
    frames = [(hb.both(hip_add=v), root) for v in (0.0, 2.0, 25.0)]
    c = run(hb.custom("male", frames))["checks"]["self"]
    assert c["status"] == "FAIL" and c["fail_frames"] == [[2, 2]]
    assert "femur.L" in c["detail"]["worst_pair"] and "femur.R" in c["detail"]["worst_pair"]


def test_allowed_pairs_still_have_a_depth_bound():
    allowed, mx = collision.self_allowance("thorax", "humerus.L")
    assert allowed and mx == 0.04
    assert collision.self_allowance("femur.L", "tibia.R") == (False, None)
    assert collision.self_allowance("femur.L", "tibia.L") == (True, None)


def test_shins_below_the_floor_fail_without_a_contact():
    m = hb.build_model("male")
    root = compose.feet_anchor(m, compose.zero_joints(), shift=(0, 0, -0.12))
    c = run(hb.custom("male", [({}, root)] * 2))["checks"]["floor"]
    assert c["status"] == "FAIL" and "tibia" in c["detail"]["worst_pair"]


# ------------------------------------------------------------------ bar against the legs (F1a review carry-over)

def test_bar_grazing_a_shin_by_three_millimetres_fails_although_other_props_allow_a_centimetre():
    """Barbell against a thigh or shank proxy: zero allowed overlap, contact or not."""
    from titere_motion.gates.common import th
    assert th("collision", "barbell_leg_overlap_max_m") == 0.0 and th("collision", "prop_overlap_max_m") == 0.01
    m = hb.build_model("male", hb.BAR60)
    d = m.forward(m.rest_qpos())
    g = m.mj.geom("tibia.L:shin").id
    shin = d.geom_xpos[g]
    r_shin = m.mj.geom_size[g][0]
    r_bar = m.props["bar"].data["geoms"][0][3]
    y = shin[1] - (r_shin + r_bar - 0.003)            # 3 mm into the front of the shin
    frames = [({}, compose.feet_anchor(m, compose.zero_joints()), {"bar": (np.array([0.0, y, shin[2]]),
                                                                       compose.IDENTITY)})] * 3
    c = run(hb.custom("male", frames, props=hb.BAR60))["checks"]["prop.bar"]
    assert c["status"] == "FAIL" and "tibia" in c["detail"]["worst_pair"]
    assert c["worst"] == pytest.approx(0.003, abs=5e-4) and c["infeasible"]["priority"] == "P0"


@pytest.mark.parametrize("prof", PROFILES)
def test_deadlift_pull_with_the_bar_through_the_knees_fails_during_the_pull(prof):
    """A deadlift-shaped pull: bar held in the hands on a vertical path over the midfoot while
    the knees travel forward of it. The bar enters the shins and knees during the pull (not at
    the floor, not at lockout)."""
    mo = hb.pull_through_knees(prof)
    c = run(mo)["checks"]["prop.bar"]
    assert c["status"] == "FAIL", c
    assert any(s in c["detail"]["worst_pair"] for s in ("tibia", "femur"))
    assert c["infeasible"]["priority"] == "P0"
    first, last = c["fail_frames"][0][0], c["fail_frames"][-1][1]
    assert 0 < first and last < mo.n - 1
