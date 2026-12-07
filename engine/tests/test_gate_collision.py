"""Collision gate: the bar never passes through the legs; self-penetration outside the
allow-list fails; nothing sinks into the floor without a contact."""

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
