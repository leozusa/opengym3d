"""Criterion 5: a barbell capsule against the leg collision proxies (mj_geomDistance)."""

import numpy as np
import pytest

from s0_myofullbody import collision


@pytest.fixture(scope="module")
def scene():
    return collision.BarScene.load()


def test_bar_through_the_shin_has_negative_distance(scene):
    q = scene.body.standing_qpos()
    centre = scene.shin_axis_point(q, height=0.20)
    d = scene.bar_clearance(q, centre)
    assert d["min_m"] < -0.01
    assert d["closest_body"].startswith("tibia")


def test_bar_3cm_in_front_of_the_shin_has_positive_3cm_distance(scene):
    q = scene.body.standing_qpos()
    centre = scene.in_front_of_shin(q, height=0.20, gap=0.03)
    d = scene.bar_clearance(q, centre)
    assert d["min_m"] == pytest.approx(0.03, abs=0.002)


def test_bar_radius_is_1_4_cm(scene):
    assert scene.bar_radius == pytest.approx(0.014)


def test_bar_far_away_is_clear_of_every_leg_geom(scene):
    q = scene.body.standing_qpos()
    d = scene.bar_clearance(q, np.array([0.0, -1.0, 0.5]))
    assert d["min_m"] > 0.5


def test_inventory_lists_collision_geoms_per_segment(scene):
    inv = collision.inventory(scene.body.model)
    for seg in ("tibia_r", "femur_r", "torso", "pelvis", "calcn_r", "humerus_r", "head"):
        assert inv[seg], seg
    assert "scapula_r" not in inv  # no collision proxy on the scapula


def test_rest_pose_overlaps_are_listed_so_they_can_be_allowed(scene):
    """At quiet standing several proxy pairs overlap (trunk-arm, trunk-pelvis, elbow);
    a self-penetration gate must start from this allow-list, not from zero."""
    pen = collision.rest_penetrations(scene.body, scene.body.standing_qpos())
    pairs = {tuple(sorted(p["bodies"])) for p in pen}
    assert ("humerus_r", "torso") in pairs
    assert not any("femur_l" in p and "femur_r" in p for p in pairs)


def test_whole_body_com_ignores_the_bar_body(scene):
    from s0_myofullbody import model as fb

    q = scene.body.standing_qpos()
    m = scene.body.model
    assert m.body(fb.root_body(m)).name == "Full Body"
    assert abs(scene.body.com(q)[2] - 0.94) < 0.05
