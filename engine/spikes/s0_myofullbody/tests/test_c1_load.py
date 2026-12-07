"""Criterion 1: the model loads, its inventory is known and its root floats."""

import mujoco
import pytest

from s0_myofullbody import model as fb


def test_inventory_counts(body):
    inv = fb.inventory(body)
    assert inv["nu"] == 416
    assert inv["njnt"] == 123
    assert inv["nbody"] == 104
    assert 60.0 < inv["total_mass_kg"] < 110.0
    assert inv["compile_s"] > 0.0


def test_root_is_floating_and_carries_pelvis_and_sacrum(body):
    m = body.model
    root = fb.root_body(m)
    assert m.jnt_type[m.body_jntadr[root]] == mujoco.mjtJoint.mjJNT_FREE
    for name in ("pelvis", "sacrum"):
        assert fb.is_ancestor(m, root, m.body(name).id)


def _spec_without_freejoint():
    spec = mujoco.MjSpec()
    b = spec.worldbody.add_body(name="pelvis", pos=[0, 0, 1])
    b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.1, 0, 0])
    c = b.add_body(name="thigh", pos=[0, 0, -0.1])
    c.add_joint(name="hip", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[1, 0, 0])
    c.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.05, 0, 0])
    return spec


def test_ensure_floating_root_adds_a_free_joint_when_missing():
    spec = _spec_without_freejoint()
    assert fb.ensure_floating_root(spec) is True
    m = spec.compile()
    assert m.jnt_type[m.body_jntadr[m.body("pelvis").id]] == mujoco.mjtJoint.mjJNT_FREE


def test_ensure_floating_root_leaves_an_existing_free_joint():
    spec = fb.build_spec()
    assert fb.ensure_floating_root(spec) is False


def test_ensure_floating_root_rejects_a_non_free_root_joint():
    spec = _spec_without_freejoint()
    spec.worldbody.first_body().add_joint(type=mujoco.mjtJoint.mjJNT_HINGE)
    with pytest.raises(ValueError):
        fb.ensure_floating_root(spec)
