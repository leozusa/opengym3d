"""Compiled motion format titere.compiled/1: round trip, byte stability, validation."""

import json

import numpy as np
import pytest

import handbuilt as hb
from titere_motion.motion import FORMAT, MotionFormatError, dumps, load, loads, save


def test_round_trip_keeps_every_field_and_the_bytes(tmp_path):
    mo = hb.hang("male")
    mo.motion_key = "k" * 64
    mo.phases = [hb.Phase("hold", "lockout", (0, 4)), hb.Phase("to", "floor", (5, 9))]
    p = save(mo, tmp_path / "m.json")
    back = load(p)
    assert dumps(back) == dumps(mo)
    assert p.read_text() == dumps(mo) + "\n"
    assert back.n == mo.n and back.fps == mo.fps and back.props == mo.props
    assert np.array_equal(back.prop_poses["bar"][0], mo.prop_poses["bar"][0])
    assert [c.site for c in back.contacts] == [c.site for c in mo.contacts]
    assert back.keypose_frames() == {"lockout": [0, 1, 2, 3, 4], "floor": [9]}
    doc = json.loads(p.read_text())
    assert doc["format"] == FORMAT and len(doc["joints"]) == 45


def _doc():
    return json.loads(dumps(hb.standing("male", 3)))


@pytest.mark.parametrize("mutate,message", [
    (lambda d: d.update(format="opengym3d-motion/1"), "format"),
    (lambda d: d["joints"].pop("knee_flex.L"), "missing"),
    (lambda d: d["joints"].update({"tail_wag": [0, 0, 0]}), "unknown"),
    (lambda d: d["root"]["quat"].__setitem__(0, [2, 0, 0, 0]), "unit quaternions"),
    (lambda d: d["root"]["pos"].pop(), "shape"),
    (lambda d: d["contacts"][0].update(frames=[[0, 7]]), "outside"),
    (lambda d: d["contacts"][0].update(on="prop.ghost.shaft"), "unknown surface"),
    (lambda d: d.update(fps=0), "fps"),
    (lambda d: d.update(props={"bar": {"kind": "barbell", "mass_kg": 60}}), "without poses"),
    (lambda d: d.update(balance={"com_over": "midfoot"}), "tol_H"),
    (lambda d: d.update(balance={"com_over": "the_moon", "tol_H": 0.03}), "com_over"),
])
def test_invalid_motions_are_rejected(mutate, message):
    d = _doc()
    mutate(d)
    with pytest.raises(MotionFormatError, match=message):
        loads(json.dumps(d))


def test_the_spec_balance_block_round_trips():
    """balance {com_over, tol_H} of the spec is carried so the balance gate can judge it."""
    import dataclasses
    mo = dataclasses.replace(hb.standing("male", 3), balance={"com_over": "midfoot", "tol_H": 0.03})
    back = loads(dumps(mo))
    assert back.balance == {"com_over": "midfoot", "tol_H": 0.03}
    assert json.loads(dumps(mo))["balance"] == {"com_over": "midfoot", "tol_H": 0.03}
    assert "balance" not in json.loads(dumps(hb.standing("male", 3)))       # absent when not declared
