"""The scene says what each hand does and which muscles the grip favours; neither touches the motion."""

import dataclasses
import json
from functools import lru_cache

import jsonschema
import numpy as np
import pytest

from titere_motion import compile as compile_mod
from titere_motion import tables
from titere_motion.gates import Context
from titere_motion.motion import format as motion_format
from titere_motion.paths import SCHEMA_DIR
from titere_motion.scene import dumps_scene, export_scene

SCHEMA = json.loads((SCHEMA_DIR / "titere.scene-1.schema.json").read_text())
CURLS = {"supinated": "example_dumbbell_curl", "neutral": "example_dumbbell_curl_neutral", "pronated": "example_dumbbell_curl_pronated"}


@lru_cache(maxsize=None)
def compiled(slug, profile="male"):
    return compile_mod.compile_target(slug, profile)


def scene_of(motion):
    s = json.loads(dumps_scene(export_scene(motion)))
    jsonschema.validate(s, SCHEMA)
    return s


# ---------------------------------------------------------------- hands

@pytest.mark.parametrize("slug, left, right", [
    ("example_deadlift", ("fist", "prop.bar.shaft", 0.014), ("fist", "prop.bar.shaft", 0.014)),
    ("example_dead_hang", ("fist", "prop.rig.bar", 0.016), ("fist", "prop.rig.bar", 0.016)),
    ("example_cable_one_arm_curl", ("fist", "prop.cable.handle", 0.015), ("relaxed", None, None)),
    ("example_pushup", ("open", None, None), ("open", None, None))])
def test_a_hand_closes_on_what_it_holds_and_lies_flat_on_what_bears_it(slug, left, right):
    mo = compiled(slug).motion
    hands = scene_of(mo)["hands"]
    for s, (state, on, radius) in (("L", left), ("R", right)):
        (h,) = hands[s]
        assert h["frames"] == [0, mo.n - 1] and (h["state"], h.get("on"), h.get("radius")) == (state, on, radius)
        assert ("style" in h) == (state == "fist")


def test_the_grip_line_is_where_the_model_has_the_bar():
    mo = compiled("example_deadlift").motion
    hands, ctx = scene_of(mo)["hands"], Context(mo)
    for s in "LR":
        h, shape = hands[s][0], hands["shape"][s]
        body = ctx.model.segments[f"hand.{s}"]
        for i in (0, 60):
            R = ctx.xmat[i, body].reshape(3, 3)
            p, ax = ctx.xpos[i, body] + R @ h["point"], R @ h["axis"]
            bar, along = ctx.xpos[i, ctx.model.props["bar"].body], ctx.xmat[i, ctx.model.props["bar"].body].reshape(3, 3)[:, 0]
            assert np.linalg.norm(np.cross(p - bar, along)) < 0.002 and abs(ax @ along) > 0.999
            assert ax @ (R @ shape["thumb"]) > 0.9                      # it runs toward the thumb
            assert (R @ shape["palm"])[1] > 0.9                         # overhand: the palm faces the lifter


def test_a_contact_for_part_of_the_rep_gives_the_hand_two_states():
    mo = compiled("example_pushup").motion
    k = mo.n // 2
    cut = [dataclasses.replace(c, frames=[(0, k)]) if c.site == "palm_center.L" else c for c in mo.contacts]
    hands = scene_of(dataclasses.replace(mo, contacts=cut))["hands"]
    assert [(h["frames"], h["state"]) for h in hands["L"]] == [([0, k], "open"), ([k + 1, mo.n - 1], "relaxed")]
    assert len(hands["R"]) == 1


@pytest.mark.parametrize("style, left", [("hook", ("fist", "hook")), ("straps", ("fist", "straps")), ("relaxed", ("relaxed", None)),
                                         ("open", ("open", None))])
def test_the_spec_chooses_how_a_hand_is_drawn(style, left):
    mo = dataclasses.replace(compiled("example_deadlift").motion, grip={"style": {"L": style}})
    hands = scene_of(mo)["hands"]
    assert (hands["L"][0]["state"], hands["L"][0].get("style")) == left
    assert (hands["R"][0]["state"], hands["R"][0]["style"]) == ("fist", "full")


def test_a_style_that_does_not_suit_what_is_held_is_drawn_full():
    mo = compiled("example_cable_one_arm_curl").motion
    hands = scene_of(dataclasses.replace(mo, grip={"style": {"L": "hook", "R": "hook"}}))["hands"]
    assert hands["L"][0]["styles"] == ["full", "thumbless"] and hands["L"][0]["style"] == "full"
    assert hands["R"][0]["state"] == "relaxed"
    fist = scene_of(dataclasses.replace(mo, grip={"style": {"R": "full"}}))["hands"]["R"][0]
    assert fist["state"] == "fist" and "on" not in fist


def test_a_mixed_grip_shows_one_palm_each_way():
    mo = compiled("example_mixed_grip_deadlift").motion
    hands, ctx = scene_of(mo)["hands"], Context(mo)
    way = {s: (ctx.xmat[0, ctx.model.segments[f"hand.{s}"]].reshape(3, 3) @ hands["shape"][s]["palm"])[1] for s in "LR"}
    assert way["L"] > 0.9 and way["R"] < -0.9


# ---------------------------------------------------------------- muscles by the grip

def flexors(motion):
    """The elbow flexors of the phase that raises the load, as (group, role) in the scene's order."""
    phase = scene_of(motion)["muscles"][1]
    return [(g["group"], g["role"], g["position"]) for g in phase["groups"] if g["direction"] == "elbow_flex+"]


@pytest.mark.parametrize("kind, want", [
    ("supinated", [("biceps_brachii", "main"), ("brachialis", "main"), ("brachioradialis", "assist")]),
    ("neutral", [("brachialis", "main"), ("biceps_brachii", "assist"), ("brachioradialis", "assist")]),
    ("pronated", [("brachialis", "main"), ("biceps_brachii", "assist"), ("brachioradialis", "assist")])])
def test_the_same_curl_names_other_leaders_with_another_grip(kind, want):
    res = compiled(CURLS[kind])
    assert res.exit_code == 0 and res.qa["qa_green"]
    assert flexors(res.motion) == [(g, r, f"forearm_pro:{kind}") for g, r in want]


def test_each_arm_of_a_mixed_grip_has_its_own_roles():
    mo = compiled("example_dumbbell_curl").motion
    joints = {**mo.joints, "forearm_pro.R": np.full(mo.n, 60.0)}
    groups = [g for g in scene_of(dataclasses.replace(mo, joints=joints))["muscles"][1]["groups"] if g["direction"] == "elbow_flex+"]
    biceps = {tuple(g["segments"]): g["role"] for g in groups if g["group"] == "biceps_brachii"}
    assert biceps == {("humerus.L",): "main", ("humerus.R",): "assist"}


def test_every_role_of_the_table_has_a_source_and_covers_its_groups():
    tab = tables.load("muscle_groups")
    with_roles = {k: e for k, e in tab["entries"].items() if "roles" in e}
    assert set(with_roles) == {"elbow_flex+"}
    for e in with_roles.values():
        cases = e["roles"]["cases"]
        for c in cases:
            assert c["source"] and c["why"] and {g["group"] for g in c["groups"]} == {g["group"] for g in e["groups"]}
            assert {g["role"] for g in c["groups"]} == {"main", "assist"}
        edges = sorted((c.get("min", -999), c.get("max", 999)) for c in cases)
        assert edges[0][0] == -999 and edges[-1][1] == 999 and all(a[1] == b[0] for a, b in zip(edges, edges[1:]))
    assert "%" not in json.dumps(tab)                                   # no percentages of activation


def test_the_brachioradialis_leads_in_no_position_while_the_studies_disagree():
    roles = tables.load("muscle_groups")["entries"]["elbow_flex+"]["roles"]
    assert {r["role"] for c in roles["cases"] for r in c["groups"] if r["group"] == "brachioradialis"} == {"assist"}
    assert all("disagree" in c["why"] for c in roles["cases"])
    assert "Kleiber 2015 found no significant change of the biceps" in roles["note"] and "lowered" in roles["note"]


def test_groups_without_a_rule_carry_no_role_and_the_first_table_stays():
    old, new = tables.load("muscle_groups", 1), tables.load("muscle_groups", 2)
    assert {k for k in old["entries"] if old["entries"][k] != new["entries"][k]} == {"elbow_flex+"}
    groups = [g for ph in scene_of(compiled("example_deadlift").motion)["muscles"] for g in ph["groups"]]
    assert groups and all(("role" in g) == ("position" in g) == (g["direction"] == "elbow_flex+") for g in groups)


def test_the_hands_leave_the_compiled_motion_alone():
    mo = compiled("example_deadlift").motion
    before = motion_format.dumps(mo)
    export_scene(mo)
    assert motion_format.dumps(mo) == before and "hands" not in json.loads(before) and "grip" not in json.loads(before)
