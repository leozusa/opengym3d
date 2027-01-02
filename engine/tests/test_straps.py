"""Bodies hung from a fixed bar with their feet down, and straps: the examples are green and look like the exercise, a
strap only pulls and only when it is taut, and what would need it to push is red."""

import copy

import numpy as np
import pytest
from supported import PROFILES, at, changed, check_green_and_steady, check_valid, context, spec

from titere_motion import scene, sheet
from titere_motion.gates import Context, balance, collision, contact
from titere_motion.gates import supports as gate
from titere_motion.physics import supports as physics

ROWS = ("example_inverted_row", "example_inverted_row_heels_raised", "example_suspended_row")
STRAPS = ("example_suspended_row", "example_suspended_pushup", "example_suspended_split_squat")
EXAMPLES = ROWS[:2] + STRAPS
UP = np.array([0.0, 0.0, 1.0])


@pytest.mark.parametrize("slug", EXAMPLES)
def test_example_is_valid(slug):
    check_valid(slug)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("slug", EXAMPLES)
def test_example_is_green_and_steady(slug, profile):
    check_green_and_steady(slug, profile)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("slug", ROWS)
def test_a_row_is_a_straight_body_pulled_up_to_its_hands(slug, profile):
    ctx = context(slug, profile)
    sh, neck, hip, ankle = (ctx.body_pos(b) for b in ("humerus.L", "head", "femur.L", "talus.L"))
    a, b = (neck - hip)[:, 1:], (hip - ankle)[:, 1:]
    bend = np.degrees(np.arccos(np.sum(a * b, axis=1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)))
    assert bend.max() < 16.0                                               # neither sags nor pikes
    hang, top = at(ctx, "hang"), at(ctx, "top")
    assert ctx.measures()["elbow_flex.L"][hang] < 15.0 and ctx.measures()["elbow_flex.L"][top] > 90.0
    hand = ctx.site("palm_center.L")
    assert sh[hang, 2] < hand[hang, 2] - 0.3                               # it hangs under them
    assert np.linalg.norm(hand[top] - sh[top]) < np.linalg.norm(hand[hang] - sh[hang]) - 0.15


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("slug", STRAPS)
def test_the_straps_are_taut_and_pull_along_themselves(slug, profile):
    ctx = context(slug, profile)
    ends = [c for c in ctx.motion.contacts if c.on.startswith(("prop.straps.", "prop.strap."))]
    assert ends
    for i in range(0, ctx.motion.n, 5):
        pulls = [p for p in gate.points(ctx, i) if p.mu == 0.0]
        assert len(pulls) == len(ends)
        for c, p in zip(ends, pulls):
            tied, length = ctx.tether(c, i)
            v = tied - ctx.site(c.site)[i]
            assert abs(np.linalg.norm(v) - length) < 0.002
            assert np.allclose(p.normal, v / np.linalg.norm(v), atol=1e-9)


def test_a_slack_strap_is_no_support():
    """5 cm longer, the straps hang loose where the hands are: red."""
    mo = copy.deepcopy(context("example_suspended_row", "male").motion)
    for side in "LR":
        mo.props["straps"].pop("length_m", None)
        mo.props["straps"][f"{side}.length_m"] = 1.30
    got = contact.run(Context(mo))["checks"]
    strap = {k: c for k, c in got.items() if k.startswith("strap.")}
    assert len(strap) == 2 and all(c["status"] == "FAIL" and c["detail"]["slack_frames"] == mo.n for c in strap.values())


def test_a_row_without_its_straps_falls():
    ctx = context("example_suspended_row", "male")
    mo = copy.deepcopy(ctx.motion)
    mo.contacts = [c for c in mo.contacts if c.prop != "straps"]
    assert balance.run(Context(mo))["checks"]["com_support"]["status"] == "FAIL"


def test_a_strap_that_would_have_to_push_holds_nothing():
    """A body leaning back from its heels: a strap tied ahead and above holds it, one tied under the hands cannot."""
    heels = [physics.Point(0, np.array([x, 0.0, 0.0]), UP) for x in (-0.1, 0.1)]
    hand = np.array([0.0, 1.0, 1.0])
    def strap(tied):
        v = np.asarray(tied, float) - hand
        return [physics.Point(0, hand, v / np.linalg.norm(v), 1.0, 0.0)]
    above, under = (physics.region(heels + strap(t), 700.0, 1e9) for t in ((0.0, 0.5, 2.3), (0.0, 1.0, 0.0)))
    assert above[:, 1].max() > 0.5
    assert under[:, 1].max() < 1e-6


def test_straps_tied_under_the_hands_do_not_compile():
    def low(doc):
        doc["props"]["straps"].update(height={"v": 0.5, "unit": "m"}, length={"v": 0.75, "unit": "m"})
    assert not changed("example_suspended_row", low).qa["qa_green"]


def test_a_strap_through_the_body_is_red():
    """Tied behind the head instead of ahead of the feet, the straps cross the trunk."""
    mo = copy.deepcopy(context("example_suspended_pushup", "male").motion)
    pos = mo.prop_poses["straps"][0]
    pos[:, 1] += 1.6
    assert collision.run(Context(mo))["checks"]["line.straps"]["status"] == "FAIL"


@pytest.mark.parametrize("change, message", [
    (lambda c: c.update(lock="full"), "lock 'position'"),
    (lambda c: c.update(phase=["hang"]), "a strap is held the whole rep"),
    (lambda c: c.update(at={"lateral": {"v": 0.1, "unit": "m"}}), "goes where the strap lets it"),
    (lambda c: c.update(site=["sole.L", "sole.R"]), "takes palm_center"),
])
def test_what_a_strap_cannot_do_is_refused(change, message):
    from titere_motion.solver import support_props
    doc = spec("example_suspended_row")
    change(next(c for c in doc["contacts"] if c["on"] == "prop.straps.handles"))
    assert any(message in m for m in support_props.problems(doc))


def test_drawn_in_the_scene_and_on_the_sheet():
    ctx = context("example_suspended_row", "male")
    doc = scene.export_scene(ctx.motion)
    lines = [e for e in doc["lines"] if e["prop"] == "straps"]
    assert [e["name"] for e in lines] == ["strap.L", "strap.R"] and all(len(e["points"]) == ctx.motion.n for e in lines)
    assert len(gate.strap_lines(ctx, 0)) == 2
    assert sheet.render(ctx.motion, frames=[0]).startswith(b"\x89PNG")


def test_a_strap_through_another_prop_is_red():
    ctx = context("example_suspended_row", "male")
    mo = copy.deepcopy(ctx.motion)
    _, _, a, b = gate.strap_lines(ctx, 0)[0]
    mo.props["box"] = {"kind": "box", "height_m": 0.3, "width_m": 0.5, "length_m": 0.3}
    for off, status in ((np.zeros(3), "FAIL"), (np.array([0.0, 1.5, 0.0]), "PASS")):
        mo.prop_poses["box"] = (np.tile(0.5 * (a + b) + [0.0, 0.0, 0.15] + off, (mo.n, 1)), np.tile([1.0, 0.0, 0.0, 0.0], (mo.n, 1)))
        got = collision.run(Context(mo))["checks"]["line.straps"]
        assert got["status"] == status
    assert "prop.box" in collision_pair(mo, a, b)


def collision_pair(mo, a, b):
    mo.prop_poses["box"] = (np.tile(0.5 * (a + b) + [0.0, 0.0, 0.15], (mo.n, 1)), mo.prop_poses["box"][1])
    return collision.run(Context(mo))["checks"]["line.straps"]["detail"]["worst_pair"]
