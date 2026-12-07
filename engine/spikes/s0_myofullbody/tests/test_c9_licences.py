"""Criterion 9: provenance of every MyoFullBody part and its upstream licence."""

from s0_myofullbody import licences


def test_every_part_of_the_model_has_a_recorded_upstream():
    parts = {p for u in licences.UPSTREAM for p in u["parts"]}
    assert {"torso", "legs", "arms", "hands", "head"} <= parts


def test_every_upstream_records_its_licence_text_and_source():
    for u in licences.UPSTREAM:
        assert u["url"].startswith("https://")
        assert u["licence"] and u["quote"]
        assert isinstance(u["commercial_use"], bool)


def test_myofullbody_is_blocked_for_commercial_use_by_the_arm_model():
    verdict = licences.commercial_verdict("myofullbody")
    assert verdict["blocked"] is True
    assert [u["name"] for u in verdict["blockers"]] == ["MoBL-ARMS Upper Extremity Dynamic Model"]


def test_legs_and_lumbar_spine_alone_are_commercially_usable():
    verdict = licences.commercial_verdict(parts={"legs", "torso", "head"})
    assert verdict["blocked"] is False
