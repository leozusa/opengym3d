"""Criterion 4 (public half): every model muscle belongs to one anatomical group.

The product mapping from these groups to a product's muscle taxonomy is kept
out of this repository; `check_mapping` is the generic totality check it uses.
"""

import pytest
from myo_sim.physics.muscle_groups import MUSCLE_FMG

from s0_myofullbody import muscles


def test_every_model_muscle_has_exactly_one_anatomical_group(body):
    names = muscles.model_muscles(body.model)
    assert len(names) == 416
    table = muscles.group_table(body.model)
    assert set(table) == set(names)
    assert all(g in muscles.GROUPS for g in table.values())


def test_unknown_muscle_name_is_an_error():
    with pytest.raises(KeyError):
        muscles.group_of("not_a_muscle_r")


@pytest.mark.parametrize(
    "fmg,group",
    [("Knee-Extensor", "quadriceps"), ("Thigh-Hamstring", "hamstrings"),
     ("Hip-Extensor", None)],
)
def test_groups_agree_with_the_upstream_functional_hint(body, fmg, group):
    if group is None:  # glmed3 is listed as a hip extensor upstream; check the gluteus maximus only
        for name in muscles.model_muscles(body.model):
            if muscles.base_name(name).startswith("glmax"):
                assert muscles.group_of(name) == "gluteus_maximus"
        return
    for name in muscles.model_muscles(body.model):
        if MUSCLE_FMG.get(muscles.base_name(name)) == fmg:
            assert muscles.group_of(name) == group, name


def test_side_is_read_from_the_name():
    assert muscles.side_of("glmax1_r") == "r"
    assert muscles.side_of("DELT1") == "r"  # right arm muscles carry no suffix
    assert muscles.side_of("DELT1_l") == "l"
    assert muscles.base_name("DELT1_l") == "DELT1"
    assert muscles.base_name("QL_post_I.2-L4_r") == "QL_post_I.2-L4"


def test_check_mapping_reports_dropped_and_unknown_muscles():
    model = ["a_r", "b_r", "c_r"]
    mapping = {"a_r": {"code": "X"}, "b_r": {"code": None, "unmapped_reason": "no code"},
               "zz": {"code": "Y"}}
    report = muscles.check_mapping(model, mapping, codes=["X", "Y", "Z"])
    assert report["missing"] == ["c_r"]
    assert report["unknown"] == ["zz"]
    assert report["total"] is False
    assert report["covered_codes"] == ["X"]
    assert report["uncovered_codes"] == ["Y", "Z"]


def test_check_mapping_requires_a_reason_for_unmapped():
    report = muscles.check_mapping(["a"], {"a": {"code": None}}, codes=["X"])
    assert report["unmapped_without_reason"] == ["a"]
    assert report["total"] is False
