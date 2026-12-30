"""Per-profile hard keypose targets (the studio's ring corrections) and sided measure names."""

import copy

from conftest import TPL_BASE
from titere_motion import schema, semantic
from titere_motion.quantities import for_profile


def spec_doc(targets):
    doc = copy.deepcopy(TPL_BASE)
    for k in ("template", "version"):
        doc.pop(k)
    doc.update({"slug": "demo", "rev": 1, "review": {"status": "draft"}})
    doc["keyposes"]["bottom"]["targets"].update(copy.deepcopy(targets))
    return doc


HARD = {"knee_flex": {"v": 100, "w": 0.8, "by_profile": {"male": {"v": 95, "unit": "deg"}}}}


def test_schema_accepts_a_per_profile_hard_target_and_sided_names():
    assert schema.validate_document(spec_doc(HARD)) == []
    sided = {"knee_flex.L": {"by_profile": {"female": {"v": 90, "unit": "deg"}}}}
    assert schema.validate_document(spec_doc(sided)) == []


def test_schema_refuses_unknown_profiles_and_bad_entries():
    for bad in ({"other": {"v": 90, "unit": "deg"}}, {"male": 90}, {"male": {"unit": "deg"}},
                {"male": {"v": 90, "unit": "deg", "w": 0.5}}):
        doc = spec_doc({"knee_flex": {"v": 100, "by_profile": bad}})
        assert schema.validate_document(doc), bad


def test_for_profile_swaps_in_the_hard_target_and_drops_the_map():
    doc = spec_doc(HARD)
    male, female = for_profile(doc, "male"), for_profile(doc, "female")
    assert male["keyposes"]["bottom"]["targets"]["knee_flex"] == {"v": 95}      # hard: no weight
    assert female["keyposes"]["bottom"]["targets"]["knee_flex"] == {"v": 100, "w": 0.8}
    assert "by_profile" in doc["keyposes"]["bottom"]["targets"]["knee_flex"]    # input unchanged


def test_a_target_that_only_exists_for_one_profile_is_absent_for_the_other():
    doc = spec_doc({"knee_flex.L": {"by_profile": {"female": {"v": 90, "unit": "deg"}}}})
    assert for_profile(doc, "female")["keyposes"]["bottom"]["targets"]["knee_flex.L"] == {"v": 90}
    assert "knee_flex.L" not in for_profile(doc, "male")["keyposes"]["bottom"]["targets"]


def test_each_per_profile_target_gets_the_anatomical_range_check():
    doc = spec_doc({"knee_flex": {"v": 100, "by_profile": {"female": {"v": 400, "unit": "deg"}}}})
    errs = semantic.check(doc).errors
    assert any("knee_flex" in e and "400" in e for e in errs), errs
    assert semantic.check(spec_doc(HARD)).errors == []


def test_a_per_profile_target_must_be_in_the_measures_unit():
    doc = spec_doc({"knee_flex": {"v": 100, "by_profile": {"male": {"v": 90, "unit": "m"}}}})
    assert any("knee_flex" in e and "unit" in e for e in semantic.check(doc).errors)
