"""Per-profile quantities: a load (or any quantity) may differ between the male and female
reference profiles (owner decision T15: intermediate-moderate loads per profile)."""

import copy

import pytest

from conftest import SPEC, TPL_BASE
from titere_motion import paths, resolve, schema, semantic
from titere_motion.quantities import for_profile
from titere_motion.solver import problem as pm

ROOTS = paths.discover(None, env={})


def spec_doc(**changes):
    doc = copy.deepcopy(TPL_BASE)
    for k in ("template", "version"):
        doc.pop(k)
    doc.update({"slug": "demo", "rev": 1, "review": {"status": "draft"}})
    doc.update(copy.deepcopy(changes))
    return doc


LOAD = {"bar": {"kind": "barbell", "mass": {"v": 60, "unit": "kg", "by_profile": {"male": 60, "female": 40}}}}


def test_schema_accepts_a_per_profile_value_on_a_quantity():
    assert schema.validate_document(spec_doc(props=LOAD)) == []


@pytest.mark.parametrize("bad", [{"other": 40}, {"female": "40"}, {}])
def test_schema_refuses_unknown_profiles_and_non_numbers(bad):
    props = copy.deepcopy(LOAD)
    props["bar"]["mass"]["by_profile"] = bad
    assert schema.validate_document(spec_doc(props=props))


def test_each_per_profile_value_gets_the_sign_and_unit_checks():
    props = copy.deepcopy(LOAD)
    props["bar"]["mass"]["by_profile"]["female"] = -5
    assert "props.bar.mass.by_profile.female: mass -5 kg is negative" in semantic.check(spec_doc(props=props)).errors
    params = {"rep_duration": {"v": 3.0, "unit": "s"},
              "stance_width": {"v": 1.2, "unit": "hip_width", "max": 1.5, "by_profile": {"female": 1.6}}}
    errs = semantic.check(spec_doc(params=params)).errors
    assert "params.stance_width.by_profile.female: v 1.6 is outside its own [min, max]" in errs


def test_for_profile_picks_the_profiles_value_and_falls_back_to_v():
    doc = spec_doc(props=LOAD, params={"rep_duration": {"v": 3.0, "unit": "s", "by_profile": {"female": 3.5}}})
    male, female = for_profile(doc, "male"), for_profile(doc, "female")
    assert male["props"]["bar"]["mass"] == {"v": 60, "unit": "kg"}
    assert female["props"]["bar"]["mass"] == {"v": 40, "unit": "kg"}
    assert male["params"]["rep_duration"] == {"v": 3.0, "unit": "s"}
    assert female["params"]["rep_duration"] == {"v": 3.5, "unit": "s"}
    assert "by_profile" in doc["props"]["bar"]["mass"]          # the input is not changed


def test_the_solver_problem_uses_the_profiles_load():
    res = resolve.resolve_slug("example_deadlift", ROOTS)
    doc = copy.deepcopy(res.doc)
    doc["props"]["bar"]["mass"] = {"v": 60, "unit": "kg", "by_profile": {"male": 60, "female": 40}}
    res = resolve.resolve_doc(doc, ROOTS)
    assert pm.build(res, "male").props["bar"]["mass_kg"] == 60.0
    assert pm.build(res, "female").props["bar"]["mass_kg"] == 40.0
    assert pm.build(res, "female").model.props["bar"].mass_kg == 40.0
