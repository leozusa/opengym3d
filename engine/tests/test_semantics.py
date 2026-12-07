"""Checks a JSON Schema cannot express: references, timing, ROM, loop closure, review freshness."""

import copy

import pytest

from conftest import SPEC, TPL_BASE, TPL_CHILD
from titere_motion import semantic
from titere_motion.validate import validate_file
from titere_motion.paths import SpecRoot


def full(**changes):
    doc = copy.deepcopy(TPL_BASE)
    for k in ("template", "version"):
        doc.pop(k)
    doc.update({"slug": "demo", "rev": 1, "review": {"status": "draft"}})
    doc.update(copy.deepcopy(changes))
    return doc


def errs(doc):
    return semantic.check(doc).errors


def test_fixture_is_clean():
    rep = semantic.check(full())
    assert rep.errors == []


def test_phase_durations_must_sum_to_one():
    doc = full()
    doc["phases"][0]["dur"] = 0.05
    assert "phase durations sum to 0.95, expected 1" in errs(doc)


def test_phase_refers_to_unknown_keypose():
    doc = full()
    doc["phases"][1]["to"] = "deep"
    assert "phase 2 refers to unknown keypose 'deep'" in errs(doc)


def test_hold_must_continue_from_previous_pose():
    doc = full(phases=[{"hold": "top", "dur": 0.2}, {"hold": "bottom", "dur": 0.3}, {"to": "top", "dur": 0.5}])
    assert "phase 2 holds 'bottom' but phase 1 ends at 'top'" in errs(doc)


def test_loop_must_close():
    doc = full(phases=[{"hold": "top", "dur": 0.2}, {"to": "bottom", "dur": 0.8}])
    assert "loop not closed: the rep starts at 'top' and ends at 'bottom'" in errs(doc)


def test_unused_keypose_is_a_warning():
    doc = full()
    doc["keyposes"]["mid"] = {"targets": {"knee_flex": 50}}
    rep = semantic.check(doc)
    assert rep.errors == [] and "keypose 'mid' is not used by any phase" in rep.warnings


def test_unknown_site_and_bad_side():
    doc = full(contacts=[{"site": "elbow_tip.L", "on": "floor", "phase": "all"},
                         {"site": "sole", "on": "floor", "phase": "all"}])
    e = errs(doc)
    assert "contact 1: unknown site 'elbow_tip.L'" in e
    assert "contact 2: unknown site 'sole'" in e


def test_contact_on_undeclared_prop():
    doc = full(contacts=[{"site": "palm_center.L", "on": "prop.bar.shaft", "phase": "all"}])
    assert "contact 1: prop 'bar' is not declared in props" in errs(doc)
    doc["props"] = {"bar": {"kind": "barbell"}}
    assert errs(doc) == []


def test_contact_phase_must_name_keyposes():
    doc = full(contacts=[{"site": "sole.L", "on": "floor", "phase": ["top", "lift"]}])
    assert "contact 1: phase refers to unknown keypose 'lift'" in errs(doc)


def test_unknown_muscle_and_double_role():
    doc = full(muscles={"primary": ["quadriceps", "quads"], "secondary": ["quadriceps"]})
    e = errs(doc)
    assert "unknown muscle 'quads'" in e
    assert "muscle 'quadriceps' is listed as both primary and secondary" in e


def test_unknown_target_name():
    doc = full()
    doc["keyposes"]["top"]["targets"]["knee_flx"] = 3
    assert "keypose 'top': unknown target 'knee_flx'" in errs(doc)


def test_prop_targets_need_a_declared_prop_and_an_axis():
    doc = full(props={"bar": {"kind": "barbell", "plate_radius": {"v": 0.225, "unit": "m"}}})
    doc["keyposes"]["bottom"]["targets"]["prop.bar.z"] = "plate_radius"
    assert errs(doc) == []
    doc["keyposes"]["bottom"]["targets"]["prop.bar.w"] = 1
    doc["keyposes"]["bottom"]["targets"]["prop.plate.z"] = 1
    e = errs(doc)
    assert "keypose 'bottom': unknown target 'prop.bar.w'" in e
    assert "keypose 'bottom': prop 'plate' is not declared in props" in e


def test_string_target_must_resolve():
    doc = full(props={"bar": {"kind": "barbell"}})
    doc["keyposes"]["bottom"]["targets"]["prop.bar.z"] = "plate_radius"
    assert "keypose 'bottom': target 'prop.bar.z' refers to 'plate_radius', which is not defined" in errs(doc)
    doc["params"]["plate_radius"] = {"v": 0.2, "unit": "m"}
    assert errs(doc) == []


@pytest.mark.parametrize("target,msg", [
    (170, "keypose 'bottom': knee_flex 170 is outside the anatomical limit [-5, 150] deg"),
    ({"min": -20}, "keypose 'bottom': knee_flex min -20 is outside the anatomical limit [-5, 150] deg"),
    ({"v": 151}, None),
    ({"min": 90, "max": 80}, "keypose 'bottom': knee_flex min 90 > max 80"),
    ({"v": 70, "min": 80}, "keypose 'bottom': knee_flex v 70 is outside its own [min, max]"),
])
def test_keypose_targets_respect_rom(target, msg):
    doc = full()
    doc["keyposes"]["bottom"]["targets"]["knee_flex"] = target
    e = errs(doc)
    assert (e == []) if msg is None else (msg in e), e


def test_technique_window_breach_is_a_warning_not_an_error():
    doc = full()
    doc["keyposes"]["bottom"]["targets"]["trunk_incl"] = {"v": 70}
    rep = semantic.check(doc, family=["squat.barbell_back"])
    assert rep.errors == []
    assert any("technique window" in w and "trunk_incl" in w for w in rep.warnings)


def test_rep_duration_is_required_in_seconds():
    doc = full()
    del doc["params"]["rep_duration"]
    assert "params.rep_duration is required (unit s)" in errs(doc)
    doc["params"]["rep_duration"] = {"v": 3, "unit": "deg"}
    assert "params.rep_duration must be in s, not deg" in errs(doc)


def test_quantity_inside_its_own_bounds():
    doc = full()
    doc["params"]["stance_width"] = {"v": 3.0, "unit": "hip_width", "max": 2.0}
    assert "params.stance_width: v 3.0 is outside its own [min, max]" in errs(doc)


def test_block_review_may_only_be_draft():
    doc = full(review={"status": "qa_green", "motion_key": "a" * 64})
    assert "review: a qa_green status must be recorded per profile (review.profiles)" in errs(doc)


def test_stale_review_falls_back(make_root):
    """A physio sign-off is bound to a motion_key; once the spec changes, it is stale."""
    from titere_motion import resolve
    root = make_root(templates=[TPL_BASE, TPL_CHILD], specs=[SPEC])
    r = resolve.resolve_slug("demo_squat", [SpecRoot(root)])
    good = r.motion_key("male")
    spec = copy.deepcopy(SPEC)
    spec["review"] = {"profiles": {"male": {"status": "physio_approved", "reviewer": "pt",
                                            "date": "2026-12-07", "motion_key": good}}}
    root = make_root(templates=[TPL_BASE, TPL_CHILD], specs=[spec], name="ok")
    assert validate_file(root / "specs" / "demo_squat.json", [SpecRoot(root)]).errors == []
    spec["params"]["grip"]["half_width"]["v"] = 1.9
    root = make_root(templates=[TPL_BASE, TPL_CHILD], specs=[spec], name="stale")
    e = validate_file(root / "specs" / "demo_squat.json", [SpecRoot(root)]).errors
    assert any("review.profiles.male: motion_key is stale" in x and "back to qa_green" in x for x in e), e


def test_residual_dof_must_exist():
    doc = full(residuals={"knee_flex.L": [[0.5, 1.0]], "elbow_twist.R": [[0.5, 1.0]]})
    assert errs(doc) == ["residuals: unknown DOF 'elbow_twist.R'"]
