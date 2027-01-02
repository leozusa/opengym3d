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


# --- every degree target is bounded (owner policy T4, design section 7) -------------------

def standing(**changes):
    doc = full(**changes)
    doc["params"]["posture"] = "standing"
    return doc


def test_impossible_anatomy_is_an_error_not_a_pass():
    doc = standing()
    doc["keyposes"]["bottom"]["targets"].update(
        {"knee_valgus": 45, "scap_elev": 90, "pelvis_tilt": 120, "trunk_incl": 170})
    e = errs(doc)
    for m in ("knee_valgus", "scap_elev", "pelvis_tilt", "trunk_incl"):
        assert any(x.startswith(f"keypose 'bottom': {m} ") for x in e), (m, e)


def test_degree_target_without_a_limit_fails(monkeypatch):
    from titere_motion import skeleton
    monkeypatch.setitem(skeleton.MEASURES, "spine_twist", {"unit": "deg", "description": "test only"})
    doc = full()
    doc["keyposes"]["bottom"]["targets"]["spine_twist"] = 5
    assert "keypose 'bottom': spine_twist has no anatomical limit or sanity range" in errs(doc)


def test_stature_fraction_targets_are_not_degree_checked():
    doc = full()
    doc["keyposes"]["bottom"]["targets"]["hip_height"] = {"v": 0.3, "w": 0.5}
    assert errs(doc) == []


def test_segment_inclination_sanity_depends_on_posture():
    doc = standing()
    doc["keyposes"]["bottom"]["targets"]["trunk_incl"] = -90
    assert any("trunk_incl -90 is outside the standing sanity range" in x for x in errs(doc))
    doc["params"]["posture"] = "supine_bench"
    doc["contacts"].append({"site": "sacrum", "on": "floor", "lock": "position"})
    assert errs(doc) == []
    doc["keyposes"]["bottom"]["targets"]["body_incl"] = 95
    assert any("body_incl 95 is outside the sanity range [-90, 90] deg" in x for x in errs(doc))


@pytest.mark.parametrize("family,kind", [(["squat.barbell_back", "stance.standing"], "error"),
                                         (["hinge.barbell_floor", "stance.standing"], "error"),
                                         (["raise.lateral", "stance.standing"], "warning"),
                                         ([], "warning")])
def test_knee_valgus_over_ten_is_a_warning_or_a_failure_by_archetype(family, kind):
    doc = standing()
    doc["keyposes"]["bottom"]["targets"]["knee_valgus"] = {"max": 14}
    rep = semantic.check(doc, family=family)
    hits = [x for x in (rep.errors if kind == "error" else rep.warnings) if "knee_valgus" in x and "10 deg" in x]
    assert hits, (rep.errors, rep.warnings)
    other = rep.warnings if kind == "error" else rep.errors
    assert not [x for x in other if "knee_valgus" in x and "10 deg" in x]
    doc["keyposes"]["bottom"]["targets"]["knee_valgus"] = {"max": 8}
    rep = semantic.check(doc, family=family)
    assert not [x for x in rep.errors + rep.warnings if "knee_valgus" in x]


def test_wrist_extension_limit_depends_on_grip_or_palm_support():
    """A flat-palm push-up needs ~75-90 deg of wrist extension; a loaded grip is held to 70."""
    doc = full(contacts=[{"site": ["palm_center.L", "palm_center.R"], "on": "floor", "lock": "full",
                          "orient": {"fingers": "forward"}, "phase": "all"}])
    doc["keyposes"]["bottom"]["targets"]["wrist_ext"] = {"v": 85, "w": 0.3}
    doc["keyposes"]["top"]["targets"]["wrist_flex"] = -90
    assert errs(doc) == []
    doc["props"] = {"mat": {"kind": "mat"}}
    doc["contacts"][0]["on"] = "prop.mat.surface"
    assert errs(doc) == []
    doc["props"] = {"bar": {"kind": "barbell"}}
    doc["contacts"][0]["on"] = "prop.bar.shaft"
    e = errs(doc)
    assert "keypose 'bottom': wrist_ext v 85 is outside the anatomical limit [-80, 70] deg" in e
    assert "keypose 'top': wrist_flex -90 is outside the anatomical limit [-70, 80] deg" in e


def test_palm_support_only_counts_in_the_keyposes_it_covers():
    doc = full(contacts=[{"site": "palm_center.L", "on": "floor", "lock": "full", "phase": "bottom"}])
    doc["keyposes"]["bottom"]["targets"]["wrist_ext.L"] = 85
    doc["keyposes"]["top"]["targets"]["wrist_ext.L"] = 85
    e = errs(doc)
    assert not any(x.startswith("keypose 'bottom'") for x in e), e
    assert "keypose 'top': wrist_ext.L 85 is outside the anatomical limit [-80, 70] deg" in e


# --- residuals are bounded whichever layer wrote them ------------------------------------

def test_spec_authored_residual_is_bounded():
    doc = full(residuals={"knee_flex.L": [[0.5, 80]]})
    assert "residuals.knee_flex.L: residual 80 exceeds the 10.0 deg residual bound" in errs(doc)


def test_spec_authored_residual_times_strictly_increase():
    doc = full(residuals={"knee_flex.L": [[0.5, 1.0], [0.5, 2.0]], "elbow_flex.R": [[0.6, 1.0], [0.2, 1.0]]})
    e = errs(doc)
    assert "residuals.knee_flex.L: residual times must be strictly increasing" in e
    assert "residuals.elbow_flex.R: residual times must be strictly increasing" in e


def test_spec_authored_residual_within_bounds_is_fine():
    assert errs(full(residuals={"knee_flex.L": [[0.2, 1.5], [0.5, -10.0]]})) == []


# --- quantities: sign and unit (gravity and geometry need them right) ---------------------

@pytest.mark.parametrize("where,value,msg", [
    (("props", "bar", "mass"), {"v": -60, "unit": "kg"}, "props.bar.mass: mass -60 kg is negative"),
    (("props", "bar", "mass"), {"v": 60, "unit": "m"}, "props.bar.mass: a mass is in kg, not m"),
    (("props", "bar", "plate_radius"), {"v": -0.2, "unit": "m"},
     "props.bar.plate_radius: -0.2 m must be positive"),
    (("props", "bar", "plate_radius"), {"v": 0.2, "unit": "H"},
     "props.bar.plate_radius: prop dimensions are in m, not H"),
    (("params", "stance_width"), {"v": -1, "unit": "hip_width"},
     "params.stance_width: -1 hip_width must be positive"),
    (("params", "stance_width"), {"v": 30, "unit": "kg"},
     "params.stance_width: unit kg does not fit a length (expected one of H, hip_width, m, shoulder_half)"),
    (("params", "grip", "half_width"), {"v": 0, "unit": "shoulder_half"},
     "params.grip.half_width: 0 shoulder_half must be positive"),
    (("params", "toe_out"), {"v": 3, "unit": "kg"}, "params.toe_out: kg is only for masses"),
])
def test_quantity_sign_and_unit(where, value, msg):
    doc = full(props={"bar": {"kind": "barbell", "mass": {"v": 60, "unit": "kg"},
                              "plate_radius": {"v": 0.225, "unit": "m"}}})
    node = doc
    for k in where[:-1]:
        node = node[k]
    node[where[-1]] = value
    assert msg in errs(doc), errs(doc)


def test_zero_mass_and_signed_offsets_are_allowed():
    doc = full(props={"bar": {"kind": "barbell", "mass": {"v": 0, "unit": "kg"}}})
    doc["params"]["foot_pitch"] = {"v": -12, "unit": "deg"}
    doc["params"]["hips_back"] = {"v": -0.02, "unit": "H"}
    assert errs(doc) == []


def test_shipped_push_up_template_accepts_a_flat_palm_wrist():
    import json
    from titere_motion.paths import PACKAGE_TEMPLATES
    doc = json.loads((PACKAGE_TEMPLATES / "pushup.floor@1.json").read_text())
    for k in ("template", "version"):
        doc.pop(k)
    doc.update({"slug": "pushup_demo", "rev": 1, "review": {"status": "draft"}})
    for kp in doc["keyposes"].values():
        kp["targets"]["wrist_ext"] = {"min": 75, "max": 90}
    assert semantic.check(doc, family=["pushup.floor"]).errors == []


# --- a target written as a reference is checked like the value it names ------------------

def test_degree_target_referring_to_a_param_respects_rom():
    doc = full()
    doc["params"]["bend"] = {"v": 170, "unit": "deg"}
    doc["keyposes"]["bottom"]["targets"]["knee_flex"] = "bend"
    assert "keypose 'bottom': knee_flex v 170 is outside the anatomical limit [-5, 150] deg" in errs(doc)
    doc["params"]["bend"] = {"v": 100, "unit": "deg", "min": -20}
    assert "keypose 'bottom': knee_flex min -20 is outside the anatomical limit [-5, 150] deg" in errs(doc)
    doc["params"]["bend"] = {"v": 100, "unit": "deg"}
    assert errs(doc) == []


def test_reference_target_unit_must_match_the_measure():
    doc = full()
    doc["params"]["bend"] = {"v": 0.5, "unit": "m"}
    doc["keyposes"]["bottom"]["targets"]["knee_flex"] = "bend"
    assert ("keypose 'bottom': knee_flex refers to 'bend' in m, but knee_flex is in deg" in errs(doc))
    doc["keyposes"]["bottom"]["targets"]["knee_flex"] = 100
    doc["keyposes"]["bottom"]["targets"]["hip_height"] = "bend"
    assert ("keypose 'bottom': hip_height refers to 'bend' in m, but hip_height is in H" in errs(doc))
    doc["params"]["bend"] = {"v": 0.3, "unit": "H"}
    assert errs(doc) == []


def test_reference_target_must_name_a_quantity():
    doc = full()
    doc["keyposes"]["bottom"]["targets"]["knee_flex"] = "grip"
    assert ("keypose 'bottom': knee_flex refers to 'grip', which is not a quantity {v, unit}" in errs(doc))


def test_reference_target_gets_the_technique_window():
    doc = full()
    doc["params"]["lean"] = {"v": 70, "unit": "deg"}
    doc["keyposes"]["bottom"]["targets"]["trunk_incl"] = "lean"
    rep = semantic.check(doc, family=["squat.barbell_back"])
    assert rep.errors == []
    assert any("technique window" in w and "trunk_incl" in w for w in rep.warnings), rep.warnings


# --- an overlay validated on its own gets the full semantic check of its spec ------------

def overlay_report(make_root, ops, **kw):
    from conftest import op as make_op
    root = make_root(templates=[TPL_BASE, TPL_CHILD], specs=[SPEC],
                     corrections={"demo_squat": [make_op(**o) for o in ops]}, **kw)
    return validate_file(root / "corrections" / "demo_squat.jsonl", [SpecRoot(root)])


def test_overlay_pushing_a_target_outside_rom_fails_on_its_own(make_root):
    rep = overlay_report(make_root, [{"path": "/keyposes/bottom/targets/knee_flex", "value": 171}])
    assert rep.kind == "overlay"
    assert "keypose 'bottom': knee_flex 171 is outside the anatomical limit [-5, 150] deg" in rep.errors, rep.errors


def test_overlay_that_opens_the_loop_fails_on_its_own(make_root):
    rep = overlay_report(make_root, [{"path": "/phases/3/to", "value": "bottom"}])
    assert "loop not closed: the rep starts at 'top' and ends at 'bottom'" in rep.errors, rep.errors


def test_clean_overlay_is_ok(make_root):
    rep = overlay_report(make_root, [{"path": "/keyposes/bottom/targets/knee_flex/v", "value": 110}])
    assert rep.ok, rep.errors


def test_overlay_file_outside_the_spec_root_is_the_one_checked(make_root, tmp_path):
    """The file named on the command line is applied, not whatever overlay the spec root holds."""
    from conftest import op as make_op, write_jsonl
    spec_root = make_root(templates=[TPL_BASE, TPL_CHILD], specs=[SPEC])
    probe = write_jsonl(tmp_path / "probe" / "corrections" / "demo_squat.jsonl",
                        [make_op(path="/keyposes/bottom/targets/knee_flex", value=171)])
    rep = validate_file(probe, [SpecRoot(spec_root)])
    assert "keypose 'bottom': knee_flex 171 is outside the anatomical limit [-5, 150] deg" in rep.errors, rep.errors


def test_only_a_param_may_be_marked_descriptive():
    props = {"bar": {"kind": "barbell", "mass": {"v": 40, "unit": "kg", "descriptive": True}}}
    assert any("only a param may be marked descriptive" in e for e in errs(full(props=props)))
    params = dict(full()["params"], cue_depth={"v": 0.1, "unit": "H", "descriptive": True})
    assert errs(full(params=params)) == []


def test_compile_refuses_the_muscles_validate_refuses():
    """The same vocabulary for both: the ascending trapezius is in it, and a name that is not stops the compile too."""
    from supported import ROOTS

    from titere_motion import resolve
    from titere_motion.solver import problem as pm
    res = copy.deepcopy(resolve.resolve_slug("example_dumbbell_curl", ROOTS))
    res.doc["muscles"]["stabilizer"] = ["trapezius_lower"]
    assert not errs(res.doc)
    pm.build(res, "male")
    res.doc["muscles"]["stabilizer"] = ["pecs"]
    assert any("unknown muscle 'pecs'" in e for e in errs(res.doc))
    with pytest.raises(pm.ProblemError, match="unknown muscle 'pecs'"):
        pm.build(res, "male")
