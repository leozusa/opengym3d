"""JSON Schema titere.motion/1: what a spec or template may say, and what it may not."""

import copy
import json

import pytest

from conftest import EXAMPLES, SPEC, TPL_BASE
from titere_motion import schema
from titere_motion.paths import PACKAGE_TEMPLATES


def errs(doc, kind=None):
    return schema.validate_document(doc, kind=kind)


def test_schema_file_is_draft_2020_12():
    s = schema.load_schema()
    assert s["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert s["title"] == "titere.motion/1"


def test_fixture_spec_and_template_are_valid():
    assert errs(SPEC) == []
    assert errs(TPL_BASE) == []
    assert schema.kind_of(SPEC) == "spec"
    assert schema.kind_of(TPL_BASE) == "template"


@pytest.mark.parametrize("path", sorted(PACKAGE_TEMPLATES.glob("*.json")), ids=lambda p: p.name)
def test_every_shipped_template_is_valid(path):
    doc = json.loads(path.read_text())
    assert errs(doc, kind="template") == []
    assert path.stem == f"{doc['template']}@{doc['version']}"


@pytest.mark.parametrize("path", sorted((EXAMPLES / "specs").glob("*.json")), ids=lambda p: p.name)
def test_every_public_example_spec_is_schema_valid(path):
    assert errs(json.loads(path.read_text()), kind="spec") == []


def test_section_5_2_example_shape_is_accepted():
    """The design doc's deadlift example (minus its elided provenance text) validates."""
    doc = {
        "schema": "titere.motion/1.0", "slug": "barbell_deadlift", "rev": 1,
        "extends": "hinge.barbell_floor@1",
        "muscles": {"primary": ["gluteus_maximus", "hamstrings", "erector_spinae"],
                    "secondary": ["quadriceps", "forearm_flexors"]},
        "params": {"stance_width": {"v": 1.05, "unit": "hip_width"},
                   "grip": {"type": "pronated", "half_width": {"v": 1.40, "unit": "shoulder_half"}},
                   "bar_path": {"kind": "vertical", "over": "midfoot"}},
        "contacts": [
            {"site": ["sole.L", "sole.R"], "on": "floor", "lock": "full", "phase": "all"},
            {"site": ["palm_center.L", "palm_center.R"], "on": "prop.bar.shaft",
             "orient": {"knuckles": "bar_axis"}, "phase": "all"}],
        "keyposes": {
            "floor": {"targets": {"prop.bar.z": "plate_radius", "trunk_incl": {"v": 58, "w": 0.6},
                                  "shin_incl": {"max": 12}}},
            "lockout": {"targets": {"trunk_incl": 0, "hip_ext": 0, "knee_flex": {"max": 5},
                                    "elbow_flex": {"max": 15}}}},
        "phases": [{"hold": "lockout", "dur": 0.08}, {"to": "floor", "dur": 0.36, "ease": "eccentric_ctl"},
                   {"hold": "floor", "dur": 0.10}, {"to": "lockout", "dur": 0.40, "ease": "concentric_drive"}],
        "balance": {"com_over": "midfoot", "tol_H": 0.03},
        "review": {"status": "draft"},
        "provenance": {"authored_by": "x", "sources": ["biomech: x"], "reference_internal": True},
    }
    assert errs(doc) == []


@pytest.mark.parametrize("unit", ["deg", "hip_width", "shoulder_half", "H", "s", "m", "kg", "ratio"])
def test_known_units_are_accepted(unit):
    doc = copy.deepcopy(SPEC)
    doc["params"]["x"] = {"v": 1, "unit": unit}
    assert errs(doc) == []


def test_unknown_unit_is_rejected():
    doc = copy.deepcopy(SPEC)
    doc["params"]["x"] = {"v": 1, "unit": "cm"}
    assert any("'cm' is not one of" in e for e in errs(doc))


def test_quantity_with_misspelt_unit_key_is_rejected():
    doc = copy.deepcopy(SPEC)
    doc["params"]["x"] = {"v": 1, "unt": "deg"}
    assert errs(doc)


@pytest.mark.parametrize("target", [12, "plate_radius", {"v": 58, "w": 0.6}, {"max": 12},
                                    {"min": 2, "max": 9}, {"v": 3, "min": 0, "max": 9}])
def test_target_forms(target):
    doc = copy.deepcopy(SPEC)
    doc["keyposes"] = {"top": {"targets": {"knee_flex": target}}}
    assert errs(doc) == []


@pytest.mark.parametrize("target", [{}, {"w": 0.5}, {"v": 1, "w": 0}, {"v": 1, "w": 1.5}, True, [1, 2]])
def test_bad_targets_are_rejected(target):
    doc = copy.deepcopy(SPEC)
    doc["keyposes"] = {"top": {"targets": {"knee_flex": target}}}
    assert errs(doc), target


def test_extends_must_pin_a_version():
    doc = copy.deepcopy(SPEC)
    doc["extends"] = "t.child"
    assert any("does not match" in e for e in errs(doc))


@pytest.mark.parametrize("status", ["draft", "qa_green", "physio_approved"])
def test_review_status_values(status):
    block = {"status": status, "reviewer": "r", "date": "2026-12-07", "motion_key": "a" * 64}
    doc = copy.deepcopy(SPEC)
    doc["review"] = {"profiles": {"male": block}}
    assert errs(doc) == []


def test_unknown_review_status_is_rejected():
    doc = copy.deepcopy(SPEC)
    doc["review"] = {"status": "approved"}
    assert any("'approved' is not one of" in e for e in errs(doc))


def test_physio_approval_needs_reviewer_date_and_motion_key():
    doc = copy.deepcopy(SPEC)
    doc["review"] = {"profiles": {"female": {"status": "physio_approved", "motion_key": "b" * 64}}}
    msgs = errs(doc)
    assert any("'reviewer' is a required property" in e for e in msgs)
    assert any("'date' is a required property" in e for e in msgs)


def test_qa_green_needs_motion_key():
    doc = copy.deepcopy(SPEC)
    doc["review"] = {"profiles": {"male": {"status": "qa_green"}}}
    assert any("'motion_key' is a required property" in e for e in errs(doc))


def test_phase_is_hold_or_to_not_both():
    doc = copy.deepcopy(SPEC)
    doc["phases"] = [{"hold": "top", "to": "bottom", "dur": 1.0}]
    assert errs(doc)


def test_unknown_ease_is_rejected():
    doc = copy.deepcopy(SPEC)
    doc["phases"] = [{"to": "top", "dur": 1.0, "ease": "bouncy"}]
    assert any("'bouncy'" in e for e in errs(doc))


def test_contact_lock_values():
    doc = copy.deepcopy(SPEC)
    doc["contacts"] = [{"site": "sole.L", "on": "floor", "lock": "glued", "phase": "all"}]
    assert any("'glued' is not one of" in e for e in errs(doc))


def test_unknown_top_level_key_is_rejected_but_x_extensions_pass():
    doc = copy.deepcopy(SPEC)
    doc["colour"] = "red"
    assert any("colour" in e for e in errs(doc))
    doc = copy.deepcopy(SPEC)
    doc["x_vendor"] = {"anything": [1, 2]}
    assert errs(doc) == []


def test_spec_cannot_carry_template_identity_and_vice_versa():
    doc = copy.deepcopy(TPL_BASE)
    doc["slug"] = "nope"
    assert errs(doc, kind="template")
    doc = copy.deepcopy(SPEC)
    doc["version"] = 1
    assert errs(doc, kind="spec")


def test_resolved_kind_requires_full_motion():
    assert any("'phases' is a required property" in e for e in errs(SPEC, kind="resolved"))


def test_overlay_op_schema():
    good = {"op": "set", "path": "/params/x/v", "value": 1, "base_rev": 1, "source": "physio",
            "author": "a", "ts": "2026-12-07T10:00:00Z", "evidence_sha": None}
    assert schema.validate_overlay_op(good) == []
    for bad in ({**good, "op": "delete"}, {**good, "source": "llm"}, {**good, "path": "params.x"},
                {**good, "ts": "yesterday"}, {**good, "evidence_sha": "abc"},
                {k: v for k, v in good.items() if k != "base_rev"}):
        assert schema.validate_overlay_op(bad), bad


def test_video_ops_must_carry_evidence_hash():
    op = {"op": "set", "path": "/params/x/v", "value": 1, "base_rev": 1, "source": "video",
          "author": "a", "ts": "2026-12-07T10:00:00Z", "evidence_sha": None}
    assert schema.validate_overlay_op(op)
    op["evidence_sha"] = "0" * 64
    assert schema.validate_overlay_op(op) == []


def test_a_param_may_be_marked_descriptive():
    doc = copy.deepcopy(SPEC)
    doc["params"]["cue_depth"] = {"v": 0.1, "unit": "H", "descriptive": True}
    doc["params"]["cue"] = {"text": "eyes up", "descriptive": True}
    doc["params"]["path"] = {"kind": "arc", "lead": {"v": 0.8, "unit": "ratio", "descriptive": True}}
    assert errs(doc) == []


@pytest.mark.parametrize("value", [False, "yes", 1])
def test_the_descriptive_mark_is_true_or_absent(value):
    doc = copy.deepcopy(SPEC)
    doc["params"]["cue_depth"] = {"v": 0.1, "unit": "H", "descriptive": value}
    assert errs(doc)
    doc["params"]["cue_depth"] = {"text": "x", "descriptive": value}
    assert errs(doc)


