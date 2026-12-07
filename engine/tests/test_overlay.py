"""Correction overlay: ops, precedence of sources, optimistic concurrency, provenance."""

import pytest

from conftest import SPEC, TPL_BASE, TPL_CHILD, op
from titere_motion import errors, overlay, resolve
from titere_motion.paths import SpecRoot


def resolved(make_root, ops):
    root = make_root(templates=[TPL_BASE, TPL_CHILD], specs=[SPEC], corrections={"demo_squat": ops})
    return resolve.resolve_slug("demo_squat", [SpecRoot(root)])


def test_no_overlay_file_means_no_ops(make_root):
    root = make_root(templates=[TPL_BASE, TPL_CHILD], specs=[SPEC])
    r = resolve.resolve_slug("demo_squat", [SpecRoot(root)])
    assert r.overlay_ops == 0


def test_set_changes_value_and_records_overlay_provenance(make_root):
    r = resolved(make_root, [op(value=1.3, source="web_editor", author="ana")])
    assert r.doc["params"]["stance_width"] == {"v": 1.3, "unit": "hip_width"}
    p = r.provenance_of("/params/stance_width/v")
    assert p["layer"] == "overlay" and p["source"] == "web_editor" and p["author"] == "ana"
    # the sibling unit keeps its template provenance
    assert r.provenance_of("/params/stance_width/unit")["ref"] == "t.child@1"


def test_precedence_video_never_beats_a_human_edit_even_when_later(make_root):
    ops = [op(value=1.31, source="json", ts="2026-12-07T10:00:00Z"),
           op(value=1.55, source="video", ts="2026-12-07T11:00:00Z", evidence_sha="0" * 64)]
    r = resolved(make_root, ops)
    assert r.doc["params"]["stance_width"]["v"] == 1.31
    assert r.provenance_of("/params/stance_width/v")["source"] == "json"


def test_precedence_video_beats_spec_and_template_sources(make_root):
    ops = [op(value=1.55, source="video", ts="2026-12-07T09:00:00Z", evidence_sha="0" * 64),
           op(value=1.11, source="spec", ts="2026-12-07T10:00:00Z"),
           op(value=1.01, source="template", ts="2026-12-07T11:00:00Z")]
    r = resolved(make_root, ops)
    assert r.doc["params"]["stance_width"]["v"] == 1.55


def test_physio_has_human_edit_priority_latest_wins_within_a_rank(make_root):
    ops = [op(value=1.40, source="physio", ts="2026-12-07T12:00:00Z"),
           op(value=1.20, source="web_editor", ts="2026-12-07T11:00:00Z"),
           op(value=1.60, source="video", ts="2026-12-07T13:00:00Z", evidence_sha="0" * 64)]
    r = resolved(make_root, ops)
    assert r.doc["params"]["stance_width"]["v"] == 1.40
    assert r.provenance_of("/params/stance_width/v")["source"] == "physio"


def test_source_ranks():
    assert overlay.RANK["template"] < overlay.RANK["spec"] < overlay.RANK["video"] < overlay.RANK["web_editor"]
    assert overlay.RANK["physio"] == overlay.RANK["web_editor"] == overlay.RANK["json"] == overlay.RANK["agent"]


def test_base_rev_mismatch_is_an_error(make_root):
    with pytest.raises(errors.ConcurrencyError, match=r"base_rev 2 != spec rev 3"):
        resolved(make_root, [op(base_rev=2)])


def test_contacts_change_only_through_a_constraint(make_root):
    with pytest.raises(errors.OverlayError, match="only a 'constraint' op may change /contacts"):
        resolved(make_root, [op(path="/contacts/0/lock", value="position")])
    r = resolved(make_root, [op(op="constraint", path="/contacts/0/lock", value="position")])
    assert r.doc["contacts"][0]["lock"] == "position"
    assert r.provenance_of("/contacts/0/lock")["source"] == "json"


def test_constraint_can_append_a_contact(make_root):
    c = {"site": "palm_center.L", "on": "floor", "lock": "full", "phase": "all"}
    r = resolved(make_root, [op(op="constraint", path="/contacts/-", value=c)])
    assert r.doc["contacts"][-1] == c


def test_set_cannot_touch_identity_or_review(make_root):
    for path in ("/slug", "/rev", "/extends", "/review/status", "/schema"):
        with pytest.raises(errors.OverlayError, match="may not change"):
            resolved(make_root, [op(path=path, value="x")])


def test_residual_is_sparse_and_bounded(make_root):
    r = resolved(make_root, [op(op="residual", path="/residuals/knee_flex.L",
                                value=[[0.2, 1.5], [0.5, -2.0]])])
    assert r.doc["residuals"]["knee_flex.L"] == [[0.2, 1.5], [0.5, -2.0]]
    with pytest.raises(errors.OverlayError, match="exceeds the 10.0 deg residual bound"):
        resolved(make_root, [op(op="residual", path="/residuals/knee_flex.L", value=[[0.2, 12.0]])])
    with pytest.raises(errors.OverlayError, match="strictly increasing"):
        resolved(make_root, [op(op="residual", path="/residuals/knee_flex.L", value=[[0.5, 1], [0.2, 1]])])
    with pytest.raises(errors.OverlayError, match="residual ops write /residuals/<dof>"):
        resolved(make_root, [op(op="residual", path="/params/x", value=[[0.5, 1]])])
    with pytest.raises(errors.OverlayError, match="unknown DOF 'knee_twist.L'"):
        resolved(make_root, [op(op="residual", path="/residuals/knee_twist.L", value=[[0.5, 1]])])


def test_set_creates_missing_object_members_but_not_array_slots(make_root):
    r = resolved(make_root, [op(path="/params/bar_path", value={"kind": "vertical", "over": "midfoot"})])
    assert r.doc["params"]["bar_path"]["over"] == "midfoot"
    with pytest.raises(errors.OverlayError, match="no element 9"):
        resolved(make_root, [op(path="/phases/9/dur", value=0.1)])


def test_overlay_result_is_revalidated(make_root):
    with pytest.raises(errors.OverlayError, match="'cm' is not one of"):
        resolved(make_root, [op(path="/params/stance_width/unit", value="cm")])


def test_bad_overlay_line_reports_its_line_number(make_root, tmp_path):
    root = make_root(templates=[TPL_BASE, TPL_CHILD], specs=[SPEC])
    (root / "corrections").mkdir(exist_ok=True)
    good = __import__("json").dumps(op())
    (root / "corrections" / "demo_squat.jsonl").write_text(good + "\n\n{not json\n")
    with pytest.raises(errors.OverlayError, match=r"demo_squat\.jsonl:3"):
        resolve.resolve_slug("demo_squat", [SpecRoot(root)])
    (root / "corrections" / "demo_squat.jsonl").write_text(good + "\n" + __import__("json").dumps(op(op="bogus")) + "\n")
    with pytest.raises(errors.OverlayError, match=r"demo_squat\.jsonl:2"):
        resolve.resolve_slug("demo_squat", [SpecRoot(root)])


def test_overlay_changes_the_motion_key(make_root):
    a = resolved(make_root, [])
    b = resolved(make_root, [op(value=1.3)])
    assert a.motion_key("male") != b.motion_key("male")
