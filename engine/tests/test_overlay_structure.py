"""Revert op, keypose add/remove and retiming of phase boundaries on the overlay."""

import copy

import pytest

from conftest import SPEC, TPL_BASE, TPL_CHILD, op
from titere_motion import edit_ops, errors, overlay, resolve, schema, semantic
from titere_motion.paths import SpecRoot

REP = 3.0


def resolved(make_root, ops):
    root = make_root(templates=[TPL_BASE, TPL_CHILD], specs=[SPEC], corrections={"demo_squat": ops})
    return resolve.resolve_slug("demo_squat", [SpecRoot(root)])


def full(partial, cid=None, **kw):
    d = op(**partial)
    if cid:
        d["cid"] = cid
    d.update(kw)
    return d


def base_doc(make_root):
    return copy.deepcopy(resolved(make_root, []).doc)


def revert(cids, ts="2026-12-07T12:00:00Z", cid=None):
    return op(op="revert", path="/", value={"cids": cids}, ts=ts, **({"cid": cid} if cid else {}))


# --- revert ---------------------------------------------------------------

def test_cid_is_optional_and_validated():
    assert schema.validate_overlay_op(op()) == []
    assert schema.validate_overlay_op(op(cid="c1")) == []
    assert schema.validate_overlay_op(op(cid=5)) != []


def test_revert_op_schema():
    assert schema.validate_overlay_op(revert(["a"])) == []
    assert schema.validate_overlay_op(op(op="revert", path="/", value={"cids": []})) != []
    assert schema.validate_overlay_op(op(op="revert", path="/", value=3)) != []


def test_revert_skips_exactly_the_listed_cids(make_root):
    ops = [op(value=1.3, cid="a", ts="2026-12-07T10:00:00Z"),
           op(value=1.5, cid="b", ts="2026-12-07T11:00:00Z"),
           revert(["b"])]
    assert resolved(make_root, ops).doc["params"]["stance_width"]["v"] == 1.3
    ops = [op(value=1.3, cid="a", ts="2026-12-07T10:00:00Z"),
           op(value=1.5, cid="b", ts="2026-12-07T11:00:00Z"),
           revert(["a"])]
    assert resolved(make_root, ops).doc["params"]["stance_width"]["v"] == 1.5


def test_revert_everything_restores_the_spec_value(make_root):
    ops = [op(value=1.3, cid="a"), revert(["a"])]
    r = resolved(make_root, ops)
    assert r.doc["params"]["stance_width"]["v"] == 1.4
    assert r.provenance_of("/params/stance_width/v")["layer"] == "template"


def test_revert_of_a_revert_restores(make_root):
    ops = [op(value=1.3, cid="a", ts="2026-12-07T10:00:00Z"),
           revert(["a"], ts="2026-12-07T11:00:00Z", cid="r1"),
           revert(["r1"], ts="2026-12-07T12:00:00Z", cid="r2")]
    assert resolved(make_root, ops).doc["params"]["stance_width"]["v"] == 1.3
    ops.append(revert(["r2"], ts="2026-12-07T13:00:00Z"))
    assert resolved(make_root, ops).doc["params"]["stance_width"]["v"] == 1.4


def test_lines_without_cid_are_never_reverted(make_root):
    ops = [op(value=1.3), revert(["nothing"])]
    assert resolved(make_root, ops).doc["params"]["stance_width"]["v"] == 1.3


# --- insert ---------------------------------------------------------------

def test_insert_inside_a_to_phase_splits_durations_exactly(make_root):
    doc = base_doc(make_root)
    ops = edit_ops.insert_keypose(doc, 1.0, "mid")      # 'to bottom' spans 0.3..1.5 s
    phases = next(o["value"] for o in ops if o["path"] == "/phases")
    assert [list(p)[0] for p in phases] == ["hold", "to", "to", "hold", "to"]
    assert phases[1]["to"] == "mid" and phases[2]["to"] == "bottom"
    assert phases[1]["dur"] == pytest.approx(0.7 / 3.0, abs=1e-9)
    assert phases[1]["dur"] + phases[2]["dur"] == pytest.approx(0.4, abs=1e-12)
    assert sum(p["dur"] for p in phases) == pytest.approx(1.0, abs=1e-12)
    assert phases[1]["ease"] == phases[2]["ease"] == "smooth"
    kp = next(o for o in ops if o["path"] == "/keyposes/mid")
    assert kp["op"] == "set"
    # a new edit point carries no targets: only joints rotated there later become targets
    assert kp["value"] == {"targets": {}, "interpolate": True}
    assert all(o["op"] == "set" for o in ops)


def test_inserted_ops_resolve_to_a_clean_spec(make_root):
    doc = base_doc(make_root)
    ops = [op(path=o["path"], value=o["value"], cid="k1", source="web_editor") for o in edit_ops.insert_keypose(doc, 1.0, "mid")]
    r = resolved(make_root, ops)
    assert "mid" in r.doc["keyposes"]
    assert schema.validate(r.doc, "resolved") == [] if hasattr(schema, "validate") else True
    assert semantic.check(r.doc).errors == []


@pytest.mark.parametrize("t", [0.1, 0.3, 1.5, 1.6])
def test_insert_on_a_hold_or_a_keypose_frame_raises_with_a_message(make_root, t):
    with pytest.raises(errors.OverlayError, match="movement|inside"):
        edit_ops.insert_keypose(base_doc(make_root), t, "mid")


def test_insert_too_close_to_a_boundary_or_with_a_taken_name_raises(make_root):
    doc = base_doc(make_root)
    with pytest.raises(errors.OverlayError, match="0.1"):
        edit_ops.insert_keypose(doc, 0.35, "mid")
    with pytest.raises(errors.OverlayError, match="already"):
        edit_ops.insert_keypose(doc, 1.0, "top")
    with pytest.raises(errors.OverlayError, match="name"):
        edit_ops.insert_keypose(doc, 1.0, "Bad Name")
    with pytest.raises(errors.OverlayError, match="rep"):
        edit_ops.insert_keypose(doc, 3.5, "mid")


# --- remove ---------------------------------------------------------------

def test_remove_a_spec_keypose_needs_confirm(make_root):
    doc = base_doc(make_root)
    with pytest.raises(errors.OverlayError, match="confirm"):
        edit_ops.remove_keypose(doc, "bottom", confirm=False)
    ops = edit_ops.remove_keypose(doc, "bottom", confirm=True)
    phases = next(o["value"] for o in ops if o["path"] == "/phases")
    assert all(p.get("to", p.get("hold")) != "bottom" for p in phases)
    assert sum(p["dur"] for p in phases) == pytest.approx(1.0, abs=1e-12)
    rm = next(o for o in ops if o["path"] == "/keyposes/bottom")
    assert rm["value"] is None


def test_removed_keypose_is_dropped_with_its_targets(make_root):
    doc = base_doc(make_root)
    ops = [op(path=o["path"], value=o["value"], cid="rm", source="web_editor")
           for o in edit_ops.remove_keypose(doc, "bottom", confirm=True)]
    r = resolved(make_root, ops)
    assert "bottom" not in r.doc["keyposes"] and "top" in r.doc["keyposes"]
    assert not [w for w in semantic.check(r.doc).warnings if "not used" in w]
    assert semantic.check(r.doc).errors == []


def test_remove_an_added_keypose_needs_no_confirm_and_inverts_the_insert(make_root):
    doc = base_doc(make_root)
    ins = edit_ops.insert_keypose(doc, 1.0, "mid")
    ops = [op(path=o["path"], value=o["value"], cid="k1", source="web_editor") for o in ins]
    r = resolved(make_root, ops)
    prov = {p: v for p, v in r.provenance.items()} if hasattr(r, "provenance") else None
    out = edit_ops.remove_keypose(r.doc, "mid", confirm=False, provenance=prov)
    phases = next(o["value"] for o in out if o["path"] == "/phases")
    orig = doc["phases"]
    assert [(list(p)[0], p["dur"]) for p in phases] == [(list(p)[0], pytest.approx(p["dur"])) for p in orig]


def test_remove_first_or_last_raises(make_root):
    doc = base_doc(make_root)
    with pytest.raises(errors.OverlayError, match="first|last|start|end"):
        edit_ops.remove_keypose(doc, "top", confirm=True)


def test_remove_unknown_or_contact_bound_keypose_raises(make_root):
    doc = base_doc(make_root)
    with pytest.raises(errors.OverlayError, match="unknown"):
        edit_ops.remove_keypose(doc, "nope", confirm=True)
    doc["contacts"][0]["phase"] = ["bottom"]
    with pytest.raises(errors.OverlayError, match="contact"):
        edit_ops.remove_keypose(doc, "bottom", confirm=True)


# --- retime ---------------------------------------------------------------

def test_retime_moves_a_boundary_and_keeps_the_total(make_root):
    doc = base_doc(make_root)
    ops = edit_ops.retime(doc, 1, 1.2)       # boundary between 'to bottom' and 'hold bottom': 1.5 -> 1.2
    phases = ops[0]["value"]
    assert ops[0]["path"] == "/phases" and ops[0]["op"] == "set"
    assert phases[1]["dur"] == pytest.approx(0.9 / 3.0)
    assert phases[2]["dur"] == pytest.approx(0.6 / 3.0)
    assert sum(p["dur"] for p in phases) == pytest.approx(1.0, abs=1e-12)
    assert doc["phases"][1]["dur"] == 0.4        # input untouched


def test_retime_enforces_the_minimum_duration(make_root):
    doc = base_doc(make_root)
    with pytest.raises(errors.OverlayError, match="0.1"):
        edit_ops.retime(doc, 1, 1.75)       # the hold would last 0.05 s
    with pytest.raises(errors.OverlayError, match="0.1"):
        edit_ops.retime(doc, 0, 0.05)       # the first hold would last 0.05 s
    edit_ops.retime(doc, 1, 1.7)            # exactly 0.1 s is allowed
    with pytest.raises(errors.OverlayError, match="boundary"):
        edit_ops.retime(doc, 7, 1.0)


def tempo_doc(make_root):
    """Eccentric 1.8 s (ok), pause 0.36 s (ok), concentric 0.72 s (already too short)."""
    doc = base_doc(make_root)
    doc["params"]["rep_duration"]["v"] = 3.6
    doc["phases"] = [
        {"hold": "top", "dur": 0.2},
        {"to": "bottom", "dur": 0.5, "ease": "eccentric_ctl"},
        {"hold": "bottom", "dur": 0.1},
        {"to": "top", "dur": 0.2, "ease": "concentric_drive"},
    ]
    return doc


def test_retime_reports_only_the_new_tempo_warning(make_root):
    doc = tempo_doc(make_root)
    pre = "concentric phase lasts 0.72 s, outside [1.0, 1.5] s"
    assert edit_ops.tempo_warnings(doc, []) == []
    ops = edit_ops.retime(doc, 1, 2.3)   # eccentric 1.58 s, pause 0.58 s
    warns = edit_ops.tempo_warnings(doc, ops)
    assert warns == ["eccentric phase lasts 1.58 s, outside [1.8, 2.2] s"]
    assert pre not in warns
    # the unchanged spec problem is still there, it is just not new
    assert pre in edit_ops.tempo.tempo_problems(edit_ops.apply_to_doc(doc, ops))


def test_retime_within_tempo_reports_nothing_new(make_root):
    doc = tempo_doc(make_root)
    ops = edit_ops.retime(doc, 1, 2.7)       # eccentric 1.98 s, pause 0.18 s
    assert edit_ops.tempo_warnings(doc, ops) == []


def test_check_ops_reports_the_edited_spec(make_root):
    doc = base_doc(make_root)
    ok = edit_ops.check_ops(doc, edit_ops.retime(doc, 1, 1.2))
    assert isinstance(ok, semantic.Report) and ok.errors == []
    short = [{"op": "set", "path": "/phases", "value": [
        {"hold": "top", "dur": 0.02}, {"to": "bottom", "dur": 0.48, "ease": "smooth"},
        {"hold": "bottom", "dur": 0.1}, {"to": "top", "dur": 0.4, "ease": "smooth"}]}]
    rep = edit_ops.check_ops(doc, short)
    assert any("phase 1 lasts 0.06 s" in w for w in rep.warnings)


# --- dependents ----------------------------------------------------------

def test_dependent_cids_detects_edits_on_an_added_keypose(make_root):
    doc = base_doc(make_root)
    ins = [op(path=o["path"], value=o["value"], cid="k1", source="web_editor", ts="2026-12-07T10:00:00Z")
           for o in edit_ops.insert_keypose(doc, 1.0, "mid")]
    edit = op(path="/keyposes/mid/targets/knee_flex", value={"by_profile": {"std": {"v": 50, "unit": "deg"}}},
              cid="e1", source="web_editor", ts="2026-12-07T11:00:00Z")
    other = op(path="/params/stance_width/v", value=1.3, cid="o1", ts="2026-12-07T11:30:00Z")
    nocid = op(path="/keyposes/mid/targets/trunk_incl", value=1, ts="2026-12-07T11:40:00Z")
    ops = overlay_ops(make_root, ins + [edit, other, nocid])
    assert edit_ops.dependent_cids(ops, ["k1"]) == ["e1"]
    assert edit_ops.dependent_cids(ops, ["o1"]) == []
    assert edit_ops.dependent_cids(ops, ["k1", "e1"]) == []


def test_dependent_cids_ignores_already_reverted_edits(make_root):
    doc = base_doc(make_root)
    ins = [op(path=o["path"], value=o["value"], cid="k1", source="web_editor")
           for o in edit_ops.insert_keypose(doc, 1.0, "mid")]
    edit = op(path="/keyposes/mid/targets/knee_flex", value={"v": 5, "unit": "deg"}, cid="e1",
              source="web_editor", ts="2026-12-07T11:00:00Z")
    rv = revert(["e1"], ts="2026-12-07T12:00:00Z")
    assert edit_ops.dependent_cids(overlay_ops(make_root, ins + [edit, rv]), ["k1"]) == []


def test_dependent_cids_on_a_removal_that_later_edits_touch(make_root):
    doc = base_doc(make_root)
    rm = [op(path=o["path"], value=o["value"], cid="r1", source="web_editor", ts="2026-12-07T10:00:00Z")
          for o in edit_ops.remove_keypose(doc, "bottom", confirm=True)]
    edit = op(path="/keyposes/bottom/targets/knee_flex", value={"v": 5, "unit": "deg"}, cid="e1",
              source="web_editor", ts="2026-12-07T11:00:00Z")
    assert edit_ops.dependent_cids(overlay_ops(make_root, rm + [edit]), ["r1"]) == ["e1"]


def overlay_ops(make_root, raw):
    return [overlay.Op(d, "t.jsonl", i) for i, d in enumerate(raw, start=1)]


def test_semantic_warns_about_phases_under_the_minimum(make_root):
    doc = base_doc(make_root)
    doc["phases"][0]["dur"], doc["phases"][1]["dur"] = 0.02, 0.48
    rep = semantic.check(doc)
    assert rep.errors == [] and any("0.1 s" in w for w in rep.warnings)
    assert not any("0.1 s" in w for w in semantic.check(base_doc(make_root)).warnings)


def test_insert_never_copies_a_neighbours_targets():
    import json
    from conftest import ENGINE
    spec = json.loads((ENGINE / "examples" / "specs" / "example_bench_press.json").read_text())
    doc = resolve.resolve_doc(spec, []).doc
    t = next(lo + (hi - lo) / 2 for (lo, hi), p in zip(edit_ops._bounds(doc), doc["phases"]) if "to" in p)
    ops = edit_ops.insert_keypose(doc, t, "mid")
    kp = next(o for o in ops if o["path"] == "/keyposes/mid")
    assert kp["value"] == {"targets": {}, "interpolate": True}
    new = edit_ops.apply_to_doc(doc, ops)
    assert semantic.check(new).errors == []


def test_dependents_are_followed_transitively(make_root):
    doc = base_doc(make_root)
    ins = [op(path=o["path"], value=o["value"], cid="A", source="web_editor", ts="2026-12-07T10:00:00Z")
           for o in edit_ops.insert_keypose(doc, 1.0, "mid")]
    c = [op(path="/keyposes/mid2", value={"targets": {}}, cid="C", source="web_editor", ts="2026-12-07T11:00:00Z"),
         op(path="/phases", value=ins[1]["value"][:1] + [{"to": "mid2", "dur": 0.1}] + ins[1]["value"][1:],
            cid="C", source="web_editor", ts="2026-12-07T11:00:00Z")]
    d = op(path="/keyposes/mid2/targets/knee_flex", value={"v": 30, "unit": "deg"}, cid="D",
           source="web_editor", ts="2026-12-07T12:00:00Z")
    ops = overlay_ops(make_root, ins + c + [d])
    assert edit_ops.dependent_cids(ops, ["A"]) == ["C", "D"]
    assert edit_ops.dependent_cids(ops, ["C"]) == ["D"]


def test_an_older_retime_has_the_later_phases_write_as_dependent(make_root):
    doc = base_doc(make_root)
    t1 = edit_ops.retime(doc, 1, 1.2)
    t2 = edit_ops.retime(edit_ops.apply_to_doc(doc, t1), 2, 1.4)
    raw = [op(path=o["path"], value=o["value"], cid="T1", source="web_editor", ts="2026-12-07T10:00:00Z") for o in t1] + \
          [op(path=o["path"], value=o["value"], cid="T2", source="web_editor", ts="2026-12-07T11:00:00Z") for o in t2]
    ops = overlay_ops(make_root, raw)
    assert edit_ops.dependent_cids(ops, ["T1"]) == ["T2"]
    assert edit_ops.dependent_cids(ops, ["T2"]) == []          # the newest one reverts alone
    rv = revert(["T2"], ts="2026-12-07T12:00:00Z")
    assert edit_ops.dependent_cids(overlay_ops(make_root, raw + [rv]), ["T1"]) == []


def test_an_older_keypose_removal_has_the_later_phases_write_as_dependent(make_root):
    doc = base_doc(make_root)
    rm = edit_ops.remove_keypose(doc, "bottom", confirm=True)
    rt = edit_ops.retime(edit_ops.apply_to_doc(doc, rm), 0, 0.5)
    raw = [op(path=o["path"], value=o["value"], cid="R", source="web_editor", ts="2026-12-07T10:00:00Z") for o in rm] + \
          [op(path=o["path"], value=o["value"], cid="T", source="web_editor", ts="2026-12-07T11:00:00Z") for o in rt]
    assert edit_ops.dependent_cids(overlay_ops(make_root, raw), ["R"]) == ["T"]


def test_an_edited_added_point_is_removed_or_reverted_with_its_marker(make_root):
    doc = base_doc(make_root)
    ins = [op(path=o["path"], value=o["value"], cid="k1", source="web_editor", ts="2026-12-07T10:00:00Z")
           for o in edit_ops.insert_keypose(doc, 1.0, "mid")]
    ring = op(path="/keyposes/mid/targets/knee_flex/by_profile/male", value={"v": 30, "unit": "deg"},
              cid="t1", source="web_editor", ts="2026-12-07T11:00:00Z")
    r = resolved(make_root, ins + [ring])
    assert r.doc["keyposes"]["mid"]["interpolate"] is True
    assert set(r.doc["keyposes"]["mid"]["targets"]) == {"knee_flex"}
    assert semantic.check(r.doc).errors == []
    # removing it drops the marker and the target with the point, and restores the phases
    rm = [op(path=o["path"], value=o["value"], cid="rm", source="web_editor", ts="2026-12-07T12:00:00Z")
          for o in edit_ops.remove_keypose(r.doc, "mid", confirm=False, provenance=dict(r.provenance))]
    gone = resolved(make_root, ins + [ring] + rm).doc
    assert "mid" not in gone["keyposes"]
    assert [(list(p)[0], p["dur"]) for p in gone["phases"]] == \
        [(list(p)[0], pytest.approx(p["dur"])) for p in doc["phases"]]
    # reverting the insert needs the target edit reverted too, and gives back the spec
    raw = ins + [ring]
    assert edit_ops.dependent_cids(overlay_ops(make_root, raw), ["k1"]) == ["t1"]
    back = resolved(make_root, raw + [revert(["k1", "t1"], ts="2026-12-07T12:00:00Z")]).doc
    assert back["keyposes"] == doc["keyposes"] and back["phases"] == doc["phases"]
