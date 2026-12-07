"""Template inheritance (pinned versions), merge rules and per-value provenance."""

import copy

import pytest

from conftest import SPEC, TPL_BASE, TPL_CHILD
from titere_motion import errors, resolve
from titere_motion.paths import SpecRoot
from titere_motion.pointer import leaves


def roots_for(root):
    return [SpecRoot(root)]


def test_chain_resolves_and_lists_templates_root_last(make_root):
    root = make_root(templates=[TPL_BASE, TPL_CHILD], specs=[SPEC])
    r = resolve.resolve_slug("demo_squat", roots_for(root))
    assert [t.ref for t in r.templates] == ["t.child@1", "t.base@1"]
    d = r.doc
    assert d["slug"] == "demo_squat" and d["rev"] == 3
    # child overrides base, spec overrides child, untouched values come from base
    assert d["params"]["stance_width"] == {"v": 1.4, "unit": "hip_width"}
    assert d["params"]["grip"] == {"type": "pronated", "half_width": {"v": 1.8, "unit": "shoulder_half"}}
    assert d["keyposes"]["bottom"]["targets"]["trunk_incl"] == {"v": 40, "w": 0.5}
    assert d["keyposes"]["bottom"]["targets"]["knee_flex"] == {"v": 100, "w": 0.8}
    assert d["phases"] == TPL_BASE["phases"]


def test_quantities_and_targets_are_atomic_not_deep_merged(make_root):
    child = copy.deepcopy(TPL_CHILD)
    child["keyposes"] = {"top": {"targets": {"knee_flex": {"min": 1}}}}
    root = make_root(templates=[TPL_BASE, child], specs=[SPEC])
    r = resolve.resolve_slug("demo_squat", roots_for(root))
    # base said {"max": 5}; the child's {"min": 1} replaces it, it does not become {"min":1,"max":5}
    assert r.doc["keyposes"]["top"]["targets"]["knee_flex"] == {"min": 1}


def test_arrays_replace_wholesale(make_root):
    spec = copy.deepcopy(SPEC)
    spec["phases"] = [{"hold": "top", "dur": 0.5}, {"to": "top", "dur": 0.5}]
    root = make_root(templates=[TPL_BASE, TPL_CHILD], specs=[spec])
    r = resolve.resolve_slug("demo_squat", roots_for(root))
    assert r.doc["phases"] == spec["phases"]


def test_pinned_version_selects_that_version(make_root):
    base2 = copy.deepcopy(TPL_BASE)
    base2["version"] = 2
    base2["params"]["stance_width"] = {"v": 9.9, "unit": "hip_width"}
    spec = copy.deepcopy(SPEC)
    spec["extends"] = "t.base@1"
    root = make_root(templates=[TPL_BASE, base2], specs=[spec])
    r = resolve.resolve_slug("demo_squat", roots_for(root))
    assert r.doc["params"]["stance_width"]["v"] == 1.2
    spec["extends"] = "t.base@2"
    root = make_root(templates=[TPL_BASE, base2], specs=[spec], name="r2")
    assert resolve.resolve_slug("demo_squat", roots_for(root)).doc["params"]["stance_width"]["v"] == 9.9


def test_unknown_template_version_names_the_available_ones(make_root):
    spec = copy.deepcopy(SPEC)
    spec["extends"] = "t.base@7"
    root = make_root(templates=[TPL_BASE], specs=[spec])
    with pytest.raises(errors.ResolveError, match=r"unknown template version t\.base@7 \(available: 1\)"):
        resolve.resolve_slug("demo_squat", roots_for(root))


def test_unknown_template_name(make_root):
    spec = copy.deepcopy(SPEC)
    spec["extends"] = "t.nothing@1"
    root = make_root(templates=[TPL_BASE], specs=[spec])
    with pytest.raises(errors.ResolveError, match=r"unknown template t\.nothing"):
        resolve.resolve_slug("demo_squat", roots_for(root))


def test_extends_cycle_is_reported_with_its_path(make_root):
    a = copy.deepcopy(TPL_BASE)
    a["extends"] = "t.child@1"
    root = make_root(templates=[a, TPL_CHILD], specs=[SPEC])
    with pytest.raises(errors.ResolveError, match=r"extends cycle: t\.child@1 -> t\.base@1 -> t\.child@1"):
        resolve.resolve_slug("demo_squat", roots_for(root))


def test_template_file_name_must_match_its_identity(make_root, tmp_path):
    root = make_root(templates=[TPL_BASE, TPL_CHILD], specs=[SPEC])
    (root / "templates" / "t.base@1.json").rename(root / "templates" / "t.base@2.json")
    spec = copy.deepcopy(SPEC)
    spec["extends"] = "t.base@2"
    (root / "specs" / "demo_squat.json").write_text(__import__("json").dumps(spec))
    with pytest.raises(errors.ResolveError, match="declares t.base@1"):
        resolve.resolve_slug("demo_squat", roots_for(root))


def test_conflicting_duplicate_template_is_an_error(make_root):
    other = copy.deepcopy(TPL_BASE)
    other["params"]["stance_width"]["v"] = 2.0
    r1 = make_root(templates=[TPL_BASE, TPL_CHILD], specs=[SPEC], name="a")
    r2 = make_root(templates=[other], name="b")
    with pytest.raises(errors.ResolveError, match=r"t\.base@1 is defined differently"):
        resolve.resolve_slug("demo_squat", [SpecRoot(r1), SpecRoot(r2)])


def test_unknown_slug(make_root):
    root = make_root(templates=[TPL_BASE])
    with pytest.raises(errors.ResolveError, match="no spec named 'ghost'"):
        resolve.resolve_slug("ghost", roots_for(root))


def test_every_resolved_value_carries_its_layer(make_root):
    root = make_root(templates=[TPL_BASE, TPL_CHILD], specs=[SPEC])
    r = resolve.resolve_slug("demo_squat", roots_for(root))
    for ptr, _ in leaves(r.doc):
        p = r.provenance_of(ptr)
        assert p is not None, ptr
        assert p["layer"] in {"template", "spec", "overlay"}
    assert r.provenance_of("/params/stance_width") == {"layer": "template", "ref": "t.child@1", "source": "template"}
    assert r.provenance_of("/params/grip/type") == {"layer": "template", "ref": "t.base@1", "source": "template"}
    assert r.provenance_of("/params/grip/half_width")["layer"] == "spec"
    assert r.provenance_of("/params/grip/half_width")["ref"] == "demo_squat@rev3"
    assert r.provenance_of("/phases")["ref"] == "t.base@1"
    assert r.provenance_of("/slug")["layer"] == "spec"


def test_resolution_is_deterministic(make_root):
    root = make_root(templates=[TPL_BASE, TPL_CHILD], specs=[SPEC])
    a = resolve.resolve_slug("demo_squat", roots_for(root))
    b = resolve.resolve_slug("demo_squat", roots_for(root))
    assert a.doc == b.doc and a.provenance == b.provenance
    assert a.motion_key("male") == b.motion_key("male")


def test_resolved_doc_validates_as_resolved(make_root):
    from titere_motion import schema
    root = make_root(templates=[TPL_BASE, TPL_CHILD], specs=[SPEC])
    r = resolve.resolve_slug("demo_squat", roots_for(root))
    assert schema.validate_document(r.doc, kind="resolved") == []


def test_implement_variants_do_not_inherit_each_others_props():
    """press.vertical carries no implement, so a dumbbell press never inherits a barbell's mass."""
    from titere_motion.templates import TemplateStore
    store = TemplateStore()
    db = resolve.resolve_doc({"schema": "titere.motion/1.0", "slug": "db_press", "rev": 1,
                              "extends": "press.vertical.dumbbell@1", "review": {"status": "draft"},
                              "provenance": {}})
    assert set(db.doc["props"]) == {"db_l", "db_r"}
    assert [t.ref for t in db.templates] == ["press.vertical.dumbbell@1", "press.vertical@1", "stance.standing@1"]
    assert "props" not in store.get("press.vertical@1").doc
