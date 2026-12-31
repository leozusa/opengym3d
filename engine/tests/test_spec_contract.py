"""What a spec says is applied or refused, never dropped in silence: placement params, posture names and
their contacts, the fields and the place of a bench, contacts that never touch, bands under a target."""

import copy

import numpy as np
import pytest

import handbuilt as hb
from titere_motion import paths, resolve, semantic, tables
from titere_motion.gates import Context, contact
from titere_motion.solver import problem as pm
from titere_motion.solver.problem import Target

ROOTS = paths.discover(None, env={})


def edited(slug, edit):
    doc = copy.deepcopy(resolve.resolve_slug(slug, ROOTS).doc)
    edit(doc)
    return doc


def build(slug, edit=lambda d: None, profile="male"):
    return pm.build(resolve.resolve_doc(edited(slug, edit), ROOTS), profile)


def contacts(*specs):
    return [{"site": s, "on": "floor", "lock": lock, "phase": "all", **({"at": at} if at else {})}
            for s, lock, at in specs]


# ---- placement params: applied to every contact of the limb, or not used, or refused

def test_stance_width_places_a_sole_and_a_forefoot():
    def edit(d):
        d["contacts"] = contacts(("sole.L", "full", None), ("forefoot.R", "full", None))
        d["params"].update(stance_width={"v": 1.4, "unit": "hip_width"}, posture="stance")
    p = build("example_split_squat", edit)
    half = 0.7 * 2 * abs(p.model.anth.landmarks["hjc"][0])
    assert p.placement["sole.L"]["x"] == pytest.approx(half)
    assert p.placement["forefoot.R"]["x"] == pytest.approx(-half)
    assert "stance_width" not in p.unused_params


def test_hand_half_width_places_forearms():
    def edit(d):
        for c in d["contacts"]:
            c.pop("at", None)
        d["params"]["hand_half_width"] = {"v": 1.1, "unit": "shoulder_half"}
    p = build("example_forearm_plank", edit)
    x = {k: v["x"] for k, v in p.placement.items() if k.startswith(("forearm", "elbow")) and "x" in v}
    half = 1.1 * abs(p.model.anth.landmarks["sjc"][0])
    assert x and all(abs(v) == pytest.approx(half) for v in x.values())
    assert "hand_half_width" not in p.unused_params


def test_foot_half_width_places_forefeet():
    def edit(d):
        d["contacts"] = contacts(("forefoot.L", "full", None), ("forefoot.R", "full", None))
        d["params"].pop("stance_width", None)
        d["params"].update(foot_half_width={"v": 0.08, "unit": "H"}, posture="stance")
    p = build("example_split_squat", edit)
    assert p.placement["forefoot.L"]["x"] == pytest.approx(0.08 * p.model.profile.stature_m)
    assert "foot_half_width" not in p.unused_params


def test_a_param_every_contact_overrides_is_reported_as_not_used():
    side = {"lateral": {"v": 0.07, "unit": "H"}}

    def edit(d):
        d["contacts"] = contacts(("sole.L", "full", side), ("sole.R", "full", side))
        d["params"].update(stance_width={"v": 1.4, "unit": "hip_width"}, posture="stance")
    assert "stance_width" in build("example_split_squat", edit).unused_params


def test_a_param_that_would_place_one_foot_and_not_the_other_is_refused():
    def edit(d):
        d["contacts"] = contacts(("sole.L", "full", None), ("toe_tip.R", "position", None))
        d["params"].update(stance_width={"v": 1.4, "unit": "hip_width"}, posture="stance")
    with pytest.raises(pm.ProblemError, match="stance_width.*toe_tip.R needs its own at.lateral"):
        build("example_split_squat", edit)


@pytest.mark.parametrize("slug,param", [("example_deadlift", "hand_half_width"), ("example_goblet_squat", "hand_half_width"),
                                        ("example_pull_up", "hand_half_width"), ("example_deadlift", "hands_forward_of_origin")])
def test_a_param_for_hands_on_a_support_is_not_used_by_hands_on_a_prop(slug, param):
    q = {"v": 1.1, "unit": "shoulder_half"} if param == "hand_half_width" else {"v": 0.2, "unit": "H"}
    assert param in build(slug, lambda d: d["params"].update({param: q})).unused_params


@pytest.mark.parametrize("slug", ["example_pull_up", "example_goblet_squat", "example_rope_pushdown", "example_band_curl",
                                  "example_deadlift", "example_dumbbell_curl"])
def test_a_place_for_a_hand_whose_prop_or_grip_sets_it_is_refused(slug):
    """Whatever the part of the prop is called: a rope, the horns of a goblet hold, a band's grip, a fixed bar."""
    def edit(d):
        c = next(c for c in d["contacts"] if "palm_center" in str(c["site"]))
        c["at"] = {"lateral": {"v": 0.4, "unit": "m"}}
    with pytest.raises(pm.ProblemError, match="at places a contact on the floor or a support pad"):
        build(slug, edit)


# ---- posture names and the contacts that define them

@pytest.mark.parametrize("name", ["stanse", "Standing", ""])
def test_an_unknown_posture_is_refused(name):
    doc = edited("example_split_squat", lambda d: d["params"].update(posture=name))
    assert any("unknown posture" in e for e in semantic.check(doc).errors)
    with pytest.raises(pm.ProblemError, match="unknown posture"):
        build("example_split_squat", lambda d: d["params"].update(posture=name))


@pytest.mark.parametrize("name,slug", [("kneeling", "example_split_squat"), ("side_plank", "example_split_squat"),
                                       ("supine_free", "example_forearm_plank"), ("prone", "example_split_squat"),
                                       ("quadruped", "example_split_squat"), ("seated", "example_deadlift")])
def test_a_posture_without_its_contacts_is_refused(name, slug):
    doc = edited(slug, lambda d: d["params"].update(posture=name))
    assert any(f"{name} needs a contact of" in e for e in semantic.check(doc).errors)
    with pytest.raises(pm.ProblemError, match="needs a contact of"):
        build(slug, lambda d: d["params"].update(posture=name))


def test_every_posture_of_the_table_says_its_contacts():
    t = tables.load("postures")
    known = t["defining_contacts"]["postures"]
    assert set(t["postures"]) <= set(known)
    model = build("example_split_squat").model
    sites = {s.split(".")[0] for s in model.sites}
    for name, lists in known.items():
        assert lists and all(lists), name
        assert {s for any_of in lists for s in any_of} <= sites, name


# ---- a bench that stands off the origin, and the fields of the static props

def test_the_lifter_goes_with_a_bench_that_is_moved_forward():
    here = build("example_bench_press")
    there = build("example_bench_press", lambda d: d["props"]["bench"].update(forward={"v": 0.6, "unit": "m"}))
    assert there.placement["sacrum"]["y"] == pytest.approx(here.placement["sacrum"]["y"] - 0.6)
    assert there.placement["sacrum"]["x"] == here.placement["sacrum"]["x"]


@pytest.mark.parametrize("field", ["lateral", "turn"])
def test_a_bench_off_the_midline_under_a_lying_lifter_is_refused(field):
    q = {"v": 30, "unit": "deg"} if field == "turn" else {"v": 0.3, "unit": "m"}
    with pytest.raises(pm.ProblemError, match="moves only forward"):
        build("example_bench_press", lambda d: d["props"]["bench"].update({field: q}))


def test_unknown_fields_of_a_bench_and_a_mat_are_refused():
    with pytest.raises(pm.ProblemError, match="pad_hieght of a bench"):
        build("example_bench_press", lambda d: d["props"]["bench"].update(pad_hieght={"v": 0.4, "unit": "m"}))
    with pytest.raises(pm.ProblemError, match="thicknes of a mat"):
        build("example_forearm_plank",
              lambda d: d.setdefault("props", {}).update(mat={"kind": "mat", "thicknes": {"v": 0.02, "unit": "m"}}))


# ---- a contact that never touches

def ghost(d):
    d["keyposes"]["ghost"] = copy.deepcopy(next(iter(d["keyposes"].values())))
    d["contacts"].append({"site": "palm_center.L", "on": "floor", "lock": "none", "phase": ["ghost"]})


def test_a_contact_of_a_keypose_no_phase_reaches_is_an_error():
    assert any("it would never touch" in e for e in semantic.check(edited("example_split_squat", ghost)).errors)
    with pytest.raises(pm.ProblemError, match="it would never touch"):
        build("example_split_squat", ghost)


def test_a_contact_with_no_active_frame_fails_its_gate(monkeypatch):
    mo = hb.standing("male")
    ctx = Context(mo)
    c = next(c for c in mo.contacts if c.site == "sole.L")
    monkeypatch.setattr(type(c), "active", lambda self, i: self is not c)
    g = contact.run(ctx)
    assert g["status"] == "FAIL"
    assert g["checks"]["never_active.sole.L@floor"]["status"] == "FAIL"
    assert "support.sole.L@floor" not in g["checks"]


# ---- bands under a target

def bands(**targets):
    return build("example_split_squat").posture_bands({k.replace("__", "."): t for k, t in targets.items()})


def test_only_a_hard_target_or_a_bound_lifts_a_posture_band():
    whole = bands()["lumbar_flex"]
    assert "lumbar_flex" not in bands(lumbar_flex=Target("lumbar_flex", "deg", v=45.0))
    assert "lumbar_flex" not in bands(lumbar_flex=Target("lumbar_flex", "deg", hi=30.0))
    wide = bands(lumbar_flex=Target("lumbar_flex", "deg", v=45.0, w=0.3))["lumbar_flex"]
    assert wide["max"] == 45.0 and wide["min"] == whole["min"]
    inside = bands(lumbar_flex=Target("lumbar_flex", "deg", v=10.0, w=0.3))["lumbar_flex"]
    assert (inside["min"], inside["max"]) == (whole["min"], whole["max"])


# ---- small ones

def test_a_contact_on_a_prop_the_spec_does_not_declare_is_a_message():
    with pytest.raises(pm.ProblemError, match="'nobox' is not declared"):
        build("example_split_squat", lambda d: d["contacts"][0].update(on="prop.nobox.top"))


def test_a_foot_turned_beyond_sideways_is_out_of_range():
    def edit(d):
        d["contacts"][0].setdefault("at", {})["turn_out"] = {"v": 120, "unit": "deg"}
    assert any("at.turn_out" in e and "outside [-90, 90]" in e
               for e in semantic.check(edited("example_split_squat", edit)).errors)
    with pytest.raises(pm.ProblemError, match="turn_out"):
        build("example_split_squat", edit)
