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
