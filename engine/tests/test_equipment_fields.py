"""A prop field the model would drop is refused, and so is a prop without what it needs: by the solver
and by ``validate``, with the reason."""

import copy
import json

import pytest
from conftest import ENGINE

from titere_motion import paths, resolve, validate
from titere_motion.solver import problem as pm

ROOTS = paths.discover(None, env={})


def q(v, unit):
    return {"v": v, "unit": unit}


def changed(slug, change):
    res = copy.deepcopy(resolve.resolve_slug(slug, ROOTS))
    change(res.doc)
    return res


def prop(**fields):
    """Sets (or, with None, drops) fields of the spec's only prop."""
    def change(doc):
        p = next(iter(doc["props"].values()))
        for k, v in fields.items():
            if v is None:
                p.pop(k, None)
            else:
                p[k] = v
    return change


def grip(**fields):
    return lambda doc: doc["params"].setdefault("grip", {}).update(fields)


REFUSED = [
    ("example_rope_pushdown", prop(length=q(0.9, "m")), "props.cable.length: not applied to a cable with attachment rope"),
    ("example_rope_pushdown", prop(grip_angle=q(45, "deg")), "props.cable.grip_angle: not applied to a cable with attachment rope"),
    ("example_cable_one_arm_curl", prop(length=q(0.9, "m")), "attachment handle"),
    ("example_band_curl", prop(length=q(0.9, "m")), "props.band.length: not applied to a band with attachment loop"),
    ("example_dead_hang", prop(spacing=q(0.9, "m")), "props.rig.spacing: not applied to a fixed_bar with layout single"),
    ("example_dip", grip(half_width=q(0.1, "m")), "params.grip.half_width: each hand holds its own bar"),
    ("example_cable_row", prop(anchor=None), "a cable needs its anchor"),
    ("example_cable_row", prop(anchor={"height": -1, "forward": q(1.0, "m")}), "the pulley is above the floor"),
    ("example_cable_row", prop(anchor={"height": q(0.0, "m"), "forward": q(1.0, "m")}), "the pulley is above the floor"),
    ("example_cable_row", prop(load=None), "a cable needs its load"),
    ("example_band_curl", prop(stiffness=None), "a band needs its stiffness"),
    ("example_band_curl", prop(rest_length=None), "a band needs its rest_length"),
    ("example_band_curl", prop(anchor=None), "a band needs its anchor"),
    ("example_kettlebell_suitcase_deadlift", prop(mass=None), "a kettlebell needs its mass"),
]


@pytest.mark.parametrize("slug, change, message", REFUSED)
def test_the_solver_and_validate_refuse_it_with_the_same_words(slug, change, message, tmp_path):
    with pytest.raises(pm.ProblemError, match=message):
        pm.build(changed(slug, change), "male")
    doc = json.loads((ENGINE / "examples" / "specs" / f"{slug}.json").read_text())
    change(doc)
    f = tmp_path / f"{slug}.json"
    f.write_text(json.dumps(doc))
    rep = validate.validate_file(f, ROOTS)
    assert not rep.ok and any(message in e for e in rep.errors), rep.errors


@pytest.mark.parametrize("slug, change", [
    ("example_cable_pushdown", prop(length=q(0.8, "m"))),
    ("example_dip", prop(spacing=q(0.6, "m"))),
    ("example_dead_hang", grip(half_width=q(0.3, "m"))),
])
def test_the_same_fields_are_applied_where_they_mean_something(slug, change):
    a, b = pm.build(resolve.resolve_slug(slug, ROOTS), "male"), pm.build(changed(slug, change), "male")
    name = next(iter(a.props))
    assert repr(a.model.props[name].data) != repr(b.model.props[name].data) or a.grip_half_width_m != b.grip_half_width_m


def test_every_public_example_stays_valid():
    for f in sorted((ENGINE / "examples" / "specs").glob("*.json")):
        rep = validate.validate_file(f, ROOTS)
        assert rep.ok, (f.name, rep.errors)
