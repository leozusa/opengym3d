"""F1 data tables: versioned, every value cited or marked own, physiotherapist flag."""

import re

import pytest

from titere_motion import hashing, tables

AUTHOR_YEAR = re.compile(r"^(de |van |von )?[A-Z][^0-9]* (19|20)\d\d[a-z]?$")   # "de Leva 1996" too


def _sourced(node, path=""):
    """Yield (path, node) for every dict that carries a value needing provenance."""
    if isinstance(node, dict):
        if any(k in node for k in ("source", "basis")):
            yield path, node
        for k, v in node.items():
            if k not in ("references",):
                yield from _sourced(v, f"{path}/{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _sourced(v, f"{path}/{i}")


@pytest.mark.parametrize("name", tables.MODEL_TABLES + tables.DYNAMIC_TABLES)
def test_model_tables_are_versioned_and_in_the_compiler_identity(name):
    t = tables.load(name)
    assert t["table"] == name and isinstance(t["version"], int)
    assert tables.path_of(name).name == f"{name}@{t['version']}.json"
    own = name in tables.DYNAMIC_TABLES
    ident = hashing.compiler_identity(dynamics=True)
    assert name in (ident["dynamics"]["tables"] if own else ident["model_tables"])


@pytest.mark.parametrize("name", tables.MODEL_TABLES + tables.DYNAMIC_TABLES)
def test_every_entry_is_cited_or_marked_own_or_policy(name):
    t = tables.load(name)
    refs = t.get("references", {})
    entries = list(_sourced(t))
    assert entries
    for path, e in entries:
        if "source" in e:
            for s in e["source"]:
                assert AUTHOR_YEAR.match(s), (path, s)
                assert s in refs, (path, s)
        else:
            assert e["basis"] in ("own", "policy"), path


def test_torque_capacity_covers_both_sexes_and_is_flagged_for_review():
    t = tables.load("joint_torque_capacity")
    assert t["physiotherapist_review"] is True
    for key, e in t["entries"].items():
        for sex in ("male", "female"):
            rows = e[sex]["at"] if "at" in e[sex] else [[None, e[sex]["mean"], e[sex]["sd"]]]
            for _, mean, sd in rows:
                assert mean > 0 and 0 < sd < mean, key
        if "at" not in e["male"]:
            assert e["female"]["mean"] < e["male"]["mean"], key


def test_torque_capacity_values_are_the_cited_means():
    e = tables.load("joint_torque_capacity")["entries"]
    # Harbo et al. 2012, Tables 3 and 4
    assert (e["knee_flex-"]["male"]["mean"], e["knee_flex-"]["female"]["mean"]) == (246.6, 166.6)
    assert (e["elbow_flex+"]["male"]["mean"], e["elbow_flex+"]["male"]["sd"]) == (50.9, 13.6)
    assert e["hip_flex-"]["mode"].startswith("isokinetic")
    # Keller & Roy 2002: extension strength at -20 and 50 deg of trunk flexion
    assert e["lumbar_flex-"]["male"]["at"] == [[-20, 235.8, 85.2], [50, 464.9, 150.7]]


def test_gate_thresholds_hold_the_design_values():
    g = tables.load("gate_thresholds")
    assert g["contact"]["grip_axis_distance_max_m"]["value"] == 0.010
    assert (g["contact"]["support_height_min_m"]["value"], g["contact"]["support_height_max_m"]["value"]) == (
        -0.010, 0.015)
    assert g["contact"]["slip_max_m"]["value"] == 0.005
    assert g["geometry"]["bone_length_drift_max"]["value"] == 0.005
    assert g["geometry"]["symmetry_max_deg"]["value"] == 5.0
    assert g["balance"]["com_margin_m"]["value"] == 0.02
    assert g["balance"]["bar_tilt_max_deg"]["value"] == 3.0
    assert g["collision"]["self_overlap_max_m"]["value"] == 0.010
    assert g["dynamics"]["residual_force_fraction"]["value"] == 0.05
    assert g["dynamics"]["residual_moment_fraction"]["value"] == 0.01
    assert g["dynamics"]["friction_mu"]["value"] == 0.8


def test_allow_list_is_explicit_and_never_lets_the_bar_through_the_legs():
    a = tables.load("collision_allowlist")
    for e in a["self"]:
        assert e["reason"] and ("max_overlap_m" in e)
    legs = {"femur", "tibia", "talus", "calcaneus", "toes"}
    assert not [e for e in a["prop"] if e["prop"] == "barbell" and e["segment"] in legs]
    assert ["femur", "femur"] not in [sorted(e["pair"]) for e in a["self"]]
