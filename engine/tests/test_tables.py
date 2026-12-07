"""Versioned tables: anatomical limits (hard), technique windows (warning), couplings."""

import re

import pytest

from titere_motion import skeleton, tables

AUTHOR_YEAR = re.compile(r"^[A-Z][^0-9]* (19|20)\d\d[a-z]?$")   # "Author[ et al.] YEAR"


def all_entries():
    for name in tables.TABLES:
        t = tables.load(name)
        for key, entry in tables.entries(t):
            yield name, key, entry


def test_tables_are_versioned_files():
    for name in tables.TABLES:
        t = tables.load(name)
        assert t["table"] == name and isinstance(t["version"], int)
        assert tables.path_of(name).name == f"{name}@{t['version']}.json"


ENTRIES = list(all_entries())


@pytest.mark.parametrize("name,key,entry", ENTRIES, ids=[f"{n}:{k}" for n, k, _ in ENTRIES])
def test_every_value_cites_a_public_source(name, key, entry):
    assert entry["source"], (name, key)
    for s in entry["source"]:
        assert AUTHOR_YEAR.match(s), (name, key, s)


def test_limits_are_ordered_and_measured_in_degrees():
    for measure, e in tables.load("anatomical_limits")["limits"].items():
        assert e["min"] < e["max"], measure
        assert skeleton.MEASURES[measure]["unit"] == "deg"


def test_mirrored_measures_are_exact_negations():
    lim = tables.load("anatomical_limits")["limits"]
    for a, b in (("hip_flex", "hip_ext"), ("shoulder_flex", "shoulder_ext"), ("wrist_flex", "wrist_ext")):
        assert lim[a]["min"] == -lim[b]["max"] and lim[a]["max"] == -lim[b]["min"]


def test_technique_windows_lie_inside_anatomical_limits():
    lim = tables.load("anatomical_limits")["limits"]
    for family, poses in tables.load("technique_windows")["windows"].items():
        for pose, measures in poses.items():
            for m, w in measures.items():
                assert m in skeleton.MEASURES, (family, pose, m)
                assert w["min"] < w["max"]
                if m in lim:
                    assert lim[m]["min"] <= w["min"] and w["max"] <= lim[m]["max"], (family, pose, m)


def test_scapulohumeral_rhythm_is_about_two_to_one():
    c = tables.load("couplings")["couplings"]["scapulohumeral_rhythm"]
    assert c["ratio"] == 2.0 and c["band"][0] < 2.0 < c["band"][1]


def test_lumbopelvic_rhythm_in_hinges_keeps_lumbar_share_small():
    c = tables.load("couplings")["couplings"]["lumbopelvic_rhythm_hinge"]
    assert 0 < c["lumbar_share_max"] < 0.5


def test_pronation_by_grip_type_covers_the_grips_and_respects_limits():
    c = tables.load("couplings")["couplings"]["pronation_by_grip"]["grips"]
    lim = tables.load("anatomical_limits")["limits"]["forearm_pro"]
    assert {"pronated", "supinated", "neutral", "mixed"} <= set(c)
    for grip, w in c.items():
        if grip == "mixed":
            continue
        assert lim["min"] <= w["min"] < w["max"] <= lim["max"], grip
    assert c["pronated"]["min"] > 0 > c["supinated"]["max"]


def test_neutral_wrist_under_load_is_within_limits():
    c = tables.load("couplings")["couplings"]["neutral_wrist_under_load"]
    lim = tables.load("anatomical_limits")["limits"]
    for m in ("wrist_flex", "wrist_ulnar_dev"):
        assert lim[m]["min"] <= c[m]["min"] < 0 < c[m]["max"] <= lim[m]["max"]


@pytest.mark.parametrize("value,ok", [(150.0, True), (152.0, True), (152.1, False), (-7.0, True), (-7.5, False)])
def test_rom_hard_fail_beyond_two_degrees(value, ok):
    lim = tables.load("anatomical_limits")["limits"]["knee_flex"]
    assert (lim["min"], lim["max"]) == (-5, 150)
    assert (tables.rom_violation("knee_flex", value) is None) == ok


def test_versions_are_part_of_the_compiler_identity():
    ids = tables.identity()
    assert set(ids) == set(tables.TABLES)
    for name, v in ids.items():
        assert re.fullmatch(name + r"@\d+:[0-9a-f]{64}", v)
