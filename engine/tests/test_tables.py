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


# --- every degree measure is bounded ------------------------------------------------------

# the opt-in measures are bounded by the model's end stops instead (tests/test_scene_skeleton.py)
DEG_MEASURES = sorted(m for m, d in skeleton.MEASURES.items()
                      if d["unit"] == "deg" and m not in skeleton.OPT_IN_MEASURES)


@pytest.mark.parametrize("measure", DEG_MEASURES)
def test_every_degree_measure_has_an_anatomical_limit_or_a_sanity_range(measure):
    t = tables.load("anatomical_limits")
    assert measure in t["limits"] or measure in t["orientation"]["measures"], measure
    assert not (measure in t["limits"] and measure in t["orientation"]["measures"]), measure


def test_segment_orientations_have_a_geometric_range_for_any_posture():
    o = tables.load("anatomical_limits")["orientation"]["measures"]
    for m in ("trunk_incl", "shin_incl", "body_incl", "pelvis_tilt"):
        assert m in o, m
        assert o[m]["any"]["min"] < o[m]["any"]["max"]
    assert (o["body_incl"]["any"]["min"], o["body_incl"]["any"]["max"]) == (-90, 90)
    for m in ("trunk_incl", "shin_incl", "pelvis_tilt"):
        assert (o[m]["any"]["min"], o[m]["any"]["max"]) == (-180, 180)


def test_standing_sanity_ranges_lie_inside_the_geometric_range():
    o = tables.load("anatomical_limits")["orientation"]["measures"]
    for m, e in o.items():
        for posture, r in e.get("postures", {}).items():
            assert e["any"]["min"] <= r["min"] < r["max"] <= e["any"]["max"], (m, posture)


def test_standing_shin_inclination_is_the_ankle_range_with_flat_feet():
    o = tables.load("anatomical_limits")["orientation"]["measures"]["shin_incl"]["postures"]["standing"]
    a = tables.load("anatomical_limits")["limits"]["ankle_dorsi"]
    assert (o["min"], o["max"]) == (a["min"], a["max"])


@pytest.mark.parametrize("measure,value", [
    ("knee_valgus", 45), ("scap_elev", 90), ("scap_retract", 60), ("shoulder_plane", 170),
])
def test_impossible_joint_angles_are_outside_the_limits(measure, value):
    assert tables.rom_violation(measure, value) is not None


@pytest.mark.parametrize("measure,posture,value,ok", [
    ("trunk_incl", "standing", 170, False), ("trunk_incl", "standing", 56, True),
    ("trunk_incl", "supine_bench", -90, True), ("trunk_incl", None, 190, False),
    ("pelvis_tilt", "standing", 120, False), ("pelvis_tilt", "standing", 45, True),
    ("shin_incl", "standing", 60, False), ("shin_incl", "prone_plank", 75, True),
    ("body_incl", None, 95, False), ("body_incl", "prone_plank", 20, True),
])
def test_segment_orientation_sanity(measure, posture, value, ok):
    assert (tables.rom_violation(measure, value, posture=posture) is None) == ok


def test_a_degree_measure_without_any_limit_is_reported():
    assert tables.rom_violation("no_such_angle", 0) is not None


def test_knee_valgus_over_ten_degrees_is_a_rule_per_archetype():
    r = tables.load("anatomical_limits")["rules"]["knee_valgus_over_threshold"]
    assert r["measure"] == "knee_valgus" and r["above_deg"] == 10
    assert r["otherwise"] == "warning"
    assert {"squat.barbell_back", "hinge.barbell_floor"} <= set(r["fail_in"])
    assert tables.knee_valgus_severity(12, ["squat.barbell_back", "stance.standing"]) == "error"
    assert tables.knee_valgus_severity(12, ["raise.lateral", "stance.standing"]) == "warning"
    assert tables.knee_valgus_severity(10, ["squat.barbell_back"]) is None


# --- wrist under load: grip vs flat-palm support --------------------------------------------

def test_neutral_wrist_coupling_applies_to_loaded_grips_only():
    c = tables.load("couplings")["couplings"]
    assert c["neutral_wrist_under_load"]["applies_to"] == "grip"
    assert c["wrist_extension_palm_support"]["applies_to"] == "palm_support"


def test_grip_hard_limit_for_wrist_extension_is_unchanged():
    assert tables.rom_violation("wrist_ext", 72) is None
    assert tables.rom_violation("wrist_ext", 73) is not None


def test_flat_palm_push_up_wrist_range_is_compatible_with_the_tables():
    """Palm flat on the floor, fingers forward: wrist extension = 90 deg minus how far the forearm
    leans back from vertical. A push-up keeps the forearm between vertical and ~15 deg back."""
    expected = (90 - 15, 90)
    lim = tables.load("anatomical_limits")["conditions"]["palm_support"]["limits"]
    corridor = tables.load("couplings")["couplings"]["wrist_extension_palm_support"]["wrist_ext"]
    assert lim["wrist_ext"]["min"] <= corridor["min"] <= expected[0]
    assert expected[1] <= corridor["max"] <= lim["wrist_ext"]["max"]
    for x in expected:
        assert tables.rom_violation("wrist_ext", x, condition="palm_support") is None
        assert tables.rom_violation("wrist_flex", -x, condition="palm_support") is None
    lim_all = tables.load("anatomical_limits")["limits"]
    assert lim["wrist_ext"]["min"] == lim_all["wrist_ext"]["min"]
    assert lim["wrist_flex"]["max"] == lim_all["wrist_flex"]["max"]
    assert lim["wrist_flex"]["min"] == -lim["wrist_ext"]["max"]


def test_the_two_limits_of_version_3_say_they_await_the_physiotherapist():
    new, old = tables.load("anatomical_limits"), tables.load("anatomical_limits", 2)
    changed = {k for k in new["limits"] if new["limits"][k] != old["limits"].get(k)}
    assert changed == {"shoulder_plane", "knee_valgus", "knee_over_foot"}
    assert all("pending" in new["limits"][k]["status"] for k in changed)
    e = tables.limit("shoulder_plane")
    got = tables.lower_bound("shoulder_plane", e, [0.0, 60.0, 62.0, 68.0, 120.0])
    assert got == pytest.approx([-180.0, -180.0, -67.06, -45.0, -45.0], abs=0.1)
    assert tables.lower_bound("elbow_flex", tables.limit("elbow_flex"), [10.0]) == pytest.approx([-5.0])
    # a target behind the frontal plane is a spec's to ask; past the back it is not
    assert tables.rom_violation("shoulder_plane", -80) is None and tables.rom_violation("shoulder_plane", 170)
