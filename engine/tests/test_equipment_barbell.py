"""Barbell variants: a lighter or shorter bar and an EZ bar, described by the spec; the standard
barbell unchanged."""

import copy

import numpy as np
import pytest

from titere_motion import compile as compile_mod
from titere_motion import paths, resolve
from titere_motion.gates import Context
from titere_motion.model import equipment
from titere_motion.model.mjcf import prop_geometry
from titere_motion.solver import problem as pm

ROOTS = paths.discover(None, env={})
PROFILES = ("male", "female")


def parts(g):
    return {p: (t, w, r) for p, t, w, r in g["geoms"]}


def ez(**bar):
    doc = copy.deepcopy(resolve.resolve_slug("example_ez_bar_curl", ROOTS))
    doc.doc["props"]["bar"].update(bar)
    return doc


def test_a_barbell_without_the_new_fields_is_the_standard_one():
    g = prop_geometry("bar", {"kind": "barbell", "mass_kg": 60})
    assert set(g) == {"kind", "mass_kg", "geoms", "axis", "grip_half_length_m", "movable", "grip_part", "plate_radius_m"}
    assert [p for p, *_ in g["geoms"]] == ["shaft", "sleeve.L", "sleeve.R", "plate.L", "plate.R"]


def test_a_shorter_lighter_bar_keeps_its_mass_split_and_its_sleeves():
    g = prop_geometry("bar", {"kind": "barbell", "mass_kg": 20, "bar_mass_kg": 8, "length_m": 1.5, "sleeve_length_m": 0.25,
                              "plate_radius_m": 0.11})
    p = parts(g)
    assert p["shaft"][1][1][0] - p["shaft"][1][0][0] == pytest.approx(1.5)
    assert g["grip_half_length_m"] == pytest.approx(0.75 - 0.25 - 0.03)
    t = abs(p["plate.L"][1][1][0] - p["plate.L"][1][0][0])
    assert 6.0 == pytest.approx(2000.0 * np.pi * 0.11 ** 2 * t)            # 6 kg a side on an 8 kg bar
    assert not [k for k in parts(prop_geometry("bar", {"kind": "barbell", "mass_kg": 8, "bar_mass_kg": 8})) if "plate" in k]
    with pytest.raises(ValueError, match="at least 8"):
        prop_geometry("bar", {"kind": "barbell", "mass_kg": 5, "bar_mass_kg": 8.0})
    with pytest.raises(ValueError, match="too short"):
        prop_geometry("bar", {"kind": "barbell", "mass_kg": 10, "bar_mass_kg": 8, "length_m": 0.6, "sleeve_length_m": 0.2})


@pytest.mark.parametrize("angle", (25.0, -25.0, 90.0))
def test_an_angled_shaft_is_one_continuous_bar_mirrored_about_its_middle(angle):
    g = prop_geometry("bar", {"kind": "barbell", "mass_kg": 20, "bar_mass_kg": 8, "length_m": 1.2, "sleeve_length_m": 0.17,
                              "grip_angle_deg": angle, "grip_half_width_m": 0.19})
    p = parts(g)
    for s, sg in (("L", 1.0), ("R", -1.0)):
        a, b = (np.array(x) for x in p[f"grip.{s}"][1])
        assert np.allclose(0.5 * (a + b), [sg * 0.19, 0, 0])               # the palm's place, on the bar's axis
        axis = (b - a) / np.linalg.norm(b - a)
        assert np.degrees(np.arccos(abs(axis[0]))) == pytest.approx(abs(angle), abs=1e-6)
        assert abs(axis @ g["grips"][s][1]) == pytest.approx(1.0)
        assert any(np.allclose(x, y) for x in (a, b) for y in p["shaft"][1])        # joined to the centre
        assert any(np.allclose(x, y) for x in (a, b) for y in p[f"outer.{s}"][1])   # and to the outer section


def test_the_spec_says_which_way_the_angled_grips_turn_and_where_they_are():
    cfg = pm.build(ez(), "male").props["bar"]
    assert cfg["grip_angle_deg"] == -25.0                                  # supinated: turned the other way
    res = ez()
    res.doc["params"]["grip"]["type"] = "pronated"
    assert pm.build(res, "male").props["bar"]["grip_angle_deg"] == 25.0
    del res.doc["params"]["grip"]["type"]
    with pytest.raises(pm.ProblemError, match="grip.type"):
        pm.build(res, "male")
    with pytest.raises(pm.ProblemError, match="0 .a straight bar. to 90"):
        pm.build(ez(grip_angle={"v": 120, "unit": "deg"}), "male")
    with pytest.raises(pm.ProblemError, match="not applied"):
        pm.build(ez(knurling={"v": 1, "unit": "m"}), "male")


@pytest.mark.parametrize("profile", PROFILES)
def test_ez_bar_curl_compiles_qa_green_with_the_hands_on_the_angled_grips(profile):
    res = compile_mod.compile_target("example_ez_bar_curl", profile)
    assert res.exit_code == 0 and res.qa["qa_green"], [it["target"] for it in res.infeasible["items"]][:6]
    ctx = Context(res.motion)
    p = ctx.model.props["bar"]
    for i in (0, res.motion.n // 3):
        R = ctx.xmat[i, p.body].reshape(3, 3)
        for s in ("L", "R"):
            g = ctx.site_xmat[i, ctx.model.sites[f"grip_axis.{s}"]].reshape(3, 3)[:, 2]
            assert abs(g @ (R @ equipment.grip_line(p.data, s)[1])) > np.cos(np.radians(0.5))
            assert abs(g @ R[:, 0]) == pytest.approx(np.cos(np.radians(25)), abs=0.01)      # not along the bar
    assert np.ptp(ctx.measures()["elbow_flex.L"]) > 100.0
