"""Physical model: profiles, de Leva masses, deterministic MJCF, joint axes, sites, props, proxies."""

import os
import subprocess
import sys

import mujoco
import numpy as np
import pytest

from conftest import ENGINE
from titere_motion import tables
from titere_motion.model import anthropometry, build_model, hinge_dofs, profile
from titere_motion.model.mjcf import joint_range, prop_geometry
from titere_motion.motion import compose
from titere_motion.gates import collision

PROFILES = ("male", "female")


def test_profile_defaults_are_the_owners_reference_profiles():
    """The project owner's athletic reference profiles (2026-12-08), male 1.79 m / 80 kg and
    female 1.68 m / 63 kg, in a new anthropometry version; version 1 stays as published."""
    assert (profile("male").stature_m, profile("male").mass_kg) == (1.79, 80.0)
    assert (profile("female").stature_m, profile("female").mass_kg) == (1.68, 63.0)
    assert tables.load("anthropometry")["version"] == 2
    old = tables.load("anthropometry", 1)["profiles"]
    assert (old["male"]["mass_kg"], old["female"]["mass_kg"]) == (74.0, 59.0)
    # only the profiles changed: segment rows and geometry are the same data
    new = tables.load("anthropometry")
    v1 = tables.load("anthropometry", 1)
    assert new["segments"] == v1["segments"] and new["geometry"] == v1["geometry"]
    with pytest.raises(ValueError):
        profile("other")
    with pytest.raises(ValueError):
        profile("male", stature_m=3.0)


def test_de_leva_rows_are_consistent():
    seg = tables.load("anthropometry")["segments"]
    for sex in PROFILES:
        # the three trunk rows add up to cervicale to mid-hip (603.3 mm male, 614.8 mm female)
        trunk = sum(seg[r][sex]["length_mm"] for r in ("upper_trunk", "middle_trunk", "lower_trunk"))
        assert trunk == pytest.approx({"male": 603.3, "female": 614.8}[sex], abs=0.05)
        total = seg["head"][sex]["mass_pct"] + sum(seg[r][sex]["mass_pct"] for r in (
            "upper_trunk", "middle_trunk", "lower_trunk")) + 2 * sum(seg[r][sex]["mass_pct"] for r in (
                "upper_arm", "forearm", "hand", "thigh", "shank", "foot"))
        assert total == pytest.approx(100.0, abs=0.02)


@pytest.mark.parametrize("prof", PROFILES)
def test_thigh_and_shank_have_plausible_proportions(prof):
    """Thigh about as long as the shank (0.95-1.0 in de Leva's male rows and in the MPFB2 male
    and female skeletons), hip joint centre at 0.50-0.55 H, both sexes."""
    a = build_model(prof).anth
    H = a.H
    thigh, shank = a.lengths["thigh"], a.lengths["shank"]
    assert 0.92 <= thigh / shank <= 1.05
    assert 0.21 * H < thigh < 0.26 * H and 0.21 * H < shank < 0.26 * H
    assert 0.50 * H < a.landmarks["hjc"][2] < 0.55 * H
    assert np.linalg.norm(a.landmarks["hjc"] - a.landmarks["kjc"]) == pytest.approx(thigh, abs=1e-12)


def test_female_leg_keeps_de_levas_length_split_at_the_mpfb2_knee():
    """de Leva's female rows put the knee too high (thigh 0.84 x shank); the model keeps the
    rows' hip-to-ankle length and splits it with the MPFB2 female thigh-to-shank ratio."""
    t = tables.load("anthropometry")
    seg, ref = t["segments"], t["reference_subjects"]["female"]["stature_m"]
    a = build_model("female").anth
    s = a.H / ref
    total = (seg["thigh"]["female"]["length_mm"] + seg["shank"]["female"]["length_mm"]) / 1000.0 * s
    assert a.lengths["thigh"] + a.lengths["shank"] == pytest.approx(total, abs=1e-12)
    ratio = t["geometry"]["thigh_to_shank"]["female"]
    assert a.lengths["thigh"] / a.lengths["shank"] == pytest.approx(ratio, abs=1e-12)
    m = build_model("male").anth
    assert m.lengths["thigh"] == pytest.approx(seg["thigh"]["male"]["length_mm"] / 1000.0 * m.H / 1.741)


@pytest.mark.parametrize("prof", PROFILES)
def test_body_mass_and_stature_match_the_profile(prof):
    m = build_model(prof)
    p = m.profile
    assert m.body_mass == pytest.approx(p.mass_kg, abs=1e-6)
    a = m.anth
    assert a.landmarks["vert"][2] == pytest.approx(p.stature_m, abs=1e-12)
    # centre of mass of quiet standing: 0.54-0.58 H for adults
    assert 0.54 * p.stature_m < m.standing_com_height < 0.58 * p.stature_m


@pytest.mark.parametrize("prof", PROFILES)
def test_the_model_carries_every_skeleton_dof_with_table_ranges(prof):
    m = build_model(prof)
    assert sorted(m.dof_names) == sorted(hinge_dofs()) and len(m.dof_names) == 45
    assert m.mj.nq == 52 and m.mj.nv == 51
    assert m.range_deg["knee_flex.L"] == (-5.0, 150.0)
    assert m.range_deg["hip_add.R"] == (-45.0, 30.0)          # negation of hip_abd [-30, 45]
    assert m.range_deg["wrist_flex.L"] == (-95.0, 80.0)       # widest condition (palm support)
    assert joint_range("scap_abduction") == (-30.0, 30.0)


def test_mjcf_is_deterministic_within_and_across_processes():
    a = build_model("male", {"bar": {"kind": "barbell", "mass_kg": 60}})
    code = ("from titere_motion.model import build_model;"
            "import sys;sys.stdout.write(build_model('male',{'bar':{'kind':'barbell','mass_kg':60}}).xml)")
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ENGINE, env=env)
    assert out.returncode == 0, out.stderr
    assert out.stdout == a.xml
    assert a.key == build_model("male", {"bar": {"kind": "barbell", "mass_kg": 60}}).key
    assert build_model("female").key != build_model("male").key


def _world(m, q, site):
    d = m.forward(q, d=mujoco.MjData(m.mj))
    return d.site_xpos[m.sites[site]].copy() if site in m.sites else d.xpos[m.segments[site]].copy()


@pytest.mark.parametrize("side", ("L", "R"))
@pytest.mark.parametrize("dof,deg,body,axis,sign", [
    ("hip_flex", 30, "tibia", 1, -1),           # knee moves forward (-Y)
    ("knee_flex", 30, "talus", 1, +1),          # ankle moves back
    ("ankle_dorsi", 20, "toe_tip", 2, +1),      # toes lift
    ("elbow_flex", 60, "hand", 1, -1),          # wrist moves forward
    ("lumbar_flex", 20, "head", 1, -1),         # trunk leans forward
    ("mtp_ext", 30, "toe_tip", 2, +1),          # toe tip lifts
])
def test_joint_axes_move_in_the_anatomical_direction(dof, deg, body, axis, sign, side):
    m = build_model("male")
    name = dof if dof == "lumbar_flex" else f"{dof}.{side}"
    target = body if body == "head" else (f"{body}.{side}" if body != "toe_tip" else f"toe_tip.{side}")
    q0 = m.qpos([0, 0, 1], compose.IDENTITY, {})
    q1 = m.qpos([0, 0, 1], compose.IDENTITY, {name: deg})
    delta = _world(m, q1, target) - _world(m, q0, target)
    assert sign * delta[axis] > 0.01


@pytest.mark.parametrize("side,lateral", (("L", 1.0), ("R", -1.0)))
def test_frontal_and_transverse_axes_are_mirrored(side, lateral):
    m = build_model("male")
    base = m.qpos([0, 0, 1], compose.IDENTITY, {})

    def moved(joints, target):
        return _world(m, m.qpos([0, 0, 1], compose.IDENTITY, joints), target) - _world(m, base, target)

    # hip adduction brings the knee toward the midline
    assert lateral * moved({f"hip_add.{side}": 15}, f"tibia.{side}")[0] < -0.02
    # glenohumeral elevation in the plane 0 raises the elbow laterally, in the plane 90 forward
    d0 = moved({f"gh_elevation.{side}": 60}, f"ulna.{side}")
    assert lateral * d0[0] > 0.1 and abs(d0[1]) < 1e-6
    d90 = moved({f"gh_plane_of_elevation.{side}": 90, f"gh_elevation.{side}": 60}, f"ulna.{side}")
    assert d90[1] < -0.1 and abs(d90[0]) < 1e-6
    # wrist flexion moves the hand toward the palm (medially with the thumb forward)
    assert lateral * moved({f"wrist_flex.{side}": 40}, f"palm_center.{side}")[0] < -0.01
    # pronation turns the palm backward: the palm centre moves to +Y
    assert moved({f"forearm_pro.{side}": 60}, f"palm_center.{side}")[1] > 0.005


def test_clinical_neutral_of_the_arm_elevated_in_a_plane_is_axial_minus_plane():
    """With the Y-X-Y sequence, plane p and axial -p is a pure elevation in plane p."""
    m = build_model("male")
    q1 = m.qpos([0, 0, 1], compose.IDENTITY, {"gh_plane_of_elevation.L": 90, "gh_axial_rot.L": -90,
                                             "gh_elevation.L": 90})
    d = m.forward(q1, d=mujoco.MjData(m.mj))
    R = d.xmat[m.segments["humerus.L"]].reshape(3, 3)
    flex = compose.quat2mat(compose.axis_angle_quat((-1, 0, 0), 90))
    assert np.allclose(R, flex, atol=1e-9)


@pytest.mark.parametrize("prof", PROFILES)
def test_rest_pose_soles_are_flat_on_the_floor(prof):
    m = build_model(prof)
    d = m.forward(m.rest_qpos(), d=mujoco.MjData(m.mj))
    for s in ("L", "R"):
        for p in ("heel_med", "heel_lat", "mt1_head", "mt5_head", "toe_tip", "midfoot"):
            assert d.site_xpos[m.sites[f"{p}.{s}"]][2] == pytest.approx(0.0, abs=1e-9)
        # medial points are nearer the midline than lateral ones
        assert abs(d.site_xpos[m.sites[f"mt1_head.{s}"]][0]) < abs(d.site_xpos[m.sites[f"mt5_head.{s}"]][0])
        assert len(m.patch(f"sole.{s}")) == 4 and len(m.patch(f"palm_center.{s}")) == 4


def test_every_skeleton_contact_site_exists_in_the_model():
    from titere_motion import skeleton
    m = build_model("male")
    assert set(skeleton.SITES) <= set(m.sites)


@pytest.mark.parametrize("prof", PROFILES)
def test_rest_pose_proxies_only_overlap_where_the_allow_list_says(prof):
    m = build_model(prof)
    d = m.forward(m.rest_qpos(), d=mujoco.MjData(m.mj))
    ft = np.zeros(6)
    bg = m.body_geoms
    for a in range(len(bg)):
        for b in range(a + 1, len(bg)):
            (g1, s1), (g2, s2) = bg[a], bg[b]
            if s1 == s2:
                continue
            dist = mujoco.mj_geomDistance(m.mj, d, g1, g2, 0.05, ft)
            allowed, mx = collision.self_allowance(s1, s2)
            limit = (np.inf if mx is None else mx) if allowed else 0.01
            assert -dist <= limit, (m.mj.geom(g1).name, m.mj.geom(g2).name, dist)


def test_barbell_is_twenty_kilograms_plus_plates_from_the_load():
    g = prop_geometry("bar", {"kind": "barbell", "mass_kg": 60})
    assert g["mass_kg"] == 60
    parts = {p: (t, w, r) for p, t, w, r in g["geoms"]}
    assert parts["shaft"][2] == 0.014
    assert abs(parts["shaft"][1][1][0] - parts["shaft"][1][0][0]) == pytest.approx(2.2)
    assert parts["plate.L"][2] == 0.225
    t = abs(parts["plate.L"][1][1][0] - parts["plate.L"][1][0][0])
    assert 20.0 == pytest.approx(2000.0 * np.pi * 0.225 ** 2 * t)       # 20 kg per side
    empty = prop_geometry("bar", {"kind": "barbell", "mass_kg": 20})
    assert not any(p.startswith("plate") for p, *_ in empty["geoms"])
    with pytest.raises(ValueError):
        prop_geometry("bar", {"kind": "barbell", "mass_kg": 15})


def test_dumbbell_bench_and_unknown_props():
    db = prop_geometry("db", {"kind": "dumbbell", "mass_kg": 12})
    assert db["grip_part"] == "handle" and db["mass_kg"] == 12
    bench = build_model("male", {"bench": {"kind": "bench"}})
    d = bench.forward(bench.rest_qpos(), {"bench": (np.array([0, 0.5, 0.45]), compose.IDENTITY)},
                      d=mujoco.MjData(bench.mj))
    g = bench.props["bench"].geoms["pad"]
    top = d.geom_xpos[g][2] + bench.mj.geom_size[g][2]
    assert top == pytest.approx(0.45)
    with pytest.raises(ValueError):
        prop_geometry("x", {"kind": "kettlebell"})


@pytest.mark.parametrize("prof", PROFILES)
def test_a_bar_rests_on_the_upper_trapezius_not_on_the_mid_back(prof):
    """upper_back bearing a bar uses its own patch (model_geometry contact_patches.upper_back_bar):
    two points either side of the spine, about 0.015 H above the glenohumeral centres and 0.035 H
    behind them; lying on a pad uses the mid-thoracic patch, 0.065 H behind them."""
    m = build_model(prof)
    H = m.profile.stature_m
    d = m.forward(m.rest_qpos())
    sjc = m.anth.landmarks["sjc"]
    bar = np.array([m.world(d, b, p) for b, p in m.patch("upper_back", bearing=True)])
    back = np.array([m.world(d, b, p) for b, p in m.patch("upper_back")])
    assert len(bar) == 2 and bar[0][0] == pytest.approx(-bar[1][0])
    assert np.all(np.abs(bar[:, 2] - sjc[2] - 0.015 * H) < 0.003 * H)
    assert np.all(np.abs(bar[:, 1] - sjc[1] - 0.035 * H) < 0.003 * H)
    assert np.all(np.abs(back[:, 1] - sjc[1] - 0.065 * H) < 0.001 * H)
    assert m.patch("sacrum", bearing=True) == m.patch("sacrum")
    assert tables.load("model_geometry")["version"] >= 2       # the patch came with version 2
