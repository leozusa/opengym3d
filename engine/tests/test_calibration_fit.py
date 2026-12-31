"""The calibration fit on synthetic measurements: a body of known geometry, leaning in its
rest pose, legs apart and arms in an A-pose, must come back as the geometry it was built from;
and the committed tables must be exactly what the committed measurements give."""

import copy
import math

import numpy as np
import pytest

from titere_motion import tables
from titere_motion.calibration import __main__ as cli
from titere_motion.calibration import fit, landmarks, switch

H = 1.75
TRUE = {  # fractions of H, upright frame (y from the mid-hip, z from the floor)
    "hip_half_width": 0.06, "thigh": 0.245, "shank": 0.25, "ankle_height": 0.04,
    "shoulder_half_width": 0.11, "upper_arm": 0.15, "forearm": 0.152, "hand": 0.062,
    "trunk": 0.325, "shoulder_below_cervicale": 0.058, "spine_posterior": 0.03,
    "sc": (0.014, -0.004, 0.015),            # lateral, y, above the shoulder
    "back": 0.06, "sacrum": 0.05, "occiput": 0.045, "occiput_from_cervicale": 0.7,
}
LEAN_DEG = 3.0       # the synthetic rest leans forward by this much
SPLAY_DEG = 5.0      # each leg abducted
ARM_DEG = 45.0       # A-pose


def rot_x(deg):
    return fit.rot_x(math.radians(deg))


def synthetic_doc(sex="male", lean=LEAN_DEG):
    t = TRUE
    hip_z = t["ankle_height"] + (t["thigh"] + t["shank"]) * math.cos(math.radians(SPLAY_DEG))
    midh = np.array([0.0, 0.0, hip_z])

    def lean_pt(p):              # upright point (H) -> leaning raw point (m)
        q = rot_x(lean) @ (np.asarray(p, float) - midh) + midh     # + about +x: the top goes forward (-Y)
        return q * H

    s = math.sin(math.radians(SPLAY_DEG))
    c = math.cos(math.radians(SPLAY_DEG))
    hjc = np.array([t["hip_half_width"], 0.0, hip_z])
    kjc = hjc + t["thigh"] * np.array([s, 0.0, -c])
    ajc = kjc + t["shank"] * np.array([s, 0.0, -c])
    cerv = np.array([0.0, t["spine_posterior"], hip_z + t["trunk"]])
    sjc = np.array([t["shoulder_half_width"], 0.0, cerv[2] - t["shoulder_below_cervicale"]])
    a = math.radians(ARM_DEG)
    down = np.array([math.sin(a), 0.0, -math.cos(a)])
    ejc = sjc + t["upper_arm"] * down
    wjc = ejc + t["forearm"] * down
    met3 = wjc + t["hand"] * down
    sc = sjc + np.array([t["sc"][0] - sjc[0], t["sc"][1], t["sc"][2]])
    up = {"hjc": hjc, "kjc": kjc, "ajc": ajc, "sjc": sjc, "ejc": ejc, "wjc": wjc, "met3": met3, "sc": sc,
          "mtp1": ajc + np.array([-0.02, -0.11, -0.025]), "mtp5": ajc + np.array([0.03, -0.1, -0.028])}
    joints = {}
    for k, p in up.items():
        legs = k in ("hjc", "kjc", "ajc", "mtp1", "mtp5")     # legs and feet do not lean with the trunk
        raw = p * H if legs else lean_pt(p)
        joints[f"{k}.L"] = landmarks.r(raw)
        joints[f"{k}.R"] = landmarks.r(raw * np.array([-1.0, 1.0, 1.0]))
    spine = []
    for i, z in enumerate(np.linspace(hip_z, cerv[2], 6)):
        spine.append({"bone": f"s{i}", "head": landmarks.r(lean_pt([0.0, t["spine_posterior"], z]))})
    spine[-1]["bone"] = "neck01"
    spine.append({"bone": "head", "head": landmarks.r(lean_pt([0.0, 0.0, cerv[2] + 0.05]))})
    # posterior skin: planes behind the body, upright frame
    pts = []
    head = 1.0 - (t["ankle_height"] + t["thigh"] + t["shank"] + t["trunk"])
    z_occ = cerv[2] + t["occiput_from_cervicale"] * (1.0 - cerv[2])
    for x in np.linspace(-0.1, 0.1, 21):
        for z in np.arange(0.3, 1.0, 0.002):
            if z < hip_z + 0.06:
                y = t["sacrum"]
            elif z < cerv[2]:
                y = t["back"]
            else:
                y = t["occiput"] - 30.0 * (z - z_occ) ** 2 if abs(x) < 0.05 else -1.0
            pts.append(lean_pt([x, y, z]) if z >= hip_z else np.array([x, y, z]) * H)
    pts.append(np.array([0.0, 0.0, 0.0]))
    pts.append(np.array([0.0, 0.0, H]))
    grid = landmarks.posterior_grid(np.array(pts))
    del head
    FL = 0.15 * H
    rows = []
    for k in range(int(FL / 0.005)):
        sfrac = k * 0.005 / FL
        lat = (-0.02, 0.025) if sfrac < 0.3 else (-0.04, 0.03)
        rows.append([landmarks.r(k * 0.005), lat[0], lat[1]])
    foot = {"length_m": landmarks.r(FL), "footprint": {"slice_m": 0.005, "rows": rows},
            "local": {"ankle": [landmarks.r(0.23 * FL), 0.0, landmarks.r(t["ankle_height"] * H)],
                      "mtp1": [landmarks.r(0.78 * FL), -0.02, 0.03], "mtp5": [landmarks.r(0.72 * FL), 0.03, 0.025]}}
    palm = {"hand_length_m": landmarks.r(t["hand"] * H), "palmar_m": landmarks.r(0.2 * t["hand"] * H)}
    return {"format": fit.MEASUREMENT_FORMAT, "subject": sex,
            "measurement": {"skin": {"z_min_m": 0.0, "z_max_m": H}, "joints": joints, "spine": spine,
                            "posterior": grid, "foot": foot, "palm": palm}}


@pytest.fixture(scope="module")
def fitted():
    sub = fit.Subject.from_doc(synthetic_doc())
    return sub, fit.subject_fit(sub, tables.load("anthropometry", 2))


def test_rest_rotation_brings_the_shoulders_over_the_hips(fitted):
    sub, g = fitted
    assert g["trunk_rest_deg"] == pytest.approx(LEAN_DEG, abs=0.01)   # leaning forward -> turned back
    assert sub.joint("sjc")[1] == pytest.approx(0.0, abs=1e-5)
    back = fit.Subject.from_doc(synthetic_doc(lean=-2.0))
    assert fit.subject_fit(back, tables.load("anthropometry", 2))["trunk_rest_deg"] == pytest.approx(-2.0, abs=0.01)


def test_lengths_widths_and_heights_come_back(fitted):
    _, g = fitted
    for k in ("thigh", "shank", "upper_arm", "forearm", "hand", "hip_half_width", "shoulder_half_width",
              "ankle_height", "trunk", "shoulder_below_cervicale"):
        assert g[k] == pytest.approx(TRUE[k], abs=2e-5), k
    assert g["sc_lateral"] == pytest.approx(TRUE["sc"][0], abs=2e-5)
    assert g["sc_anterior"] == pytest.approx(-TRUE["sc"][1], abs=2e-5)
    assert g["sc_above_shoulder"] == pytest.approx(TRUE["sc"][2], abs=2e-5)
    # straight legs under the hips: the canonical hip is higher than the splayed one
    assert g["z_hjc"] == pytest.approx(TRUE["ankle_height"] + TRUE["thigh"] + TRUE["shank"], abs=2e-5)
    assert g["head"] == pytest.approx(1.0 - g["z_hjc"] - TRUE["trunk"], abs=2e-5)


def test_spine_pivots_are_the_rig_spine_behind_the_axis(fitted):
    _, g = fitted
    for k in ("lumbar_pivot_posterior", "thoracic_pivot_posterior", "cervical_pivot_posterior"):
        assert g[k] == pytest.approx(TRUE["spine_posterior"], abs=2e-5), k


def test_sites_are_the_most_posterior_skin(fitted):
    _, g = fitted
    # the grid stores cell maxima at 0.01 mm and its cells are 5 mm tall: the rest rotation moves
    # a point by at most 2.5 mm * sin(3 deg) between the cell's middle and the point
    tol = 0.0003
    assert g["upper_back_posterior"] == pytest.approx(TRUE["back"], abs=tol)
    assert g["sacrum_posterior"] == pytest.approx(TRUE["sacrum"], abs=tol)
    assert g["occiput_posterior"] == pytest.approx(TRUE["occiput"], abs=tol)
    assert g["occiput_from_cervicale"] == pytest.approx(TRUE["occiput_from_cervicale"], abs=0.03)


def test_foot_and_palm(fitted):
    _, g = fitted
    assert g["ankle_from_heel_FL"] == pytest.approx(0.23, abs=1e-4)
    assert g["mtp_from_heel_FL"] == pytest.approx(0.75, abs=1e-4)
    assert g["heel_half_spread_FL"] == pytest.approx(0.045 / 2 / (0.15 * H), abs=1e-4)
    assert g["mt1_lateral_FL"] == pytest.approx(-0.04 / (0.15 * H), abs=1e-4)
    assert g["mt5_lateral_FL"] == pytest.approx(0.03 / (0.15 * H), abs=1e-4)
    assert g["palm_center_palmar"] == pytest.approx(0.2, abs=1e-4)


def test_calibrated_table_keeps_de_levas_masses_and_carries_the_fit():
    base = tables.load("anthropometry", 2)
    subs = {s: fit.Subject.from_doc(synthetic_doc(s)) for s in fit.SEXES}
    t = fit.calibrated_table(base, subs, {"male": {}, "female": {}}, "anthropometry_test", 1, "test@1")
    for row, e in t["segments"].items():
        for sex in fit.SEXES:
            for k in ("mass_pct", "com_pct", "r_sagittal_pct"):
                assert e[sex][k] == base["segments"][row][sex][k]
    ref = base["reference_subjects"]["male"]["stature_m"] * 1000
    assert t["segments"]["upper_arm"]["male"]["length_mm"] == pytest.approx(TRUE["upper_arm"] * ref, abs=0.01)
    trunk = sum(t["segments"][r]["male"]["length_mm"] for r in fit.TRUNK_ROWS)
    assert trunk == pytest.approx(TRUE["trunk"] * ref, abs=0.03)
    assert t["geometry"]["thigh_to_shank"]["male"] is None
    assert t["geometry"]["joint_pivots"]["thoracic"]["male"][1] == pytest.approx(TRUE["spine_posterior"], abs=2e-5)
    # the base table is not modified
    assert base["geometry"].get("joint_pivots") is None and base["table"] == "anthropometry"


def test_table_bytes_are_deterministic_and_follow_the_measurement():
    base = tables.load("anthropometry", 2)
    subs = {s: fit.Subject.from_doc(synthetic_doc(s)) for s in fit.SEXES}
    a = fit.table_bytes(fit.calibrated_table(base, subs, {}, "anthropometry_test", 1, "test@1"))
    b = fit.table_bytes(fit.calibrated_table(base, copy.deepcopy(subs), {}, "anthropometry_test", 1, "test@1"))
    assert a == b
    other = dict(subs, male=fit.Subject.from_doc(synthetic_doc("male", lean=1.0)))
    assert fit.table_bytes(fit.calibrated_table(base, other, {}, "anthropometry_test", 1, "test@1")) != a


def test_a_measurement_file_of_another_format_or_subject_is_refused(tmp_path):
    p = tmp_path / "m.json"
    p.write_text('{"format": "something/1", "subject": "male"}')
    with pytest.raises(ValueError):
        fit.load_measurement(p)
    p.write_text('{"format": "%s", "subject": "child"}' % fit.MEASUREMENT_FORMAT)
    with pytest.raises(ValueError):
        fit.load_measurement(p)


def test_landmarks_posterior_grid_keeps_the_most_posterior_point_per_cell():
    pts = np.array([[0.005, 0.10, 1.0012], [0.004, 0.12, 1.0013], [-0.003, 0.11, 1.0011], [0.015, 0.2, 1.001],
                    [0.0, 0.0, 0.0]])
    g = landmarks.posterior_grid(pts)
    i = int((1.0012 - g["z0_m"]) // g["z_bin_m"])
    assert g["max_y"][i][0] == 0.12 and g["max_y"][i][1] == 0.2
    assert g["max_y"][1][0] is None


def test_landmarks_rounding_and_mesh_hash_are_stable():
    assert landmarks.r(0.123456789) == 0.12346 and landmarks.r(-0.000001) == 0.0
    v = np.random.default_rng(0).normal(size=(100, 3))
    assert landmarks.mesh_sha256(v) == landmarks.mesh_sha256(v + 1e-9)
    assert landmarks.mesh_sha256(v) != landmarks.mesh_sha256(v + 1e-4)


@pytest.mark.parametrize("set_id", ["mpfb2@1", "mpfb2@2"])
def test_committed_measurements_reproduce_the_committed_tables_byte_for_byte(set_id):
    built = cli.build_tables(set_id)
    assert built
    for fname, data in built.items():
        assert (tables.TABLE_DIR / fname).read_bytes() == data, fname
    assert set(built) == {f"{v}.json" for v in switch.manifest(set_id)["tables"].values()}
