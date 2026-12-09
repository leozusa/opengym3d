"""ROM gate: anatomical limits measured from frames, palm-support condition, technique
windows (warning), knee valgus rule."""

import numpy as np
import pytest

import handbuilt as hb
from titere_motion import skeleton
from titere_motion.gates import Context, rom

PROFILES = ("male", "female")


def run(mo):
    return rom.run(Context(mo))


def test_every_degree_measure_is_judged():
    g = run(hb.standing("male"))
    judged = {k.split(".", 1)[1].split(".")[0] for k in g["checks"] if k.startswith("anatomical.")}
    deg = {m for m, d in skeleton.MEASURES.items() if d["unit"] == "deg" and m not in skeleton.OPT_IN_MEASURES}
    assert judged == deg


@pytest.mark.parametrize("prof", PROFILES)
def test_squat_stays_inside_every_limit_and_window(prof):
    g = run(hb.squat(prof))
    assert g["status"] == "PASS", [k for k, c in g["checks"].items() if c["status"] != "PASS"]
    assert g["checks"]["technique.bottom.knee_flex"]["worst"] == pytest.approx(100.0, abs=0.1)
    assert max(g["checks"]["anatomical.knee_flex.L"]["per_frame"]) == pytest.approx(100.0, abs=1e-6)


def test_elbow_past_its_limit_fails():
    mo = hb.custom("male", [hb.both(elbow_flex=e) for e in (140.0, 151.0, 153.0, 165.0)])
    c = run(mo)["checks"]["anatomical.elbow_flex.L"]
    assert c["status"] == "FAIL" and c["fail_frames"] == [[2, 3]]      # 150 + 2 deg tolerance
    assert c["worst"] == pytest.approx(165.0) and c["infeasible"]["residual"] == pytest.approx(15.0)


def test_wrist_extension_under_a_flat_palm_needs_the_palm_contact():
    ok = run(hb.plank("male"))
    assert ok["checks"]["anatomical.wrist_flex.L"]["status"] == "PASS"
    bad = run(hb.plank("male", palm_contacts=False))
    assert bad["checks"]["anatomical.wrist_flex.L"]["status"] == "FAIL"
    assert bad["checks"]["anatomical.wrist_ext.R"]["status"] == "FAIL"


def test_shallow_squat_warns_on_the_technique_window_only():
    g = run(hb.squat("male", hip=75.0, knee=70.0, ankle=20.0))
    c = g["checks"]["technique.bottom.knee_flex"]
    assert c["status"] == "WARN" and c["worst"] == pytest.approx(70.0, abs=0.1)
    assert all(v["status"] != "FAIL" for v in g["checks"].values())


def _knees_in(add, families):
    frames = []
    for k in np.linspace(0, 1, 10):
        frames.append(hb.both(hip_flex=60 * k, knee_flex=60 * k, ankle_dorsi=20 * k, hip_add=add * k,
                              subtalar_inv=-add * k, gh_plane_of_elevation=90.0, gh_axial_rot=-90.0,
                              gh_elevation=40 * k))
    return hb.custom("male", frames, symmetric=True, families=families)


def test_knee_valgus_over_ten_degrees_fails_in_a_loaded_squat_and_warns_elsewhere():
    loaded = run(_knees_in(16.0, ["squat.barbell_back"]))["checks"]["knee_valgus.L"]
    assert loaded["status"] == "FAIL" and loaded["worst"] > 10.0
    other = run(_knees_in(16.0, ["curl.standing"]))["checks"]["knee_valgus.R"]
    assert other["status"] == "WARN"
    mild = run(_knees_in(8.0, ["squat.barbell_back"]))["checks"]["knee_valgus.L"]
    assert mild["status"] == "PASS" and 0 < mild["worst"] < 10.0


def test_shoulder_rotation_is_clinical_plane_plus_axial():
    # arm flexed forward 90 with axial = -plane is neutral; 30 deg more internal rotation
    mo = hb.custom("male", [hb.both(gh_plane_of_elevation=90.0, gh_axial_rot=a, gh_elevation=90.0)
                            for a in (-90.0, -60.0)])
    meas = Context(mo).measures()
    assert meas["shoulder_rot.L"][0] == pytest.approx(0.0) and meas["shoulder_rot.L"][1] == pytest.approx(-30.0)
    assert meas["shoulder_flex.L"][0] == pytest.approx(90.0, abs=1e-6)


# ------------------------------------------------------------------ technique corridors (F1a review carry-over)

def test_technique_windows_are_corridors_over_every_frame_of_a_transition():
    """Knee flexion overshoots to 146 deg in the middle of the descent and settles at 100 at
    the bottom: inside the bottom window at the keypose, outside the corridor (between the
    top and bottom windows, -5 to 140 deg) mid-descent. Judged as a warning on those frames."""
    n, mid = 21, 10
    knee = list(np.interp(range(mid + 1), [0, 5, mid], [0.0, 146.0, 100.0])) + \
        list(np.interp(range(mid + 1, n), [mid + 1, n - 1], [90.0, 0.0]))
    frames = [hb.both(hip_flex=0.8 * k, knee_flex=k, ankle_dorsi=0.25 * k) for k in knee]
    mo = hb.custom("male", frames, symmetric=True, families=["squat.barbell_back", "stance.standing"],
                   phases=[hb.Phase("hold", "top", (0, 0)), hb.Phase("to", "bottom", (1, mid)),
                           hb.Phase("to", "top", (mid + 1, n - 1))])
    c = run(mo)["checks"]["technique.bottom.knee_flex"]
    assert c["status"] == "WARN" and c["worst"] == pytest.approx(146.0, abs=0.01)
    assert c["warn_frames"] == [[5, 5]] and c["threshold"]["corridor"] == "phase"
