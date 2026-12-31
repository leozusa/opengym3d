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


# ------------------------------------------------------------------ limits that depend on the pose (version 3)


def _arms(elev, plane, blade=0.0):
    """Both arms raised ``elev`` deg in the plane ``plane``, without the scapula's share."""
    return hb.both(gh_plane_of_elevation=plane, gh_elevation=elev, gh_axial_rot=-plane, scap_elevation=blade)


@pytest.mark.parametrize("elev,plane,ok", [
    (30.0, -85.0, True), (55.0, -85.0, True),            # extension, whatever the plane
    (62.0, -60.0, True), (62.0, -75.0, False),           # along shoulder_ext at 60 deg: -67 deg here
    (80.0, -44.0, True), (80.0, -55.0, False),           # a raised arm: 45 deg behind the frontal plane, as before
])
def test_the_plane_of_elevation_opens_behind_the_body_while_the_arm_is_low(elev, plane, ok):
    c = run(hb.custom("male", [_arms(elev, plane)] * 2))["checks"]["anatomical.shoulder_plane.L"]
    assert c["worst"] == pytest.approx(plane, abs=0.5)
    assert (c["status"] == "PASS") == ok, c


def test_extension_itself_still_ends_at_sixty_degrees():
    c = run(hb.custom("male", [_arms(e, -90.0) for e in (50.0, 59.0, 66.0)]))["checks"]
    assert c["anatomical.shoulder_ext.L"]["fail_frames"] == [[2, 2]] == c["anatomical.shoulder_flex.L"]["fail_frames"]


def test_a_shin_that_points_up_has_no_frontal_plane_angle():
    pose = hb.both(hip_flex=20.0, knee_flex=140.0)         # the feet up behind a standing thigh
    g = run(hb.custom("male", [pose] * 2, contacts=[]))
    assert set(g["checks"]["anatomical.knee_valgus.L"]["per_frame"]) == {None}
    assert g["checks"]["knee_valgus.L"]["status"] == "PASS"


def test_the_knee_is_judged_against_the_direction_of_its_foot():
    """Feet and thighs turned out together: the frontal projection reads far outward, the knee is over
    its foot. Turned out alone, the knee leaves the foot's plane."""
    from titere_motion.motion.format import Contact
    feet = [Contact(f"sole.{s}", "floor", "none", [(0, 1)]) for s in "LR"]

    def squat(turn, splay=0.0):
        return hb.both(hip_flex=55.0, knee_flex=70.0, ankle_dorsi=15.0, hip_rot=-turn, hip_add=-splay)

    along = run(hb.custom("male", [squat(40.0)] * 2, contacts=feet))["checks"]
    assert abs(along["anatomical.knee_over_foot.L"]["worst"]) < 6.0
    assert min(along["anatomical.knee_valgus.L"]["per_frame"]) < -20.0
    assert along["anatomical.knee_valgus.L"]["status"] == "PASS"
    out = run(hb.custom("male", [{**squat(0.0), **hb.both(subtalar_inv=-24.0)}] * 2, contacts=feet))["checks"]
    assert out["anatomical.knee_over_foot.L"]["status"] == "FAIL"
    assert out["anatomical.knee_over_foot.L"]["worst"] < -22.0
    # a foot in the air points where it likes
    free = run(hb.custom("male", [{**squat(0.0), **hb.both(subtalar_inv=-24.0)}] * 2, contacts=[]))["checks"]
    assert free["anatomical.knee_over_foot.L"]["status"] == "PASS"


def test_a_deep_knee_falling_in_is_caught_where_the_projection_ends():
    from titere_motion.motion.format import Contact
    feet = [Contact(f"sole.{s}", "floor", "none", [(0, 1)]) for s in "LR"]
    deep = hb.both(hip_flex=100.0, knee_flex=110.0, ankle_dorsi=25.0, subtalar_inv=14.0)
    g = run(hb.custom("male", [deep] * 2, contacts=feet, families=["squat.barbell_back"]))["checks"]
    assert set(g["anatomical.knee_valgus.L"]["per_frame"]) == {None}
    assert g["knee_valgus.L"]["status"] == "FAIL" and g["knee_valgus.L"]["worst"] > 10.0


def test_a_loaded_arm_behind_the_trunk_with_a_shrugged_shoulder_warns():
    from titere_motion.motion.format import Contact
    hands = [Contact(f"palm_center.{s}", "floor", "none", [(0, 1)]) for s in "LR"]
    for blade, contacts, want in ((20.0, hands, "WARN"), (5.0, hands, "PASS"), (20.0, [], "PASS")):
        g = run(hb.custom("male", [_arms(45.0, -90.0, blade)] * 2, contacts=contacts))
        assert g["checks"]["shoulder_load.L"]["status"] == want, (blade, len(contacts))
