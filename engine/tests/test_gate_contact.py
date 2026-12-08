"""Contact gate: grip on the prop axis, soles and pads within height, no slip."""

import numpy as np
import pytest

import handbuilt as hb
from titere_motion.gates import Context, contact
from titere_motion.motion import compose

PROFILES = ("male", "female")


def run(mo):
    return contact.run(Context(mo))


@pytest.mark.parametrize("prof", PROFILES)
def test_barbell_hang_grip_and_soles_pass(prof):
    g = run(hb.hang(prof))
    assert g["status"] == "PASS", g
    c = g["checks"]["grip.palm_center.L@prop.bar.shaft"]
    assert c["worst"] < 1e-6 and len(c["per_frame"]) == 10
    assert g["checks"]["support.sole.L@floor"]["status"] == "PASS"


def test_bar_three_centimetres_off_the_palms_fails_the_grip():
    g = run(hb.hang("male", offset=(0.0, 0.0, 0.03)))
    c = g["checks"]["grip.palm_center.R@prop.bar.shaft"]
    assert c["status"] == "FAIL" and c["worst"] == pytest.approx(0.03, abs=1e-6)
    assert c["fail_frames"] == [[0, 9]]
    assert c["infeasible"]["priority"] == "P0" and c["infeasible"]["residual"] == pytest.approx(0.02, abs=1e-6)


def test_hands_beyond_the_inner_collars_fail_the_grip():
    """Palm centres on the axis but outside the shaft's grip section (on the sleeves)."""
    g = run(hb.hang("male", offset=(0.9, 0.0, 0.0)))
    c = g["checks"]["grip.palm_center.L@prop.bar.shaft"]
    assert c["status"] == "FAIL" and c["detail"]["axis_off_grip_frames"] == 10
    assert c["worst"] < 1e-6        # on the axis, yet off the grip


@pytest.mark.parametrize("prof", PROFILES)
def test_standing_and_squat_soles_pass(prof):
    for mo in (hb.standing(prof), hb.squat(prof)):
        g = run(mo)
        assert g["status"] == "PASS"
        c = g["checks"]["support.sole.R@floor"]
        assert abs(c["worst"]) < 1e-9 and c["detail"]["slip_max_m"] < 1e-9


def test_feet_three_centimetres_above_the_floor_fail():
    m = hb.build_model("male")
    root = compose.feet_anchor(m, compose.zero_joints(), shift=(0, 0, 0.03))
    g = run(hb.custom("male", [({}, root) for _ in range(5)]))
    c = g["checks"]["support.sole.L@floor"]
    assert c["status"] == "FAIL" and c["worst"] == pytest.approx(0.03, abs=1e-9)
    assert c["detail"]["height_frames"] == 5


def test_feet_one_centimetre_into_the_floor_pass_and_two_fail():
    m = hb.build_model("male")
    for depth, status in ((0.009, "PASS"), (0.02, "FAIL")):
        root = compose.feet_anchor(m, compose.zero_joints(), shift=(0, 0, -depth))
        g = run(hb.custom("male", [({}, root) for _ in range(3)]))
        assert g["checks"]["support.sole.L@floor"]["status"] == status, depth


def test_locked_feet_sliding_one_centimetre_fail_on_slip():
    m = hb.build_model("male")
    frames = [({}, compose.feet_anchor(m, compose.zero_joints(), shift=(x, 0, 0))) for x in np.linspace(0, 0.01, 6)]
    c = run(hb.custom("male", frames))["checks"]["support.sole.L@floor"]
    assert c["status"] == "FAIL" and c["detail"]["slip_max_m"] == pytest.approx(0.01, abs=1e-9)
    assert c["detail"]["height_frames"] == 0 and c["detail"]["slip_frames"] == 3   # 6, 8 and 10 mm


@pytest.mark.parametrize("prof", PROFILES)
def test_back_on_a_bench_passes_and_a_three_centimetre_gap_fails(prof):
    assert run(hb.supine_on_bench(prof))["status"] == "PASS"
    c = run(hb.supine_on_bench(prof, gap=0.03))["checks"]["support.upper_back@prop.bench.pad"]
    assert c["status"] == "FAIL" and c["worst"] < -0.02


@pytest.mark.parametrize("prof", PROFILES)
def test_plank_palms_and_toes_on_the_floor_pass(prof):
    g = run(hb.plank(prof))
    assert g["status"] == "PASS", g
    assert {"support.palm_center.L@floor", "support.toe_tip.R@floor"} <= set(g["checks"])


@pytest.mark.parametrize("prof", PROFILES)
def test_back_beside_a_bench_moved_sideways_fails_the_support(prof):
    """The bench 1.5 m to the side: the body lies in mid-air at pad height. The pad's plane
    still passes through the back, but no patch point is over the pad."""
    g = run(hb.supine_on_bench(prof, shift=1.5))
    for site in ("upper_back", "sacrum"):
        c = g["checks"][f"support.{site}@prop.bench.pad"]
        assert c["status"] == "FAIL" and c["detail"]["off_pad_frames"] == 6, site
        assert c["detail"]["off_pad_max_m"] > 1.2
        assert c["infeasible"]["priority"] == "P0" and c["infeasible"]["residual"] > 1.2


def test_back_hanging_over_the_pad_edge_fails_and_a_small_shift_passes():
    """Upper-back patch +-9 cm wide, pad 31 cm: 5 cm sideways keeps it on the pad, 20 cm does not."""
    assert run(hb.supine_on_bench("male", shift=0.05))["status"] == "PASS"
    c = run(hb.supine_on_bench("male", shift=0.20))["checks"]["support.upper_back@prop.bench.pad"]
    assert c["status"] == "FAIL" and c["detail"]["off_pad_max_m"] == pytest.approx(0.20 + 0.0895 - 0.155, abs=2e-3)


@pytest.mark.parametrize("prof", PROFILES)
def test_bar_resting_on_the_upper_back_passes(prof):
    g = run(hb.bar_on_back(prof))
    c = g["checks"]["prop_contact.upper_back@prop.bar.shaft"]
    assert c["status"] == "PASS" and abs(c["worst"]) < 1e-9 and c["detail"]["slip_max_m"] < 1e-9
    assert not [x for x in g.get("not_applicable", []) if x.startswith("upper_back")]


@pytest.mark.parametrize("lift", (0.05, 0.45))
def test_bar_floating_above_the_back_fails(lift):
    c = run(hb.bar_on_back("male", lift=lift))["checks"]["prop_contact.upper_back@prop.bar.shaft"]
    assert c["status"] == "FAIL" and c["worst"] == pytest.approx(lift, abs=1e-6)
    assert c["fail_frames"] == [[0, 4]] and c["infeasible"]["priority"] == "P0"
    assert c["infeasible"]["residual"] == pytest.approx(lift - 0.015, abs=1e-6)


def test_bar_sliding_along_the_back_fails_on_slip():
    c = run(hb.bar_on_back("male", n=6, slide=0.01))["checks"]["prop_contact.upper_back@prop.bar.shaft"]
    assert c["status"] == "FAIL" and c["detail"]["slip_max_m"] == pytest.approx(0.01, abs=1e-9)
    assert c["detail"]["distance_frames"] == 0 and c["detail"]["slip_frames"] == 3


# ------------------------------------------------------------------ grip slip (lock 'full')

GRIP_L = "grip.palm_center.L@prop.bar.shaft"


@pytest.mark.parametrize("prof", PROFILES)
def test_still_grip_has_no_slip(prof):
    c = run(hb.hang(prof))["checks"][GRIP_L]
    assert c["status"] == "PASS" and c["detail"]["slip_max_m"] < 1e-9 and c["detail"]["slip_frames"] == 0
    assert len(c["detail"]["slip_per_frame"]) == 10


def test_bar_sliding_ten_centimetres_through_locked_palms_fails_on_slip():
    """The palms stay still while a 60 kg bar slides 10 cm along its axis and back over a 2 s rep."""
    from titere_motion import report
    rep = report.evaluate(hb.hang_slip("male", slide=0.10))
    for side in ("L", "R"):
        c = rep["gates"]["contact"]["checks"][f"grip.palm_center.{side}@prop.bar.shaft"]
        assert c["status"] == "FAIL" and c["unit"] == "m"
        assert c["detail"]["slip_max_m"] == pytest.approx(0.10, abs=1e-6)
        slip = np.array(c["detail"]["slip_per_frame"])
        assert slip[0] == 0.0 and c["detail"]["slip_frames"] == int((slip > 0.005).sum()) > 0
        over = np.flatnonzero(slip > 0.005)                   # out and back over the rep
        assert c["fail_frames"] == [[int(over[0]), int(over[-1])]] and 0 < over[0] < 30 < over[-1] < 60
        assert c["infeasible"]["priority"] == "P0"
        assert c["infeasible"]["residual"] == pytest.approx(0.095, abs=1e-6)
        assert c["detail"]["axis_distance_frames"] == 0      # on the axis all along: only the slip fails
    assert rep["verdict"] == "FAIL"
    targets = {it["target"] for it in rep["infeasible"]["items"]}
    assert "contact:palm_center.L@prop.bar.shaft" in targets


@pytest.mark.parametrize("roll, fails", ((15.0, False), (40.0, True)))
def test_bar_rolling_in_locked_palms_fails_past_five_millimetres_of_surface_slip(roll, fails):
    """The bar turns about its own axis in still palms: the shaft surface (radius 1.4 cm) slips
    under the skin by radius x angle: 3.7 mm at 15 deg, 9.8 mm at 40 deg."""
    c = run(hb.hang_slip("male", roll_deg=roll))["checks"][GRIP_L]
    assert c["detail"]["slip_max_m"] == pytest.approx(0.014 * np.radians(roll), abs=1e-6)
    assert c["status"] == ("FAIL" if fails else "PASS")


@pytest.mark.parametrize("prof", PROFILES)
def test_dumbbell_curl_handles_turn_with_the_hands(prof):
    """The elbow flexes 110 deg: the hand turns about the handle and the handle with it."""
    g = run(hb.curl(prof, 10.0, n=61))
    for s, db in (("L", "db_l"), ("R", "db_r")):
        c = g["checks"][f"grip.palm_center.{s}@prop.{db}.handle"]
        assert c["status"] == "PASS" and c["detail"]["slip_max_m"] < 1e-6


# ------------------------------------------------------------------ heel lift (F1a review carry-over)

def test_heels_lifted_ten_degrees_fail_a_full_lock_although_the_metatarsals_touch():
    """Lock 'full' fixes position and orientation: a sole patch tilted 10 deg (heels about
    3 cm up) fails even though its lowest points (metatarsal heads) sit on the floor."""
    c = run(hb.heel_raise("male"))["checks"]["support.sole.L@floor"]
    assert c["status"] == "FAIL" and abs(c["worst"]) < 0.003 and c["detail"]["height_frames"] == 0
    assert c["detail"]["patch_top_max_m"] > 0.025 and c["detail"]["flat_frames"] == 4
    assert c["infeasible"]["priority"] == "P0" and c["infeasible"]["target"] == "contact:sole.L@floor"


def test_heels_rising_during_the_rep_fail_a_full_lock_on_drift():
    """From flat to 3 deg: the heel points rise about 9 mm along the normal (no tangential slip
    to speak of) and stay inside the height band: the 3-D drift catches it."""
    c = run(hb.heel_raise("male", degs=(0.0, 1.0, 2.0, 3.0)))["checks"]["support.sole.R@floor"]
    assert c["status"] == "FAIL" and c["detail"]["flat_frames"] == 0
    assert c["detail"]["drift_max_m"] > 0.008 and c["detail"]["slip_frames"] >= 1


def test_heels_rising_pass_a_position_lock_that_lets_the_foot_pivot():
    c = run(hb.heel_raise("male", degs=(0.0, 1.0, 2.0, 3.0), lock="position"))["checks"]["support.sole.R@floor"]
    assert c["status"] == "PASS", c["detail"]


@pytest.mark.parametrize("deg", (4.0, 5.0))
def test_a_static_heel_lift_of_four_or_five_degrees_fails_a_full_lock_on_flatness(deg):
    """Heels lifted from the first frame (no drift to catch) and every point inside the height
    band (heels 11-14 mm up): the spread of the patch heights shows the foot is not flat."""
    c = run(hb.heel_raise("male", degs=(deg,) * 4))["checks"]["support.sole.L@floor"]
    assert c["detail"]["drift_max_m"] < 1e-9 and c["detail"]["flat_frames"] == 0
    assert c["status"] == "FAIL" and c["detail"]["spread_frames"] == 4
    assert c["threshold"]["flatness_max_m"] == 0.005
    assert c["detail"]["patch_spread_max_m"] > 0.01
    assert c["infeasible"]["priority"] == "P0"
    assert c["infeasible"]["residual"] == pytest.approx(c["detail"]["patch_spread_max_m"] - 0.005, abs=1e-6)


def test_a_one_degree_heel_lift_stays_within_the_flatness_tolerance():
    c = run(hb.heel_raise("male", degs=(1.0,) * 4))["checks"]["support.sole.L@floor"]
    assert c["status"] == "PASS" and c["detail"]["spread_frames"] == 0
    assert 0.002 < c["detail"]["patch_spread_max_m"] < 0.005


def test_a_static_heel_lift_passes_a_position_lock():
    """Lock 'position' lets the patch pivot: no flatness check."""
    c = run(hb.heel_raise("male", degs=(5.0,) * 4, lock="position"))["checks"]["support.sole.L@floor"]
    assert c["status"] == "PASS" and c["detail"]["spread_frames"] == 0
