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
