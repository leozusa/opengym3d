"""Balance gate: centre of mass over the support, bar tilt, bar path."""

import numpy as np
import pytest

import handbuilt as hb
from titere_motion.gates import Context, balance

PROFILES = ("male", "female")
VERTICAL = (("kind", "vertical"), ("over", "midfoot"))


def run(mo):
    return balance.run(Context(mo))


@pytest.mark.parametrize("prof", PROFILES)
def test_standing_squat_plank_and_bench_keep_the_com_over_the_support(prof):
    for mo in (hb.standing(prof), hb.squat(prof), hb.plank(prof), hb.supine_on_bench(prof)):
        c = run(mo)["checks"]["com_support"]
        assert c["status"] == "PASS" and c["worst"] >= 0.02, (mo.slug, c["worst"])


def test_rigid_lean_past_the_toes_fails():
    c = run(hb.lean("male"))["checks"]["com_support"]
    assert c["status"] == "FAIL" and c["worst"] < -0.05 and c["fail_frames"] == [[0, 7]]


def test_com_inside_by_less_than_the_margin_fails():
    """Design section 7 lists the 2 cm margin among the hard gates: inside by less fails."""
    statuses = {}
    for ankle in (4.0, 5.0, 6.0, 7.0):
        statuses[ankle] = run(hb.lean("male", ankle=ankle, n=2))["checks"]["com_support"]
    inside = [c for c in statuses.values() if 0 <= c["worst"] < 0.02]
    assert inside and all(c["status"] == "FAIL" and c["infeasible"]["priority"] == "P2" for c in inside)
    assert all(c["infeasible"]["residual"] == pytest.approx(0.02 - c["worst"]) for c in inside)
    assert not any(c["status"] == "WARN" for c in statuses.values())


def test_held_barbell_counts_in_the_centre_of_mass():
    ctx = Context(hb.hang("male"))
    body_only = ctx.com[0]
    system = balance.system_com(ctx, 0)
    assert system[1] < body_only[1] - 0.01        # 60 kg in front of the thighs pulls it forward


def test_level_bar_passes_and_a_five_degree_tilt_fails():
    assert run(hb.hang("male"))["checks"]["bar_tilt.bar"]["status"] == "PASS"
    c = run(hb.hang("male", tilt_deg=5.0))["checks"]["bar_tilt.bar"]
    assert c["status"] == "FAIL" and c["worst"] == pytest.approx(5.0, abs=1e-6)


def test_bar_path_over_the_midfoot():
    ok = run(hb.hang("male", bar_path=VERTICAL))["checks"]["bar_path.bar"]
    assert ok["status"] == "PASS" and ok["worst"] < 0.0537
    arms = tuple(sorted(hb.both(gh_plane_of_elevation=90.0, gh_axial_rot=-75.0, gh_elevation=35.0,
                                forearm_pro=75.0).items()))
    bad = run(hb.hang("male", joints=arms, bar_path=VERTICAL))["checks"]["bar_path.bar"]
    assert bad["status"] == "FAIL" and bad["worst"] > 0.2
    assert "bar_path.bar" not in run(hb.hang("male"))["checks"]       # no path declared: not judged


def test_hull_and_signed_distance():
    import numpy as np
    sq = balance.hull(np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]]))
    assert len(sq) == 4
    assert balance.signed_distance([0.5, 0.5], sq) == pytest.approx(0.5)
    assert balance.signed_distance([1.5, 0.5], sq) == pytest.approx(-0.5)


def test_back_on_a_bench_moved_sideways_has_no_support():
    c = run(hb.supine_on_bench("male", shift=1.5))["checks"]["com_support"]
    assert c["status"] == "FAIL" and c["fail_frames"] == [[0, 5]]


def test_support_points_are_only_the_patch_points_on_the_pad():
    ctx = Context(hb.supine_on_bench("male", shift=0.20))
    pts = balance.support_points(ctx, 0)
    bench_x = 0.20
    assert len(pts) > 0 and np.all(np.abs(pts[:, 0] - bench_x) <= 0.155 + 0.01 + 1e-9)
    assert len(balance.support_points(Context(hb.supine_on_bench("male", shift=1.5)), 0)) == 0


def test_feet_lifted_off_the_floor_are_no_support():
    m = hb.build_model("male")
    root = hb.compose.feet_anchor(m, hb.compose.zero_joints(), shift=(0, 0, 0.03))
    ctx = Context(hb.custom("male", [({}, root) for _ in range(3)]))
    assert len(balance.support_points(ctx, 0)) == 0


MIDFOOT = {"com_over": "midfoot", "tol_H": 0.03}


def test_com_over_the_midfoot_is_judged_when_the_motion_declares_it():
    """balance {com_over: midfoot, tol_H} of the spec, carried by the compiled motion: the
    horizontal distance of the system CoM from the midpoint of the two midfoot sites stays
    within tol_H x H. Upright at rest the CoM is about 7 cm behind the midfoot (inside the
    feet by 4 cm, so the support check passes) and beyond 0.03 H (5.4 cm): FAIL P2. Leaning
    4 deg forward on the ankles puts it over the midfoot."""
    import dataclasses
    rest = run(dataclasses.replace(hb.lean("male", ankle=0.0, n=3), balance=dict(MIDFOOT)))["checks"]
    assert rest["com_support"]["status"] == "PASS"
    c = rest["com_midfoot"]
    assert c["status"] == "FAIL" and c["fail_frames"] == [[0, 2]]
    assert c["threshold"]["tolerance_m"] == pytest.approx(0.03 * 1.79, abs=0.01)
    assert c["worst"] == pytest.approx(0.0701, abs=2e-3)
    assert c["infeasible"]["target"] == "balance:com_over_midfoot" and c["infeasible"]["priority"] == "P2"
    lean = run(dataclasses.replace(hb.lean("male", ankle=4.0, n=3), balance=dict(MIDFOOT)))["checks"]
    assert lean["com_midfoot"]["status"] == "PASS" and lean["com_midfoot"]["worst"] < 0.01
    assert "com_midfoot" not in run(hb.lean("male", ankle=0.0, n=3))["checks"]       # not declared
    base = dataclasses.replace(hb.lean("male", ankle=0.0, n=3), balance={"com_over": "base_of_support"})
    assert "com_midfoot" not in run(base)["checks"]
