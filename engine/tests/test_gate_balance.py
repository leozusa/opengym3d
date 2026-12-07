"""Balance gate: centre of mass over the support, bar tilt, bar path."""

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


def test_com_inside_by_less_than_the_margin_warns():
    statuses = {}
    for ankle in (4.0, 5.0, 6.0, 7.0):
        statuses[ankle] = run(hb.lean("male", ankle=ankle, n=2))["checks"]["com_support"]
    assert any(c["status"] == "WARN" and 0 <= c["worst"] < 0.02 for c in statuses.values())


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
