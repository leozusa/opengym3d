"""Dynamics gate: gravity, loads and contacts explain the motion (Hicks residual), no frame
past an end stop, joint torques within the reference population's capacity."""

import numpy as np
import pytest

import handbuilt as hb
from titere_motion.gates import Context, dynamics

PROFILES = ("male", "female")


def run(mo):
    return dynamics.run(Context(mo))


@pytest.mark.parametrize("prof", PROFILES)
def test_standing_has_no_residual_and_feet_carry_the_weight(prof):
    ctx = Context(hb.standing(prof))
    g = dynamics.run(ctx)
    assert g["status"] == "PASS"
    assert g["checks"]["residual_force"]["detail"]["peak_residual_force_N"] < 1e-3
    weight = ctx.model.body_mass * 9.81
    assert np.allclose(ctx.dynamics["support_force"], weight, rtol=1e-6)


@pytest.mark.parametrize("prof", PROFILES)
def test_slow_squat_plank_bench_and_light_curl_pass(prof):
    for mo in (hb.squat(prof), hb.plank(prof), hb.supine_on_bench(prof), hb.curl(prof, 5.0, n=91)):
        g = run(mo)
        assert g["checks"]["residual_force"]["status"] == "PASS", mo.slug
        assert g["checks"]["residual_moment"]["status"] == "PASS", mo.slug
        assert g["status"] == "PASS", (mo.slug, [k for k, c in g["checks"].items() if c["status"] != "PASS"])


def test_hang_puts_the_bar_weight_on_the_feet():
    ctx = Context(hb.hang("male"))
    dynamics.run(ctx)
    assert np.allclose(ctx.dynamics["support_force"], (ctx.model.body_mass + 60.0) * 9.81, rtol=1e-6)


def test_rigid_lean_past_the_toes_is_infeasible():
    g = run(hb.lean("male"))
    f, mo = g["checks"]["residual_force"], g["checks"]["residual_moment"]
    assert f["status"] == "FAIL" and f["fail_frames"] == [[0, 7]] and f["unit"] == "N"
    assert mo["status"] == "FAIL" and mo["fail_frames"] == [[0, 7]] and mo["unit"] == "N m"
    assert mo["worst"] > mo["threshold"]["moment_limit_Nm"]
    assert f["infeasible"]["target"] == "physics:contact_equilibrium.force"
    assert mo["infeasible"]["target"] == "physics:contact_equilibrium.moment"
    assert f["infeasible"]["residual"] == pytest.approx(f["worst"] - f["threshold"]["force_limit_N"], abs=1e-5)
    assert mo["infeasible"]["residual"] == pytest.approx(mo["worst"] - mo["threshold"]["moment_limit_Nm"], abs=1e-5)


def test_only_the_moment_failing_reports_a_positive_moment_residual():
    """The 1 s bodyweight squat: the moment residual fails, the force residual does not."""
    g = run(hb.squat("male", n=31))
    f, mo = g["checks"]["residual_force"], g["checks"]["residual_moment"]
    assert f["status"] == "PASS" and "infeasible" not in f
    assert mo["status"] == "FAIL" and mo["unit"] == "N m"
    assert mo["infeasible"]["residual"] > 10.0
    assert mo["infeasible"]["residual"] == pytest.approx(mo["worst"] - mo["threshold"]["moment_limit_Nm"], abs=1e-5)


def test_fast_rep_fails_where_a_slow_one_passes():
    """Same 10 kg curl for the female profile: 2 s rep needs a centre of pressure outside the feet."""
    slow, fast = run(hb.curl("female", 10.0, n=91))["checks"], run(hb.curl("female", 10.0, n=61))["checks"]
    assert slow["residual_force"]["status"] == slow["residual_moment"]["status"] == "PASS"
    assert "FAIL" in (fast["residual_force"]["status"], fast["residual_moment"]["status"])


def test_hip_rotation_past_its_end_stop_fails():
    c = run(hb.custom("male", [{"hip_rot.L": v} for v in (0.0, 46.0, 50.0)]))["checks"]["end_stops"]
    assert c["status"] == "FAIL" and c["fail_frames"] == [[2, 2]] and c["worst"] == pytest.approx(5.0)


def test_heavy_curl_exceeds_elbow_flexor_capacity_and_a_light_one_does_not():
    light = run(hb.curl("male", 10.0, n=91))["checks"]["torque.elbow_flex.L+"]
    assert light["status"] == "PASS" and 20.0 < light["worst"] < 50.9
    heavy = run(hb.curl("male", 40.0, n=91))["checks"]["torque.elbow_flex.R+"]
    assert heavy["status"] == "FAIL" and heavy["worst"] > 50.9 + 2 * 13.6
    assert heavy["threshold"]["fail_above_Nm"] == pytest.approx(50.9 + 2 * 13.6)
    assert heavy["infeasible"]["priority"] == "P2"


def test_locked_elbow_hands_its_load_to_the_end_stop():
    """Arms held forward with elbows at -5 deg: the stop carries the extension load."""
    mo = hb.custom("male", [hb.both(gh_plane_of_elevation=90.0, gh_axial_rot=-90.0, gh_elevation=60.0,
                                    scap_upward_rot=30.0, elbow_flex=-5.0)] * 3)
    ctx = Context(mo)
    g = dynamics.run(ctx)
    k = ctx.model.dadr["elbow_flex.L"]
    assert ctx.dynamics["stop"][1, k] != 0.0 and ctx.dynamics["active"][1, k] == 0.0
    assert "elbow_flex.L" in g["checks"]["end_stops"]["detail"]["dofs_carried_by_a_stop"]


def test_trunk_extension_capacity_follows_spine_flexion():
    from titere_motion import tables
    e = tables.load("joint_torque_capacity")["entries"]["lumbar_flex-"]
    assert dynamics.capacity(e, "male", -40.0) == (235.8, 85.2)
    assert dynamics.capacity(e, "male", 15.0) == pytest.approx((350.35, 117.95))
    assert dynamics.capacity(e, "female", 80.0) == (237.3, 71.9)


def test_unjudged_dofs_are_reported_not_hidden():
    g = run(hb.squat("male"))
    nj = g["not_judged_peak_abs_torque_Nm"]
    assert "hip_add.L" in nj and "lumbar_flex+" in nj and "subtalar_inv.R" in nj


def test_body_beside_a_bench_moved_sideways_is_infeasible():
    g = run(hb.supine_on_bench("male", shift=1.5))
    assert g["checks"]["residual_force"]["status"] == "FAIL"
    assert g["checks"]["residual_force"]["fail_frames"] == [[0, 5]]


def _elbow_peak(ctx):
    a = ctx.dynamics["active"]
    return max(float(np.abs(a[:, ctx.model.dadr[f"elbow_flex.{s}"]]).max()) for s in ("L", "R"))


def test_bar_on_the_back_loads_the_back_not_the_hands():
    """Palms on the bar and the bar resting on the upper back: the back carries the bar, the
    elbows only their own forearms. Holding the same bar there with the hands alone loads them."""
    ctx = Context(hb.bar_on_back("male", hands=True))
    g = dynamics.run(ctx)
    loads = ctx.dynamics["loads"][2]["bar"]
    assert loads["force_on_body"]["upper_back"][2] == pytest.approx(-60.0 * 9.81, rel=1e-3)
    for s in ("L", "R"):
        assert np.linalg.norm(loads["force_on_body"][f"palm_center.{s}"]) < 1.0
    assert _elbow_peak(ctx) < 3.0
    assert g["checks"]["prop_equilibrium.bar.force"]["status"] == "PASS"
    assert g["checks"]["prop_equilibrium.bar.moment"]["status"] == "PASS"
    hands = Context(hb.bar_on_back("male", hands=True, back=False))
    dynamics.run(hands)
    assert _elbow_peak(hands) > 20.0


def test_bar_floating_above_the_back_is_not_carried():
    """A 60 kg bar 45 cm above the back with a scheduled back contact: no contact point can hold
    it, so the prop is out of equilibrium and the body is not loaded with it."""
    ctx = Context(hb.bar_on_back("male", lift=0.45))
    g = dynamics.run(ctx)
    c = g["checks"]["prop_equilibrium.bar.force"]
    assert c["status"] == "FAIL" and c["fail_frames"] == [[0, 4]] and c["unit"] == "N"
    assert c["worst"] == pytest.approx(60.0 * 9.81, rel=1e-3) and c["infeasible"]["priority"] == "P2"
    assert c["infeasible"]["residual"] == pytest.approx(0.95 * 60.0 * 9.81, rel=1e-3)
    assert np.allclose(ctx.dynamics["support_force"], ctx.model.body_mass * 9.81, rtol=1e-3)
