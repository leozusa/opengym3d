"""A weight plate held by its rim in both hands: the example is green and looks like the exercise, and the plate is a solid."""

import copy

import numpy as np
import pytest
from supported import PROFILES, ROOTS, at, changed, check_green_and_steady, check_valid, context

from titere_motion import scene, sheet
from titere_motion.gates import Context, collision
from titere_motion.model import plate

SLUG = "example_plate_front_raise"


def test_example_is_valid():
    check_valid(SLUG)


@pytest.mark.parametrize("profile", PROFILES)
def test_example_is_green_and_steady(profile):
    check_green_and_steady(SLUG, profile)


@pytest.mark.parametrize("profile", PROFILES)
def test_the_palms_stay_on_either_side_of_the_rim_and_it_goes_up_to_the_shoulders(profile):
    ctx = context(SLUG, profile)
    left, right = ctx.site("palm_center.L"), ctx.site("palm_center.R")
    r = 0.15 - plate.table()["plate"]["rim_in_m"]
    assert np.allclose(np.linalg.norm(left - right, axis=1), 2 * r, atol=0.005)
    c = ctx.xpos[:, ctx.model.props["disc"].body]
    assert np.allclose(c, 0.5 * (left + right), atol=0.005)
    sh = ctx.body_pos("humerus.L")[:, 2]
    low, high = at(ctx, "low"), at(ctx, "high")
    assert c[low, 2] < sh[low] - 0.3 and abs(c[high, 2] - sh[high]) < 0.12


def test_it_does_not_go_through_the_body():
    """Brought 25 cm closer, it cuts the trunk."""
    mo = copy.deepcopy(context(SLUG, "male").motion)
    mo.prop_poses["disc"][0][:, 1] += 0.25
    assert collision.run(Context(mo))["status"] == "FAIL"


@pytest.mark.parametrize("cfg, message", [
    ({"hands": "L", "mass_kg": 5.0}, "in both hands"),
    ({"hands": "LR"}, "needs its mass"),
    ({"hands": "LR", "mass_kg": 1.0, "radius_m": 0.05}, "too small for two hands"),
])
def test_what_it_cannot_be_is_refused(cfg, message):
    with pytest.raises(ValueError, match=message):
        plate.geometry("disc", {"kind": "plate", **cfg})


def test_drawn_in_the_scene_and_on_the_sheet():
    ctx = context(SLUG, "male")
    doc = scene.export_scene(ctx.motion)
    assert sum(1 for g in doc["geoms"] if g["segment"] == "prop.disc" and g["kind"] == "cylinder") == 1
    assert sheet._geom_color("prop.disc.plate") == sheet.PLATE
    assert sheet.render(ctx.motion, frames=[0]).startswith(b"\x89PNG")


def crunch(doc):
    doc["params"] = {"rep_duration": {"v": 4.0, "unit": "s"}, "posture": "supine_free", "grip": {"type": "neutral"}}
    doc["balance"] = {"com_over": "base_of_support"}                       # lying down, not over the midfoot
    doc["contacts"] = [
        {"site": ["sole.L", "sole.R"], "on": "floor", "lock": "full", "phase": "all", "at": {"lateral": {"v": 0.8, "unit": "hip_width"}}},
        {"site": "sacrum", "on": "floor", "lock": "full", "phase": "all"},
        {"site": "lower_back", "on": "floor", "lock": "none", "phase": "all"},
        {"site": ["upper_back", "head_back"], "on": "floor", "lock": "none", "phase": ["down"]},
        {"site": ["palm_center.L", "palm_center.R"], "on": "prop.disc.rim", "lock": "full", "phase": "all"}]
    arms = {"knee_flex": {"v": 90, "w": 0.7}, "shoulder_flex": {"v": 85, "w": 0.6}, "elbow_flex": {"v": 15, "w": 0.6}}
    doc["keyposes"] = {"down": {"targets": arms}, "up": {"targets": {
        **arms, "thoracic_flex": {"v": 30, "w": 0.7}, "lumbar_flex": {"v": 10, "w": 0.5}, "cervical_flex": {"v": 20, "w": 0.5}}}}
    doc["phases"] = [{"hold": "down", "dur": 0.05}, {"to": "up", "dur": 0.4, "ease": "concentric_drive"}, {"hold": "up", "dur": 0.1},
                     {"to": "down", "dur": 0.4, "ease": "eccentric_ctl"}, {"hold": "down", "dur": 0.05}]


def test_the_disc_does_not_spin_between_the_hands():
    """The line between the hands and the way of each grip left both hands free to turn about the rim, and the disc with
    them: 200 m/s2 on a crunch."""
    from titere_motion.gates.common import th
    res = changed(SLUG, crunch)
    checks = res.qa["gates"]["contact"]["checks"]
    for s in "LR":
        assert checks[f"grip.palm_center.{s}@prop.disc.rim"]["detail"]["slip_max_m"] <= th("contact", "slip_max_m")
    assert res.qa["gates"]["geometry"]["checks"]["prop_acceleration"]["worst"] < 5.0
    assert res.qa["qa_green"], [it["target"] for it in res.infeasible["items"]][:6]


def test_the_solver_sees_a_hand_that_rolls_on_the_rim():
    from titere_motion import resolve
    from titere_motion.solver import problem as pm
    from titere_motion.solver.solve import Solver
    ctx = context(SLUG, "male")
    solver = Solver(pm.build(resolve.resolve_slug(SLUG, ROOTS), "male"))
    solver.set_active({c.key for c in solver.p.contacts})
    solver.close_hands(ctx.qpos[0])
    q = ctx.qpos[0].copy()
    roll = lambda: {s: float(r[0]) for s, r in solver.grip_rolls(solver.kin.batch(q, perturb=False), "disc").items()}
    assert roll() == pytest.approx({"L": 0.0, "R": 0.0}, abs=1e-9)
    for s in "LR":
        q[solver.model.qadr[f"wrist_flex.{s}"]] += 0.4
    assert min(abs(v) for v in roll().values()) > 0.2


def test_the_solver_keeps_the_disc_off_the_body():
    """Its rim alone was kept off: a disc held at the chest lay 7 cm into the belly."""
    from titere_motion import resolve
    from titere_motion.solver import problem as pm
    from titere_motion.solver.solve import Solver
    ctx = context(SLUG, "male")
    solver = Solver(pm.build(resolve.resolve_slug(SLUG, ROOTS), "male"))
    solver.set_active({c.key for c in solver.p.contacts})
    parts = solver.held_parts(solver.kin.batch(ctx.qpos[0], perturb=False))
    assert [p[6] for p in parts if p[0] == "prop.disc.plate"] == ["cylinder"]
