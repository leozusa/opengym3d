"""Arms resting on a preacher bench or on the lifter's own thighs, and the wrist as the joint that lifts: the
examples are green and look like the exercise, what rests is really carried, and what the solver would not apply
is refused."""

import copy
import dataclasses
import json
from functools import lru_cache

import numpy as np
import pytest
from conftest import ENGINE

from titere_motion import compile as compile_mod
from titere_motion import paths, resolve, scene, skeleton, tables, validate
from titere_motion.gates import Context, arm_rest, collision, contact, dynamics
from titere_motion.model import arm_supports, build_model
from titere_motion.model.mjcf import prop_geometry
from titere_motion.motion import format as motion_format
from titere_motion.solver import problem as pm
from titere_motion.solver.solve import Solver

ROOTS = paths.discover(None, env={})
PROFILES = ("male", "female")
EXAMPLES = ("example_preacher_curl", "example_standing_preacher_curl", "example_concentration_curl",
            "example_wrist_curl", "example_reverse_wrist_curl", "example_wrist_curl_on_pad", "example_ez_preacher_curl")
G = 9.81


@lru_cache(maxsize=None)
def compiled(slug, profile):
    return compile_mod.compile_target(slug, profile)


@lru_cache(maxsize=None)
def context(slug, profile):
    return Context(compiled(slug, profile).motion)


def q(v, unit):
    return {"v": v, "unit": unit}


def changed(slug, change):
    res = copy.deepcopy(resolve.resolve_slug(slug, ROOTS))
    change(res.doc)
    return res


def at(ctx, kp):
    return ctx.motion.keypose_frames()[kp][0]


@pytest.mark.parametrize("slug", EXAMPLES)
def test_example_is_valid(slug):
    rep = validate.validate_file(ENGINE / "examples" / "specs" / f"{slug}.json", ROOTS)
    assert rep.ok and not rep.warnings, rep.errors + rep.warnings


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("slug", EXAMPLES)
def test_example_compiles_qa_green(slug, profile):
    res = compiled(slug, profile)
    assert res.exit_code == 0 and res.qa["qa_green"], [it["target"] for it in res.infeasible["items"]][:6]


# ------------------------------------------------------------------ form

@pytest.mark.parametrize("profile", PROFILES)
def test_preacher_curl_moves_only_the_forearms(profile):
    ctx = context("example_preacher_curl", profile)
    m = ctx.measures()
    assert m["elbow_flex.L"][at(ctx, "bottom")] < 25 and m["elbow_flex.L"][at(ctx, "top")] > 118
    assert np.ptp(m["trunk_incl"]) < 3 and np.all(np.abs(m["trunk_incl"] - 10) < 4)
    for body in ("humerus.L", "ulna.L"):                       # the shoulder and the elbow stay where they lie
        assert np.linalg.norm(np.ptp(ctx.body_pos(body), axis=0)) < 0.01, body
    # the upper arms lie along the pad, side by side
    pad = ctx.model.props["scott"].data["pads"]["arms"]
    arm = ctx.body_pos("ulna.L")[0] - ctx.body_pos("humerus.L")[0]
    assert np.degrees(np.arccos(-arm @ np.array(pad["R"])[:, 1] / np.linalg.norm(arm))) < 5


@pytest.mark.parametrize("profile", PROFILES)
def test_concentration_curl_keeps_the_arm_against_the_inner_thigh(profile):
    ctx = context("example_concentration_curl", profile)
    m = ctx.measures()
    assert m["elbow_flex.L"][at(ctx, "bottom")] < 25 and m["elbow_flex.L"][at(ctx, "top")] > 118
    assert np.all((m["trunk_incl"] > 35) & (m["trunk_incl"] < 65)) and np.ptp(m["trunk_incl"]) < 3
    knee, hip, elbow = (ctx.body_pos(b)[0] for b in ("tibia.L", "femur.L", "ulna.L"))
    along = (elbow - hip) @ (knee - hip) / ((knee - hip) @ (knee - hip))
    assert 0.6 < along <= 1.02 and np.linalg.norm(np.ptp(ctx.body_pos("ulna.L"), axis=0)) < 0.01
    # the back of the arm against the inner face: the surface faces the other thigh there, not up
    rest = next(c for c in ctx.motion.contacts if c.site == "upper_arm_back.L")
    for i in range(ctx.motion.n):
        _, _, dist, n, _ = min(arm_rest.points(ctx, rest, i), key=lambda p: p[2])
        assert abs(dist) < 0.005 and -n[0] > 0.7 and n[2] < 0.6


@pytest.mark.parametrize("profile", PROFILES)
def test_concentration_curl_leans_forward_and_does_not_fold_to_a_side(profile):
    """It was green with the female lifter's thorax bent 22 deg and her lumbar spine 8 to the same side."""
    ctx = context("example_concentration_curl", profile)
    j = ctx.motion.joints
    assert (np.abs(j["lumbar_lat_bend"]) + np.abs(j["thoracic_lat_bend"])).max() < 12
    d = ctx.body_pos("humerus.L") - ctx.body_pos("humerus.R")
    assert np.degrees(np.arctan2(np.abs(d[:, 2]), np.hypot(d[:, 0], d[:, 1]))).max() < 26
    feet = [ctx.body_pos(f"calcaneus.{s}") for s in "LR"]
    assert np.abs(feet[0][:, 1] - feet[1][:, 1]).max() < 0.02          # nobody asked for one foot ahead of the other


# the pose of the same curl when nothing asked for the inner face: the arm across the top of the thigh (joints, deg)
ACROSS = {
    "ankle_dorsi.L": 12.3, "ankle_dorsi.R": -18.1, "cervical_flex": 10.0, "elbow_flex.L": 20.0, "elbow_flex.R": 62.5, "forearm_pro.L": -64.0,
    "forearm_pro.R": 64.0, "gh_axial_rot.L": -37.9, "gh_axial_rot.R": -57.9, "gh_elevation.L": 54.9, "gh_elevation.R": 36.6,
    "gh_plane_of_elevation.L": 73.9, "gh_plane_of_elevation.R": 84.8, "hip_add.L": -24.4, "hip_add.R": -24.4, "hip_flex.L": 105.6,
    "hip_flex.R": 105.6, "hip_rot.L": 14.0, "hip_rot.R": -0.4, "knee_flex.L": 103.2, "knee_flex.R": 72.8, "lumbar_axial_rot": -5.7,
    "lumbar_flex": 11.6, "lumbar_lat_bend": 8.0, "scap_abduction.L": 13.7, "scap_abduction.R": -3.5, "scap_elevation.L": -3.6,
    "scap_elevation.R": 1.8, "scap_upward_rot.L": 26.0, "scap_upward_rot.R": 14.8, "scap_winging.L": 1.3, "scap_winging.R": 4.8,
    "subtalar_inv.L": 13.6, "subtalar_inv.R": -0.8, "thoracic_axial_rot": -8.6, "thoracic_flex": 17.2, "thoracic_lat_bend": 9.8,
    "wrist_dev.R": -1.2, "wrist_flex.R": -21.8}


def test_an_arm_across_the_top_of_the_thigh_fails():
    mo = compiled("example_concentration_curl", "male").motion
    still = {k: np.full(mo.n, ACROSS.get(k, 0.0)) for k in mo.joints}
    ctx = Context(dataclasses.replace(mo, joints=still, root_pos=np.tile([0.0, 0.0, 0.4934], (mo.n, 1)),
                                      root_quat=np.tile([0.99183, 0.12753, 0.0, 0.0] / np.hypot(0.99183, 0.12753), (mo.n, 1))))
    d = contact.run(ctx)["checks"]["rest.upper_arm_back.L@body.thigh.L"]
    assert d["status"] == "FAIL" and d["detail"]["off_surface_frames"] == mo.n and d["detail"]["distance_frames"] == 0
    c = collision.run(ctx)["checks"]["self"]
    assert c["status"] == "FAIL" and c["detail"]["worst_pair"].startswith("ulna.L:forearm|femur.L")      # 12 mm into the thigh


def test_an_arm_at_rest_on_a_thigh_has_its_own_depth_there():
    c = pm.ContactSpec(site="upper_arm_back.L", on="body.thigh.L", lock="full", orient={})
    assert collision.self_allowance("ulna.L", "femur.L") == (True, 0.03)
    assert collision.self_allowance("femur.L", "ulna.L", [c]) == (True, 0.01) == collision.self_allowance("humerus.L", "femur.L", [c])
    assert collision.self_allowance("ulna.R", "femur.R", [c]) == (True, 0.03)

@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("slug, low, high, palm", [("example_wrist_curl", -45, 40, 1.0), ("example_reverse_wrist_curl", 35, -40, -1.0)])
def test_only_the_wrist_moves_in_a_wrist_curl(slug, low, high, palm, profile):
    ctx = context(slug, profile)
    m = ctx.measures()
    for s in "LR":
        assert abs(m[f"wrist_flex.{s}"][at(ctx, "bottom")] - low) < 2.5 and abs(m[f"wrist_flex.{s}"][at(ctx, "top")] - high) < 2.5
        assert np.ptp(m[f"elbow_flex.{s}"]) < 5 and np.ptp(m["trunk_incl"]) < 3
        # the hand past the knee, the forearm along the thigh
        assert ctx.site(f"palm_center.{s}")[0, 1] < ctx.body_pos(f"tibia.{s}")[0, 1]
        fore, thigh = (ctx.body_pos(b)[0] - ctx.body_pos(a)[0] for a, b in ((f"ulna.{s}", f"hand.{s}"), (f"femur.{s}", f"tibia.{s}")))
        assert np.degrees(np.arccos(fore @ thigh / np.linalg.norm(fore) / np.linalg.norm(thigh))) < 30
        # it lies on it: both ends bear on every frame, on the thigh's upper side
        rest = next(c for c in ctx.motion.contacts if c.site == f"forearm.{s}")
        for i in range(ctx.motion.n):
            pts = arm_rest.points(ctx, rest, i)
            assert max(abs(p[2]) for p in pts) < 0.010 and min(p[3][2] for p in pts) > 0.62
            assert len(arm_rest.bearing(ctx, rest, i)) == 2
        # palm up or down, half way through the lift
        i = int(np.argmin(np.abs(m[f"wrist_flex.{s}"][:46])))
        hand = ctx.body_R(f"hand.{s}", i)
        assert palm * (hand[:, 0] * (-1.0 if s == "L" else 1.0))[2] > 0.6
    z = ctx.motion.prop_poses["bar"][0][:, 2]
    assert z[at(ctx, "top")] - z[at(ctx, "bottom")] > 0.03


@pytest.mark.parametrize("profile", PROFILES)
def test_forearms_lie_level_on_a_pad_and_the_dumbbells_clear_it(profile):
    ctx = context("example_wrist_curl_on_pad", profile)
    m = ctx.measures()
    for s in "LR":
        assert abs(m[f"wrist_flex.{s}"][at(ctx, "bottom")] + 45) < 2.5 and abs(m[f"wrist_flex.{s}"][at(ctx, "top")] - 40) < 2.5
        assert np.abs(m[f"forearm_incl.{s}"] - 90).max() < 3 and np.ptp(m[f"elbow_flex.{s}"]) < 5
    assert np.ptp(m["trunk_incl"]) < 3


@pytest.mark.parametrize("profile", PROFILES)
def test_a_bar_with_grips_of_its_own_curls_all_the_way(profile):
    """Held square on its grips by arms that could not move, its elbows stopped at 49 deg of 125."""
    ctx = context("example_ez_preacher_curl", profile)
    m = ctx.measures()
    assert m["elbow_flex.L"][at(ctx, "bottom")] < 25 and m["elbow_flex.L"][at(ctx, "top")] > 120
    assert np.ptp(m["trunk_incl"]) < 3 and np.ptp(m["shoulder_abd.L"]) < 3
    grips = ctx.model.props["bar"].data["grips"]
    assert abs(grips["L"][1][0]) < 0.95                                    # not a straight bar


def one_wrist(doc):
    for kp in doc["keyposes"].values():
        kp["targets"]["wrist_flex.L"] = kp["targets"].pop("wrist_flex")


def test_a_wrist_target_with_a_side_frees_that_wrist_only():
    both = pm.build(resolve.resolve_slug("example_wrist_curl", ROOTS), "male")
    assert both.wrist_moves == {"wrist_flex.L", "wrist_flex.R"}
    s = Solver(pm.build(changed("example_wrist_curl", one_wrist), "male"))
    assert s.p.wrist_moves == {"wrist_flex.L"}
    s.set_active(frozenset(c.key for c in s.p.contacts))
    assert set(s.wrist_windows("L")) == {"wrist_ulnar_dev"} and set(s.wrist_windows("R")) == {"wrist_flex", "wrist_ulnar_dev"}


def test_the_scene_shows_no_neutral_window_for_a_wrist_that_moves_the_load():
    mo = compiled("example_wrist_curl", "male").motion
    assert mo.wrist_moves == ["wrist_flex.L", "wrist_flex.R"]
    back = motion_format.loads(motion_format.dumps(mo))
    assert back.wrist_moves == mo.wrist_moves
    w = scene._hand_windows(Context(back), 45)
    assert not any(k.startswith("wrist_flex") for k in w) and "wrist_ulnar_dev.L" in w
    plain = scene._hand_windows(Context(dataclasses.replace(mo, wrist_moves=[])), 45)
    assert plain["wrist_flex.L"][1] < 39                                   # what it used to show, and the curl goes past it
    assert "wrist_moves" not in compiled("example_preacher_curl", "male").motion.to_dict()
    for bad in (["elbow_flex.L"], [], "wrist_flex.L", ["wrist_flex.L", "wrist_flex.L"]):
        with pytest.raises(motion_format.MotionFormatError, match="wrist_moves"):
            motion_format.CompiledMotion.from_dict({**mo.to_dict(), "wrist_moves": bad})


# ------------------------------------------------------------------ what carries the arm

@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("slug, site", [("example_preacher_curl", "upper_arm_back.L"), ("example_concentration_curl", "upper_arm_back.L"),
                                        ("example_wrist_curl", "forearm.L")])
def test_the_support_carries_the_arm_and_the_shoulder_is_spared(slug, site, profile):
    ctx = context(slug, profile)
    r = dynamics.inverse(ctx)
    i, m = at(ctx, "bottom"), ctx.model
    up = r["arm_rests"][i][site][2]
    load = next(p.mass_kg for p in m.props.values() if p.movable) / (2 if slug == "example_wrist_curl" else 1)
    assert load * G < up < (load + 0.12 * m.body_mass) * G      # the load and no more than two arms' weight
    free = dataclasses.replace(ctx.motion, contacts=[c for c in ctx.motion.contacts if c.site != site])
    alone = dynamics.inverse(Context(free))
    k = m.dadr["gh_elevation.L"]
    assert abs(r["active"][i][k]) < 0.6 * abs(alone["active"][i][k])
    if site.startswith("upper"):                                # a force above the elbow leaves its torque as it was
        e = m.dadr["elbow_flex.L"]
        assert r["active"][i][e] == pytest.approx(alone["active"][i][e], abs=0.01)


def test_the_report_says_a_resting_arms_torque_is_a_lower_bound():
    g = dynamics.run(context("example_concentration_curl", "male"))
    assert g["checks"]["torque.gh_elevation.L+"]["detail"]["lower_bound"] is True
    assert "lower_bound" not in g["checks"]["torque.elbow_flex.L+"]["detail"]       # the support is above the elbow
    assert {"gh_elevation.L", "wrist_flex.R"} <= set(g["lower_bound_torques"]["dofs"]) and "the least" in g["lower_bound_torques"]["why"]
    assert not {"lumbar_flex", "elbow_flex.L"} & set(g["lower_bound_torques"]["dofs"])


def test_a_rest_on_the_body_is_a_pair_the_floor_does_not_feel():
    ctx = context("example_wrist_curl", "male")
    held = ctx.model.body_mass + ctx.model.props["bar"].mass_kg
    r = dynamics.inverse(ctx)
    i = at(ctx, "top")
    assert r["support_vertical"][i] == pytest.approx(held * G, rel=0.02)
    assert r["residual_force"][i] < 1.0


# ------------------------------------------------------------------ the gates see it

def moved(mo, dof, deg):
    return dataclasses.replace(mo, joints={**mo.joints, dof: np.asarray(mo.joints[dof]) + deg})


def test_an_arm_off_its_support_fails():
    mo = compiled("example_concentration_curl", "male").motion
    key = "rest.upper_arm_back.L@body.thigh.L"
    assert contact.run(Context(mo))["checks"][key]["status"] == "PASS"
    assert contact.run(Context(moved(mo, "gh_elevation.L", 15.0)))["checks"][key]["status"] == "FAIL"
    slid = dataclasses.replace(mo, joints={**mo.joints, "gh_axial_rot.L": np.asarray(mo.joints["gh_axial_rot.L"]) + np.linspace(0, 30, mo.n)})
    assert contact.run(Context(slid))["checks"][key]["detail"]["slip_frames"] > 0


def test_a_hand_under_the_thigh_does_not_rest_on_it():
    model = build_model("male", {})
    d = model.forward(model.rest_qpos())
    caps = arm_supports.capsules(model, "femur.L")
    hip, knee = (model.anth.landmarks[k] for k in ("hjc", "kjc"))
    mid = 0.5 * (hip + knee) + 0.001
    pts = mid + np.array([[0.0, -0.5, 0.0], [0.0, 0.5, 0.0]])
    dist, nrm = arm_supports.surface_distance(pts, d.geom_xpos, d.geom_xmat, caps)
    assert np.allclose(nrm[:, 1], [-1.0, 1.0], atol=1e-3) and np.all(dist > 0.4) and np.all(dist < 0.5)
    assert arm_supports.upright_min("palm_center.L") > 0.5 and arm_supports.upright_min("upper_arm_back.L") is None
    assert arm_supports.surface_length(model, "body.thigh.L") == pytest.approx(np.linalg.norm(hip - knee))


# ------------------------------------------------------------------ the bench

def test_the_bench_is_set_to_the_lifter_and_takes_the_spec_over_it():
    a, b = (pm.build(resolve.resolve_slug("example_preacher_curl", ROOTS), p) for p in PROFILES)
    for p in (a, b):
        lm = p.model.anth.landmarks
        want = 0.45 + lm["sjc"][2] - p.model.mj.site_pos[p.model.sites["ischia"]][2] - lm["midh"][2] - 0.16
        assert p.props["scott"]["arm_height_m"] == pytest.approx(want, abs=1e-6)
    res = changed("example_preacher_curl", lambda d: d["props"]["scott"].update(arm_height=q(0.9, "m"), arm_angle=q(35, "deg")))
    cfg = pm.build(res, "male").props["scott"]
    assert cfg["arm_height_m"] == 0.9 and cfg["arm_angle_deg"] == 35
    g = prop_geometry("scott", cfg)
    pad = g["pads"]["arms"]
    top = np.array(pad["origin"]) + 0.5 * pad["length_m"] * np.array(pad["R"])[:, 1]
    assert np.allclose(top, [0.0, -cfg["arm_forward_m"], 0.9 - 0.45])   # its top edge, from the seat's top
    assert np.array(pad["R"])[1, 2] < 0 < np.array(pad["R"])[2, 2]        # facing up and away from the lifter


def without_seat(doc):
    doc["params"]["posture"] = "standing"
    doc["contacts"] = [c for c in doc["contacts"] if c["site"] != "ischia"]


def test_nobody_on_the_seat_no_seat():
    p = pm.build(changed("example_preacher_curl", without_seat), "male")
    assert sorted(p.model.props["scott"].data["pads"]) == ["arms"]

    def both(doc):
        without_seat(doc)
        doc["props"]["scott"]["seat_height"] = q(0.5, "m")
    with pytest.raises(pm.ProblemError, match="no contact is on its seat"):
        pm.build(changed("example_preacher_curl", both), "male")


# ------------------------------------------------------------------ refused, never dropped

def scott(**fields):
    return lambda doc: doc["props"]["scott"].update(fields)


def on(site, surface):
    def change(doc):
        next(c for c in doc["contacts"] if c["site"] == site)["on"] = surface
    return change


def wrist(kp, value):
    return lambda doc: doc["keyposes"][kp]["targets"].update(wrist_flex=value)


REFUSED = [
    ("example_preacher_curl", scott(width=q(0.5, "m")), "field.s. width of a preacher_bench are not applied"),
    ("example_preacher_curl", scott(arm_angle=q(120, "deg")), "arm_angle must be in"),
    ("example_concentration_curl", on("upper_arm_back.L", "body.shin.L"), "is no surface of the body"),
    ("example_concentration_curl", on("ischia", "body.thigh.L"), "does not rest on the body"),
    ("example_wrist_curl", lambda doc: doc["params"].update(moving_joint="elbow"), "only wrist needs saying"),
    ("example_wrist_curl", wrist("top", {"v": 40, "w": 0.5}), "give it without a weight"),
    ("example_wrist_curl", wrist("top", {"v": -45}), "no keypose moves it"),
]


@pytest.mark.parametrize("slug, change, message", REFUSED, ids=[m for _, _, m in REFUSED])
def test_the_solver_and_validate_refuse_it(slug, change, message, tmp_path):
    with pytest.raises(pm.ProblemError, match=message):
        pm.build(changed(slug, change), "male")
    doc = changed(slug, change).doc
    f = tmp_path / f"{slug}.json"
    f.write_text(json.dumps({**doc, "review": {"status": "draft"}}))
    rep = validate.validate_file(f, ROOTS)
    assert not rep.ok
    import re
    assert any(re.search(message, e) for e in rep.errors), rep.errors


def test_a_compiled_motion_names_a_known_surface():
    doc = compiled("example_concentration_curl", "male").motion.to_dict()
    motion_format.CompiledMotion.from_dict(doc)
    doc["contacts"][-1] = {**doc["contacts"][-1], "site": "upper_arm_back.L", "on": "body.tail.L"}
    with pytest.raises(motion_format.MotionFormatError, match="no surface of the body"):
        motion_format.CompiledMotion.from_dict(doc)


def test_the_sites_are_the_tables_and_mirror_each_other():
    for name in tables.load("arm_supports")["contact_sites"]["sites"]:
        assert skeleton.is_site(f"{name}.L") and skeleton.is_site(f"{name}.R") and not skeleton.is_site(name)
    m = build_model("female", {})
    for site in ("forearm", "upper_arm_back"):
        left, right = (np.array([p for _, p in m.patch(f"{site}.{s}")]) for s in "LR")
        assert np.allclose(left * [-1, 1, 1], right) and np.all(left[:, 1] > 0)


@pytest.mark.parametrize("slug", ["example_wrist_curl", "example_reverse_wrist_curl", "example_preacher_curl"])
def test_both_arms_on_their_own_support_are_mirror_images(slug):
    """Each forearm on its own thigh is the same on both sides: taken for two different surfaces, the lifter was
    solved as crooked and bent 24 deg to one side with every gate green."""
    assert pm.build(resolve.resolve_slug(slug, ROOTS), "female").symmetric


@pytest.mark.parametrize("slug", ["example_wrist_curl", "example_reverse_wrist_curl"])
@pytest.mark.parametrize("profile", PROFILES)
def test_a_wrist_curl_with_both_hands_keeps_the_trunk_square(slug, profile):
    joints = compiled(slug, profile).motion.joints
    assert max(float(np.abs(joints[k]).max()) for k in ("lumbar_lat_bend", "thoracic_lat_bend", "lumbar_axial_rot", "thoracic_axial_rot")) < 0.1


@pytest.mark.parametrize("site, on, rests", [("forearm.L", "prop.scott.arms", True), ("forearm.L", "body.thigh.L", True),
                                             ("upper_arm_back.L", "prop.b.back", True), ("forearm.L", "prop.mat.surface", False),
                                             ("forearm.L", "prop.b.pad", False), ("forearm.L", "prop.box.top", False)])
def test_a_forearm_that_bears_the_body_is_no_arm_at_rest(site, on, rests):
    """Counted as an arm at rest, the forearms of a plank on a mat held nothing and the body had no support."""
    c = pm.ContactSpec(site=site, on=on, lock="full", orient={})
    assert arm_supports.rests(c) == rests


def test_a_forearm_on_a_bench_whose_hand_holds_a_load_is_at_rest():
    """Counted as bearing the body, a wrist curl kneeling behind a bench no longer solved."""
    def on(site, surface):
        return pm.ContactSpec(site=site, on=surface, lock="full", orient={})
    fore = on("forearm.L", "prop.bench.pad")
    assert arm_supports.rests(fore, [fore, on("palm_center.L", "prop.db_l.handle")])
    assert not arm_supports.rests(fore, [fore, on("palm_center.R", "prop.db_r.handle")])                 # the other hand's
    assert not arm_supports.rests(fore, [fore, on("palm_center.L", "prop.bench.pad"), on("palm_center.R", "floor")])


def kneeling(doc):
    """Forearms across a bench in front of the knees, the hands past its far edge."""
    doc["params"]["posture"] = "kneeling"
    doc["params"].pop("stance_width")
    doc["props"]["bench"] = {"kind": "bench", "pad_height": q(0.45, "m"), "pad_length": q(0.3, "m"), "pad_width": q(1.2, "m"), "forward": q(0.35, "m")}
    palms = [c for c in doc["contacts"] if "palm" in str(c["site"])]
    both = {"lock": "position", "phase": "all", "on": "floor"}
    doc["contacts"] = [{**both, "site": ["knee.L", "knee.R"], "at": {"lateral": q(1.0, "hip_width")}}, {**both, "site": ["instep.L", "instep.R"]},
                       {"site": ["forearm.L", "forearm.R"], "on": "prop.bench.pad", "lock": "full", "phase": "all"}] + palms
    for kp in doc["keyposes"].values():
        kp["targets"]["trunk_incl"] = {"v": 30, "w": 0.4}


@pytest.mark.xfail(reason="kneeling with arms at rest on a pad has no start of its own: the fit may leave the forearms under the bench "
                          "(README, arms at rest)", strict=False)
@pytest.mark.parametrize("profile", PROFILES)
def test_a_wrist_curl_kneeling_over_a_bench(profile):
    res = compile_mod.compile_resolved(changed("example_wrist_curl_on_pad", kneeling), profile)
    assert res.exit_code == 0 and res.qa["qa_green"]
