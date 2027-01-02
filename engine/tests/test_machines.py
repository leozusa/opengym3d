"""Machines: a lever about a fixed axis, a carriage on a rail, and the fixed pads beside them."""

import copy
import dataclasses
import json
from functools import lru_cache

import jsonschema
import numpy as np
import pytest

from titere_motion import compile as compile_mod
from titere_motion import paths, resolve, scene, semantic
from titere_motion.gates import Context, balance, collision, contact, geometry
from titere_motion.gates import dynamics as dynamics_gate
from titere_motion.gates import machines as machines_gate
from titere_motion.model import machines
from titere_motion.model.mjcf import prop_geometry
from titere_motion.physics import machines as physics
from titere_motion.physics.dynamics import point_acc
from titere_motion.solver import machine_rows
from titere_motion.solver import problem as pm
from titere_motion.solver.solve import Solver

ROOTS = paths.discover(None, env={})
PROFILES = ("male", "female")
G = 9.81
# example -> its moving parts
EXAMPLES = {"example_leg_extension": ("arm",), "example_lying_leg_curl": ("arm",), "example_leg_press": ("sled",),
            "example_leg_press_calf_raise": ("sled",), "example_machine_hack_squat": ("sled",),
            "example_machine_chest_press": ("arm",), "example_machine_row": ("arm",),
            "example_machine_lateral_raise": ("arm_l", "arm_r"), "example_machine_hip_abduction": ("arm_l", "arm_r")}


@lru_cache(maxsize=None)
def compiled(slug, profile="male"):
    return compile_mod.compile_target(slug, profile)


@lru_cache(maxsize=None)
def _resolved(slug):
    return resolve.resolve_slug(slug, ROOTS)


def spec(slug):
    return copy.deepcopy(_resolved(slug))


def v(x, unit):
    return {"v": x, "unit": unit}


def lever(turns="sagittal", **cfg):
    return prop_geometry("arm", {"kind": "lever", "turns": turns, "end": "roller", "sides": "LR", "axis_x_m": 0.0, "axis_y_m": 0.2,
                                 "axis_z_m": 0.6, "arm_m": 0.4, "at.L": 0.1, "at.R": -0.1, "load_kg": 30.0, "drive_sign": 1.0, **cfg})


def carriage(tilt=45.0, **cfg):
    pad = machines.table()["carriage"]["pads"]["platform"]
    return prop_geometry("sled", {"kind": "carriage", "rail_tilt_deg": tilt, "rail_y_m": 0.0, "rail_z_m": 0.5, "pad.platform.y_m": 0.0,
                                  "pad.platform.z_m": 0.0, **{f"pad.platform.{k}": x for k, x in pad.items()}, "sled_kg": 30.0, **cfg})


# ------------------------------------------------------------------ geometry and load


@pytest.mark.parametrize("data", [lever("sagittal"), lever("frontal", sides="L"), lever("horizontal", sides="R"), carriage(45.0), carriage(110.0)],
                         ids=["sagittal", "frontal", "horizontal", "carriage", "carriage_back"])
def test_a_part_has_one_coordinate_and_off_track_sees_anything_else(data):
    u = np.linspace(-0.6, 0.9, 7)
    pos, R = machines.pose(data, u)
    assert np.allclose(machines.coordinate(data, pos, R), u)
    assert np.allclose(machines.off_track(data, pos, R), 0.0, atol=1e-12)
    across = np.array([1.0, 0.0, 0.0])
    assert np.all(machines.off_track(data, pos + 0.01 * across, R) > 0.0099)
    # how a point moves with the coordinate is the derivative of where it is
    point = np.array([0.31, 0.04, 0.02])
    at = lambda x: machines.pose(data, np.array(x))[0] + machines.pose(data, np.array(x))[1] @ point
    step = (at(0.3 + 1e-6) - at(0.3 - 1e-6)) / 2e-6
    assert np.allclose(machines.motion_direction(data, data.get("axis"), at(0.3)), step, atol=1e-7)


def test_a_stack_resists_the_same_at_any_angle_and_plates_do_not():
    stack, plates = lever(), lever(load_kg=0.0, plates_kg=30.0, plates_arm_m=0.3)
    angles = np.radians([-60.0, 0.0, 45.0, 90.0])
    assert [machines.load_force(stack, a, 0.4, 1.0) for a in angles] == pytest.approx([30 * G * 0.4] * 4)
    got = np.array([machines.load_force(plates, a, 0.4, 0.0) for a in angles])
    assert np.allclose(np.abs(got), 30 * G * 0.3 * np.abs(np.cos(angles)))
    # the weight's work is what the plates lose in height
    h = lambda a: 0.3 * machines.arm_direction(plates, np.array(a))[2]
    assert got[2] == pytest.approx(-30 * G * (h(angles[2] + 1e-6) - h(angles[2] - 1e-6)) / 2e-6, rel=1e-6)
    turned = lever(load_kg=0.0, plates_kg=30.0, plates_arm_m=0.3, plates_angle_deg=90.0)
    assert machines.load_force(turned, 0.0, 0.4, 0.0) == pytest.approx(0.0, abs=1e-9)


def test_a_carriage_weighs_by_the_slope_of_its_rail():
    for tilt in (30.0, 45.0, 90.0, 135.0):
        data = carriage(tilt, plates_kg=50.0)
        assert machines.load_force(data, 0.2, 1.0, 0.0) == pytest.approx(-80 * G * np.sin(np.radians(tilt)))
    assert machines.load_force(carriage(0.0, sled_kg=0.0, load_kg=60.0), 0.2, 1.0, -1.0) == pytest.approx(-60 * G)


def test_a_roller_only_pushes_and_a_hand_goes_either_way():
    """The unit forces a contact may use: a roller's is straight away from its axis, a hand's along the way its
    handle moves and no other: the arm of a machine is nothing to hang from."""
    n, way = np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.3, 0.0])
    units, _ = physics._columns(physics.Push("shin.L", 1, np.zeros(3), n, 0.0, way))
    assert len(units) == 1 and np.allclose(units[0], n)
    units, _ = physics._columns(physics.Push("palm_center.L", 1, np.zeros(3), None, 0.0, way))
    assert np.allclose(sorted(float(e @ way) / 0.3 for e in units), [-1.0, 1.0])
    assert all(np.allclose(np.cross(e, way), 0.0) for e in units)


def test_a_fixed_pad_may_face_down_to_hold_the_thighs():
    for tilt, normal in ((0.0, [0, 0, 1]), (90.0, [0, 1, 0]), (180.0, [0, 0, -1])):
        data = prop_geometry("hold", {"kind": "pad", "height_m": 0.6, "tilt_deg": tilt})
        assert np.allclose(np.asarray(data["pads"]["top"]["R"])[:, 2], normal, atol=1e-9)
    with pytest.raises(ValueError, match="180"):
        prop_geometry("hold", {"kind": "pad", "tilt_deg": 200.0})


def test_shoulder_pads_leave_room_for_the_neck():
    pad = machines.table()["carriage"]["pads"]["shoulders"]
    data = prop_geometry("sled", {"kind": "carriage", "rail_tilt_deg": 110.0, "sled_kg": 30.0, **{f"pad.shoulders.{k}": x for k, x in pad.items()}})
    assert sorted(g[0] for g in data["geoms"]) == ["shoulders.L", "shoulders.R"]
    inner = data["geoms"][0][2][0] - data["geoms"][0][3][0]
    assert 2 * inner == pytest.approx(pad["gap_m"])


# ------------------------------------------------------------------ what a spec may say


def change(path, value):
    def do(doc):
        *way, last = path.split(".")
        node = doc
        for k in way:
            node = node[int(k) if isinstance(node, list) else k]
        if value is None:
            del node[last]
        else:
            node[last] = value
    return do


def both(*steps):
    return lambda doc: [s(doc) for s in steps]


def contact_on(part, **fields):
    def do(doc):
        for c in doc["contacts"]:
            if c["on"] == part:
                c.update(fields)
    return do


LEG, ROW, PRESS, RAISE, SQUAT = (
    "example_leg_extension", "example_machine_row", "example_leg_press", "example_machine_lateral_raise", "example_machine_hack_squat")
REFUSED = {
    "unknown_field": (LEG, change("props.arm.cam", v(3, "deg")), "cam"),
    "no_plane": (LEG, change("props.arm.turns", None), "needs turns"),
    "plane_word": (LEG, change("props.arm.turns", "oblique"), "turns"),
    "no_resistance": (LEG, change("props.arm.load", None), "resistance"),
    "zero_load": (LEG, change("props.arm.load", v(0, "kg")), "positive"),
    "stack_and_plates": (LEG, change("props.arm.plates_mass", v(10, "kg")), "not both"),
    "plates_arm_on_a_stack": (LEG, change("props.arm.plates_arm", v(0.3, "m")), "plates_arm"),
    "roller_driven": (LEG, change("props.arm.drives", "back"), "drives"),
    "roller_with_handle": (LEG, change("props.arm.handle", "across"), "handle"),
    "no_axis": (LEG, change("props.arm.joint", None), "axis"),
    "axis_out_of_plane": (ROW, change("props.arm.axis.lateral", v(0.1, "m")), "axis"),
    "handle_without_drives": (ROW, change("props.arm.drives", None), "drives"),
    "handle_lie_unsaid": (ROW, change("props.arm.handle", None), "lies"),
    "handle_radius": (ROW, change("props.arm.radius", v(0.05, "m")), "radius"),
    "handle_let_slide": (ROW, contact_on("prop.arm.handle", lock="none"), "lock full"),
    "roller_locked": (LEG, contact_on("prop.arm.roller", lock="full"), "lock none"),
    "released_mid_rep": (LEG, contact_on("prop.arm.roller", phase=["bent"]), "whole rep"),
    "palm_on_a_roller": (ROW, contact_on("prop.arm.handle", on="prop.arm.roller", lock="none"), "palm"),
    "both_sides_frontal": (LEG, change("props.arm.turns", "frontal"), "a lever of its own"),
    "horizontal_plates": ("example_machine_hip_abduction", both(change("props.arm_l.load", None), change("props.arm_l.plates_mass", v(10, "kg"))),
                          "resist nothing"),
    "level_rail_weight": (PRESS, change("props.sled.rail.tilt", v(0, "deg")), "resists nothing"),
    "no_rail": (PRESS, change("props.sled.rail", None), "rail"),
    "sled_stack_and_mass": (PRESS, change("props.sled.load", v(60, "kg")), "not both"),
    "sled_drives_without_stack": (PRESS, change("props.sled.drives", "down"), "drives"),
    "idle_pad": (PRESS, change("props.sled.pads.back", {"to_rail": v(0, "deg")}), "no contact"),
    "sled_orient": (PRESS, contact_on("prop.sled.platform", orient={"toes": "forward"}), None),
    "joint_off_the_limb": (LEG, change("props.arm.joint", "elbow"), "tibia"),
    "handle_about_a_knee": (ROW, change("props.arm.joint", "knee"), "hand"),
    "bar_path_of_a_handle": (ROW, change("params.bar_path", {"kind": "vertical", "over": "midfoot"}), "bar_path"),
    "posture_without_a_fit": (RAISE, change("params.posture", "seated"), "fit"),
    "free_weight_too": (RAISE, change("props.bar", {"kind": "barbell", "mass": v(20, "kg")}), None),
}


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_what_a_machine_cannot_do_is_refused_by_validate_and_by_the_solver(name):
    slug, do, words = REFUSED[name]
    res = spec(slug)
    do(res.doc)
    said = [str(e) for e in semantic.check(res.doc).errors]
    assert said, "validate accepts it"
    with pytest.raises(pm.ProblemError) as err:
        pm.build(res, "male")
    if words:
        assert any(words in e for e in said), said
        assert words in str(err.value), str(err.value)


def test_a_bar_without_a_machine_keeps_refusing_what_it_cannot_apply():
    doc = spec("example_leg_extension").doc
    del doc["props"]["arm"]
    doc["contacts"] = [c for c in doc["contacts"] if "prop.arm" not in c["on"]]
    assert any("props.handles.forward" in str(e) for e in semantic.check(doc).errors)


@pytest.mark.parametrize("slug", sorted(EXAMPLES))
def test_the_examples_validate_and_build_for_both_profiles(slug):
    rep = semantic.check(spec(slug).doc)
    assert not rep.errors, rep.errors
    for profile in PROFILES:
        prob = pm.build(spec(slug), profile)
        assert all(prob.model.props[n].kind in machines.MOVING for n in EXAMPLES[slug])


# ------------------------------------------------------------------ the compiled examples


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("slug", sorted(EXAMPLES))
def test_the_example_is_green_and_its_forces_add_up(slug, profile):
    res = compiled(slug, profile)
    assert res.exit_code == 0 and res.qa["qa_green"], [it["target"] for it in res.infeasible["items"]][:6]
    gates = res.qa["gates"]
    assert gates["balance"]["checks"]["still"]["status"] == "PASS" and "com_support" not in gates["balance"]["checks"]
    ctx = Context(res.motion)
    r = dynamics_gate.inverse(ctx)
    weight = ctx.model.body_mass * G
    assert r["residual_force"].max() < 0.01 * weight
    acc = point_acc(ctx.com, 1.0 / ctx.motion.fps)[:, 2]
    for i in range(0, ctx.motion.n, 5):
        for name in EXAMPLES[slug]:
            assert gates["contact"]["checks"][f"track.{name}"]["status"] == "PASS"
            data, got = ctx.model.props[name].data, r["machines"][i][name]
            # the contacts give the part what its load needs: the load is counted once, whoever carries it
            work = sum(f @ machines.motion_direction(data, ctx.xpos[i, ctx.model.props[name].body], p) for s, p, f in got["forces"])
            arm = data["arm_m"] if data["kind"] == "lever" else 1.0
            assert work / arm == pytest.approx(got["need_N"], abs=0.02 * abs(got["need_N"]))
        up = r["support_vertical"][i] + sum(f[2] for g in r["machines"][i].values() for _, _, f in g["forces"]) + \
            sum(f[2] for _, _, f in r["hands"][i])
        assert up == pytest.approx(weight + ctx.model.body_mass * acc[i], abs=0.02 * weight)


# example -> what holds still while the part moves: (joints, sites)
STILL = {"example_leg_extension": (("hip_flex", "hip_add"), ("ischia", "upper_back", "palm_center.L")),
         "example_lying_leg_curl": (("hip_flex", "hip_add"), ("pelvis_front", "chest", "palm_center.L")),
         "example_leg_press": (("lumbar_flex",), ("sacrum", "upper_back", "palm_center.L")),
         "example_leg_press_calf_raise": (("hip_flex", "lumbar_flex"), ("sacrum", "upper_back", "palm_center.L")),
         "example_machine_hack_squat": (("lumbar_flex",), ("sole.L",)),
         "example_machine_chest_press": (("knee_flex", "lumbar_flex"), ("ischia", "upper_back", "sole.L")),
         "example_machine_row": (("knee_flex", "lumbar_flex"), ("ischia", "chest", "sole.L")),
         "example_machine_lateral_raise": (("elbow_flex", "lumbar_flex"), ("ischia", "upper_back", "sole.L")),
         "example_machine_hip_abduction": (("knee_flex", "hip_flex"), ("ischia", "upper_back", "palm_center.L"))}


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("slug", sorted(EXAMPLES))
def test_only_what_the_machine_moves_moves(slug, profile):
    """Green is not good form: a hip abduction passed every gate with its knees swinging 48 deg round the seat."""
    ctx = Context(compiled(slug, profile).motion)
    joints, sites = STILL[slug]
    for j in joints:
        for name in [n for n in ctx.motion.joints if n.split(".")[0] == j]:
            assert np.ptp(ctx.motion.joints[name]) < 2.0, name
    for s in sites:
        assert np.ptp(ctx.site(s), axis=0).max() < 0.005, s
    assert ctx.motion.symmetric and max(np.abs(x - ctx.motion.joints[n[:-1] + "R"]).max()
                                        for n, x in ctx.motion.joints.items() if n.endswith(".L")) < 0.5


def test_the_stack_loads_the_knee_by_its_own_moment():
    """A knee extension: with nearly no stack the knees hold little but the shins; the difference is the load
    times the arm, shared by two knees."""
    mo = compiled(LEG).motion
    k = Context(mo).model.dof_names.index("knee_flex.L") + 6
    props = copy.deepcopy(mo.props)
    props["arm"]["load_kg"] = 20.0
    half = Context(dataclasses.replace(mo, props=props))
    full = Context(mo)
    got = (dynamics_gate.inverse(full)["tau"][0, k] - dynamics_gate.inverse(half)["tau"][0, k])
    arm = full.model.props["arm"].data["arm_m"]
    assert abs(got) == pytest.approx(0.5 * 20.0 * G * arm, rel=0.15)


@pytest.mark.parametrize("slug, site", [(LEG, "shin"), ("example_lying_leg_curl", "shank_back")])
def test_the_roller_is_set_to_where_the_legs_end_up(slug, site):
    """Set from a first solve that had not settled, the roller was 9 cm short of the shins it is for."""
    for profile in PROFILES:
        ctx = Context(compiled(slug, profile).motion)
        p = ctx.model.props["arm"]
        for side in "LR":
            z = (ctx.site(f"{site}.{side}") - ctx.xpos[:, p.body])[:, 0]
            assert abs(z[0] - ctx.motion.props["arm"][f"at.{side}"]) < 0.005


def test_a_hanging_arm_is_written_the_way_nearest_the_keypose_before():
    s = Solver(pm.build(spec(ROW), "male"))
    cols = [s.model.qadr[f"{d}.L"] for d in ("gh_plane_of_elevation", "gh_elevation", "gh_axial_rot")]
    humerus = lambda q: s.kin.batch(q, perturb=False).xmat[0, s.model.segments["humerus.L"]].copy()
    q = np.zeros(s.model.mj.nq)
    q[3] = 1.0
    before = q.copy()
    before[cols], q[cols] = np.radians([86.0, 60.0, -94.0]), np.radians([-62.0, -5.0, 65.0])
    was = humerus(q)
    assert s.nearest_arms(q, before)
    assert np.allclose(np.degrees(q[cols]), [118.0, 5.0, -115.0]) and np.allclose(humerus(q), was)
    assert not s.nearest_arms(q, before)


def moved(mo, name, pos=(0, 0, 0), turn=None):
    """The motion with a part's poses shifted (m), or turned (rad) about its axis."""
    data = Context(mo).model.props[name].data
    p, q = (x.copy() for x in mo.prop_poses[name])
    if turn is not None:
        from titere_motion.motion import compose
        k = machines.PLANES[data["turns"]][0]
        dq = compose.axis_angle_quat(k, float(np.degrees(turn)))
        q = np.array([compose.quat_mul(dq, x) for x in q])
    return dataclasses.replace(mo, prop_poses={**mo.prop_poses, name: (p + np.asarray(pos, float), q)})


def failing(mo, gate=contact):
    return {k for k, c in gate.run(Context(mo))["checks"].items() if c["status"] == "FAIL"}


PUSH, OPEN = "example_machine_chest_press", "example_machine_hip_abduction"


def without(mo, *sites):
    return dataclasses.replace(mo, contacts=[c for c in mo.contacts if c.site.split(".")[0] not in sites])


def test_a_lifter_with_nothing_behind_them_does_not_hold_on_by_the_handle():
    """A chest press without its backrest: the handles of a lever, pulled across the way they move, held them up."""
    mo = compiled(PUSH).motion
    assert balance.run(Context(mo))["checks"]["still"]["status"] == "PASS"
    assert balance.run(Context(without(mo, "upper_back")))["checks"]["still"]["status"] == "FAIL"


def test_a_stack_whose_cable_goes_slack_fails():
    """The same press three times as fast: its handle is accelerated harder than the stack falls."""
    mo = compiled(PUSH).motion
    assert not failing(mo, dynamics_gate) and not failing(mo, geometry)
    fast = Context(dataclasses.replace(mo, fps=3 * mo.fps))
    c = dynamics_gate.run(fast)["checks"]["machine.arm.force"]
    assert c["status"] == "FAIL" and c["detail"]["slack_frames"] > 0 and c["detail"]["least_need_N"] < 0
    # and the end of the arm is what the acceleration gate looks at, not the axis, which never moves
    assert geometry.run(fast)["checks"]["prop_acceleration"]["status"] == "FAIL"


def test_a_limb_that_slides_along_its_roller_fails():
    mo = compiled(LEG).motion
    p, q = (x.copy() for x in mo.prop_poses["arm"])
    p[:, 0] += np.linspace(0.0, 0.06, mo.n)
    c = contact.run(Context(dataclasses.replace(mo, prop_poses={**mo.prop_poses, "arm": (p, q)})))["checks"]["roller.shin.L@prop.arm.roller"]
    assert c["status"] == "FAIL" and c["detail"]["axial_frames"] > 0 and not c["detail"]["beside_frames"]


def test_a_limb_turned_on_its_roller_fails():
    """Straight knees and the hips rolled 35 deg: the roller lies on the edge of the shins."""
    mo = compiled(LEG).motion
    f = next(iter(mo.keypose_frames()["straight"]))
    held = {k: np.full(mo.n, x[f]) for k, x in mo.joints.items()}
    for s in "LR":
        held[f"hip_rot.{s}"] = held[f"hip_rot.{s}"] + 35.0
    poses = {k: (np.repeat(p[[f]], mo.n, 0), np.repeat(q[[f]], mo.n, 0)) for k, (p, q) in mo.prop_poses.items()}
    c = contact.run(Context(dataclasses.replace(mo, joints=held, prop_poses=poses)))["checks"]["roller.shin.L@prop.arm.roller"]
    assert c["status"] == "FAIL" and c["detail"]["turned_frames"] == mo.n


def test_a_machine_that_nothing_touches_is_judged_and_not_a_crash():
    mo = dataclasses.replace(compiled(LEG).motion, contacts=[])
    ctx = Context(mo)
    got = dynamics_gate.inverse(ctx)
    assert all({"need_N", "load_N", "residual"} <= set(m["arm"]) for m in got["machines"]) and got["hands"] == [[]] * mo.n
    assert "machine.arm.force" in failing(mo, dynamics_gate)


def test_a_machine_that_never_settles_is_infeasible_and_gives_no_motion(monkeypatch, tmp_path):
    monkeypatch.setattr(machine_rows, "RESET_M", -1.0)                         # as if every setting moved it
    res = compile_mod.compile_target(LEG, "male", out_dir=tmp_path)
    assert res.exit_code == 4 and res.motion is None
    (item,) = res.infeasible["items"]
    assert item["target"] == "contact:machine@prop.arm:set" and item["priority"] == "P0" and item["blocking"]
    assert "arm" in res.message and [p.name for p in tmp_path.iterdir()] == [f"{LEG}.male.infeasible.json"]


@pytest.mark.parametrize("profile", PROFILES)
def test_the_seat_does_not_do_the_work_of_the_hips(profile):
    """The thighs slide over the seat of a hip abduction: it bore them with a friction that pushed them along and
    took a fifth of the load off the muscle."""
    mo = compiled(OPEN, profile).motion
    props = copy.deepcopy(mo.props)
    for a in ("arm_l", "arm_r"):
        props[a]["load_kg"] = 1e-3
    ctx, legs = Context(mo), dynamics_gate.inverse(Context(dataclasses.replace(mo, props=props)))
    r, k = dynamics_gate.inverse(ctx), ctx.model.dadr["hip_add.L"]
    for i in range(0, mo.n, 10):                                               # the load's own share, without the leg's inertia
        machine = r["machines"][i]["arm_l"]["need_N"] * ctx.model.props["arm_l"].data["arm_m"]
        assert 0.99 < abs((r["tau"][i, k] - legs["tau"][i, k]) / machine) < 1.03, i


def test_a_pelvis_sunk_in_its_backrest_fails():
    mo = compiled(OPEN).motion
    assert not failing(mo, collision)
    p, q = (x.copy() for x in mo.prop_poses["seat"])
    p[:, 1] -= 0.04
    c = collision.run(Context(dataclasses.replace(mo, prop_poses={**mo.prop_poses, "seat": (p, q)})))["checks"]["prop.seat"]
    assert c["status"] == "FAIL" and c["detail"]["worst_pair"].startswith("prop.seat.back|pelvis")


def test_a_back_that_moves_the_load_is_warned_about():
    mo = compiled(ROW).motion
    checks = geometry.run(Context(mo))["checks"]
    assert all(checks[f"steady.{m}"]["status"] == "PASS" for m in ("lumbar_flex", "thoracic_flex", "trunk_incl"))
    swing = {**mo.joints, "lumbar_flex": mo.joints["lumbar_flex"] + 12.0 * np.sin(np.linspace(0.0, np.pi, mo.n))}
    checks = geometry.run(Context(dataclasses.replace(mo, joints=swing)))["checks"]
    assert checks["steady.lumbar_flex"]["status"] == "WARN" and checks["steady.trunk_incl"]["status"] == "WARN"


@pytest.mark.parametrize("name", ["hip_flex.R", "hip_flex"])
def test_a_hip_named_only_after_the_first_pose_is_read_on_its_side(name):
    """A one-leg press names the hip of one leg, and some poses not at all: the check broke on it."""
    mo = compiled(ROW).motion
    first, later = mo.phases[0].keypose, next(p.keypose for p in mo.phases if p.keypose != mo.phases[0].keypose)
    targets = {k: {m: t for m, t in v.items() if m.split(".")[0] != "hip_flex"} for k, v in mo.targets.items()}
    targets[later][name] = {"v": float(Context(mo).joint_deg("hip_flex.R")[0]), "w": 0.5}
    assert name not in targets[first]
    checks = geometry.run(Context(dataclasses.replace(mo, targets=targets)))["checks"]
    assert checks["steady.trunk_incl"]["status"] == "PASS"


def test_a_hand_cannot_hold_the_seat_harder_than_a_hang():
    mo = compiled(LEG).motion
    assert dynamics_gate.run(Context(mo))["checks"]["machine.hands"]["status"] == "PASS"
    props = copy.deepcopy(mo.props)
    props["arm"]["load_kg"] *= 3.0
    assert "machine.hands" in failing(dataclasses.replace(mo, props=props), dynamics_gate)


def test_a_hand_enters_its_handle_and_no_beam():
    data = Context(compiled(ROW).motion).model.props["arm"].data
    assert machines_gate.part_limit("lever", "handle.L", data, "hand.L", True) == np.inf
    assert all(machines_gate.part_limit("lever", p, data, "hand.L", True) == 0.0 for p in data["structural"])
    assert collision.contact_allowance(Context(compiled(ROW).motion).model, "lever",
                                       [c for c in compiled(ROW).motion.contacts if c.prop == "arm"], "hand.L") <= 0.035


def test_an_arm_off_its_axis_fails_the_track():
    mo = compiled(LEG).motion
    assert not failing(mo)
    assert "track.arm" in failing(moved(mo, "arm", (0.0, 0.01, 0.0)))


def test_an_arm_that_leaves_the_shins_fails_the_roller_and_gives_no_force():
    mo = moved(compiled(LEG).motion, "arm", turn=-0.15)
    bad = failing(mo) | failing(moved(compiled(LEG).motion, "arm", turn=0.15))
    assert {"roller.shin.L@prop.arm.roller", "roller.shin.R@prop.arm.roller"} <= bad and "track.arm" not in bad
    away = [m for m in (mo, moved(compiled(LEG).motion, "arm", turn=0.15)) if not physics.pushes(Context(m), "arm", 0)]
    assert away and all("machine.arm.force" in failing(m, dynamics_gate) for m in away)


def test_an_axis_far_from_the_joint_fails():
    mo = compiled(LEG).motion
    props = copy.deepcopy(mo.props)
    props["arm"]["axis_z_m"] += 0.06
    far = dataclasses.replace(mo, props=props, prop_poses=moved(mo, "arm", (0, 0, 0.06)).prop_poses)
    bad = failing(far)
    assert "joint_axis.arm" in bad and "track.arm" not in bad


def test_feet_off_the_platform_fail_the_pad():
    mo = compiled(PRESS).motion
    assert not failing(mo)
    rail = Context(mo).model.props["sled"].data["rail"]
    bad = failing(moved(mo, "sled", 0.03 * rail))
    assert "pad.sole.L@prop.sled.platform" in bad and "track.sled" not in bad


def test_a_platform_through_the_feet_fails_collision():
    mo = compiled(PRESS).motion
    rail = Context(mo).model.props["sled"].data["rail"]
    assert "prop.sled" in failing(moved(mo, "sled", -0.06 * rail), collision)


def test_a_body_on_a_machine_is_held_still_or_fails():
    """A straight-legged knee extension tips the lifter forward off the seat: the side handles keep them on
    it, and without the handles nothing does."""
    mo = compiled(LEG).motion
    assert balance.run(Context(mo))["checks"]["still"]["status"] == "PASS"
    loose = dataclasses.replace(mo, contacts=[c for c in mo.contacts if not c.site.startswith("palm_center.")])
    assert balance.run(Context(loose))["checks"]["still"]["status"] == "FAIL"


def test_the_part_moves_with_the_limb_and_the_lifter_does_not():
    ctx = Context(compiled(LEG).motion)
    u = np.degrees(np.ptp(physics.coordinates(ctx, "arm")))
    knee = np.ptp(compiled(LEG).motion.joints["knee_flex.L"])
    assert knee > 85.0 and abs(u - knee) < 5.0
    assert np.ptp(ctx.site("upper_back"), axis=0).max() < 0.01 and np.ptp(ctx.site("ischia"), axis=0).max() < 0.01


@pytest.mark.parametrize("slug, rails", [(PRESS, 2), (LEG, 1)])
def test_the_scene_carries_the_parts_and_the_rails(slug, rails):
    mo = compiled(slug).motion
    sc = scene.export_scene(mo)
    jsonschema.validate(sc, json.loads((paths.SCHEMA_DIR / "titere.scene-1.schema.json").read_text()))
    lines = [e for e in sc.get("lines", []) if e["kind"] == "rail"]
    assert len(lines) == rails
    part = "sled" if slug == PRESS else "arm"
    named = {g["part"] for g in sc["geoms"] if g["segment"] == f"prop.{part}"}
    assert named == ({"platform"} if slug == PRESS else {"roller", "beam.a", "beam.b", "stub.a", "stub.b"})
    axle = [e for e in lines if e["name"] == "axle"]
    assert len(axle) == (0 if slug == PRESS else 1)
    for e in axle:                                                             # from beam to beam, along the axis
        a, b = np.array(e["points"][0])
        assert np.allclose(a[1:], b[1:]) and abs(a[0] - b[0]) > 0.3 and np.allclose(a[1:], [mo.props["arm"][f"axis_{k}_m"] for k in "yz"], atol=1e-4)


def test_the_same_spec_gives_the_same_curves():
    a, b = compiled(SQUAT).motion, compile_mod.compile_target(SQUAT, "male").motion
    assert all(np.array_equal(a.joints[k], b.joints[k]) for k in a.joints)


# ------------------------------------------------------------------ a body hung over a carriage, handles that turn


def assisted_pull_up(rail=None):
    """Hung from a bar with the knees on a pad that a stack pushes up."""
    res = spec("example_machine_chest_press")
    doc = res.doc
    w = lambda x, weight, **more: {"v": x, "w": weight, **more}
    still = {"scap_elev": w(0, 0.5), "knee_flex": w(85, 0.5), "hip_flex": w(4, 0.5), "ankle_dorsi": w(-26, 0.5), "shoulder_plane": w(30, 0.4),
             "lumbar_flex": w(0, 0.5, min=-6, max=6), "thoracic_flex": w(0, 0.5, min=-8, max=6), "cervical_flex": w(0, 0.3, min=-10, max=10)}
    doc["params"] = {"rep_duration": v(4.5, "s"), "posture": "machine_standing",
                     "grip": {"type": "pronated", "half_width": v(1.8, "shoulder_half")}}
    doc["props"] = {"rig": {"kind": "fixed_bar", "height": v(2.35, "m")},
                    "sled": {"kind": "carriage", "rail": {"tilt": v(90, "deg"), **(rail or {})}, "load": v(35, "kg"), "drives": "up",
                             "pads": {"knees": {"to_rail": v(-90, "deg"), "width": v(0.45, "m"), "length": v(0.3, "m")}}}}
    doc["contacts"] = [{"site": ["palm_center.L", "palm_center.R"], "on": "prop.rig.bar", "lock": "full", "phase": "all"},
                       {"site": ["knee.L", "knee.R"], "on": "prop.sled.knees", "lock": "full", "phase": "all"}]
    doc["keyposes"] = {"in": {"targets": {**still, "scap_elev": w(14, 0.5), "elbow_flex": {"v": 6}, "shoulder_abd": {"min": 148}}},
                       "out": {"targets": {**still, "scap_retract": w(12, 0.6), "elbow_flex": w(112, 0.6), "forearm_incl": w(10, 0.5),
                                           "trunk_incl": w(-4, 0.8, min=-14, max=6), "shoulder_abd": w(56, 0.5, min=30, max=80)}}}
    return res


def test_a_body_part_held_by_a_carriage_does_not_hang_from_its_hands_alone():
    """The pad under the knees carries 35 kg of it: its centre of mass is where hands and pad hold it, not under the bar."""
    res = compile_mod.compile_resolved(assisted_pull_up(), "male")
    checks = res.qa["gates"]["balance"]["checks"]
    assert res.qa["qa_green"], [it["target"] for it in res.infeasible["items"]][:6]
    assert "com_hang" not in checks and checks["still"]["status"] == "PASS"
    # and the pad does carry it: without its stack the same frames are not held
    mo = copy.deepcopy(res.motion)
    mo.props["sled"]["load_kg"] = 1.0
    assert balance.run(Context(mo))["checks"]["still"]["status"] == "FAIL" or \
        dynamics_gate.run(Context(mo))["checks"]["machine.hands"]["status"] == "FAIL"


def test_a_hung_body_goes_onto_the_pad_where_the_spec_puts_it():
    """A rail 10 cm ahead of where the knees hang: the pad stayed there and the knees beside it."""
    solver = Solver(pm.build(assisted_pull_up({"height": v(0.701, "m"), "forward": v(0.167, "m")}), "male"))
    from titere_motion.solver import run
    Q = run.solve_keyposes(solver)
    mc = solver.machines["sled"]
    assert mc.pads["prop.sled.knees"][1] == pytest.approx(-0.167) and mc.pads["prop.sled.knees"][2] == pytest.approx(0.701)
    b = solver.kin.batch(Q["in"], perturb=False)
    for s in "LR":
        knee = b.site_xpos[0, solver.model.sites[f"knee.{s}"]]
        assert abs(knee[2] - 0.701) < 0.005 and abs(knee[1] + 0.167) < 0.155


@pytest.mark.parametrize("profile", PROFILES)
def test_an_upright_handle_stays_in_the_hand_through_a_press(profile):
    """The handle turns with its arm. Each frame began halfway between the two keyposes' joints, far from it, and the
    hand ended 13 cm off; now a frame that ends off the machine is found again from the one before."""
    res = spec("example_machine_chest_press")
    res.doc["params"]["grip"]["type"] = "neutral"
    res.doc["props"]["arm"]["handle"] = "upright"
    got = compile_mod.compile_resolved(res, profile)
    for s in "LR":
        c = got.qa["gates"]["contact"]["checks"][f"grip.palm_center.{s}@prop.arm.handle"]
        assert c["status"] == "PASS" and c["worst"] < 0.005
    assert got.qa["qa_green"], [it["target"] for it in got.infeasible["items"]][:6]
