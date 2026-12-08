"""Sitting on an adjustable bench with its backrest raised (posture seated): the prop's two pads
(seat and backrest, finite rectangles, the backrest tilted), the sitting-bones contact, the
seated seed, oriented pads in the gates and the solver, a thigh allowed into the seat only up to
its allow-list depth, and the public seated dumbbell press compiled qa_green for both profiles
with its form checked on the frames (back on the pad, forearms vertical under the dumbbells at
the start, dumbbells over the shoulders at the top, never touching each other or the head), the
two dumbbells kept apart solid to solid (designed to fail when driven together) and what the
allow-list waived reported by the collision gate."""

import copy
import json
from functools import lru_cache

import mujoco
import numpy as np
import pytest

from titere_motion import compile as compile_mod
from titere_motion import paths, resolve
from titere_motion.gates import Context
from titere_motion.gates import collision as collision_gate
from titere_motion.model import build_model, pads
from titere_motion.motion.format import CompiledMotion
from titere_motion.report import evaluate
from titere_motion.solver import geometry
from titere_motion.solver import problem as pm
from titere_motion.solver import run
from titere_motion.solver.solve import Solver

from conftest import EXAMPLES

PROFILES = ("male", "female")
SLUG = "example_seated_dumbbell_press"


@lru_cache(maxsize=None)
def compiled(profile):
    return compile_mod.compile_target(SLUG, profile)


def spec():
    return json.loads((EXAMPLES / "specs" / f"{SLUG}.json").read_text())


def problem_of(tmp_path, doc, profile="male"):
    path = tmp_path / "specs" / f"{doc['slug']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc))
    roots = paths.discover(None, env={})
    return pm.build(resolve.resolve_file(path, roots), profile)


# ------------------------------------------------------------------ the prop


def test_the_adjustable_bench_is_a_seat_and_a_tilted_backrest():
    m = build_model("male", {"bench": {"kind": "adjustable_bench", "back_angle_deg": 85.0}})
    p = m.props["bench"]
    assert p.kind == "adjustable_bench" and not p.movable and set(p.data["pads"]) == {"seat", "back"}
    seat, back = p.data["pads"]["seat"], p.data["pads"]["back"]
    assert (seat["width_m"], seat["length_m"]) == (0.30, 0.30) and p.data["pad_height_m"] == 0.45
    a = np.radians(85.0)
    o, R = pads.frame(back, np.zeros(3), np.eye(3))
    assert np.allclose(R[:, 2], [0.0, -np.sin(a), np.cos(a)])             # the backrest faces forward
    lower = o - 0.5 * back["length_m"] * R[:, 1]
    assert np.allclose(lower, [0.0, 0.15, 0.0])                              # from the seat's rear edge
    # MuJoCo's box is the pad: its frame, and its front face through the pad's surface
    d = m.forward(m.rest_qpos(), {"bench": (np.array([0.0, 0.0, 0.45]), np.array([1.0, 0.0, 0.0, 0.0]))})
    g = p.geoms["back"]
    assert np.allclose(d.geom_xmat[g].reshape(3, 3), R, atol=1e-9)
    assert np.allclose(d.geom_xpos[g], o + [0.0, 0.0, 0.45] - 0.03 * R[:, 2], atol=1e-9)


def test_a_spec_sets_the_bench_and_a_wrong_angle_is_refused():
    m = build_model("female", {"b": {"kind": "adjustable_bench", "seat_height_m": 0.42, "back_angle_deg": 90.0}})
    o, R = pads.frame(m.props["b"].data["pads"]["back"], np.zeros(3), np.eye(3))
    assert m.props["b"].data["pad_height_m"] == 0.42 and np.allclose(R[:, 2], [0.0, -1.0, 0.0])
    with pytest.raises(ValueError, match="back_angle"):
        build_model("female", {"b": {"kind": "adjustable_bench", "back_angle_deg": 95.0}})


def test_a_flat_bench_pad_is_its_prop_frame_bit_for_bit():
    m = build_model("male", {"bench": {"kind": "bench"}})
    pad = m.props["bench"].data["pads"]["pad"]
    pos, R = np.array([0.1, -0.2, 0.43]), np.eye(3)
    o, Rw = pads.frame(pad, pos, R)
    assert pads.is_identity(pad) and np.array_equal(o, pos) and np.array_equal(Rw, R)


def test_the_dumbbell_dimensions_of_a_spec_shape_the_model_and_unknown_fields_are_refused(tmp_path):
    m = build_model("male", {"d": {"kind": "dumbbell", "mass_kg": 9.0, "head_radius_m": 0.062,
                                   "head_width_m": 0.05}})
    geoms = {part: (where, size) for part, _, where, size in m.props["d"].data["geoms"]}
    assert geoms["head.a"][1] == 0.062 and np.isclose(geoms["head.a"][0][1][0] - geoms["head.a"][0][0][0], 0.05)
    doc = spec()
    doc["props"]["db_l"]["grip_texture"] = {"v": 1, "unit": "m"}
    with pytest.raises(pm.ProblemError, match="grip_texture"):
        problem_of(tmp_path, doc)


def test_a_contact_on_a_pad_the_bench_does_not_have_is_refused(tmp_path):
    doc = spec()
    doc["contacts"] = [{"site": "ischia", "on": "prop.bench.armrest", "lock": "full", "phase": "all"},
                       {"site": ["sole.L", "sole.R"], "on": "floor", "lock": "full", "phase": "all"},
                       {"site": "palm_center.L", "on": "prop.db_l.handle", "lock": "full", "phase": "all"},
                       {"site": "palm_center.R", "on": "prop.db_r.handle", "lock": "full", "phase": "all"}]
    with pytest.raises(pm.ProblemError, match="armrest"):
        problem_of(tmp_path, doc)


# ------------------------------------------------------------------ solver pieces


def test_the_seated_seed_sits_on_the_seat_with_the_back_on_the_backrest():
    from solved import problem
    for profile in PROFILES:
        p = problem(SLUG, profile)
        s = Solver(p)
        q = run.seed(s)
        b = s.kin.batch(q, perturb=False)
        for c in s.supports:
            pts = np.stack([b.points(bd, x)[0] for bd, x in s.model.patch(c.site)])
            assert np.abs(s.support_heights(c, pts)).max() < 1e-4, c.key
            if c.prop:
                assert s.pad_excess(c, pts[None]).max() < 0.0, c.key
        meas = s.measures(b)
        assert abs(meas["knee_flex.L"][0] - 90.0) < 0.5
        assert abs(meas["pelvis_tilt"][0]) < 1.0 and -5.0 <= meas["lumbar_flex"][0] <= 0.0
        assert meas["forearm_incl.L"][0] <= 10.5                         # forearms vertical under the dumbbells


def test_the_depth_into_a_tilted_pad_is_what_the_collision_gate_measures():
    from solved import problem
    p = problem(SLUG, "male")
    s = Solver(p)
    box = next(bx for bx in s.pad_boxes if bx[1] == "back")
    m = p.model.mj
    g_pad = p.model.props["bench"].geoms["back"]
    rng = np.random.default_rng(1)
    k = next(k for k, (_, seg) in enumerate(s.geoms) if seg == "humerus.L")
    o, R = box[3], box[4]
    checked = 0
    for _ in range(500):
        q = s.model.rest_qpos()
        # an upper arm at random places and tilts around the backrest's front face
        spot = o + R @ np.array([rng.uniform(-0.15, 0.15), rng.uniform(-0.3, 0.3), rng.uniform(-0.02, 0.05)])
        q[0:3] = spot - np.array([0.179, 0.0, 1.30 - 0.957])
        q[3:7] = [np.cos(rng.uniform(0, np.pi)), *rng.normal(size=3)]
        q[3:7] /= np.linalg.norm(q[3:7])
        b = s.kin.batch(q, perturb=False)
        P1, P2 = geometry.capsule_ends(b.geom_xpos[:, s.geom_ids], b.geom_xmat[:, s.geom_ids], s.geom_half)
        depth = float(s.pad_depths(P1, P2, box)[0, k])
        d = p.model.forward(q, prop_poses={"bench": p.static_poses["bench"]})
        dist = mujoco.mj_geomDistance(m, d, g_pad, s.geoms[k][0], 0.05, np.zeros(6))
        if -0.02 < dist < 0.04:
            assert depth == pytest.approx(-dist, abs=1e-3), (depth, dist)
            checked += 1
    assert checked >= 10


def test_a_thigh_may_rest_in_the_seat_only_to_its_allow_list_depth():
    """The allow-list lets a thigh into the seat while the sitting bones are on it, up to its
    max_overlap_m (3 cm); the body sunk 3 cm keeps the thighs within it, sunk 6 cm does not."""
    mo = compiled("male").motion
    ctx = Context(mo)
    assert collision_gate.prop_allowance(ctx, "adjustable_bench", "bench", "femur.L", 0) == 0.03
    assert collision_gate.prop_allowance(ctx, "adjustable_bench", "bench", "pelvis", 0) == np.inf
    assert collision_gate.prop_allowance(ctx, "adjustable_bench", "bench", "head", 0) is None

    def sunk(dz):
        doc = copy.deepcopy(mo.to_dict())
        doc["root"]["pos"] = [[x, y, z - dz] for x, y, z in doc["root"]["pos"]]
        return CompiledMotion.from_dict(doc)

    ok = evaluate(sunk(0.03))["gates"]["collision"]["checks"]["prop.bench"]
    deep = evaluate(sunk(0.06))["gates"]["collision"]["checks"]["prop.bench"]
    assert ok["status"] == "PASS"
    assert deep["status"] == "FAIL" and "femur" in deep["detail"]["worst_pair"]


# ------------------------------------------------------------------ the public example


@pytest.mark.parametrize("profile", PROFILES)
def test_seated_dumbbell_press_compiles_qa_green_with_correct_form(profile):
    res = compiled(profile)
    assert res.exit_code == 0 and res.qa["qa_green"], [it["target"] for it in res.infeasible["items"]][:6]
    gates = res.qa["gates"]
    for gate in ("contact", "geometry", "balance"):
        assert gates[gate]["status"] == "PASS", gate
    for name, c in gates["collision"]["checks"].items():
        assert c["status"] == "PASS" or name == "allowance", name
    # the female's thighs rest in the 0.45 m seat (higher than her knee) with no contact force of
    # their own: within the allow-list's 3 cm, and reported (WARN), never hidden
    allowance = gates["collision"]["checks"]["allowance"]
    thighs = {k: v for k, v in allowance["detail"]["pairs"].items() if "femur" in k}
    if profile == "male":
        assert allowance["status"] == "PASS" and not thighs
    else:
        assert allowance["status"] == "WARN" and set(thighs) == {"prop.bench|femur.L", "prop.bench|femur.R"}
        assert all(0.01 < v["worst_m"] <= v["allowed_m"] == 0.03 for v in thighs.values())
    checks = gates["contact"]["checks"]
    for key in ("support.ischia@prop.bench.seat", "support.upper_back@prop.bench.back",
                "support.sole.L@floor", "support.sole.R@floor"):
        assert checks[key]["status"] == "PASS" and checks[key]["detail"]["drift_max_m"] <= 0.005, key
    assert gates["balance"]["checks"]["dumbbell_path.db_l"]["status"] == "PASS"
    mo = res.motion
    ctx = Context(mo)
    meas = ctx.measures()
    H = ctx.model.profile.stature_m
    # the back stays on the pad: trunk and spine still on every frame
    for m in ("lumbar_flex", "trunk_incl", "pelvis_tilt"):
        assert np.ptp(meas[m]) < 0.5, m
    assert np.all(np.abs(meas["cervical_flex"]) < 5.0)                     # head near neutral
    kf = mo.keypose_frames()
    rack, lock = kf["rack"][0], kf["lockout"][0]
    sh_half = abs(float(ctx.model.anth.landmarks["sjc"][0]))
    for side, name, sg in (("L", "db_l", 1.0), ("R", "db_r", -1.0)):
        db = mo.prop_poses[name][0]
        sh = ctx.body_pos(f"humerus.{side}")
        # start: beside the head at about shoulder height, the forearm within 12 deg of vertical
        assert meas[f"forearm_incl.{side}"][rack] <= 12.0
        assert 0.10 * H < db[rack, 2] - sh[rack, 2] < 0.17 * H
        assert sg * (db[rack, 0] - sh[rack, 0]) > 0.05                       # outside the shoulder
        assert 75.0 <= meas[f"elbow_flex.{side}"][rack] <= 110.0
        # top: over the shoulder, elbows nearly straight
        assert abs(sg * db[lock, 0] - sh_half) < 0.01 and abs(db[lock, 1] - sh[lock, 1]) < 0.01
        assert meas[f"elbow_flex.{side}"][lock] <= 12.0
        assert db[lock, 2] - sh[lock, 2] > 0.3 * H
    # the dumbbells never touch each other (their inner ends apart on every frame)
    half = max(abs(w[1][0]) for part, _, w, _ in ctx.model.props["db_l"].data["geoms"] if part.startswith("head"))
    gap = (mo.prop_poses["db_l"][0][:, 0] - mo.prop_poses["db_r"][0][:, 0]) - 2.0 * half
    assert gap.min() > 0.05
    assert 80.0 < meas["knee_flex.L"][0] < 100.0


@pytest.mark.parametrize("profile", PROFILES)
def test_seated_dumbbell_press_is_smooth(profile):
    mo = compiled(profile).motion

    def peak(pos):
        return float((np.linalg.norm(np.diff(np.asarray(pos), 2, axis=0), axis=1) * mo.fps ** 2).max())

    assert peak(mo.root_pos) < 0.5                                         # seated: the pelvis stays put
    for name in ("db_l", "db_r"):
        assert peak(mo.prop_poses[name][0]) < 5.0, name


# ------------------------------------------------------------------ the press path


def test_a_press_path_takes_its_fields_in_their_units_and_lists_the_rest(tmp_path):
    doc = spec()
    doc["slug"] = "path_fields"
    doc["params"]["path"] = {"lockout_half_width": {"v": 0.85, "unit": "shoulder_half"},
                             "lockout_forward": {"v": 0.01, "unit": "H"},
                             "rack_forward": {"v": 0.05, "unit": "m"},
                             "lateral_exponent": {"v": 1.5, "unit": "ratio"},
                             "wobble": {"v": 1.0, "unit": "ratio"}}
    p = problem_of(tmp_path, doc)
    sh_half = abs(float(p.model.anth.landmarks["sjc"][0]))
    H = p.model.profile.stature_m
    dp = p.dumbbell_path
    assert dp["sides"] == {"L": "db_l", "R": "db_r"} and (dp["rack"], dp["lockout"]) == ("rack", "lockout")
    assert dp["lockout_half_width_m"] == pytest.approx(0.85 * sh_half)
    assert dp["lockout_forward_m"] == pytest.approx(0.01 * H) and dp["rack_forward_m"] == 0.05
    assert dp["lateral_exponent"] == 1.5
    assert "path.wobble" in p.unused_params and "path" not in p.unused_params
    doc["params"]["path"]["horizontal_exponent"] = {"v": 1.0, "unit": "ratio"}
    with pytest.raises(pm.ProblemError, match="declare one"):
        problem_of(tmp_path, doc)


def test_the_balance_gate_fails_a_dumbbell_off_its_press_path():
    res = compiled("male")
    mo = res.motion
    assert mo.dumbbell_path["lockout_half_width_m"] > 0
    doc = copy.deepcopy(mo.to_dict())
    kf = mo.keypose_frames()
    mid = (kf["rack"][-1] + kf["lockout"][0]) // 2
    doc["prop_poses"]["db_l"]["pos"][mid][1] -= 0.10                         # 10 cm forward mid-press
    bad = evaluate(CompiledMotion.from_dict(doc))["gates"]["balance"]["checks"]["dumbbell_path.db_l"]
    assert bad["status"] == "FAIL" and bad["worst_frame"] == mid
    good = res.qa["gates"]["balance"]["checks"]["dumbbell_path.db_l"]
    assert good["status"] == "PASS"


def test_a_dumbbell_head_is_measured_as_its_cylinder_against_the_gripping_forearm():
    """Against the gripping side's forearm the solver's distance from a held dumbbell head is the
    solid cylinder's (what the collision gate measures with MuJoCo), not the capsule on its axis,
    which reaches the head's radius beyond each flat face onto that forearm; against every other
    proxy it stays the containing capsule's (never more than the cylinder's)."""
    from solved import problem
    p = problem(SLUG, "male")
    s = Solver(p)
    q = run.seed(s)
    s.set_active(frozenset(c.key for c in p.contacts))
    b = s.kin.batch(q, perturb=False)
    P1, P2 = geometry.capsule_ends(b.geom_xpos[:, s.geom_ids], b.geom_xmat[:, s.geom_ids], s.geom_half)
    parts = s.held_parts(b)
    dist = s.held_distances(parts, P1, P2)[0]
    poses = {n: (pos[0], np.array([1.0, 0.0, 0.0, 0.0])) for n, pos in s.prop_centres(b).items()}
    m = p.model.mj
    d = p.model.forward(q, prop_poses={**poses, "bench": p.static_poses["bench"]})
    for side in ("L", "R"):
        # the prop frame: its x along the grip axis (the model's dumbbells lie along their x)
        g = b.site_xmat[0, p.model.sites[f"grip_axis.{side}"]].reshape(3, 3)
        R = np.column_stack([g[:, 2], np.cross(g[:, 2], [0, 0, 1.0]) / np.linalg.norm(np.cross(g[:, 2], [0, 0, 1.0])),
                             np.zeros(3)])
        R[:, 2] = np.cross(R[:, 0], R[:, 1])
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, R.flatten())
        name = "db_l" if side == "L" else "db_r"
        d.mocap_quat[p.model.props[name].mocap] = quat
    mujoco.mj_kinematics(m, d)
    checked = 0
    for k, part in enumerate(parts):
        if part[6] != "cylinder":
            continue
        gid = m.geom(part[0]).id
        for j, (gb, seg) in enumerate(s.geoms):
            ref = mujoco.mj_geomDistance(m, d, gid, gb, 0.1, np.zeros(6))
            if ref >= 0.08:
                continue
            if seg in (f"ulna.{part[5]}", f"radius.{part[5]}"):
                assert dist[k, j] == pytest.approx(ref, abs=1.5e-3), (part[0], seg)
                checked += 1
            else:
                assert dist[k, j] <= ref + 1e-6, (part[0], seg)
    assert checked >= 4
    forearm = next(j for j, (_, seg) in enumerate(s.geoms) if seg == "ulna.L")
    head = next(k for k, pt in enumerate(parts) if pt[0] == "prop.db_l.head.b")
    assert dist[head, forearm] > 0.02                                    # clear of the forearm


# ------------------------------------------------------------------ props against each other


def _two_dumbbells(profile="male"):
    props = {n: {"kind": "dumbbell", "mass_kg": 10.0, "head_radius_m": 0.064, "head_width_m": 0.058}
             for n in ("db_a", "db_b")}
    return build_model(profile, props)


def _quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
    return q


def _rot(axis, deg):
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, np.asarray(axis, float) / np.linalg.norm(axis), np.radians(deg))
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def test_the_solver_measures_two_dumbbells_solid_to_solid_as_mujoco_does():
    """geometry.part_distance between the parts of two dumbbells (heads as the cylinders they are,
    handles as capsules) against mj_geomDistance: face to face, offset, tilted, side by side,
    clear and overlapping: within a millimetre and a half when clear or less than 5 mm inside
    (where the solver's row binds), an overlap no deeper than MuJoCo's penetration depth beyond."""
    m = _two_dumbbells()
    mj = m.mj
    geoms = {n: m.props[n].data["geoms"] for n in ("db_a", "db_b")}
    cases = [(np.array([0.30, 0.0, 1.5]), np.eye(3)),                         # face to face, 4.4 cm apart
             (np.array([0.24, 0.0, 1.5]), np.eye(3)),                         # face to face, 1.6 cm inside
             (np.array([0.25, 0.05, 1.53]), np.eye(3)),                       # offset
             (np.array([0.27, 0.02, 1.5]), _rot([0, 0, 1], 30.0)),            # turned 30 deg
             (np.array([0.22, 0.03, 1.48]), _rot([1, 1, 0], 50.0)),           # tilted, inside
             (np.array([0.13, 0.0, 1.5]), _rot([0, 0, 1], 90.0)),             # side by side, touching
             (np.array([0.10, 0.0, 1.5]), _rot([0, 0, 1], 90.0))]             # side by side, inside
    checked = 0
    for pos_b, R_b in cases:
        poses = {"db_a": (np.array([0.0, 0.0, 1.5]), np.array([1.0, 0.0, 0.0, 0.0])), "db_b": (pos_b, _quat(R_b))}
        d = m.forward(m.rest_qpos(), poses)
        mujoco.mj_kinematics(mj, d)
        frames = {"db_a": (poses["db_a"][0], np.eye(3)), "db_b": (pos_b, R_b)}
        for pa, ka, ga, ra in geoms["db_a"]:
            for pb, kb, gb, rb in geoms["db_b"]:
                (oa, Ra), (ob, Rb) = frames["db_a"], frames["db_b"]
                A = (oa + Ra @ np.array(ga[0], float))[None], (oa + Ra @ np.array(ga[1], float))[None], ra, ka
                B = (ob + Rb @ np.array(gb[0], float))[None], (ob + Rb @ np.array(gb[1], float))[None], rb, kb
                ref = mujoco.mj_geomDistance(mj, d, m.props["db_a"].geoms[pa], m.props["db_b"].geoms[pb], 0.2,
                                             np.zeros(6))
                if ref >= 0.2:
                    continue
                got = float(geometry.part_distance(A, B)[0])
                if ref > -0.005:
                    # clear or barely touching: where the solver's row binds
                    assert got == pytest.approx(ref, abs=1.5e-3), (pa, pb, pos_b.tolist(), ref, got)
                    checked += 1
                else:
                    # deeper: an overlap still, no deeper than MuJoCo's penetration depth
                    assert ref - 1e-6 <= got < 0.0, (pa, pb, pos_b.tolist(), ref, got)
    assert checked >= 20


def test_the_collision_gate_fails_two_dumbbells_through_each_other():
    """prop_pair: any overlap of one held dumbbell with the other fails, solid to solid; the
    compiled press keeps them apart on every frame (the form: they converge without touching)."""
    res = compiled("male")
    mo = res.motion
    good = res.qa["gates"]["collision"]["checks"]["prop_pair"]
    assert good["status"] == "PASS" and good["worst"] == 0.0
    ctx = Context(mo)
    m = ctx.model.mj
    gap = min(mujoco.mj_geomDistance(m, ctx.data(i), a, b, 0.5, np.zeros(6))
              for i in range(mo.n) for a in ctx.model.props["db_l"].geoms.values()
              for b in ctx.model.props["db_r"].geoms.values())
    assert gap > 0.0
    assert good["detail"]["min_clearance_m"] == pytest.approx(min(gap, 0.05), abs=1e-6)   # capped at the cutoff
    lock = mo.keypose_frames()["lockout"]
    doc = copy.deepcopy(mo.to_dict())
    for i in lock:
        doc["prop_poses"]["db_r"]["pos"][i][0] += gap + 0.01 if doc["prop_poses"]["db_r"]["pos"][i][0] < 0 else 0.0
    bad = evaluate(CompiledMotion.from_dict(doc))["gates"]["collision"]["checks"]["prop_pair"]
    assert bad["status"] == "FAIL" and bad["fail_frames"] == [[lock[0], lock[-1]]]
    assert "db_l" in bad["detail"]["worst_pair"] and "db_r" in bad["detail"]["worst_pair"]
    assert bad["worst"] > 0.005


@pytest.mark.parametrize("profile", PROFILES)
def test_dumbbells_driven_into_each_other_stop_apart_and_report_the_path(profile):
    """Designed to fail: a lockout 0.1 shoulder half-widths from the midline with 9 cm heads. P0
    keeps the dumbbells apart (never touching); the lockout path (P3) is INFEASIBLE."""
    from conftest import EXAMPLES as EX
    res = compile_mod.compile_target(str(EX / "infeasible" / "specs" / "fail_dumbbells_through_each_other.json"),
                                     profile)
    assert res.exit_code == compile_mod.EXIT_INFEASIBLE
    targets = {it["target"] for it in res.infeasible["items"] if it["blocking"]}
    assert {"prop.db_l.path", "prop.db_r.path"} <= targets
    assert not [t for t in targets if t.startswith("collision:")]
    assert res.qa["gates"]["collision"]["checks"]["prop_pair"]["status"] == "PASS"
    ctx = Context(res.motion)
    m = ctx.model.mj
    gap = min(mujoco.mj_geomDistance(m, ctx.data(i), a, b, 0.5, np.zeros(6))
              for i in range(res.motion.n) for a in ctx.model.props["db_l"].geoms.values()
              for b in ctx.model.props["db_r"].geoms.values())
    assert gap > 0.0


def test_the_collision_gate_reports_what_the_allow_list_waived():
    """allowance: every depth the allow-list waived beyond the plain 1 cm, per surface and segment,
    against the entry's max_overlap_m; WARN when the segment has no contact force of its own there
    (the thighs in the seat while only the sitting bones are on it)."""
    mo = compiled("male").motion
    rep = evaluate(mo)["gates"]["collision"]["checks"]["allowance"]
    assert rep["status"] == "PASS" and not [k for k in rep["detail"]["pairs"] if "femur" in k]
    # the gripping hands are inside the handles (their own contact: no warning, but listed)
    assert rep["detail"]["pairs"]["prop.db_l|hand.L"]["no_contact_force_frames"] == []
    doc = copy.deepcopy(mo.to_dict())
    doc["root"]["pos"] = [[x, y, z - 0.025] for x, y, z in doc["root"]["pos"]]
    sunk = evaluate(CompiledMotion.from_dict(doc))["gates"]["collision"]["checks"]
    assert sunk["prop.bench"]["status"] == "PASS"                             # within the 3 cm allowed
    al = sunk["allowance"]
    assert al["status"] == "WARN" and al["warn_frames"] == [[0, mo.n - 1]]
    femur = al["detail"]["pairs"]["prop.bench|femur.L"]
    assert femur["allowed_m"] == 0.03 and 0.01 < femur["worst_m"] <= 0.03
    assert femur["used_of_allowed"] == pytest.approx(femur["worst_m"] / 0.03, abs=1e-4)
    assert femur["no_contact_force_frames"] == [[0, mo.n - 1]]
    assert al["worst"] >= femur["worst_m"]
