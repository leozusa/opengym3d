"""Solver capabilities of F1c-0, each proven on a generic public example compiled qa_green for both
profiles: a flat bench with a supine seed, the back and sacrum on its pad and the bar's J from
over the shoulders to the lower sternum; a barbell resting on the upper back and held in both
hands, placed on top of it whatever the grip and stance; a contact active only in some keyposes
with a supine floor seed; a standing barbell held at the shoulders; standing dumbbells; a barbell
pulled from the floor; smooth loaded transitions (the look-ahead passes and the centre-of-mass
path)."""

from functools import lru_cache

import numpy as np
import pytest

from titere_motion import compile as compile_mod
from titere_motion.gates import Context
from titere_motion.solver import run

PROFILES = ("male", "female")
EXAMPLES = ("example_bench_press", "example_back_squat", "example_glute_bridge", "example_overhead_press",
            "example_dumbbell_curl", "example_dumbbell_press", "example_lateral_raise", "example_bent_over_row",
            "example_deadlift")
G = 9.81


@lru_cache(maxsize=None)
def compiled(slug, profile):
    return compile_mod.compile_target(slug, profile)


def peak_acc(pos, fps):
    return float((np.linalg.norm(np.diff(np.asarray(pos), 2, axis=0), axis=1) * fps ** 2).max())


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("slug", EXAMPLES)
def test_capability_example_compiles_qa_green(slug, profile):
    res = compiled(slug, profile)
    assert res.exit_code == 0 and res.qa["qa_green"], [it["target"] for it in res.infeasible["items"]][:6]
    assert not [it for it in res.infeasible["items"] if it["blocking"]]
    for gate in ("contact", "geometry", "balance", "collision"):
        assert res.qa["gates"][gate]["status"] == "PASS", gate
    # loaded motions are smooth: the root and every prop accelerate at a few m/s^2 at most
    mo = res.motion
    assert peak_acc(mo.root_pos, mo.fps) < 3.0
    for name, (pos, _) in mo.prop_poses.items():
        assert peak_acc(pos, mo.fps) < 5.0, name


@pytest.mark.parametrize("profile", PROFILES)
def test_the_reference_loads_are_the_profiles(profile):
    """Per-profile loads reach the compiled motion and its dynamics."""
    want = {"male": (50.0, 55.0, 35.0, 8.0), "female": (30.0, 30.0, 22.0, 5.0)}[profile]
    got = (compiled("example_bench_press", profile).motion.props["bar"]["mass_kg"],
           compiled("example_back_squat", profile).motion.props["bar"]["mass_kg"],
           compiled("example_overhead_press", profile).motion.props["bar"]["mass_kg"],
           compiled("example_dumbbell_curl", profile).motion.props["db_l"]["mass_kg"])
    assert got == want


@pytest.mark.parametrize("profile", PROFILES)
def test_bench_press_lies_on_the_pad_with_the_feet_on_the_floor(profile):
    res = compiled("example_bench_press", profile)
    mo = res.motion
    pos, _ = mo.prop_poses["bench"]
    assert np.allclose(pos, [0.0, 0.0, 0.43])                    # the template's pad, centred on the origin
    checks = res.qa["gates"]["contact"]["checks"]
    for site in ("upper_back", "sacrum"):
        c = checks[f"support.{site}@prop.bench.pad"]
        assert c["status"] == "PASS" and c["detail"]["drift_max_m"] <= 0.005, site
    for side in ("L", "R"):
        assert checks[f"support.sole.{side}@floor"]["status"] == "PASS"
    sacrum = np.array(res.qa["solver"]["anchors"]["sacrum"])
    assert abs(sacrum[:, 1].mean() - (-0.61 + 0.10)) < 0.005   # 10 cm from the pad's foot end
    ctx = Context(mo)
    head, pelvis = ctx.body_pos("head"), ctx.body_pos("pelvis")
    assert np.all(head[:, 1] > pelvis[:, 1] + 0.3)                # lying, head toward +Y


@pytest.mark.parametrize("profile", PROFILES)
def test_bench_press_bar_follows_its_j_curve_from_over_the_shoulders_to_the_lower_sternum(profile):
    """bar_path j_curve (bottom: lower_sternum, top: over_shoulder) is kept, not ignored: at the
    bottom the bar rests on the chest at the level of the xiphoid (the lower sternum), at the top
    it is over the shoulder joints."""
    from titere_motion import measures
    res = compiled("example_bench_press", profile)
    assert "bar_path" not in res.qa["solver"]["unused_params"]
    mo = res.motion
    ctx = Context(mo)
    model, H = ctx.model, ctx.model.profile.stature_m
    bar = mo.prop_poses["bar"][0]
    r_bar = model.props["bar"].data["geoms"][0][3]
    body, a, b, r = measures.chest_points(model)
    for kp in ("bottom", "top"):
        hold = [p.frames for p in mo.phases if p.keypose == kp and p.name == "hold"][0]
        i = (hold[0] + hold[1]) // 2
        R = ctx.xmat[i, body].reshape(3, 3)
        local = R.T @ (bar[i] - ctx.xpos[i, body])
        if kp == "bottom":
            # on the chest proxy (within the contact band), level with the xiphoid
            u = np.clip((local - a) @ (b - a) / ((b - a) @ (b - a)), 0.0, 1.0)
            gap = float(np.linalg.norm(local - (a + u * (b - a)))) - r - r_bar
            assert -0.01 <= gap <= 0.015, gap
            assert abs(local[2]) <= 0.03 * H, local
        else:
            sh = 0.5 * (ctx.body_pos("humerus.L")[i] + ctx.body_pos("humerus.R")[i])
            assert abs(bar[i, 1] - sh[1]) <= 0.03 * H
    lo = [p.frames for p in mo.phases if p.keypose == "bottom" and p.name == "hold"][0][0]
    assert bar[0, 2] - bar[lo, 2] > 0.3                          # a full press, chest to straight arms


@pytest.mark.parametrize("profile", PROFILES)
def test_a_bar_on_the_upper_back_stays_in_place_and_the_back_carries_it(profile):
    res = compiled("example_back_squat", profile)
    c = res.qa["gates"]["contact"]["checks"]["prop_contact.upper_back@prop.bar.shaft"]
    assert c["status"] == "PASS" and c["detail"]["slip_max_m"] <= 0.005
    assert -0.01 <= c["worst"] <= 0.015
    mo = res.motion
    ctx = Context(mo)
    from titere_motion.gates import dynamics
    dynamics.run(ctx)
    mg = mo.props["bar"]["mass_kg"] * G
    for kp, share in (("top", 0.98), ("bottom", 0.9)):
        # the bar rests on top of the trapezius shelf: upright, the back carries it all; with the
        # trunk inclined at the bottom the hands take a small share through friction
        hold = [p for p in mo.phases if p.name == "hold" and p.keypose == kp][0]
        i = (hold.frames[0] + hold.frames[1]) // 2
        loads = ctx.dynamics["loads"][i]["bar"]
        f = loads["force_on_body"]
        assert -f["upper_back"][2] >= share * mg, kp
        total = f["upper_back"][2] + f["palm_center.L"][2] + f["palm_center.R"][2]
        assert total == pytest.approx(-mg, rel=1e-3) and loads["residual_force"] < 1e-6
    meas = ctx.measures()
    assert np.nanmax(meas["knee_flex.L"]) > 85.0                  # a squat, not a dip


@pytest.mark.parametrize("profile", PROFILES)
def test_the_bar_is_placed_on_top_of_the_back_with_room_to_spare_whatever_the_grip_and_stance(profile):
    """The solver keeps the back-loaded bar inside its on-top bound (contact normal within 30 deg of
    the thorax axis), not on it: the audit judges the bound with a 0.5 deg allowance and no length
    tolerance, and a bar left on the boundary (the template's grip with the shoulder blades pulled
    back) failed it by 25 to 35 micrometres. Checked on the keypose that places it, over grips and
    stances around the template's, with a weighted scapular retraction."""
    import copy
    from titere_motion import paths, resolve
    from titere_motion.solver import problem as pm, settings
    from titere_motion.solver.solve import Solver
    roots = paths.discover(None, env={})
    base = resolve.resolve_slug("example_back_squat", roots).doc
    for grip in (1.6, 1.8, 2.0):
        for stance in (1.3, 1.6):
            doc = copy.deepcopy(base)
            doc["params"]["grip"]["half_width"] = {"v": grip, "unit": "shoulder_half"}
            doc["params"]["stance_width"] = {"v": stance, "unit": "hip_width"}
            for kp in ("top", "bottom"):
                doc["keyposes"][kp]["targets"]["scap_retract"] = {"v": 8, "w": 0.4}
            p = pm.build(resolve.resolve_doc(doc, roots), profile)
            s = Solver(p)
            Q = run.solve_keyposes(s)
            kp = p.timing.keypose_order()[0]
            s.set_active(run.keypose_active(p, kp))
            b = s.kin.batch(Q[kp], perturb=False)
            c = s.bearing[0]
            pts = s._bearing_points(b, c)[0]
            up = b.xmat[0, p.model.patch(c.site, bearing=True)[0][0]].reshape(3, 3)[:, 2]
            lift = float((s.grip_frame(b)[0][0] - pts[0, s._upper_edge(c)].mean(axis=0)) @ up)
            r = p.model.props["bar"].data["geoms"][0][3] + settings.BEARING_CLEARANCE_M
            need = np.cos(np.radians(settings.BEARING_TILT_DEG + run.ORIENT_AUDIT_TOLERANCE_DEG)) * r
            assert lift - need > 5e-5, (grip, stance, lift - need)


@pytest.mark.parametrize("profile", PROFILES)
def test_a_contact_listed_for_the_bottom_is_active_there_only(profile):
    res = compiled("example_glute_bridge", profile)
    mo = res.motion
    sacrum = next(c for c in mo.contacts if c.site == "sacrum")
    holds = [p.frames for p in mo.phases if p.keypose == "bottom" and p.name == "hold"]
    back = [p.frames for p in mo.phases if p.keypose == "bottom" and p.name == "to"][0]
    assert sacrum.frames == [(holds[0][0], holds[0][1]), (back[1], holds[1][1])]
    assert res.qa["gates"]["contact"]["checks"]["support.sacrum@floor"]["status"] == "PASS"
    ctx = Context(mo)
    z = ctx.site("sacrum")[:, 2]
    top = [p.frames for p in mo.phases if p.keypose == "top" and p.name == "hold"][0]
    assert z[holds[0][0]] < 0.02 and z[top[0]:top[1] + 1].min() > 0.10       # off the floor at the top
    assert np.all(ctx.body_pos("head")[:, 1] > ctx.body_pos("pelvis")[:, 1])   # supine, head toward +Y


@pytest.mark.parametrize("profile", PROFILES)
def test_a_standing_barbell_starts_in_the_front_rack_and_ends_overhead(profile):
    res = compiled("example_overhead_press", profile)
    mo = res.motion
    ctx = Context(mo)
    bar = mo.prop_poses["bar"][0]
    lock = [p.frames for p in mo.phases if p.keypose == "lockout" and p.name == "hold"][0]
    H = ctx.model.profile.stature_m
    assert 0.72 * H < bar[0, 2] < 0.88 * H                       # at the shoulders (they sit at 0.82 H)
    assert bar[lock[0], 2] > H                                    # above the head
    assert res.qa["gates"]["balance"]["checks"]["bar_path.bar"]["status"] == "PASS"


@pytest.mark.parametrize("profile", PROFILES)
def test_standing_dumbbells_press_from_the_shoulders_to_overhead(profile):
    """The front-rack branch of the standing seed with dumbbells: the first keypose bends the
    elbows, so the seed holds the dumbbells at the shoulders; the press ends with them overhead."""
    from solved import problem
    p = problem("example_dumbbell_press", profile)
    assert run._rack(p.keyposes[p.timing.keypose_order()[0]])
    res = compiled("example_dumbbell_press", profile)
    mo = res.motion
    ctx = Context(mo)
    H = ctx.model.profile.stature_m
    meas = ctx.measures()
    lock = [p.frames for p in mo.phases if p.keypose == "lockout" and p.name == "hold"][0]
    for side, name in (("L", "db_l"), ("R", "db_r")):
        db = mo.prop_poses[name][0]
        sh = ctx.body_pos(f"humerus.{side}")
        assert sh[0, 2] < db[0, 2] < sh[0, 2] + 0.2 * H              # at the shoulders, above the joint
        assert abs(db[0, 1] - sh[0, 1]) < 0.1 * H                    # neither far ahead nor behind
        assert db[lock[0], 2] > 1.1 * H                               # overhead
        assert meas[f"elbow_flex.{side}"][lock[0]] < 15.0
    gates = res.qa["gates"]
    assert gates["dynamics"]["checks"]["residual_moment"]["status"] == "PASS"


@pytest.mark.parametrize("profile", PROFILES)
def test_standing_dumbbells_rise_from_hanging_to_shoulder_height(profile):
    """The lateral raise: dumbbells hanging at the sides, raised in the scapular plane to about
    shoulder height with the elbows nearly straight."""
    res = compiled("example_lateral_raise", profile)
    mo = res.motion
    ctx = Context(mo)
    H = ctx.model.profile.stature_m
    meas = ctx.measures()
    top = [p.frames for p in mo.phases if p.keypose == "top" and p.name == "hold"][0]
    for side, name in (("L", "db_l"), ("R", "db_r")):
        db = mo.prop_poses[name][0]
        sh = ctx.body_pos(f"humerus.{side}")
        assert db[0, 2] < sh[0, 2] - 0.25 * H                         # hanging
        # about shoulder height: the handle hangs a little below the arm's axis (palm down, the
        # elbows slightly bent), never above the glenohumeral centre
        assert sh[top[0], 2] - 0.1 * H < db[top[0], 2] < sh[top[0], 2]
        assert 75.0 < meas[f"shoulder_abd.{side}"][top[0]] < 95.0
        assert 15.0 < meas[f"shoulder_plane.{side}"][top[0]] < 45.0   # scapular plane
        assert meas[f"elbow_flex.{side}"][top[0]] < 25.0


@pytest.mark.parametrize("profile", PROFILES)
def test_a_barbell_held_in_a_hinge_rows_from_straight_arms(profile):
    """The hinged first keypose seeds the trunk from its target; the bar hangs from straight
    arms there and is pulled up toward the trunk while the trunk holds its incline."""
    res = compiled("example_bent_over_row", profile)
    mo = res.motion
    ctx = Context(mo)
    meas = ctx.measures()
    bar = mo.prop_poses["bar"][0]
    hang = [p.frames for p in mo.phases if p.keypose == "hang" and p.name == "hold"][0]
    pull = [p.frames for p in mo.phases if p.keypose == "pull" and p.name == "hold"][0]
    assert np.all((meas["trunk_incl"] > 35.0) & (meas["trunk_incl"] < 55.0))
    assert meas["elbow_flex.L"][hang[0]] < 15.0 and meas["elbow_flex.L"][pull[0]] > 80.0
    assert bar[pull[0], 2] - bar[hang[0], 2] > 0.2
    knee = ctx.body_pos("tibia.L")[:, 2]
    assert np.all(bar[:, 2] > knee + 0.1)                             # never down at the knees


@pytest.mark.parametrize("profile", PROFILES)
def test_a_barbell_is_pulled_from_the_floor_over_the_midfoot_in_front_of_the_shins(profile):
    """The floor pull: at the floor the bar is at the plate radius over the midfoot with straight
    arms, the hips clear of their flexion end stop, the shins and the lumbar spine within their
    bounds; on every frame the bar stays over the midfoot and in front of the shins (below the
    knees), and nothing snaps (F1c-0: a deep squat at the hip end stop, the bar 7 cm ahead of the
    midfoot, joint accelerations of 18 928 deg/s^2 where the frames reached the floor keypose)."""
    res = compiled("example_deadlift", profile)
    mo = res.motion
    ctx = Context(mo)
    model = ctx.model
    meas = ctx.measures()
    bar = mo.prop_poses["bar"][0]
    floor = [p.frames for p in mo.phases if p.keypose == "floor" and p.name == "hold"][0]
    i = floor[0]
    assert abs(bar[i, 2] - 0.225) <= 0.005                         # the plates on the floor
    assert meas["hip_flex.L"][i] <= 118.0                           # 2 deg or more from the end stop
    assert meas["shin_incl.L"][i] <= 16.0 and meas["lumbar_flex"][i] <= 16.0
    assert meas["elbow_flex.L"][i] <= 10.0
    mid = 0.5 * (ctx.site_xpos[:, model.sites["midfoot.L"]] + ctx.site_xpos[:, model.sites["midfoot.R"]])
    assert np.all(np.abs(bar[:, 1] - mid[:, 1]) <= 0.01)            # over the midfoot on every frame
    for s in ("L", "R"):
        knee, ankle = ctx.body_pos(f"tibia.{s}"), ctx.body_pos(f"talus.{s}")
        below = bar[:, 2] < knee[:, 2]
        u = (bar[:, 2] - ankle[:, 2]) / (knee[:, 2] - ankle[:, 2])
        assert np.all(bar[below, 1] < (ankle[:, 1] + u * (knee[:, 1] - ankle[:, 1]))[below])   # in front
    g = res.qa["gates"]["geometry"]["checks"]
    assert g["joint_acceleration"]["worst"] < 3000.0 and g["prop_acceleration"]["status"] == "PASS"
    assert bar[0, 2] - bar[i, 2] > 0.5                              # floor to lockout


@pytest.mark.parametrize("profile", PROFILES)
def test_standing_dumbbells_curl_up_and_down(profile):
    res = compiled("example_dumbbell_curl", profile)
    meas = Context(res.motion).measures()
    assert np.nanmin(meas["elbow_flex.L"]) < 15.0 and np.nanmax(meas["elbow_flex.L"]) > 120.0


def test_the_look_ahead_pass_smooths_a_loaded_transition(monkeypatch):
    """The designed heavy curl (40 kg dumbbells, male): in one pass the dumbbells, held apart from
    each other (P0) and passing the thighs, jerk at about 21 m/s^2; the second pass, toward the
    smooth look-ahead of the first pass's departures and a centre-of-mass path that leans against
    the load, cuts the peak by about 40 %. Before the two dumbbells were kept apart they hung 12 cm
    inside each other, and on that (impossible) motion the female profile showed the jerk and
    the second pass also removed a 5 N residual; with the dumbbells apart the female's first pass
    is already smooth, and the male's second pass raises the residual moment at the hang (an open
    engine item: the heavy curl is designed to fail on joint torque in any case)."""
    from conftest import EXAMPLES
    spec = str(EXAMPLES / "infeasible" / "specs" / "fail_heavy_curl.json")
    two = compile_mod.compile_target(spec, "male")

    def one_pass(solver, Q, measured):
        modes = run.frame_modes(solver, Q, measured)
        ft = {i: [(row, t.unit, v, t.lo, t.hi) for row, t, v, hard in md["targets"] if hard]
              for i, md in modes.items()}
        frames = run._pass(solver, Q, modes)
        return frames, ft, {i: {"prior": md["prior"], "com": md["com"]} for i, md in modes.items()}

    monkeypatch.setattr(run, "solve_frames", one_pass)
    one = compile_mod.compile_target(spec, "male")
    acc = {k: peak_acc(r.motion.prop_poses["db_l"][0], r.motion.fps) for k, r in (("one", one), ("two", two))}
    assert acc["one"] > 15.0 and acc["two"] < 0.7 * acc["one"], acc
    for r in (one, two):
        assert r.qa["gates"]["collision"]["checks"]["prop_pair"]["status"] == "PASS"


def test_a_target_on_a_measure_undefined_at_the_pose_adds_no_row():
    """The plane of elevation is undefined (NaN) with the arm below 20 deg of elevation, as
    the gates treat it. Solving a lateral raise's top keypose from hanging arms, its plane
    target must not enter the solver as a NaN row (it stopped the male solve with an SVD that
    did not converge); it joins once the arm is raised."""
    from solved import problem
    from titere_motion.solver.solve import Solver
    p = problem("example_lateral_raise", "male")
    solver = Solver(p)
    q = run.seed(solver)
    b = solver.kin.batch(q, perturb=False)
    assert np.isnan(solver.measures(b)["shoulder_plane.L"][0])
    solver.set_active(run.keypose_active(p, "top"))
    targets = p.keyposes["top"]
    mode = {"kp": "top", "targets": [(n, t, t.v, t.hard) for n, t in targets.items()], "prior": q.copy(),
            "prior_weight": 1.0}
    rows = solver.rows(q, mode)
    assert all(np.all(np.isfinite(r.J)) and np.all(np.isfinite(r.r)) for r in rows)
    assert not [r for r in rows if "shoulder_plane" in r.name]


def test_a_target_undefined_in_one_keypose_has_no_path_on_the_frames():
    """A transition frame interpolates the keyposes' measured values; where one keypose leaves
    the measure undefined (the lateral raise's plane of elevation with the arms down) there is
    no path to follow, and no NaN target reaches the frames."""
    from solved import problem
    from titere_motion.solver.solve import Solver
    p = problem("example_lateral_raise", "male")
    solver = Solver(p)
    q = run.seed(solver)
    order = p.timing.keypose_order()
    names = sorted(set().union(*(p.keyposes.get(kp, {}) for kp in order)))
    measured = {kp: run._measured(solver, q, names) for kp in order}
    assert np.isnan(measured["bottom"]["shoulder_plane.L"])
    measured["top"]["shoulder_plane.L"] = measured["top"]["shoulder_plane.R"] = 30.0
    modes = run.frame_modes(solver, {kp: q for kp in order}, measured)
    assert modes
    for md in modes.values():
        for row, t, v, hard in md["targets"]:
            assert v is None or np.isfinite(v), row
            assert not row.startswith("shoulder_plane"), row


@pytest.mark.parametrize("profile", PROFILES)
def test_bench_press_bar_keeps_the_declared_lockout_offset_and_arc(profile):
    """The example's J fields reach the motion: locked out 0.02 H toward the feet of the shoulder
    joints, and between the ends the bar's progress along the body is its progress in height to
    the power 0.75 (a slight arc, ahead of the straight line on the way down), as the balance gate
    judges it."""
    from titere_motion import measures
    res = compiled("example_bench_press", profile)
    mo = res.motion
    ctx = Context(mo)
    H = ctx.model.profile.stature_m
    bar = np.asarray(mo.prop_poses["bar"][0])
    at = measures.bench_bar(ctx.model, ctx.xpos, ctx.xmat, bar, ctx.model.props["bar"].data["geoms"][0][3])
    kf = mo.keypose_frames()
    assert at["along"][kf["top"][0]] == pytest.approx(-0.02 * H, abs=0.003)
    t, b = kf["top"][0], kf["bottom"][0]
    mid = [i for i in range(t, b) if 0.3 < (bar[t, 2] - bar[i, 2]) / (bar[t, 2] - bar[b, 2]) < 0.7]
    assert mid
    for i in mid:
        depth = (bar[t, 2] - bar[i, 2]) / (bar[t, 2] - bar[b, 2])
        want = bar[t, 1] + depth ** 0.75 * (bar[b, 1] - bar[t, 1])
        assert bar[i, 1] == pytest.approx(want, abs=0.005)
        assert abs(bar[i, 1] - (bar[t, 1] + depth * (bar[b, 1] - bar[t, 1]))) > 0.002   # not the straight line
    checks = res.qa["gates"]["balance"]["checks"]
    assert checks["bar_path.bar"]["status"] == "PASS" and checks["bar_path.bar"]["threshold"]["kind"] == "j_curve"
    assert checks["bar_chest.bar"]["status"] == "PASS" and abs(checks["bar_chest.bar"]["worst"]) <= 0.003


def test_the_balance_gate_fails_a_bench_bar_off_the_chest_or_off_its_path():
    """The gate judges the J on the frames, not the solver's word: a bar held 5 cm above the chest
    at the bottom fails bar_chest (P0); a bar 10 cm off its arc mid-descent fails bar_path."""
    import copy
    from titere_motion.gates import balance
    mo = compiled("example_bench_press", "male").motion
    kf = mo.keypose_frames()
    lifted = copy.deepcopy(mo)
    pos = np.array(lifted.prop_poses["bar"][0])
    pos[kf["bottom"], 2] += 0.05
    lifted.prop_poses["bar"] = (pos, lifted.prop_poses["bar"][1])
    g = balance.run(Context(lifted))
    assert g["checks"]["bar_chest.bar"]["status"] == "FAIL"
    assert g["checks"]["bar_chest.bar"]["worst"] > 0.03          # the chest curves away under the bar
    off = copy.deepcopy(mo)
    pos = np.array(off.prop_poses["bar"][0])
    i = (kf["top"][0] + kf["bottom"][0]) // 2 + 10
    pos[i, 1] += 0.10
    off.prop_poses["bar"] = (pos, off.prop_poses["bar"][1])
    g = balance.run(Context(off))
    assert g["checks"]["bar_path.bar"]["status"] == "FAIL" and g["checks"]["bar_path.bar"]["worst_frame"] == i


SCAPULA_DOFS = ("scap_abduction", "scap_elevation", "scap_upward_rot", "scap_winging")


def _transitions(mo):
    """(frame the transition leaves, its frames) of every 'to' phase."""
    return [(max(ph.frames[0] - 1, 0), range(ph.frames[0], ph.frames[1] + 1)) for ph in mo.phases
            if ph.name == "to"]


@pytest.mark.parametrize("profile", PROFILES)
def test_bench_press_shoulder_blades_stay_set_between_the_keyposes(profile):
    """The example bounds the shoulder-blade set (scap_retract, scap_elev) in both keyposes. Between
    them every scapulothoracic DOF stays within its two keyposes' values, half the targets gate's
    angle tolerance outside, and the targets gate judges it on the frames. Free, the blades swung
    mid-descent to about 15 deg of winging and to the retraction end stop, and came back at the
    keyposes."""
    res = compiled("example_bench_press", profile)
    mo = res.motion
    assert mo.targets["top"]["scap_retract"].get("min") is not None
    for start, frames in _transitions(mo):
        end = frames[-1]
        for d in SCAPULA_DOFS:
            for s in ("L", "R"):
                v = np.asarray(mo.joints[f"{d}.{s}"])
                lo, hi = min(v[start], v[end]), max(v[start], v[end])
                seg = v[list(frames)]
                assert np.all(seg >= lo - 1.0 - 1e-6) and np.all(seg <= hi + 1.0 + 1e-6), (d, s, lo, hi, seg.min(), seg.max())
    checks = res.qa["gates"]["targets"]["checks"]
    keys = sorted(k for k in checks if k.startswith("scapula_set."))
    assert keys == sorted(f"scapula_set.{d}.{s}" for d in SCAPULA_DOFS for s in ("L", "R"))
    assert all(checks[k]["status"] == "PASS" for k in keys)
    assert checks["scapula_set.scap_winging.L"]["threshold"]["tolerance"] == 2.0


def test_the_targets_gate_fails_shoulder_blades_that_leave_their_set_mid_transition():
    """The gate judges the frames, not the solver's word: 15 deg of winging added mid-descent fails
    scapula_set.scap_winging.L at that frame (P3), and a motion whose keyposes do not bound the set
    has no such check."""
    import copy
    from titere_motion.gates import targets
    mo = compiled("example_bench_press", "male").motion
    kf = mo.keypose_frames()
    i = (kf["top"][0] + kf["bottom"][0]) // 2 + 10
    bad = copy.deepcopy(mo)
    w = np.array(bad.joints["scap_winging.L"])
    w[i] += 15.0
    bad.joints["scap_winging.L"] = w
    c = targets.run(Context(bad))["checks"]["scapula_set.scap_winging.L"]
    assert c["status"] == "FAIL" and c["worst_frame"] == i
    assert c["infeasible"]["priority"] == "P3" and c["infeasible"]["target"] == "scapula:set.scap_winging.L"
    free = copy.deepcopy(mo)
    free.targets = {kp: {n: t for n, t in ts.items() if not n.startswith("scap_")} for kp, ts in mo.targets.items()}
    assert not [k for k in targets.run(Context(free))["checks"] if k.startswith("scapula_set.")]


def test_only_a_transition_between_two_set_keyposes_keeps_the_blades_in_their_envelope():
    """frame_modes gives a transition frame the shoulder-blade envelope only when both keyposes bound
    the set; the push-up, which does not, has none."""
    from solved import problem
    from titere_motion.solver.solve import Solver
    for slug, want in (("example_bench_press", True), ("example_pushup", False)):
        p = problem(slug, "male")
        solver = Solver(p)
        q = run.seed(solver)
        order = p.timing.keypose_order()
        names = sorted(set().union(*(p.keyposes.get(kp, {}) for kp in order)))
        measured = {kp: run._measured(solver, q, names) for kp in order}
        modes = run.frame_modes(solver, {kp: q for kp in order}, measured)
        assert modes
        assert all(("scap_set" in md) is want for md in modes.values()), slug
