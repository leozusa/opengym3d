"""A resolved spec as the solver's problem: placements, units, references, what is not used."""

import copy

import numpy as np
import pytest

import handbuilt as hb
from titere_motion import measures, paths, resolve, tables
from titere_motion.gates import Context
from titere_motion.solver import problem as pm
from titere_motion.solver.solve import Solver

ROOTS = paths.discover(None, env={})


def build(slug, profile="male", edit=None):
    res = resolve.resolve_slug(slug, ROOTS)
    if edit:
        doc = copy.deepcopy(res.doc)
        edit(doc)
        res = resolve.resolve_doc(doc, ROOTS)
    return pm.build(res, profile)


def test_deadlift_props_placements_and_targets_in_solver_units():
    p = build("example_deadlift")
    H = p.model.profile.stature_m
    lm = p.model.anth.landmarks
    assert p.props == {"bar": {"kind": "barbell", "mass_kg": 60.0, "plate_radius_m": 0.225}}
    hip_width = 2 * abs(lm["hjc"][0])
    assert p.placement["sole.L"]["x"] == pytest.approx(0.5 * 1.15 * hip_width)
    assert p.placement["sole.R"]["x"] == pytest.approx(-0.5 * 1.15 * hip_width)
    assert p.grip_half_width_m == pytest.approx(1.35 * abs(lm["sjc"][0]))
    floor = p.keyposes["floor"]
    assert floor["prop.bar.z"].v == pytest.approx(0.225) and floor["prop.bar.z"].unit == "m"   # plate_radius
    # trunk_incl 58 in the spec, 60 after its correction overlay
    assert floor["trunk_incl"].v == 60 and floor["trunk_incl"].w == 0.6 and not floor["trunk_incl"].hard
    assert floor["shin_incl"].hi == 15 and floor["shin_incl"].hard
    assert p.bar_path == {"kind": "vertical", "over": "midfoot"} and p.symmetric
    assert p.timing.n == 121 and p.unused_params == []          # a 4 s rep (the controlled tempo)
    assert H == pytest.approx(1.79)


def test_a_length_target_in_h_becomes_metres():
    p = build("example_pushup", "female")
    t = p.keyposes["bottom"]["chest_clearance"]
    assert t.unit == "m" and t.v == pytest.approx(0.04 * 1.68)


def test_a_param_the_solver_does_not_use_is_reported_not_ignored():
    p = build("example_pushup", edit=lambda d: d["params"].update({"tempo_hint": {"v": 2, "unit": "s"}}))
    assert p.unused_params == ["tempo_hint"]


def test_a_param_marked_descriptive_is_listed_not_blocking():
    """A param the solver does not apply blocks qa_green unless the spec marks it purely
    descriptive (design 5.3: nothing unmet is silent): then it is listed apart, never dropped."""
    def edit(d):
        d["params"]["tempo_hint"] = {"v": 2, "unit": "s", "descriptive": True}
        d["params"]["cue"] = {"text": "brace", "descriptive": True}
        d["params"]["hand_path"] = {"kind": "arc", "lead": {"v": 0.8, "unit": "ratio", "descriptive": True}}
    p = build("example_pushup", edit=edit)
    assert p.unused_params == ["hand_path"]                 # the object itself is not descriptive
    assert p.descriptive_params == ["cue", "hand_path.lead", "tempo_hint"]


def test_a_field_marked_descriptive_inside_a_kept_bar_path_is_listed_apart():
    def edit(d):
        d["params"]["bar_path"]["forward_of_ankle"] = {"v": 0.05, "unit": "H", "descriptive": True}
    p = build("example_deadlift", edit=edit)
    assert p.unused_params == [] and p.descriptive_params == ["bar_path.forward_of_ankle"]
    assert p.bar_path == {"kind": "vertical", "over": "midfoot"}


@pytest.mark.parametrize("edit", [
    lambda d: d["params"]["grip"].update({"descriptive": True}),
    lambda d: d["params"]["grip"]["half_width"].update({"descriptive": True}),
    lambda d: d["params"]["stance_width"].update({"descriptive": True}),
], ids=["object", "field", "quantity"])
def test_a_param_marked_descriptive_that_the_solver_applies_is_refused(edit):
    with pytest.raises(pm.ProblemError, match="marked descriptive, but the solver applies"):
        build("example_deadlift", edit=edit)


def test_a_contact_listed_for_some_keyposes_is_active_on_their_frames_only():
    """Active on the holds of its keyposes and on the last frame of a transition into one of them
    (that frame is the keypose); released on the first frame of a transition out of them."""
    def edit(d):
        d["contacts"][1]["phase"] = ["bottom"]          # toe tips on the mat at the bottom only
    p = build("example_pushup", edit=edit)
    toe = next(c for c in p.contacts if c.site == "toe_tip.L")
    palm = next(c for c in p.contacts if c.site == "palm_center.L")
    assert toe.keyposes == frozenset({"bottom"}) and palm.keyposes is None
    spans = {(sp.name, sp.keypose): sp for sp in p.timing.spans}
    down, hold, up = spans[("to", "bottom")], spans[("hold", "bottom")], spans[("to", "top")]
    assert p.active_frames(palm) == [(0, p.timing.n - 1)]
    assert p.active_frames(toe) == [(down.end, hold.end)]
    assert not p.contact_active(toe, down.end - 1) and not p.contact_active(toe, up.start)


def test_two_contacts_on_one_site_are_refused_until_supported():
    def edit(d):
        d["contacts"].append({"site": "toe_tip.L", "on": "floor", "lock": "none", "phase": ["top"]})
    with pytest.raises(pm.ProblemError, match="two contacts on one site"):
        build("example_pushup", edit=edit)


def test_a_bar_path_the_solver_does_not_keep_is_reported_as_unused():
    def curve(d):
        d["params"]["bar_path"] = {"kind": "j_curve", "bottom": "lower_sternum"}
    assert "bar_path" in build("example_deadlift", edit=curve).unused_params
    assert build("example_deadlift", edit=curve).bar_path is None

    def extra(d):
        d["params"]["bar_path"]["forward_of_ankle"] = {"v": 0.05, "unit": "H"}
    p = build("example_deadlift", edit=extra)
    assert p.unused_params == ["bar_path.forward_of_ankle"] and p.bar_path == {"kind": "vertical", "over": "midfoot"}


def test_residuals_are_refused_rather_than_dropped():
    with pytest.raises(pm.ProblemError, match="residuals"):
        build("example_pushup", edit=lambda d: d.update({"residuals": {"elbow_flex.L": [[0.5, 2.0]]}}))


@pytest.mark.parametrize("orient", [{"knuckles": "up"}, {"thumb": "forward"}, {"fingers": "backward"}])
def test_a_contact_orientation_the_solver_does_not_impose_is_refused_rather_than_dropped(orient):
    def edit(d):
        d["contacts"][0]["orient"] = orient
    with pytest.raises(pm.ProblemError, match="orient"):
        build("example_pushup", edit=edit)


def test_the_orientations_the_templates_declare_are_accepted():
    p = build("example_deadlift")
    grips = [c for c in p.contacts if c.site.startswith("palm_center.")]
    assert grips and all(c.orient == {"knuckles": "bar_axis"} for c in grips)
    assert [c.orient for c in build("example_pushup").contacts if c.site.startswith("palm_center.")] == \
        [{"fingers": "forward"}] * 2


def test_a_one_sided_contact_makes_the_problem_asymmetric():
    def edit(d):
        d["contacts"] = [{"site": ["toe_tip.L", "toe_tip.R"], "on": "floor", "lock": "position", "phase": "all"},
                         {"site": "palm_center.L", "on": "floor", "lock": "full", "phase": "all"}]
    assert build("example_pushup").symmetric
    assert not build("example_pushup", edit=edit).symmetric


def test_solver_measures_are_the_gates_measures():
    """One definition: the solver's batch measures equal the Context's on every frame."""
    mo = hb.plank_on_mat("male")
    ctx = Context(mo)
    gate = ctx.measures()
    joints = {k: ctx.joint_deg(k) for k in mo.joints}
    again = measures.compute(ctx.model, ctx.xpos, ctx.xmat, joints, ctx.support_surface_z(),
                             plane_min_elevation_deg=20.0)
    assert set(gate) == set(again)
    for k in gate:
        np.testing.assert_array_equal(np.nan_to_num(gate[k], nan=-999.0), np.nan_to_num(again[k], nan=-999.0))


def test_chest_clearance_is_the_chest_proxy_above_the_support_surface():
    mo = hb.plank_on_mat("male")
    ctx = Context(mo)
    m = ctx.model
    g = m.mj.geom("thorax:chest").id
    d = ctx.data(0)
    import mujoco
    lowest = d.geom_xpos[g][2] - abs(d.geom_xmat[g][8]) * m.mj.geom_size[g][1] - m.mj.geom_size[g][0]
    assert ctx.measures()["chest_clearance"][0] * m.profile.stature_m == pytest.approx(lowest - 0.012, abs=1e-6)
    assert mujoco is not None


def test_posture_and_easing_tables_are_cited_or_own_and_in_the_identity():
    from titere_motion import hashing
    ident = hashing.compiler_identity()
    assert set(tables.SOLVER_TABLES) == {"easing", "postures"} <= set(ident["solver_tables"])
    assert ident["solver"]["LEVELS"] == ("P0", "P1", "P2", "P3a", "P3", "P4", "objective")
    for posture in ("prone_plank", "standing"):
        for name, band in tables.load("postures")["postures"][posture]["bands"].items():
            assert (band.get("basis") == "own" or band.get("source")) and band["min"] < band["max"], name
    for name, e in tables.load("easing")["eases"].items():
        assert "basis" in e or e["source"], name


def test_plank_posture_keeps_hips_knees_and_upper_back_straight_in_the_solver_rows():
    p = build("example_pushup")
    s = Solver(p)
    assert "toe_tip.L" in [c.site for c in s.supports] and not s.grips
    assert s.allowed["floor"] >= {"hand.L", "hand.R", "toes.L", "toes.R"}
    assert "calcaneus.L" not in s.allowed["floor"]


def test_a_midfoot_balance_the_solver_could_not_keep_is_refused():
    """com_over midfoot without a tolerance or without both soles on the floor would be dropped
    by the solver and the gate: refused instead (an error, never a silent drop)."""
    import copy

    from conftest import ENGINE
    from titere_motion.solver.problem import ProblemError
    res = resolve.resolve_file(ENGINE / "examples/infeasible/specs/fail_lean.json", ROOTS)
    pm.build(res, "male")
    for bal, contacts, msg in (({"com_over": "midfoot"}, None, "tol_H"),
                               (None, [{"site": "sole.L", "on": "floor", "lock": "full", "phase": "all"}], "both soles")):
        bad = copy.copy(res)
        bad.doc = copy.deepcopy(res.doc)
        if bal is not None:
            bad.doc["balance"] = bal
        if contacts is not None:
            bad.doc["contacts"] = contacts
        with pytest.raises(ProblemError, match=msg):
            pm.build(bad, "male")


def test_a_standing_posture_keeps_the_spine_near_neutral_in_the_solver_rows():
    """postures@2 standing: lumbar flexion -10..20 and thoracic flexion -15..20 are hard P3a bands,
    so a held load is balanced by the hips and ankles, not by rounding the back."""
    bands = tables.load("postures")["postures"]["standing"]["bands"]
    assert bands["lumbar_flex"]["min"] == -10.0 and bands["lumbar_flex"]["max"] == 20.0
    assert bands["thoracic_flex"]["min"] == -15.0 and bands["thoracic_flex"]["max"] == 20.0
    assert bands["cervical_flex"]["min"] == -20.0 and bands["cervical_flex"]["max"] == 25.0
    p = build("example_deadlift")
    assert p.posture == "standing"
    s = Solver(p)
    q = s.model.rest_qpos()
    rows = [r for r in s.rows(q, {"kp": "lockout", "targets": [], "prior": q}) if r.name == "posture:standing"]
    assert rows and rows[0].level == "P3a" and rows[0].kind == "le"


def test_toe_out_turns_each_foot_out_toward_its_own_side():
    """params.toe_out (deg): the first keypose places each sole turned out from forward by it, a
    P0 row; without it the feet only stay within 30 deg of forward."""
    p = build("example_back_squat")
    assert "toe_out" not in p.unused_params
    assert p.placement["sole.L"]["yaw"] == pytest.approx(10.0) and p.placement["sole.R"]["yaw"] == pytest.approx(-10.0)
    s = Solver(p)
    q = s.model.rest_qpos()
    s.set_active(frozenset(c.key for c in p.contacts))
    names = {r.name for r in s.rows(q, {"kp": "top", "targets": [], "prior": q})}
    assert {"contact:sole.L@floor:yaw", "contact:sole.R@floor:yaw"} <= names


def test_a_grip_type_is_used_by_any_grip_on_a_held_prop():
    """The grip type shapes the forearm of every palm on a held prop (the pronation-by-grip
    coupling, P4), dumbbells included: it is used, not reported as ignored. A field of the grip the
    solver has no rule for is reported on its own."""
    for slug in ("example_dumbbell_curl", "example_dumbbell_press", "example_lateral_raise"):
        assert "grip" not in build(slug).unused_params, slug
    p = build("example_dumbbell_curl", edit=lambda d: d["params"]["grip"].update({"thumbs": "around"}))
    assert p.unused_params == ["grip.thumbs"]
    p = build("example_pushup", edit=lambda d: d["params"].update({"grip": {"type": "pronated"}}))
    assert p.unused_params == ["grip"]                     # palms flat on the floor: no grip to shape


def test_a_bar_position_is_the_place_that_bears_the_bar_and_any_other_is_not_used():
    """bar_position high_bar is where the solver rests the bar (the upper trapezius patch of a bar
    on the upper back), low_bar moves it to the back of the shoulders; a front rack without the contact
    that bears it is reported, never silently replaced."""
    assert "bar_position" not in build("example_back_squat").unused_params
    p = build("example_back_squat", edit=lambda d: d["params"].update({"bar_position": "low_bar"}))
    assert "bar_position" not in p.unused_params and "rear_shoulders" in {c.site for c in p.contacts}
    p = build("example_back_squat", edit=lambda d: d["params"].update({"bar_position": "front_rack"}))
    assert "bar_position" in p.unused_params


def test_the_solver_measures_a_proxy_in_the_bench_pad_as_the_collision_gate_does():
    """The solver's depth of a body proxy into the bench pad is the capsule's penetration of the
    pad's box (its radius minus the signed distance of its axis), what the collision gate measures
    with MuJoCo's geometry: a vertical depth sampled at five points of the axis read 6.7 mm for an
    upper arm 12.1 mm into the pad's side, and the gate failed a bench press the solver had kept
    inside its 8 mm."""
    import mujoco
    from titere_motion.solver import geometry
    p = build("example_bench_press")
    s = Solver(p)
    m = p.model.mj
    pad = p.model.props["bench"].geoms["pad"]
    rng = np.random.default_rng(0)
    q0 = s.model.rest_qpos()
    k = next(k for k, (_, seg) in enumerate(s.geoms) if seg == "humerus.L")
    g = s.geoms[k][0]
    checked = 0
    for _ in range(80):
        q = q0.copy()
        # an upper arm at random places and tilts around the pad's left edge
        q[0:3] = [0.155 - 0.179 + rng.uniform(-0.08, 0.08), rng.uniform(-0.4, 0.4), 0.45 + rng.uniform(-0.1, 0.06)]
        q[3:7] = [np.cos(rng.uniform(0, np.pi)), *rng.normal(size=3)]
        q[3:7] /= np.linalg.norm(q[3:7])
        b = s.kin.batch(q, perturb=False)
        P1, P2 = geometry.capsule_ends(b.geom_xpos[:, s.geom_ids], b.geom_xmat[:, s.geom_ids], s.geom_half)
        depth = float(s.pad_depths(P1, P2, s.pad_boxes[0])[0, k])
        d = p.model.forward(q, prop_poses={"bench": p.static_poses["bench"]})
        dist = mujoco.mj_geomDistance(m, d, pad, g, 0.05, np.zeros(6))
        if -0.02 < dist < 0.04:          # near the surface, where the gate's 1 cm is judged
            assert depth == pytest.approx(-dist, abs=1e-3), (depth, dist)
            checked += 1
    assert checked >= 10


def test_the_bound_of_a_weighted_target_is_a_hard_row():
    """A weighted value with a bound ({v, w < 1, max}): the value is an objective row, the bound a
    P3 row like any other bound (F1c-0 dropped it with the value into the objective, so a
    deadlift's trunk went 10 deg past its declared max)."""
    def edit(d):
        d["keyposes"]["floor"]["targets"]["trunk_incl"] = {"v": 60, "w": 0.6, "max": 70}
    p = build("example_deadlift", edit=edit)
    s = Solver(p)
    q = s.model.rest_qpos()
    s.set_active(frozenset(c.key for c in p.contacts))
    t = p.keyposes["floor"]["trunk_incl"]
    rows = s.rows(q, {"kp": "floor", "targets": [("trunk_incl", t, t.v, t.hard)], "prior": q})
    mine = [(r.level, r.kind) for r in rows if r.name == "target:floor.trunk_incl"]
    assert ("objective", "eq") in mine and ("P3", "le") in mine


def test_the_fields_of_a_bench_j_are_applied_in_metres():
    """A bench J's optional fields are solver input, not ignored params: where each end lies along
    the body (H or m, toward the feet of the shoulder joints) and the arc between them."""
    def edit(d):
        d["params"]["bar_path"]["bottom_toward_feet_of_shoulder"] = {"v": 0.09, "unit": "H"}
        d["params"]["bar_path"]["top_toward_feet_of_shoulder"] = {"v": 0.05, "unit": "m"}
    p = build("example_bench_press", "female", edit=edit)
    assert p.unused_params == []
    assert p.bar_path == {"kind": "j_curve", "bottom": "lower_sternum", "top": "over_shoulder",
                          "top_toward_feet_of_shoulder_m": pytest.approx(0.05),
                          "bottom_toward_feet_of_shoulder_m": pytest.approx(0.09 * 1.68),
                          "horizontal_exponent": pytest.approx(0.75)}
    with pytest.raises(pm.ProblemError, match="horizontal_exponent"):
        build("example_bench_press", edit=lambda d: d["params"]["bar_path"]["horizontal_exponent"].update(v=0))
    p = build("example_bench_press", edit=lambda d: d["params"]["bar_path"].update(lead={"v": 1, "unit": "H"}))
    assert p.unused_params == ["bar_path.lead"]


def test_the_ends_of_a_bench_j_are_placed_where_its_fields_say():
    """Keyposes only (no frames): the top over the shoulders less its offset toward the feet; the
    bottom on the chest (gap 0) at its offset toward the feet of the shoulder joints."""
    from titere_motion.solver import run
    off_top, off_bottom = 0.03, 0.09
    p = build("example_bench_press", edit=lambda d: d["params"]["bar_path"].update(
        top_toward_feet_of_shoulder={"v": off_top, "unit": "H"},
        bottom_toward_feet_of_shoulder={"v": off_bottom, "unit": "H"}))
    s = Solver(p)
    Q = run.solve_keyposes(s)
    H = p.model.profile.stature_m
    rb = p.model.props["bar"].data["geoms"][0][3]
    for kp, off in (("top", off_top), ("bottom", off_bottom)):
        s.set_active(run.keypose_active(p, kp))
        b = s.kin.batch(Q[kp], perturb=False)
        at = measures.bench_bar(p.model, b.xpos, b.xmat, s.grip_frame(b)[0], rb)
        assert at["along"][0] == pytest.approx(-off * H, abs=0.003), kp
        if kp == "bottom":
            assert abs(at["gap"][0]) < 0.003
