"""The stability ball: the examples are green and look like the exercise, the ball gives no more than what it can pass to
the floor under its middle, and a body that leaves it or leans on its side is red."""

import copy

import numpy as np
import pytest
from supported import PROFILES, ROOTS, at, changed, check_green_and_steady, check_valid, context, spec, without

from titere_motion import resolve, scene, sheet
from titere_motion.gates import Context, balance, contact
from titere_motion.gates import supports as gate
from titere_motion.model import supports
from titere_motion.physics import supports as physics
from titere_motion.solver import problem, run
from titere_motion.solver.geometry import hull
from titere_motion.solver.solve import Solver

EXAMPLES = ("example_ball_seated_lateral_raise", "example_ball_dumbbell_press", "example_ball_crunch", "example_ball_back_extension",
            "example_ball_feet_raised_pushup", "example_ball_hands_raised_pushup")
UP = np.array([0.0, 0.0, 1.0])


@pytest.mark.parametrize("slug", EXAMPLES)
def test_example_is_valid(slug):
    check_valid(slug)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("slug", EXAMPLES)
def test_example_is_green_and_steady(slug, profile):
    check_green_and_steady(slug, profile)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("slug", EXAMPLES)
def test_the_body_lies_on_top_of_the_ball_and_sinks_little(slug, profile):
    """What is on the ball is on its upper half on every frame, no more than its give into it, and the ball stands still."""
    ctx = context(slug, profile)
    ball = ctx.model.props["ball"]
    r, give = ball.data["shapes"]["shell"]["solid_m"], supports.table()["ball"]["give_m"]
    for c in (c for c in ctx.motion.contacts if c.prop == "ball"):
        for i in range(0, ctx.motion.n, 5):
            if not c.active(i):
                continue
            v = ctx.site(c.site)[i] - ctx.xpos[i, ball.body]
            assert v[2] > 0.3 * r and r - give - 0.012 < np.linalg.norm(v) < r + 0.03
    assert np.ptp(ctx.xpos[:, ball.body], axis=0).max() == 0.0 and ctx.xpos[0, ball.body, 2] == pytest.approx(r)


# ------------------------------------------------------------------ what the ball can give


def ball(**kw):
    return {"b": physics.Ball(np.zeros(3), 12.0, 0.04)}


def on_ball(*points, r=0.3):
    c = np.array([0.0, 0.0, r])
    out = []
    for p in points:
        n = np.asarray(p, float) / np.linalg.norm(p)
        out.append(physics.Point(0, c + r * n, n, ball="b"))
    return out


def test_alone_on_a_ball_there_is_hardly_a_place_to_stay():
    """Lying on its top the body can only be over the patch the ball stands on, where a bench as wide holds it all over."""
    top = on_ball((0.5, 0.5, 1.0), (-0.5, 0.5, 1.0), (0.5, -0.5, 1.0), (-0.5, -0.5, 1.0))
    poly = physics.region(top, 700.0, 1e9, balls=ball())
    assert 0.0 < np.abs(poly).max() < 0.06
    bench = physics.region([p._replace(ball="", normal=UP) for p in top], 700.0, 1e9)
    assert np.abs(bench).max() > 0.1


def test_its_side_holds_nobody():
    """A body that only touches the side of the ball pushes it away: no place at all; a fixed round support would hold it."""
    side = on_ball((1.0, 0.1, 0.2), (1.0, -0.1, 0.2))
    assert len(physics.region(side, 700.0, 1e9, balls=ball())) == 0


def test_feet_on_the_floor_open_it_toward_them():
    top = on_ball((0.2, 0.2, 1.0), (-0.2, 0.2, 1.0), (0.2, -0.2, 1.0), (-0.2, -0.2, 1.0))
    feet = [physics.Point(0, np.array([x, -0.5, 0.0]), UP) for x in (-0.15, 0.15)]
    poly = physics.region(top + feet, 700.0, 1e9, balls=ball())
    assert poly[:, 1].min() == pytest.approx(-0.5, abs=1e-3) and poly[:, 1].max() < 0.06


def test_the_region_is_exact_on_the_sides_near_the_centre_of_mass():
    """Looked for in eight directions, a corner square to one of them was lost or found as the points fell: with the belly
    on the ball and the toes a metre behind there were 2 cm of room where there are 5."""
    top = on_ball((0.063, -0.019, 0.298), (-0.063, -0.019, 0.298), (0.063, -0.061, 0.306), (-0.063, -0.061, 0.306), (0.0, -0.04, 0.302),
                  (0.054, 0.144, 0.264), (-0.054, 0.144, 0.264), (0.0, 0.128, 0.272), r=0.325)
    toes = [physics.Point(0, np.array([x, 1.078, 0.0]), UP) for x in (-0.161, 0.161)]
    com = np.array([0.0, 0.095])

    def room(ways, near=None):
        poly = physics.region(top + toes, 700.0, 1e9, ways=ways, balls=ball(), near=near, room=0.03)
        return balance.signed_distance(com, hull(poly))
    exact = room(360)
    assert exact == pytest.approx(0.05, abs=0.01) and room(8) < exact - 0.015
    assert room(8, com) == pytest.approx(exact, abs=1e-3)
    assert room(12, com) == pytest.approx(exact, abs=1e-3)


@pytest.mark.parametrize("profile", PROFILES)
def test_the_pelvis_on_the_ball_too_leaves_the_back_where_it_is_asked(profile):
    """With that room lost, a chest asked to hang 28 deg over the ball hung 44 to bring the weight back."""
    res = copy.deepcopy(resolve.resolve_slug("example_ball_back_extension", ROOTS))
    belly = next(c for c in res.doc["contacts"] if c["site"] == "abdomen")
    belly["at"]["forward"]["v"] = 0.04
    res.doc["contacts"].append({"site": "pelvis_front", "on": "prop.ball.shell", "lock": "none", "phase": "all"})
    asked = problem.build(res, profile)
    asked.closer = True
    solver = Solver(asked)
    bend = {k: np.degrees(q[solver.model.qadr["thoracic_flex"]]) for k, q in run.solve_keyposes(solver).items()}
    assert bend["down"] == pytest.approx(28.0, abs=1.0) and bend["up"] == pytest.approx(-12.0, abs=1.0)


# ------------------------------------------------------------------ red


@pytest.mark.parametrize("slug", ("example_ball_seated_lateral_raise", "example_ball_dumbbell_press", "example_ball_back_extension"))
def test_with_the_feet_off_the_floor_the_body_falls(slug):
    ctx = Context(without(context(slug, "male").motion, "sole", "toe_tip"))
    assert balance.run(ctx)["checks"]["com_support"]["status"] == "FAIL"


def test_a_ball_rolled_from_under_the_body_is_no_support():
    mo = copy.deepcopy(context("example_ball_seated_lateral_raise", "male").motion)
    mo.prop_poses["ball"][0][:, 0] += 0.25
    ctx = Context(mo)
    assert contact.run(ctx)["status"] == "FAIL" and balance.run(ctx)["checks"]["com_support"]["status"] == "FAIL"


def test_a_press_on_a_ball_with_the_feet_off_does_not_compile():
    def off(doc):
        doc["contacts"] = [c for c in doc["contacts"] if "sole.L" not in c["site"]]
    assert not changed("example_ball_dumbbell_press", off).qa["qa_green"]


# ------------------------------------------------------------------ refused, drawn


@pytest.mark.parametrize("change, message", [
    (lambda c: c.update(lock="full"), "nothing lies flat on a ball"),
    (lambda c: c.update(on="prop.ball.top"), "a ball has no part 'top'"),
])
def test_what_a_ball_cannot_do_is_refused(change, message):
    from titere_motion.solver import support_props
    doc = spec("example_ball_seated_lateral_raise")
    change(next(c for c in doc["contacts"] if c["on"] == "prop.ball.shell"))
    assert any(message in m for m in support_props.problems(doc))


def test_a_size_no_ball_has_is_refused():
    with pytest.raises(ValueError, match="0.45 to 0.85 m across"):
        supports.geometry("b", {"kind": "ball", "diameter_m": 1.2})


def test_drawn_in_the_scene_and_on_the_sheet():
    ctx = context("example_ball_crunch", "male")
    doc = scene.export_scene(ctx.motion)
    assert sum(1 for g in doc["geoms"] if g["role"] == "prop" and g["kind"] == "sphere") == 1
    assert gate.balls(ctx, 0) and sheet._geom_color("prop.ball.shell") == sheet.ROLLER
    assert sheet.render(ctx.motion, frames=[0]).startswith(b"\x89PNG")


# ------------------------------------------------------------------ what bears on a round surface


def test_the_back_bears_on_the_ball_where_it_touches_it():
    """The patch of the upper back is flat and 18 cm wide: its corners leave a ball of 0.55 m by 2 cm while the back lies on
    it, and both judges count the site between them."""
    ctx = context("example_ball_dumbbell_press", "male")
    c = next(c for c in ctx.motion.contacts if c.site == "upper_back")
    site = ctx.site("upper_back")
    for i in range(0, ctx.motion.n, 10):
        pts = np.array([w for _, _, w in ctx.support_points(c, i)])
        assert np.linalg.norm(pts - site[i], axis=1).min() < 1e-9
    got = contact.run(ctx)["checks"]["support.upper_back@prop.ball.shell"]
    assert abs(got["worst"]) < 0.005


@pytest.mark.parametrize("profile", PROFILES)
def test_the_solver_and_the_gate_count_the_same_points(profile):
    from titere_motion.solver import problem as pm
    from titere_motion.solver.solve import Solver
    from titere_motion import resolve
    from supported import ROOTS
    ctx = context("example_ball_dumbbell_press", profile)
    solver = Solver(pm.build(resolve.resolve_slug("example_ball_dumbbell_press", ROOTS), profile))
    solver.set_active({c.key for c in solver.p.contacts})
    b = solver.kin.batch(ctx.qpos[0], perturb=False)
    ours = sorted(tuple(np.round(p.at, 4)) for p in solver.support_set(lambda body, local: b.points(body, local)[0]))
    theirs = sorted(tuple(np.round(p.at, 4)) for p in gate.points(ctx, 0))
    assert np.allclose(ours, theirs, atol=2e-4)


def test_a_press_on_a_small_ball_is_green():
    """On 0.48 m no corner of the patch was on the ball: the contact, the balance and the residual were red for it."""
    def small(doc):
        doc["props"]["ball"]["diameter"] = {"v": 0.48, "unit": "m"}
    res = changed("example_ball_dumbbell_press", small)
    assert res.qa["qa_green"], [it["target"] for it in res.infeasible["items"]][:6]


def test_a_back_that_bends_unasked_is_warned():
    """A bridge off the ball that goes up with the small of the back and not with the hips."""
    from titere_motion.gates import machines
    mo = copy.deepcopy(context("example_ball_dumbbell_press", "male").motion)
    assert {k: c["status"] for k, c in machines.steady(Context(mo)).items()} == {"steady.lumbar_flex": "PASS", "steady.thoracic_flex": "PASS"}
    mo.joints["lumbar_flex"] = mo.joints["lumbar_flex"] - np.linspace(0.0, 20.0, mo.n)
    assert machines.steady(Context(mo))["steady.lumbar_flex"]["status"] == "WARN"
