"""What holds the feet down: the examples are green and look like the exercise, the roller carries a force the body
really needs, and the same motions without it, or beyond what it may hold, are red."""

import copy

import numpy as np
import pytest
from supported import PROFILES, changed, check_green_and_steady, check_valid, context, spec, without

from titere_motion import scene, sheet
from titere_motion.gates import Context, balance, collision, contact, dynamics
from titere_motion.gates import supports as gate
from titere_motion.model import supports
from titere_motion.physics import supports as physics

EXAMPLES = ("example_anchored_sit_up", "example_kneeling_nordic_lean", "example_bench_back_extension")


@pytest.mark.parametrize("slug", EXAMPLES)
def test_example_is_valid(slug):
    check_valid(slug)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("slug", EXAMPLES)
def test_example_is_green_and_steady(slug, profile):
    check_green_and_steady(slug, profile)


# ------------------------------------------------------------------ the force that holds the feet


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("slug", EXAMPLES)
def test_the_roller_bears_a_force_the_body_needs(slug, profile):
    """Without the roller the same frames have no balance and no forces that explain them."""
    ctx = context(slug, profile)
    res = dynamics.inverse(ctx)
    peak = max(float(np.linalg.norm(f)) for h in res["holds"] for f in h.values())
    assert 50.0 < peak < gate.force_cap(ctx.model)
    for h in res["holds"]:
        for name, f in h.items():
            assert name.startswith("anchor.roller.")
    c = next(c for c in ctx.motion.contacts if c.prop == "anchor")
    worst = int(np.argmax([np.linalg.norm(h.get("anchor.roller.L", np.zeros(3))) for h in res["holds"]]))
    f = res["holds"][worst]["anchor.roller.L"]
    assert f @ ctx.support_normal(c, worst) > 0.0 and f[2] < 0.0             # it pushes, and it pushes down
    bare = Context(without(ctx.motion, c.site.split(".")[0]))
    assert balance.run(bare)["checks"]["com_support"]["status"] == "FAIL"
    assert dynamics.run(bare)["checks"]["residual_moment"]["status"] == "FAIL"


def test_a_sit_up_with_free_feet_does_not_hold():
    """Compiled without the roller, the trunk outweighs the legs."""
    def free(doc):
        del doc["props"]["anchor"]
        doc["contacts"] = [c for c in doc["contacts"] if c["on"] != "prop.anchor.roller"]
    assert not changed("example_anchored_sit_up", free).qa["qa_green"]


def test_the_hold_has_a_cap(monkeypatch):
    ctx = Context(copy.deepcopy(context("example_kneeling_nordic_lean", "male").motion))
    assert all(c["status"] == "PASS" for k, c in dynamics.run(ctx)["checks"].items() if k.startswith("hold."))
    full = supports.threshold("hold_force_max_W")
    monkeypatch.setattr(supports, "threshold", lambda key: 0.25 * full)
    low = Context(ctx.motion)
    assert dynamics.run(low)["checks"]["hold.anchor.roller.L"]["status"] == "FAIL"
    assert balance.run(low)["checks"]["com_support"]["status"] == "FAIL"


def test_a_roller_the_legs_left_holds_nothing():
    """Moved 4 cm off the shins it touches nothing: the contact fails, and so does the balance it gave."""
    mo = copy.deepcopy(context("example_kneeling_nordic_lean", "male").motion)
    mo.props["anchor"]["roller.z_m"] += 0.04
    ctx = Context(mo)
    checks = contact.run(ctx)["checks"]
    assert checks["support.shank_back.L@prop.anchor.roller"]["status"] == "FAIL"
    assert balance.run(ctx)["checks"]["com_support"]["status"] == "FAIL"


# ------------------------------------------------------------------ the region that takes the polygon's place


def square(h=0.1, z=0.0, **kw):
    return [physics.Point(0, np.array([x, y, z]), np.array([0.0, 0.0, 1.0]), **kw) for x in (-h, h) for y in (-h, h)]


def extent(poly):
    return np.round(np.array([poly.min(axis=0), poly.max(axis=0)]), 6).tolist()


def test_on_flat_ground_the_region_is_the_polygon():
    poly = physics.region(square(), 700.0, 1e9)
    assert extent(poly) == [[-0.1, -0.1], [0.1, 0.1]]


def test_a_hold_widens_it_by_what_its_cap_allows():
    """Feet held down 1 m ahead with at most half the weight move the edge behind the body back: the moment
    of the cap about the back edge over the weight."""
    hold = [physics.Point(0, np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, -1.0]), hold="h")]
    poly = physics.region(square() + hold, 700.0, 350.0)
    assert poly[:, 1].max() == pytest.approx(0.1 + 0.5 * 1.1, abs=1e-3)
    assert poly[:, 1].min() == pytest.approx(-0.1, abs=1e-3)


def test_nothing_under_the_body_has_no_region():
    down = [physics.Point(0, np.zeros(3), np.array([0.0, 0.0, -1.0]))]
    assert len(physics.region(down, 700.0, 1e9)) == 0 and len(physics.region([], 700.0, 1e9)) == 0


# ------------------------------------------------------------------ refused, drawn


@pytest.mark.parametrize("change, message", [
    (lambda c: c.update(lock="full"), "a roller is round"),
    (lambda c: c.update(phase=["down"]), "holds them the whole rep"),
    (lambda c: c.update(site=["sole.L", "sole.R"]), "takes instep, shin, shank_back, heel_back"),
    (lambda c: c.update(site=["instep.L"]), "one roller lies across both legs"),
])
def test_a_hold_that_could_not_be_used_is_refused(change, message):
    from titere_motion.solver import support_props
    doc = spec("example_anchored_sit_up")
    change(next(c for c in doc["contacts"] if c["on"] == "prop.anchor.roller"))
    assert any(message in m for m in support_props.problems(doc))


def test_a_field_it_does_not_build_is_refused():
    from titere_motion.solver import support_props
    doc = spec("example_anchored_sit_up", props={"anchor": {"kind": "foot_hold", "height": {"v": 0.1, "unit": "m"}}})
    assert any("field(s) height" in m for m in support_props.problems(doc))


def test_drawn_in_the_scene_and_on_the_sheet():
    ctx = context("example_anchored_sit_up", "male")
    doc = scene.export_scene(ctx.motion)
    n = sum(1 for g in doc["geoms"] if g["role"] == "prop" and g["kind"] == "cylinder")
    rollers = [p for prop in ctx.model.props.values() for p in prop.data.get("shapes", {})]
    assert n >= len(rollers) > 0
    assert sheet.ROLLER in {sheet._geom_color(f"prop.x.{p}") for p in rollers}
    posts = [e for e in doc["lines"] if e["name"] == "post.roller"]
    assert len(posts) == 1 and posts[0]["points"][0][1][2] == 0.0 < posts[0]["points"][0][0][2]
    assert sheet.render(ctx.motion, frames=[0]).startswith(b"\x89PNG")


def test_a_motion_without_them_reads_nothing_of_theirs():
    from solved import problem
    from titere_motion.solver.solve import Solver
    s = Solver(problem("example_pushup"))
    assert not s.special and not s.centres


# ------------------------------------------------------------------ things that do not move, in one another


def test_a_roller_under_the_legs_or_in_the_floor_is_red():
    """Set against the front of the shins of a body lying face down, the roller was under them, 2 cm in the floor."""
    mo = copy.deepcopy(context("example_kneeling_nordic_lean", "male").motion)
    checks = contact.run(Context(mo))["checks"]
    assert checks["over.shank_back.L@prop.anchor.roller"]["status"] == "PASS"
    assert collision.run(Context(mo))["checks"]["fixed"]["status"] == "PASS"
    mo.props["anchor"]["roller.z_m"] = 0.02
    checks = contact.run(Context(mo))["checks"]
    assert checks["over.shank_back.L@prop.anchor.roller"]["status"] == "FAIL"
    got = collision.run(Context(mo))["checks"]["fixed"]
    assert got["status"] == "FAIL" and got["detail"]["worst_pair"].startswith("floor|prop.anchor.roller")


def test_a_roller_level_with_the_heels_is_not_under_them():
    """Behind the heels of flat feet, which pull back against it: its push is level, and a millionth of a unit of rounding
    made the same roller over them on one frame and under them on the next."""
    import types

    def over(up):
        ctx = types.SimpleNamespace(motion=types.SimpleNamespace(n=len(up)), support_normal=lambda c, i: (0.0, -1.0, up[i]))
        return gate.over_check(ctx, types.SimpleNamespace(site="heel_back.L", on="prop.anchor.roller", active=lambda i: True))
    assert over([0.0, 1e-6, -1e-6, 1.2e-5])["status"] == "PASS"
    got = over([0.0, 0.05])
    assert got["status"] == "FAIL" and got["fail_frames"] == [[1, 1]]


def test_two_things_that_do_not_move_are_not_in_the_same_place():
    """A box where the ball is: no gate looked at two props when neither moves."""
    mo = copy.deepcopy(context("example_ball_crunch", "male").motion)
    assert collision.run(Context(mo))["checks"]["fixed"]["status"] == "PASS"
    mo.props["box"] = {"kind": "box", "height_m": 0.5, "width_m": 0.5, "length_m": 0.5}
    pos = np.tile(mo.prop_poses["ball"][0][:1] * [1.0, 1.0, 0.0] + [0.0, 0.0, 0.5], (mo.n, 1))
    mo.prop_poses["box"] = (pos, mo.prop_poses["ball"][1].copy())
    got = collision.run(Context(mo))["checks"]["fixed"]
    assert got["status"] == "FAIL" and "prop.ball.shell" in got["detail"]["worst_pair"] and "prop.box" in got["detail"]["worst_pair"]


def test_the_cap_is_on_what_the_region_caps():
    """Square to the roller in both: judged with its friction, a force the region allows was over the same cap."""
    ctx = context("example_bench_back_extension", "male")
    res = dynamics.inverse(ctx)
    c = next(c for c in ctx.motion.contacts if c.site == "shank_back.L")
    i = int(np.argmax([p.get("anchor.roller.L", 0.0) for p in res["pressed"]]))
    f, n = res["holds"][i]["anchor.roller.L"], ctx.support_normal(c, i)
    assert res["pressed"][i]["anchor.roller.L"] == pytest.approx(f @ n, rel=1e-6)
    got = dynamics.run(ctx)["checks"]["hold.anchor.roller.L"]
    assert got["worst"] == pytest.approx(f @ n, abs=0.01) and got["detail"]["with_friction_max_N"] >= got["worst"] - 0.01


@pytest.mark.parametrize("first, differs, second, kept, solves", [
    ("green", True, "green", "first", 1),         # what is green is not solved again, nor moved
    ("red", False, "green", "first", 1),          # nothing the closer way would change
    ("red", True, "green", "second", 2),
    ("red", True, "red", "first", 2)])
def test_only_a_red_motion_is_solved_the_closer_way_and_kept_if_green(monkeypatch, first, differs, second, kept, solves):
    import types

    from titere_motion import compile as compile_mod
    from titere_motion import solver
    calls = []

    def solve(res, profile, closer=False):
        calls.append(closer)
        return types.SimpleNamespace(slug="x", name="second" if closer else "first"), types.SimpleNamespace(diagnostics={"closer": differs})

    def judged(motion, sol, res):
        green = (second if motion.name == "second" else first) == "green"
        return {"solver": {}}, {"items": []}, compile_mod.EXIT_GREEN if green else compile_mod.EXIT_NOT_GREEN

    monkeypatch.setattr(solver, "compile_resolved", solve)
    monkeypatch.setattr(compile_mod, "judged", judged)
    got = compile_mod.compile_resolved(types.SimpleNamespace(doc={"slug": "x"}), "male")
    assert got.motion.name == kept and len(calls) == solves and calls[0] is False
    assert got.qa["solver"].get("closer", False) == (kept == "second")
