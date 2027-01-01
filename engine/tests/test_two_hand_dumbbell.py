"""One dumbbell in both hands: held by its end or as a goblet."""

import copy
import json
from functools import lru_cache

import mujoco
import numpy as np
import pytest
from conftest import ENGINE

from titere_motion import compile as compile_mod
from titere_motion import hands, paths, resolve, validate
from titere_motion.gates import Context, collision, contact, dynamics
from titere_motion.model.mjcf import prop_geometry
from titere_motion.solver import problem as pm
from titere_motion.solver.solve import Solver

ROOTS = paths.discover(None, env={})
PROFILES = ("male", "female")
EXAMPLES = ("example_dumbbell_goblet_squat", "example_dumbbell_overhead_extension", "example_dumbbell_pullover_both_hands")
G = 9.81


@lru_cache(maxsize=None)
def compiled(slug, profile):
    return compile_mod.compile_target(slug, profile)


def changed(slug, change):
    res = copy.deepcopy(resolve.resolve_slug(slug, ROOTS))
    change(res.doc)
    return res


def at(mo, kp):
    return mo.keypose_frames()[kp][0]


def db(**cfg):
    return prop_geometry("db", {"kind": "dumbbell", "mass_kg": 12, **cfg})


def test_the_dumbbell_hangs_from_its_upper_head():
    plain, end, goblet = db(), db(hold="end", hands="LR"), db(hold="goblet", hands="LR")
    parts = {n: (np.array(w), r) for n, _, w, r in end["geoms"]}
    assert parts["head.a"][0][:, 2].min() == 0.0 and parts["head.b"][0][:, 2].max() == pytest.approx(-0.13)
    assert end["com"][2] == pytest.approx(-0.065) and goblet["com"][2] < 0
    width = {n: np.ptp(np.array(w)[:, 0]) for n, _, w, _ in plain["geoms"]}
    assert np.ptp(parts["head.a"][0][:, 2]) == pytest.approx(width["head.a"])      # the same dumbbell, stood up
    for s, sg in (("L", 1.0), ("R", -1.0)):
        p, a = goblet["grips"][s]
        assert p[0] * sg > 0 and a[2] > 0 and a[0] * sg > 0


@pytest.mark.parametrize("slug", EXAMPLES)
def test_example_is_valid(slug):
    rep = validate.validate_file(ENGINE / "examples" / "specs" / f"{slug}.json", ROOTS)
    assert rep.ok and not rep.warnings, rep.errors + rep.warnings


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("slug", EXAMPLES)
def test_example_compiles_qa_green(slug, profile):
    res = compiled(slug, profile)
    assert res.exit_code == 0 and res.qa["qa_green"], [it["target"] for it in res.infeasible["items"]][:6]


@pytest.mark.parametrize("profile", PROFILES)
def test_goblet_squat_goes_deep_with_the_dumbbell_at_the_chest(profile):
    ctx = Context(compiled("example_dumbbell_goblet_squat", profile).motion)
    m = ctx.measures()
    assert m["knee_flex.L"][at(ctx.motion, "bottom")] > 100 and m["trunk_incl"].max() < 25
    gap = ctx.body_pos("thorax")[:, 1] - ctx.prop_com("db")[:, 1]
    assert np.all((gap > 0.1) & (gap < 0.35))


@pytest.mark.parametrize("profile", PROFILES)
def test_overhead_extension_goes_behind_the_head_and_the_dumbbell_hangs_plumb(profile):
    mo = compiled("example_dumbbell_overhead_extension", profile).motion
    ctx = Context(mo)
    m, i, j = ctx.measures(), at(mo, "bottom"), at(mo, "top")
    pos = mo.prop_poses["db"][0]
    head = ctx.body_pos("head")
    assert pos[i, 1] - head[i, 1] > 0.08 and pos[j, 2] - pos[i, 2] > 0.15
    assert m["elbow_flex.L"][i] > 95 and m["elbow_flex.L"][j] < 30
    assert m["shoulder_abd.L"].min() > 150 and np.all(np.abs(m["trunk_incl"]) < 6)
    d = pos - ctx.prop_com("db")
    assert np.allclose(d[:, 2], np.linalg.norm(d, axis=1), atol=1e-9)


@pytest.mark.parametrize("profile", PROFILES)
def test_pullover_travels_from_over_the_chest_to_behind_the_head(profile):
    mo = compiled("example_dumbbell_pullover_both_hands", profile).motion
    ctx = Context(mo)
    m, i, j = ctx.measures(), at(mo, "bottom"), at(mo, "top")
    assert m["shoulder_flex.L"][i] > 155 and m["shoulder_flex.L"][j] < 95
    assert np.all((m["elbow_flex.L"] > 10) & (m["elbow_flex.L"] < 35))
    assert mo.prop_poses["db"][0][i, 1] > ctx.body_pos("head")[i, 1] + 0.1


def test_its_weight_is_counted_once_and_carried_by_both_hands():
    mo = compiled("example_dumbbell_goblet_squat", "male").motion
    ctx = Context(mo)
    f = dynamics.inverse(ctx)["loads"][0]["db"]["force_on_body"]
    assert sum(np.array(v) for v in f.values()) == pytest.approx([0, 0, -16 * G], abs=1e-6)
    s = Solver(pm.build(resolve.resolve_slug("example_dumbbell_goblet_squat", ROOTS), "male"))
    assert s.bar == "db" and s.dumbbells == []
    b = s.kin.batch(ctx.qpos[0], perturb=False)
    want = (ctx.com[0] * ctx.model.body_mass + 16 * ctx.prop_com("db")[0]) / (ctx.model.body_mass + 16)
    assert np.allclose(s.system_com(b)[0], want, atol=1e-6)


def test_a_palm_turned_from_the_head_fails():
    import dataclasses
    mo = compiled("example_dumbbell_overhead_extension", "male").motion
    assert contact.run(Context(mo))["checks"]["palms_face.db"]["status"] == "PASS"
    bent = dataclasses.replace(mo, joints={**mo.joints, **{f"wrist_flex.{s}": np.asarray(mo.joints[f"wrist_flex.{s}"]) + 40.0 for s in "LR"}})
    assert contact.run(Context(bent))["checks"]["palms_face.db"]["status"] == "FAIL"


def test_the_hands_are_drawn_open_under_the_head():
    out = hands.states(Context(compiled("example_dumbbell_overhead_extension", "male").motion))
    assert {e["state"] for s in "LR" for e in out[s]} == {"open"}


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("slug", EXAMPLES)
def test_the_dumbbell_touches_neither_the_head_nor_the_forearms(slug, profile):
    """Green with its lower head 8 mm inside the skull (overhead) and the forearms (pullover)."""
    ctx = Context(compiled(slug, profile).motion)
    m, ft = ctx.model, np.zeros(6)
    for i in range(ctx.motion.n):
        d = ctx.data(i)
        for part in m.props["db"].geoms.values():
            for g, seg in m.body_geoms:
                if seg == "head" or seg.startswith("ulna."):
                    assert mujoco.mj_geomDistance(m.mj, d, part, g, 0.05, ft) >= 0.0, (i, seg)


def test_a_dumbbell_in_the_head_fails_whatever_holds_it():
    import dataclasses
    mo = compiled("example_dumbbell_overhead_extension", "male").motion
    assert collision.run(Context(mo))["checks"]["prop.db"]["status"] == "PASS"
    bent = dataclasses.replace(mo, joints={**mo.joints, "cervical_flex": np.asarray(mo.joints["cervical_flex"]) - 4.0})
    d = collision.run(Context(bent))["checks"]["prop.db"]
    assert d["status"] == "FAIL" and "skull" in d["detail"]["worst_pair"] and d["residual"] < 0.0099       # the plain limit let it in
    assert collision.dumbbell_limit({}, "head") == 0.0 and collision.dumbbell_limit({}, "ulna.L") is None


def hold(value):
    return lambda doc: doc["props"]["db"].update(hold=value) if value else doc["props"]["db"].pop("hold")


def left_only(doc):
    doc["contacts"][-1]["site"] = "palm_center.L"


def at_part(part):
    return lambda doc: doc["contacts"][-1].update(on=f"prop.db.{part}")


def locks_differ(doc):
    c = doc["contacts"].pop()
    doc["contacts"] += [{**c, "site": "palm_center.L", "lock": "position"}, {**c, "site": "palm_center.R", "lock": "full"}]


@pytest.mark.parametrize("change, message", [
    (at_part("banana"), "both palms on prop.db.head, not prop.db.banana"),
    (at_part("handle"), "both palms on prop.db.head, not prop.db.handle"),
    (locks_differ, "its two contacts have different locks"),
    (hold(None), "both palms hold this dumbbell; say how with hold"),
    (hold("handle"), "both palms hold this dumbbell; say how with hold"),
    (hold("side"), "hold: one of handle, end, goblet"),
    (left_only, "takes both hands on the dumbbell"),
    (lambda doc: (hold("goblet")(doc), doc["contacts"][-1].update(lock="position")), "a goblet hold cannot swing"),
])
def test_a_hold_that_does_not_fit_is_refused_by_the_solver_and_validate(change, message, tmp_path):
    slug = "example_dumbbell_overhead_extension"
    with pytest.raises(pm.ProblemError, match=message):
        pm.build(changed(slug, change), "male")
    doc = json.loads((ENGINE / "examples" / "specs" / f"{slug}.json").read_text())
    change(doc)
    f = tmp_path / f"{slug}.json"
    f.write_text(json.dumps(doc))
    rep = validate.validate_file(f, ROOTS)
    assert not rep.ok and any(message in e for e in rep.errors), rep.errors
