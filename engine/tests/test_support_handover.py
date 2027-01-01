"""A contact that the next phase leaves while the body still rests on it: how far the support goes (the
round of the back, model/rolling.py), how long the contact carries (solver/weight_transfer.py) and when a
pose that gave up its targets to balance is no longer green."""

import copy
from functools import lru_cache

import numpy as np
import pytest

import handbuilt as hb
from titere_motion import compile as compile_mod
from titere_motion import paths, resolve
from titere_motion.gates import Context, targets
from titere_motion.gates.balance import balance_point, hull, signed_distance, support_points
from titere_motion.model import rolling
from titere_motion.motion import dumps, loads
from titere_motion.solver import problem as pm
from titere_motion.solver import run, weight_transfer
from titere_motion.solver.solve import Solver

ROOTS = paths.discover(None, env={})
PROFILES = ("male", "female")


def q(v, unit):
    return {"v": v, "unit": unit}


def w(v, weight):
    return {"v": v, "w": weight}


def hips_up():
    """On the back with the thighs raised, the hips curl off the floor; the arms lie beside the body and
    hold nothing, and the sacrum leaves the floor on the way up."""
    doc = copy.deepcopy(resolve.resolve_slug("example_leg_raise", ROOTS).doc)
    arms = {"shoulder_abd": w(15, 0.4), "elbow_flex": w(10, 0.4), "shoulder_flex": w(0, 0.4)}
    doc["params"] = {"rep_duration": q(6.0, "s"), "posture": "supine_free"}
    doc["contacts"] = [
        {"site": "upper_back", "on": "floor", "lock": "none", "phase": "all"},
        {"site": "lower_back", "on": "floor", "lock": "none", "phase": "all"},
        {"site": "sacrum", "on": "floor", "lock": "none", "phase": ["down"]}]
    doc["keyposes"] = {
        "down": {"targets": {**arms, "hip_flex": w(90, 0.7), "knee_flex": w(90, 0.7)}},
        "up": {"targets": {**arms, "hip_flex": w(115, 0.7), "knee_flex": w(100, 0.7), "lumbar_flex": w(36, 0.8)}}}
    doc["phases"] = [{"hold": "down", "dur": 0.05}, {"to": "up", "dur": 0.4, "ease": "smooth"},
                     {"hold": "up", "dur": 0.05}, {"to": "down", "dur": 0.45, "ease": "smooth"},
                     {"hold": "down", "dur": 0.05}]
    return doc


def lean_back():
    """Sitting on the floor, leaning back on the hands; they leave the floor as the trunk comes up."""
    doc = copy.deepcopy(resolve.resolve_slug("example_seated_forward_fold", ROOTS).doc)
    doc["contacts"].append({"site": ["palm_center.L", "palm_center.R"], "on": "floor", "lock": "position",
                            "phase": ["lean"], "at": {"forward": q(-0.25, "H"), "lateral": q(1.1, "shoulder_half")}})
    legs = {"knee_flex": w(8, 0.6), "elbow_flex": w(10, 0.4)}
    doc["keyposes"] = {"lean": {"targets": {**legs, "trunk_incl": w(-35, 0.7)}},
                       "upright": {"targets": {**legs, "trunk_incl": w(0, 0.7), "shoulder_flex": w(40, 0.5)}}}
    doc["phases"] = [{"hold": "lean", "dur": 0.05}, {"to": "upright", "dur": 0.25, "ease": "smooth"},
                     {"hold": "upright", "dur": 0.4}, {"to": "lean", "dur": 0.25, "ease": "smooth"},
                     {"hold": "lean", "dur": 0.05}]
    return doc


def build(doc, profile):
    return pm.build(resolve.resolve_doc(doc, ROOTS), profile)


@lru_cache(maxsize=None)
def hips_up_compiled(profile):
    return compile_mod.compile_resolved(resolve.resolve_doc(hips_up(), ROOTS), profile)


# ---- the round of the back


def test_a_bent_back_rolls_between_its_patches_and_a_straight_one_does_not():
    s = Solver(build(hips_up(), "male"))
    at = s.model.qadr
    c = next(c for c in s.supports if c.site == "lower_back")
    stay = [x.key for x in s.supports if x.site != "sacrum"]

    def roll(pelvis, lumbar, lift=0.0):
        """Lying with the chest level, the pelvis tilted back and the lumbar segment the rest of the bend."""
        x = np.array(s.model.mj.qpos0, float)
        half = np.radians(-90.0 - pelvis) / 2.0
        x[3:7] = np.cos(half), np.sin(half), 0.0, 0.0
        x[at["lumbar_flex"]], x[at["thoracic_flex"]] = np.radians(lumbar), np.radians(pelvis - lumbar)
        b = s.kin.batch(x, perturb=False)              # laid on the floor: out of reach of it nothing bears
        x[2] -= min(b.points(bd, lc)[0, 2] for site in ("sacrum", "lower_back") for bd, lc in s.model.patch(site)) - lift
        b = s.kin.batch(x, perturb=False)
        pts, on, bend = s.roll_points(b, c, stay)
        edges = [np.stack([b.points(bd, lc)[0] for bd, lc in s.model.patch(site)]) for site in ("sacrum", "lower_back")]
        # the share of the way from the sacrum's upper edge (its largest y, toward the head) to the other's lower one
        a, e = edges[0][:, 1].max(), edges[1][:, 1].min()
        return bool(on[0]), float(bend[0]), (pts[0, 0, 1] - a) / (e - a)

    assert not roll(0.0, 0.0)[0] and not roll(5.0, 10.0)[0]
    on, bend, share = roll(15.0, 30.0)
    assert not roll(15.0, 30.0, lift=0.05)[0]           # 5 cm over the floor the arc touches nothing
    assert on and bend == pytest.approx(30.0, abs=0.5) and share == pytest.approx(0.5, abs=0.02)
    assert roll(25.0, 30.0)[2] > 0.8 and roll(5.0, 30.0)[2] < 0.2
    # with the sacrum's own contact active the two patches bear and the roll adds nothing
    assert s.roll_points(s.kin.batch(np.array(s.model.mj.qpos0, float), perturb=False), c,
                         [x.key for x in s.supports]) is None


@pytest.mark.parametrize("profile", PROFILES)
def test_hips_curl_off_the_floor_without_the_hands(profile):
    """The pose before was balanced over the back alone: hips at 110 deg, knees at 45, the arms up at 80."""
    res = hips_up_compiled(profile)
    assert res.exit_code == 0, [it["target"] for it in res.infeasible["items"]][:6]
    ctx = Context(res.motion)
    m, i = ctx.measures(), res.motion.keypose_frames()["down"][0]
    assert abs(m["hip_flex.L"][i] - 90) < 10 and abs(m["knee_flex.L"][i] - 90) < 15
    assert abs(m["shoulder_abd.L"][i] - 15) < 12
    up = res.motion.keypose_frames()["up"][0]
    lift = [min(p[2] for p in ctx.patch_points("sacrum", k)) for k in (i, up)]
    assert lift[0] < 0.01 and lift[1] > 0.015


# ---- a contact goes on carrying


def test_a_contact_carries_until_the_body_balances_without_it():
    """Leaning back on the hands the body cannot balance on its seat: the trunk stayed up at 0 deg."""
    p = build(lean_back(), "female")
    s = Solver(p)
    Q = run.solve_keyposes(s)
    assert weight_transfer.worst_miss(s, Q["lean"], {"trunk_incl": p.keyposes["lean"]["trunk_incl"]}) < 15
    palms = [c for c in p.contacts if c.site.startswith("palm_center.")]
    out = next(sp for sp in p.timing.spans if sp.name == "to" and sp.source == "lean")
    back = next(sp for sp in p.timing.spans if sp.name == "to" and sp.keypose == "lean")
    for c in palms:
        k = p.carry[out.start][c.key]
        assert 0.3 * (out.end - out.start) < k < out.end - out.start
        assert p.contact_active(c, out.start + k - 1) and not p.contact_active(c, out.start + k)
        k = p.carry[back.start][c.key]
        assert p.contact_active(c, back.end - k) and not p.contact_active(c, back.end - k - 1)
    # the centre of mass is asked over the seat and the feet little by little, all of it at the release
    lack = [v[1] for _, v in sorted(weight_transfer.handover(s, Q).items()) if _ <= out.end]
    assert lack == sorted(lack, reverse=True) and lack[0] > 0.02 and lack[-1] < 0.002


def test_the_same_two_keyposes_at_another_pace_carry_their_own_frames():
    """The frames of the first transition were used for every one between the same keyposes."""
    doc = lean_back()
    doc["phases"] = [{"hold": "lean", "dur": 0.05}] + [x for up, back, rest in ((0.25, 0.2, 0.05), (0.15, 0.2, 0.05)) for x in (
        {"to": "upright", "dur": up, "ease": "smooth"}, {"hold": "upright", "dur": 0.025},
        {"to": "lean", "dur": back, "ease": "smooth"}, {"hold": "lean", "dur": rest - 0.025})]
    doc["phases"][-1]["dur"] = 0.05
    p = build(doc, "female")
    run.solve_keyposes(Solver(p))
    spans = [sp for sp in p.timing.spans if sp.name == "to" and sp.source == "lean"]
    assert len(spans) == 2
    share = [max(p.carry[sp.start].values()) / (sp.end - sp.start) for sp in spans]
    assert share[0] == pytest.approx(share[1], abs=0.1) and share[1] < 1.0


def test_a_step_that_costs_no_target_is_released_at_once():
    p = pm.build(resolve.resolve_slug("example_reverse_lunge", ROOTS), "male")
    run.solve_keyposes(Solver(p))
    assert p.carry == {}


# ---- far from a declared target is not green


def squat_asking(v, weight):
    mo = loads(dumps(hb.squat("male")))                    # knee 100 at the bottom keypose
    mo.targets = {"bottom": {"knee_flex": {"unit": "deg", "v": v, "w": weight}}}
    return targets.run(Context(mo))["checks"]["bottom.knee_flex"]


@pytest.mark.parametrize("v, weight, status", [(120.0, 0.7, "WARN"), (130.0, 0.7, "FAIL"), (135.0, 0.4, "WARN"),
                                               (142.0, 0.4, "FAIL"), (142.0, 0.05, "FAIL")])
def test_a_weighted_target_missed_by_far_fails(v, weight, status):
    c = squat_asking(v, weight)
    assert c["status"] == status
    assert ("infeasible" in c) == (status == "FAIL")


def test_the_solver_reports_a_weighted_target_missed_by_far_as_blocking(monkeypatch):
    from titere_motion.solver import run as run_mod
    p = build(hips_up(), "male")
    s = Solver(p)
    Q = run_mod.solve_keyposes(s)
    p.keyposes["down"]["knee_flex"].v = 20.0                                     # 65 deg from where it is
    from titere_motion.solver.solve import Solution
    sol = Solution(frames=[Q["down"].copy() for _ in range(p.timing.n)], keyposes=Q, anchors=dict(s.anchors),
                   measured={}, items=[], diagnostics={})
    items = {it["target"]: it for it in run_mod.audit(s, sol)}
    assert items["target:down.knee_flex"]["blocking"] is True
    near = items.get("target:down.hip_flex")
    assert near is None or near["blocking"] is False


@pytest.mark.parametrize("profile", PROFILES)
def test_the_gate_counts_the_roll_as_support(profile):
    """On the frames the hips leave the floor the centre of mass is below the lower back's patch."""
    res = hips_up_compiled(profile)
    ctx = Context(res.motion)
    sacrum = next(c for c in res.motion.contacts if c.site == "sacrum")
    off = [i for i in range(res.motion.n) if not sacrum.active(i)]
    assert off
    for i in off[::5]:
        sp = support_points(ctx, i)
        assert signed_distance(balance_point(ctx, i), hull(sp[:, :2])) >= 0.02
    assert set(rolling.table()) == {"lower_back"}


@pytest.mark.parametrize("v, status", [(110.0, "PASS"), (150.0, "WARN"), (215.0, "FAIL")])
def test_a_joint_that_covers_little_of_the_way_it_is_asked_fails(v, status):
    """A curl asked from 20 to 125 deg went to 49 and was green: each keypose alone is a preference missed."""
    mo = loads(dumps(hb.squat("male")))                    # the knees go from 0 to 100 deg
    mo.targets = {"top": {"knee_flex": {"unit": "deg", "v": 0.0, "w": 0.1}},
                  "bottom": {"knee_flex": {"unit": "deg", "v": v, "w": 0.1}}}
    c = targets.run(Context(mo))["checks"]["travel.knee_flex"]
    assert c["status"] == status and c["detail"]["covered_deg"] == pytest.approx(100.0, abs=3.0)
    mo.targets["bottom"]["knee_flex"]["v"] = 10.0          # a small way is not judged
    assert "travel.knee_flex" not in targets.run(Context(mo))["checks"]
    # the plane of elevation is a direction: near overhead a small move of the arm turns it round
    mo.targets["top"]["shoulder_plane"], mo.targets["bottom"]["shoulder_plane"] = ({"unit": "deg", "v": x, "w": 0.1} for x in (90.0, 60.0))
    assert not any(k.startswith("travel.shoulder_plane") for k in targets.run(Context(mo))["checks"])
    # a posture set 20 deg apart that stays where it was is worth a warning, no more
    mo.targets["top"]["elbow_flex"], mo.targets["bottom"]["elbow_flex"] = ({"unit": "deg", "v": x, "w": 0.1} for x in (0.0, 20.0))
    assert targets.run(Context(mo))["checks"]["travel.elbow_flex"]["status"] == "WARN"
    # an angle set by hand is hard: met or missed by itself, no part of a way
    mo.targets["bottom"]["elbow_flex"] = {"unit": "deg", "v": 60.0}
    assert "travel.elbow_flex" not in targets.run(Context(mo))["checks"]
