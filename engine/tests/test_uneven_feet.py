"""A barbell on uneven feet (a split stance, a lunge), free or on its rails: level, square, and where the body is."""

import copy
from functools import lru_cache

import numpy as np
import pytest

from titere_motion import paths, resolve
from titere_motion.model import equipment
from titere_motion.solver import poses
from titere_motion.solver import problem as pm
from titere_motion.solver.solve import Solver

ROOTS = paths.discover(None, env={})
PROFILES = ("male", "female")


def q(v, unit):
    return {"v": v, "unit": unit}


def split_doc(rail=None, on_back=True, grip="pronated"):
    """A split stance under a barbell: on the back, or hanging from the hands."""
    doc = copy.deepcopy(resolve.resolve_slug("example_split_squat", ROOTS).doc)
    doc["props"] = {"bar": {"kind": "barbell", "mass": q(25, "kg")}}
    if rail is not None:
        doc["props"]["bar"]["rail"] = {"forward": q(rail, "m")}
    doc["params"]["grip"] = {"type": grip, "half_width": q(1.8 if on_back else 1.3, "shoulder_half")}
    doc["contacts"].append({"site": ["palm_center.L", "palm_center.R"], "on": "prop.bar.shaft", "lock": "full", "phase": "all"})
    if on_back:
        doc["contacts"].append({"site": "upper_back", "on": "prop.bar.shaft", "lock": "full", "phase": "all"})
    return doc


def build(doc, profile="male"):
    return pm.build(resolve.resolve_doc(doc, ROOTS), profile)


def rows(solver, kp=None, **mode):
    solver.set_active([c.key for c in solver.p.contacts])
    solver._sel = {}
    q0 = np.array(solver.model.mj.qpos0, float)
    return solver.rows(q0, {"kp": kp, "targets": [], "prior": q0, "prior_weight": 1.0, **mode})


# ---- point 8: a rail and hands on a fixed bar in the balance of a posture with a start


def test_the_pressure_point_counts_what_the_rail_pushes(monkeypatch):
    s = Solver(build(split_doc(rail=0.0)))
    frames = [np.array(s.model.mj.qpos0, float) for _ in range(s.p.timing.n)]
    held = poses.pressure_points(s, frames)
    monkeypatch.setattr(type(s), "guide", lambda self: None)
    free = poses.pressure_points(s, frames)
    monkeypatch.undo()
    s.set_active([c.key for c in s.p.contacts])
    b = s.kin.batch(frames[0], perturb=False)
    reach = s.support_points(b)[:, 1].mean()
    most = equipment.threshold("guide_reaction_max_fraction") * s.grip_frame(b)[0][0, 2]
    assert abs(reach - free[0, 1]) > 0.01                       # the body does not stand over its feet here
    assert np.allclose(held[:, 0], free[:, 0])
    assert np.allclose(held[:, 1], free[:, 1] + np.clip(reach - free[:, 1], -most, most), atol=1e-6)


def test_hands_on_a_fixed_bar_are_part_of_the_support_of_a_body_on_its_feet():
    """As the balance gate counts them: the polygon the solver keeps the centre of mass in reaches the hands."""
    doc = split_doc()
    doc["props"] = {"rig": {"kind": "fixed_bar", "height": q(1.2, "m")}}
    doc["contacts"] = doc["contacts"][:2] + [
        {"site": ["palm_center.L", "palm_center.R"], "on": "prop.rig.bar", "lock": "full", "phase": "all"}]
    s = Solver(build(doc))
    s.set_active([c.key for c in s.p.contacts])
    s._sel, s._mode_com, s._mode_kp = {}, None, None
    q0 = np.array(s.model.mj.qpos0, float)
    for side in "LR":
        q0[s.model.qadr[f"gh_plane_of_elevation.{side}"]] = np.radians(90.0)
        q0[s.model.qadr[f"gh_elevation.{side}"]] = np.radians(80.0)
    b = s.kin.batch(q0)
    feet = np.concatenate([[b.points(bd, lc)[0] for bd, lc in s.model.patch(c.site)] for c in s.supports])[:, :2]
    hands = np.concatenate(s.hold_points(b))[:, :2]
    ahead = np.tile([0.0, 0.5 * (feet[:, 1].min() + hands[:, 1].min())], (b.size, 1))
    assert hands[:, 1].min() < feet[:, 1].min() - 0.1
    need = s._support_rows(b, ahead, 0.0, ahead)[0].r
    assert need.max() < 0.0, "between the toes and the hands is inside"
