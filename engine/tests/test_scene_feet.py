"""The scene says where each foot is, from the model's own points; it is drawn only and touches no motion."""

import json
from functools import lru_cache

import jsonschema
import numpy as np
import pytest

from titere_motion import compile as compile_mod
from titere_motion import feet
from titere_motion.gates import Context
from titere_motion.motion import format as motion_format
from titere_motion.paths import SCHEMA_DIR
from titere_motion.scene import dumps_scene, export_scene

SCHEMA = json.loads((SCHEMA_DIR / "titere.scene-1.schema.json").read_text())


@lru_cache(maxsize=None)
def compiled(profile):
    return compile_mod.compile_target("example_back_squat", profile).motion


@lru_cache(maxsize=None)
def scene(profile):
    s = json.loads(dumps_scene(export_scene(compiled(profile))))
    jsonschema.validate(s, SCHEMA)
    return s


@pytest.mark.parametrize("profile", ["male", "female"])
def test_the_points_are_the_models_and_lie_on_the_floor_under_a_flat_foot(profile):
    ctx, shapes = Context(compiled(profile)), scene(profile)["feet"]
    for s in "LR":
        f = shapes[s]
        body = ctx.model.segments[f["body"]]
        for i in (0, 60):
            R, o = ctx.xmat[i, body].reshape(3, 3), ctx.xpos[i, body]
            for k in feet.PLANTAR:
                p = o + R @ f["points"][k]
                assert np.linalg.norm(p - ctx.site(f"{k}.{s}")[i]) < 2e-5 and abs(p[2]) < 1e-4
        mid = {k: np.array(v) for k, v in f["points"].items()}
        assert (mid["mt1_head"] - mid["mt5_head"]) @ f["medial"] > 0
        assert (mid["toe_tip"] - mid["heel_med"]) @ f["forward"] > 0.8 * f["length"]
        assert mid["heel_med"] @ f["up"] == mid["toe_tip"] @ f["up"] < 0


@pytest.mark.parametrize("profile", ["male", "female"])
def test_the_parts_name_geoms_of_their_bodies_and_the_leg_the_one_at_the_ankle(profile):
    sc = scene(profile)
    segment = {g["id"]: g["segment"] for g in sc["geoms"]}
    low = {g["id"]: g["pos"][2] for g in sc["skeleton"]["geoms"]}
    for s in "LR":
        f = sc["feet"][s]
        for part, name in ((f, "calcaneus"), (f["toes"], "toes"), (f["shank"], "tibia")):
            assert part["body"] == segment[part["geom"]] == f"{name}.{s}"
        assert low[f["shank"]["geom"]] == min(z for g, z in low.items() if segment[g] == f"tibia.{s}")


def test_a_womans_foot_is_smaller_and_the_sides_mirror_each_other():
    man, woman = scene("male")["feet"], scene("female")["feet"]
    assert woman["L"]["length"] < man["L"]["length"]
    for f in (man, woman):
        for k, p in f["L"]["points"].items():
            assert np.allclose(np.array(p) * [-1, 1, 1], f["R"]["points"][k], atol=1e-9)


def test_a_bundle_without_feet_is_still_valid():
    jsonschema.validate({k: v for k, v in scene("male").items() if k != "feet"}, SCHEMA)


def test_the_feet_leave_the_compiled_motion_alone():
    mo = compiled("male")
    before = motion_format.dumps(mo)
    export_scene(mo)
    assert motion_format.dumps(mo) == before and "feet" not in json.loads(before)
