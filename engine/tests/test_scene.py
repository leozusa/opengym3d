"""Scene bundles: a compiled motion as world transforms of every geom, for the player."""

import json
import subprocess
import sys

import jsonschema
import numpy as np
import pytest

from conftest import ENGINE, EXAMPLES
from titere_motion import compile as compile_mod
from titere_motion.gates.context import Context
from titere_motion.motion import format as motion_format
from titere_motion.paths import SCHEMA_DIR
from titere_motion.scene import dumps_scene, export_scene

HANG = EXAMPLES / "motions" / "hang_female.json"      # has a barbell prop


def load_schema(name):
    return json.loads((SCHEMA_DIR / f"{name}.schema.json").read_text())


@pytest.fixture(scope="module")
def pushup_male():
    return compile_mod.compile_target("example_pushup", "male").motion


@pytest.fixture(scope="module")
def hang():
    return motion_format.load(HANG)


def test_scene_matches_model_kinematics(pushup_male):
    scene = export_scene(pushup_male)
    ctx = Context(pushup_male)
    i = pushup_male.n // 2
    d = ctx.data(i)
    for k, g in enumerate(scene["geoms"]):
        assert np.allclose(scene["frames"]["pos"][i][k], d.geom_xpos[g["id"]], atol=1e-5)
        q = np.zeros(4)
        import mujoco
        mujoco.mju_mat2Quat(q, d.geom_xmat[g["id"]])
        assert abs(abs(np.dot(q, scene["frames"]["quat"][i][k])) - 1.0) < 1e-5


def test_scene_lists_every_body_proxy_and_prop(hang):
    scene = export_scene(hang)
    roles = {g["role"] for g in scene["geoms"]}
    assert roles == {"body", "prop", "floor"}
    assert len([g for g in scene["geoms"] if g["role"] == "body"]) == len(Context(hang).model.body_geoms)
    assert {g["segment"] for g in scene["geoms"] if g["role"] == "prop"} == {"prop.bar"}
    assert {g["kind"] for g in scene["geoms"]} <= {"capsule", "sphere", "cylinder", "box", "plane"}


def test_scene_header_and_shapes(hang):
    scene = export_scene(hang)
    assert scene["format"] == "titere.scene/1"
    assert (scene["slug"], scene["profile"], scene["n_frames"], scene["fps"]) == ("example_hang", "female", 15, 30)
    assert scene["motion_key"] == hang.motion_key and scene["stature_m"] > 1.0
    pos, quat = scene["frames"]["pos"], scene["frames"]["quat"]
    assert len(pos) == len(quat) == 15 and len(pos[0]) == len(quat[0]) == len(scene["geoms"])
    assert all(len(p) == 3 for p in pos[0]) and all(len(q) == 4 for q in quat[0])
    assert scene["phases"] == hang.to_dict()["phases"] and scene["contacts"] == hang.to_dict()["contacts"]


def test_scene_rounding(hang):
    text = dumps_scene(export_scene(hang))
    for frame in json.loads(text)["frames"]["pos"][:3]:
        for p in frame:
            assert all(round(v, 5) == v for v in p)
    for frame in json.loads(text)["frames"]["quat"][:3]:
        for q in frame:
            assert all(round(v, 6) == v for v in q)


CODE = ("import sys; from titere_motion.motion import format as f; from titere_motion.scene import *;"
        "open(sys.argv[1], 'w').write(dumps_scene(export_scene(f.load(sys.argv[2]))))")


def run_in_subprocess(out):
    subprocess.run([sys.executable, "-c", CODE, str(out), str(HANG)], check=True, cwd=ENGINE)
    return out


def test_scene_is_byte_identical_across_processes(tmp_path):
    a = run_in_subprocess(tmp_path / "a.json")
    b = run_in_subprocess(tmp_path / "b.json")
    assert a.read_bytes() == b.read_bytes() and a.stat().st_size > 1000


def test_scene_validates_against_schema(pushup_male, hang):
    for m in (pushup_male, hang):
        jsonschema.validate(json.loads(dumps_scene(export_scene(m))), load_schema("titere.scene-1"))


def test_schema_rejects_a_malformed_scene(hang):
    doc = json.loads(dumps_scene(export_scene(hang)))
    doc["geoms"][0]["role"] = "ghost"
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(doc, load_schema("titere.scene-1"))
