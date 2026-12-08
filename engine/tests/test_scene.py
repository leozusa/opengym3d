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


# ------------------------------------------------------------------ series, corridors, issues, muscles

import handbuilt as hb                                    # noqa: E402
from types import SimpleNamespace                         # noqa: E402

from titere_motion import report                          # noqa: E402


@pytest.fixture(scope="module")
def pushup_male_qa(pushup_male):
    return report.evaluate(pushup_male)


@pytest.fixture(scope="module")
def qa_with_fail():
    """The designed bad case: a barbell resting at knee height between the legs."""
    motion = hb.bar_through_knees("male")
    return SimpleNamespace(motion=motion, qa=report.evaluate(motion))


def test_series_cover_every_measure_and_hinge_dof(pushup_male):
    scene = export_scene(pushup_male)
    ctx = Context(pushup_male)
    assert set(ctx.measures()) | set(ctx.model.dof_names) == set(scene["series"])
    for name, s in scene["series"].items():
        assert s["unit"] in ("deg", "H") and len(s["values"]) == pushup_male.n, name
    assert scene["series"]["knee_flex.L"]["unit"] == "deg" and scene["series"]["hip_height"]["unit"] == "H"
    assert np.allclose(scene["series"]["knee_flex.L"]["values"], ctx.measures()["knee_flex.L"], atol=1e-3)


def test_series_undefined_values_are_null(pushup_male):
    text = dumps_scene(export_scene(pushup_male))        # allow_nan=False: no NaN may survive
    assert "NaN" not in text


def test_issues_come_from_non_pass_checks_with_frame_ranges(qa_with_fail):
    scene = export_scene(qa_with_fail.motion, qa_with_fail.qa)
    fail = [x for x in scene["issues"] if x["status"] == "FAIL"]
    assert any(x["family"] == "collision" for x in fail)
    assert all(a <= b for x in fail for a, b in x["frames"])
    coll = next(x for x in fail if x["family"] == "collision")
    assert coll["check"] == "prop.bar" and coll["frames"] == [[0, 4]] and coll["unit"]
    assert {"prop.bar", "femur.L"} <= set(coll["segments"]) or "femur.R" in coll["segments"]
    inf = [x for x in scene["issues"] if x["family"] == "infeasible"]
    assert inf and all(x["status"] == "FAIL" and x["priority"] and x["frames"] for x in inf)
    assert {x["check"] for x in inf} == {i["target"] for i in qa_with_fail.qa["infeasible"]["items"]}


def test_issues_are_sorted_fail_before_warn_then_family_and_check(qa_with_fail):
    issues = export_scene(qa_with_fail.motion, qa_with_fail.qa)["issues"]
    key = [(0 if x["status"] == "FAIL" else 1, x["family"], x["check"]) for x in issues]
    assert key == sorted(key)
    qa = json.loads(json.dumps(qa_with_fail.qa))
    qa["gates"]["dynamics"]["checks"]["end_stops"].update(status="WARN", warn_frames=[[1, 2]])
    issues = export_scene(qa_with_fail.motion, qa)["issues"]
    warn = [x for x in issues if x["status"] == "WARN"]
    assert warn and warn[0]["frames"] == [[1, 2]]
    assert issues.index(warn[0]) > max(i for i, x in enumerate(issues) if x["status"] == "FAIL")


def test_no_qa_no_issues(hang):
    assert export_scene(hang)["issues"] == []


def test_export_refuses_a_qa_of_another_motion(hang, qa_with_fail):
    with pytest.raises(ValueError, match="motion_key"):
        export_scene(hang, {**qa_with_fail.qa, "motion_key": "sha256:other"})


def test_corridors_follow_rom_gate(pushup_male, pushup_male_qa):
    scene = export_scene(pushup_male, pushup_male_qa)
    assert scene["corridors"]            # every corridor measure also has a series
    assert set(scene["corridors"]) <= set(scene["series"])
    for name, runs_ in scene["corridors"].items():
        for a, b, lo, hi in runs_:
            assert 0 <= a <= b < pushup_male.n and lo <= hi, name
        # consecutive runs never repeat the same bounds back to back
        for r, s in zip(runs_, runs_[1:]):
            assert not (s[0] == r[1] + 1 and s[2:] == r[2:]), name


def test_corridor_bounds_match_the_gate(pushup_male):
    from titere_motion.gates import rom
    meas = Context(pushup_male).measures()
    scene = export_scene(pushup_male)
    for key, (_fam, frames, _w, names) in rom.corridors(pushup_male, meas).items():
        for nm in names:
            for i, (lo, hi, _at) in frames.items():
                run = [r for r in scene["corridors"][nm] if r[0] <= i <= r[1]]
                assert run and run[0][2] <= lo + 1e-3 and run[0][3] >= hi - 1e-3, (key, nm, i)


def test_muscle_groups_are_generic_names(pushup_male):
    names = {g["group"] for ph in export_scene(pushup_male)["muscles"] for g in ph["groups"]}
    assert names and not any(n.isupper() for n in names)      # no all-caps product codes


def test_muscle_groups_per_phase(pushup_male):
    from titere_motion import muscles
    scene = export_scene(pushup_male)
    assert [m["phase"] for m in scene["muscles"]] == list(range(len(pushup_male.phases)))
    for ph in scene["muscles"]:
        for g in ph["groups"]:
            assert muscles.is_muscle(g["group"]) and g["segments"] and g["direction"][-1] in "+-"
            assert set(g["segments"]) <= set(Context(pushup_male).model.segments)


def test_muscle_table_maps_the_squat_knee_to_quadriceps():
    from titere_motion.scene import muscle_table
    e = muscle_table()["entries"]["knee_flex-"]
    assert {"group": "quadriceps", "segment": "femur"} in e["groups"] and e["source"]
    assert all(v["source"] for v in muscle_table()["entries"].values())


def test_squat_descent_loads_the_quadriceps_and_hip_extensors():
    squat = hb.squat("male")
    groups = {(g["group"], g["direction"]) for ph in export_scene(squat)["muscles"] for g in ph["groups"]}
    assert ("quadriceps", "knee_flex-") in groups and ("gluteus_maximus", "hip_flex-") in groups


def test_scene_with_new_keys_validates_and_is_stable(pushup_male, pushup_male_qa):
    doc = json.loads(dumps_scene(export_scene(pushup_male, pushup_male_qa)))
    jsonschema.validate(doc, load_schema("titere.scene-1"))
    assert dumps_scene(export_scene(pushup_male, pushup_male_qa)) == dumps_scene(export_scene(pushup_male, pushup_male_qa))
