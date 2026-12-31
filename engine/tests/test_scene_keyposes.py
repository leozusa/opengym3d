"""The keypose list of a scene bundle: the edit points of one rep, in order, the same for both profiles."""

import json

import jsonschema
import pytest

from titere_motion import compile as compile_mod
from titere_motion import resolve
from titere_motion.paths import SCHEMA_DIR
from titere_motion.scene import added_keyposes, dumps_scene, export_scene


@pytest.fixture(scope="module")
def motions():
    return {p: compile_mod.compile_target("example_pushup", p).motion for p in ("male", "female")}


def test_both_profiles_give_the_same_names_and_frames(motions):
    kp = {p: export_scene(m)["keyposes"] for p, m in motions.items()}
    assert [(k["name"], k["kind"]) for k in kp["male"]] == [
        ("top", "hold"), ("bottom", "end_of_to"), ("bottom", "hold"), ("top", "end_of_to"), ("top", "hold")]
    assert [(k["name"], k["frames"]) for k in kp["male"]] == [(k["name"], k["frames"]) for k in kp["female"]]
    m = motions["male"]
    for k, ph in zip(kp["male"], m.phases):
        a, b = ph.frames
        assert k["frames"] == ([a, b] if k["kind"] == "hold" else [b, b])


def test_spec_keyposes_are_confirm_and_the_rep_ends_never(motions):
    kp = export_scene(motions["male"])["keyposes"]
    assert all(k["origin"] == "spec" for k in kp)
    assert [k["removable"] for k in kp] == ["never", "confirm", "confirm", "never", "never"]


def test_added_keypose_is_added_and_free(motions):
    kp = export_scene(motions["male"], added={"bottom"})["keyposes"]
    b = [k for k in kp if k["name"] == "bottom"]
    assert b and all(k["origin"] == "added" and k["removable"] == "free" for k in b)
    assert kp[0]["origin"] == "spec" and kp[0]["removable"] == "never"


def test_added_keyposes_from_provenance():
    prov = {"/keyposes/mid": {"layer": "overlay"}, "/keyposes/mid/targets": {"layer": "overlay"},
            "/keyposes/top": {"layer": "template"}, "/phases": {"layer": "overlay"}}
    assert added_keyposes(prov) == {"mid"}


def test_added_keyposes_matches_only_the_exact_pointer():
    prov = {"/keyposes/bottom/targets/knee_flex/by_profile/male": {"layer": "overlay"},
            "/keyposes/bottom/targets": {"layer": "overlay"},
            "/keyposes/edit_1": {"layer": "overlay"},
            "/keyposes/edit_2": {"layer": "template"},
            "/keyposes": {"layer": "overlay"}}
    assert added_keyposes(prov) == {"edit_1"}


def test_deterministic_and_schema_valid(motions):
    sc = export_scene(motions["male"])
    assert dumps_scene(sc) == dumps_scene(export_scene(motions["male"]))
    schema = json.loads((SCHEMA_DIR / "titere.scene-1.schema.json").read_text())
    jsonschema.validate(json.loads(dumps_scene(sc)), schema)
    assert "keyposes" in schema["required"]
    bad = json.loads(dumps_scene(sc))
    bad["keyposes"][0]["removable"] = "maybe"
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, schema)
