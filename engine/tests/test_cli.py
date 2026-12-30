"""python -m titere_motion validate|resolve, spec discovery, and the public examples."""

import json
import os
import subprocess
import sys

import pytest

from conftest import ENGINE, EXAMPLES, SPEC, TPL_BASE, TPL_CHILD
from titere_motion import paths

INVALID = EXAMPLES / "invalid"
EXPECTED = json.loads((EXAMPLES / "invalid_expected.json").read_text())


def run(*args, env=None, cwd=ENGINE):
    e = {k: v for k, v in os.environ.items() if k != "TITERE_SPECS_DIR"}
    e.update(env or {})
    return subprocess.run([sys.executable, "-m", "titere_motion", *map(str, args)],
                          capture_output=True, text=True, cwd=cwd, env=e)


def test_public_examples_validate():
    files = sorted((EXAMPLES / "specs").glob("*.json")) + sorted((EXAMPLES / "corrections").glob("*.jsonl"))
    files += sorted(paths.PACKAGE_TEMPLATES.glob("*.json"))
    assert len(files) >= 5
    out = run("validate", *files)
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout.count("ok ") == len(files)


def test_every_invalid_example_is_listed_with_its_reason():
    on_disk = {p.name for p in INVALID.glob("*.json")}
    assert on_disk == set(EXPECTED)
    assert len(on_disk) >= 10


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_invalid_example_fails_for_its_stated_reason(name):
    out = run("validate", INVALID / name)
    assert out.returncode == 1, out.stdout
    assert EXPECTED[name] in out.stdout, out.stdout
    assert out.stdout.count("  error:") == 1, out.stdout     # fails for that one reason only


def test_validate_mixed_batch_exit_code():
    out = run("validate", EXAMPLES / "specs" / "example_deadlift.json", INVALID / sorted(EXPECTED)[0])
    assert out.returncode == 1
    assert "ok " in out.stdout and "FAIL " in out.stdout


def test_validate_missing_file():
    out = run("validate", "nope.json")
    assert out.returncode == 1 and "FAIL nope.json" in out.stdout


def test_resolve_public_example_without_private_specs():
    out = run("resolve", "example_deadlift")
    assert out.returncode == 0, out.stderr
    doc = json.loads(out.stdout)
    assert doc["resolved"]["slug"] == "example_deadlift"
    assert doc["templates"][0]["ref"] == "hinge.barbell_floor@1"
    assert set(doc["motion_key"]) == {"male", "female"}
    assert doc["provenance"]["/slug"]["layer"] == "spec"
    # the public example ships an overlay op
    assert any(p["layer"] == "overlay" for p in doc["provenance"].values())


def write_root(tmp_path):
    root = tmp_path / "private"
    for t in (TPL_BASE, TPL_CHILD):
        (root / "templates").mkdir(parents=True, exist_ok=True)
        (root / "templates" / f"{t['template']}@{t['version']}.json").write_text(json.dumps(t))
    (root / "specs").mkdir()
    (root / "specs" / "demo_squat.json").write_text(json.dumps(SPEC))
    return root


def test_resolve_finds_specs_via_flag_and_env(tmp_path):
    root = write_root(tmp_path)
    assert run("resolve", "demo_squat").returncode == 1
    assert run("resolve", "demo_squat", "--specs-dir", root).returncode == 0
    assert run("resolve", "demo_squat", env={"TITERE_SPECS_DIR": str(root)}).returncode == 0


def test_flag_beats_env(tmp_path):
    root = write_root(tmp_path)
    out = run("resolve", "demo_squat", "--specs-dir", root, env={"TITERE_SPECS_DIR": str(tmp_path / "nowhere")})
    assert out.returncode == 0, out.stderr


def test_missing_specs_dir_is_an_error(tmp_path):
    out = run("resolve", "x", "--specs-dir", tmp_path / "nowhere")
    assert out.returncode == 1 and "specs dir not found" in out.stderr


def test_submodule_location_is_used_when_present(tmp_path, monkeypatch):
    root = write_root(tmp_path)
    monkeypatch.delenv("TITERE_SPECS_DIR", raising=False)
    monkeypatch.setattr(paths, "SUBMODULE", root)
    found = paths.discover(None)
    assert found[0].path == root and found[-1].path == EXAMPLES


def test_absent_or_empty_submodule_is_ignored(tmp_path, monkeypatch):
    monkeypatch.delenv("TITERE_SPECS_DIR", raising=False)
    monkeypatch.setattr(paths, "SUBMODULE", tmp_path / "empty")
    (tmp_path / "empty").mkdir()
    assert [r.path for r in paths.discover(None)] == [EXAMPLES]


def test_resolve_unknown_slug():
    out = run("resolve", "does_not_exist")
    assert out.returncode == 1 and "no spec named 'does_not_exist'" in out.stderr


def test_validate_infers_the_root_from_the_spec_path(tmp_path):
    root = write_root(tmp_path)
    out = run("validate", root / "specs" / "demo_squat.json")
    assert out.returncode == 0, out.stdout


def test_extension_blocks_are_checked_against_the_roots_schemas(tmp_path):
    root = write_root(tmp_path)
    spec = dict(SPEC, x_vendor={"code": 5})
    (root / "specs" / "demo_squat.json").write_text(json.dumps(spec))
    (root / "schemas").mkdir()
    (root / "schemas" / "x_vendor.schema.json").write_text(json.dumps(
        {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object",
         "properties": {"code": {"type": "string"}}, "required": ["code"]}))
    out = run("validate", root / "specs" / "demo_squat.json")
    assert out.returncode == 1 and "x_vendor" in out.stdout and "is not of type 'string'" in out.stdout


# ------------------------------------------------------------------ scene

HANG_MOTION = EXAMPLES / "motions" / "hang_female.json"


def test_cli_scene_writes_a_bundle(tmp_path):
    out = tmp_path / "scene.json"
    r = run("scene", HANG_MOTION, "--out", out)
    assert r.returncode == 0, r.stderr
    doc = json.loads(out.read_text())
    assert doc["format"] == "titere.scene/1" and doc["issues"] == [] and "series" in doc


def test_cli_scene_with_its_own_qa(tmp_path):
    qa = tmp_path / "qa.json"
    run("check", HANG_MOTION, "--out", qa)
    out = tmp_path / "scene.json"
    r = run("scene", HANG_MOTION, "--qa", qa, "--out", out)
    assert r.returncode == 0, r.stderr
    key = json.loads(qa.read_text())["motion_key"]
    assert json.loads(out.read_text())["motion_key"] == key


def test_cli_scene_refuses_mismatched_qa(tmp_path):
    qa = tmp_path / "qa.json"
    qa.write_text(json.dumps({"motion_key": "sha256:other", "gates": {}, "infeasible": {"items": []}}))
    out = tmp_path / "scene.json"
    r = run("scene", HANG_MOTION, "--qa", qa, "--out", out)
    assert r.returncode == 2
    key = json.loads(HANG_MOTION.read_text()).get("motion_key", "")
    assert "sha256:other" in r.stderr and "motion_key" in r.stderr and key in r.stderr
    assert not out.exists()
