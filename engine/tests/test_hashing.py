"""motion_key = sha256(canonical JSON of resolved spec + templates@ver + compiler@ver + profile + assets)."""

import json
import os
import subprocess
import sys

import pytest

from conftest import ENGINE, SPEC, TPL_BASE, TPL_CHILD
from titere_motion import hashing, resolve
from titere_motion.paths import SpecRoot


def test_canonical_json_sorts_keys_and_is_compact():
    assert hashing.canonical_json({"b": 1, "a": [2, {"d": 1, "c": 0}]}) == b'{"a":[2,{"c":0,"d":1}],"b":1}'


def test_integral_floats_and_negative_zero_normalise():
    assert hashing.canonical_json({"x": 1.0, "y": -0.0, "z": 0.5}) == b'{"x":1,"y":0,"z":0.5}'


def test_non_finite_numbers_are_rejected():
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError):
            hashing.canonical_json({"x": bad})


def test_unicode_is_kept_verbatim():
    assert hashing.canonical_json({"n": "rodilla—tibia"}) == '{"n":"rodilla—tibia"}'.encode()


def test_golden_key_for_a_fixed_payload():
    """Pins the byte-level recipe; changing it changes every motion_key in the catalogue."""
    key = hashing.motion_key_of(spec={"slug": "x", "rev": 1, "params": {"a": {"v": 1.5, "unit": "deg"}}},
                                templates=[("t@1", "0" * 64)], compiler={"name": "c", "version": "1"},
                                profile="male", assets={})
    assert key == hashing.sha256_hex(
        b'{"assets":{},"compiler":{"name":"c","version":"1"},"profile":"male",'
        b'"spec":{"params":{"a":{"unit":"deg","v":1.5}},"rev":1,"slug":"x"},'
        b'"templates":[{"ref":"t@1","sha256":"' + b"0" * 64 + b'"}]}')
    assert key == "668b98413da8336b78e1bce615ad988e64e12b03b94a966306e53164dba82cfe"


@pytest.fixture
def r(make_root):
    root = make_root(templates=[TPL_BASE, TPL_CHILD], specs=[SPEC])
    return resolve.resolve_slug("demo_squat", [SpecRoot(root)])


def test_key_depends_on_profile_and_is_hex(r):
    m, f = r.motion_key("male"), r.motion_key("female")
    assert m != f and len(m) == 64 and int(m, 16) >= 0


def test_key_ignores_review_provenance_and_extensions(make_root):
    spec2 = json.loads(json.dumps(SPEC))
    spec2["review"] = {"status": "draft", "notes": "looked fine"}
    spec2["provenance"] = {"authored_by": "someone else", "sources": []}
    spec2["x_vendor"] = {"id": 7}
    a = resolve.resolve_slug("demo_squat", [SpecRoot(make_root(templates=[TPL_BASE, TPL_CHILD], specs=[SPEC], name="a"))])
    b = resolve.resolve_slug("demo_squat", [SpecRoot(make_root(templates=[TPL_BASE, TPL_CHILD], specs=[spec2], name="b"))])
    assert a.motion_key("male") == b.motion_key("male")


def test_key_changes_with_any_motion_value(make_root):
    spec2 = json.loads(json.dumps(SPEC))
    spec2["params"]["grip"]["half_width"]["v"] = 1.81
    a = resolve.resolve_slug("demo_squat", [SpecRoot(make_root(templates=[TPL_BASE, TPL_CHILD], specs=[SPEC], name="a"))])
    b = resolve.resolve_slug("demo_squat", [SpecRoot(make_root(templates=[TPL_BASE, TPL_CHILD], specs=[spec2], name="b"))])
    assert a.motion_key("male") != b.motion_key("male")


def test_key_changes_when_a_template_file_changes_under_the_same_version(make_root):
    """Same resolved values, but the template bytes differ: a silently edited published version is caught."""
    base2 = json.loads(json.dumps(TPL_BASE))
    base2["provenance"]["sources"] = ["edited after publishing"]
    a = resolve.resolve_slug("demo_squat", [SpecRoot(make_root(templates=[TPL_BASE, TPL_CHILD], specs=[SPEC], name="a"))])
    b = resolve.resolve_slug("demo_squat", [SpecRoot(make_root(templates=[base2, TPL_CHILD], specs=[SPEC], name="b"))])
    assert a.doc == b.doc
    assert a.motion_key("male") != b.motion_key("male")


def test_key_changes_with_compiler_version_and_assets(r, monkeypatch):
    k = r.motion_key("male")
    assert r.motion_key("male", assets={"rig.male": "f" * 64}) != k
    monkeypatch.setattr(hashing, "COMPILER_VERSION", "999.0.0")
    assert r.motion_key("male") != k


def test_key_is_identical_across_processes_with_random_hash_seeds(make_root):
    root = make_root(templates=[TPL_BASE, TPL_CHILD], specs=[SPEC])
    keys = set()
    for seed in ("1", "2", "random"):
        out = subprocess.run(
            [sys.executable, "-m", "titere_motion", "resolve", "demo_squat", "--specs-dir", str(root)],
            capture_output=True, text=True, cwd=ENGINE, env={**os.environ, "PYTHONHASHSEED": seed}, check=True)
        keys.add(json.loads(out.stdout)["motion_key"]["male"])
    assert len(keys) == 1


def test_the_dynamics_are_in_the_key_of_the_specs_that_say_them_only(monkeypatch):
    """A change to the trajectory solver or to its table gives no new key to a lift it never touches."""
    from titere_motion import paths, tables
    from titere_motion.solver import trajectory
    roots = paths.discover(None, env={})
    squat, march = (resolve.resolve_slug(s, roots) for s in ("example_back_squat", "example_march"))
    before = squat.motion_key("male"), march.motion_key("male")
    monkeypatch.setattr(trajectory, "SMOOTH_WEIGHT", 123.0)
    assert squat.motion_key("male") == before[0] and march.motion_key("male") != before[1]
    monkeypatch.undo()
    real = tables.load
    monkeypatch.setattr(tables, "load", lambda name, version=None: {**real(name, version), "version": 99} if name == "dynamics"
                        else real(name, version))
    assert squat.motion_key("male") == before[0] and march.motion_key("male") != before[1]
    assert set(hashing.compiler_identity()) == {"name", "version", "tables", "model_tables", "solver_tables", "solver"}
