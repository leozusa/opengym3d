"""The private product specs, when a checkout is available (skipped otherwise)."""

import os
from pathlib import Path

import pytest

from titere_motion import paths
from titere_motion.validate import validate_file


def private_root():
    env = os.environ.get("TITERE_SPECS_DIR")
    if env and (Path(env) / "specs").is_dir():
        return Path(env)
    if (paths.SUBMODULE / "specs").is_dir():
        return paths.SUBMODULE
    return None


ROOT = private_root()
pytestmark = pytest.mark.skipif(ROOT is None, reason="private specs checkout not available")


def test_every_private_spec_validates():
    roots = paths.discover(str(ROOT))
    files = sorted((ROOT / "specs").glob("*.json"))
    assert files
    for f in files:
        rep = validate_file(f, roots)
        assert rep.errors == [], (f.name, rep.errors)
