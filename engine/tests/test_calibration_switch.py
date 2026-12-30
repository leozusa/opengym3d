"""The opt-in calibration switch: off by default and byte-identical; on, every consumer sees
the calibrated tables and the motion key changes."""

import pytest

from titere_motion import hashing, tables
from titere_motion.calibration import switch
from titere_motion.model import anthropometry, build_model, profile

SET = "mpfb2@2"


@pytest.fixture
def calibrated(monkeypatch):
    monkeypatch.setenv(switch.ENV, SET)
    yield


@pytest.fixture
def off(monkeypatch):
    monkeypatch.delenv(switch.ENV, raising=False)
    yield


def test_off_by_default_and_for_the_off_words(off, monkeypatch):
    assert switch.active() is None
    for word in ("", "none", "off", "default", " None "):
        monkeypatch.setenv(switch.ENV, word)
        assert switch.active() is None
        assert tables.load("anthropometry")["table"] == "anthropometry"


def test_unknown_set_or_version_is_an_error_not_a_default(monkeypatch):
    for bad in ("mpfb3", "mpfb2@99", "mpfb2@x", "smpl@1"):
        monkeypatch.setenv(switch.ENV, bad)
        with pytest.raises(ValueError):
            switch.active()


def test_a_name_alone_picks_the_latest_version(monkeypatch):
    monkeypatch.setenv(switch.ENV, "mpfb2")
    assert switch.active() == f"mpfb2@{max(switch.sets()['mpfb2'])}"


def test_default_tables_and_identity_are_untouched_when_off(off):
    t = tables.load("anthropometry")
    assert (t["table"], t["version"]) == ("anthropometry", 2)
    assert tables.load("model_geometry")["table"] == "model_geometry"
    ident = tables.identity(tables.MODEL_TABLES)["anthropometry"]
    assert ident.startswith("anthropometry@2:")


def test_switch_redirects_the_anthropometry_and_the_identity_names_it(calibrated):
    t = tables.load("anthropometry")
    assert t["table"] == "anthropometry_mpfb" and t["calibration"]["name"] == SET
    # an explicit version still reads the default table
    assert tables.load("anthropometry", 2)["table"] == "anthropometry"
    ident = hashing.compiler_identity()["model_tables"]
    assert ident["anthropometry"].startswith("anthropometry_mpfb@2:")
    assert ident["model_geometry"].startswith("model_geometry_mpfb@1:")
    assert ident["collision_allowlist"].startswith("collision_allowlist_mpfb@1:")
    assert tables.load("model_geometry", 2)["table"] == "model_geometry"


def test_model_and_caches_follow_the_switch_inside_one_process(off, monkeypatch):
    m0 = build_model("male")
    a0 = anthropometry(profile("male"))
    monkeypatch.setenv(switch.ENV, SET)
    m1 = build_model("male")
    a1 = anthropometry(profile("male"))
    assert m1.key != m0.key
    assert a1.lengths["upper_arm"] != a0.lengths["upper_arm"]
    monkeypatch.delenv(switch.ENV)
    assert build_model("male").key == m0.key
    assert anthropometry(profile("male")) is a0


def test_motion_key_changes_with_the_switch(off, monkeypatch):
    k0 = hashing.compiler_identity()
    monkeypatch.setenv(switch.ENV, SET)
    k1 = hashing.compiler_identity()
    assert k0 != k1
    assert k0["tables"] == k1["tables"]            # only the model tables differ
