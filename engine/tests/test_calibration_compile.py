"""Compiling with the calibration switch on, and a keypose whose measured value is undefined."""

import math

import pytest

from titere_motion import compile as compile_mod
from titere_motion.calibration import switch


def test_an_undefined_measure_is_left_out_of_the_reported_keypose_values():
    """The plane of elevation is undefined with the arm below 20 deg (NaN): the QA report lists
    the keypose values that exist instead of failing to write (canonical JSON refuses NaN)."""
    out = compile_mod.measured_report({"bottom": {"shoulder_plane.L": math.nan, "shoulder_abd.L": 12.3456789},
                                       "top": {"shoulder_plane.L": 30.0000001}})
    assert out == {"bottom": {"shoulder_abd.L": 12.345679}, "top": {"shoulder_plane.L": 30.0}}


@pytest.mark.parametrize("profile", ["male"])
def test_calibrated_lateral_raise_compiles_with_the_arms_hanging_below_the_plane_threshold(profile, tmp_path,
                                                                                            monkeypatch):
    monkeypatch.setenv(switch.ENV, "mpfb2@1")
    res = compile_mod.compile_target("example_lateral_raise", profile, out_dir=tmp_path)
    assert res.exit_code in (compile_mod.EXIT_GREEN, compile_mod.EXIT_NOT_GREEN, compile_mod.EXIT_INFEASIBLE)
    assert (tmp_path / f"example_lateral_raise.{profile}.qa.json").exists()
    assert res.qa["model"]["tables"]["anthropometry"].startswith("anthropometry_mpfb@1:")
