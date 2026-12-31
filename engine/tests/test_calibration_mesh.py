"""Measuring the MPFB2 athletes without Blender (criterion 1 of the calibration).

The numpy rebuild of MPFB2's skin and rig (``calibration.mpfb2_mesh``) must give what Blender
gave (the committed format-1 files were measured in Blender 5.3 with MPFB2 2.0.16), measure the
same bytes twice, and add per-segment cross-section radii. Tests that rebuild from MPFB2's data
files run where they are ($TITERE_MPFB2_DATA); the comparisons of committed files run anywhere."""

import ast
import json
import os

import numpy as np
import pytest

from conftest import ENGINE
from titere_motion.calibration import __main__ as cli
from titere_motion.calibration import fit, landmarks, switch
from titere_motion.calibration import mpfb2_mesh as mm

SET = "mpfb2@2"
DATA = os.environ.get(cli.MPFB2_DATA_ENV)
needs_data = pytest.mark.skipif(not DATA or not os.path.isdir(DATA),
                                reason="MPFB2's data files ($TITERE_MPFB2_DATA) are not on this machine")
TOL = 2e-5          # two units of the files' 0.01 mm rounding


def committed(sex, fmt):
    if fmt == 1:
        return json.loads((fit.CAL_DIR / switch.manifest("mpfb2@1")["measurements"][sex]).read_text())
    return json.loads((fit.CAL_DIR / switch.manifest(SET)["measurements"][sex]).read_text())


@pytest.mark.parametrize("sex", fit.SEXES)
def test_the_numpy_measurement_reproduces_the_blender_measurement(sex):
    """Rig joints, spine, posterior height map, foot and palm of the numpy rebuild equal the
    Blender measurement to the files' rounding; the subdivided skin has the same vertex count."""
    a, b = committed(sex, 1)["measurement"], committed(sex, 2)["measurement"]
    assert committed(sex, 2)["format"] == fit.MEASUREMENT_FORMAT_2
    assert b["skin"]["vertices"] == a["skin"]["vertices"]
    for k in ("z_min_m", "z_max_m", "lateral_max_m", "lateral_min_m"):
        assert b["skin"][k] == pytest.approx(a["skin"][k], abs=TOL), k
    assert set(a["joints"]) == set(b["joints"])
    for k, p in a["joints"].items():
        assert np.allclose(p, b["joints"][k], atol=TOL), k
    for ea, eb in zip(a["spine"], b["spine"]):
        assert ea["bone"] == eb["bone"]
        assert np.allclose(ea.get("head", ea.get("tail")), eb.get("head", eb.get("tail")), atol=TOL)
    ga, gb = a["posterior"]["max_y"], b["posterior"]["max_y"]
    assert len(ga) == len(gb) and a["posterior"]["z0_m"] == b["posterior"]["z0_m"]
    for ra, rb in zip(ga, gb):
        for ca, cb in zip(ra, rb):
            assert (ca is None) == (cb is None)
            if ca is not None:
                assert abs(ca - cb) <= TOL
    assert np.allclose(np.array(a["foot"]["footprint"]["rows"]), np.array(b["foot"]["footprint"]["rows"]), atol=TOL)
    assert a["palm"]["palmar_m"] == pytest.approx(b["palm"]["palmar_m"], abs=TOL)


@pytest.mark.parametrize("sex", fit.SEXES)
def test_every_body_has_cross_section_radii_per_slice(sex):
    """Criterion 1(a): per segment, plane sections every centimetre along its axis with the skin's
    distance from the axis (median, 90th percentile, largest) and the radial envelope."""
    env = committed(sex, 2)["measurement"]["envelopes"]
    assert env["slice_m"] == 0.01 and env["sectors"] == landmarks.SECTORS
    assert set(env["bodies"]) == {"humerus", "forearm", "hand", "femur", "tibia", "foot", "trunk", "neck", "head"}
    for body, e in env["bodies"].items():
        assert len(e["rows"]) >= 8, body
        for row in e["rows"]:
            assert 0.0 < row["median_m"] <= row["p90_m"] <= row["max_m"], (body, row["t"])
            assert len(row["sectors_m"]) == landmarks.SECTORS
            assert max(x for x in row["sectors_m"] if x is not None) == pytest.approx(row["max_m"], abs=1e-9)
    mid = [r for r in env["bodies"]["femur"]["rows"] if 0.45 <= r["t"] <= 0.55]
    assert mid and all(0.06 < r["median_m"] < 0.11 for r in mid)        # a thigh, not a bone


def test_the_measured_subjects_are_the_renderers_macros():
    """The engine's subjects and the Blender tool's are one list (the tool is not run here)."""
    tree = ast.parse((ENGINE / "tools" / "mpfb2_measure.py").read_text())
    tool = next(ast.literal_eval(n.value) for n in tree.body
                if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "SUBJECTS")
    assert tool == mm.SUBJECTS
    for sex in fit.SEXES:
        assert committed(sex, 2)["generator"]["macros_set"] == mm.SUBJECTS[sex]


def test_macro_weights_interpolate_between_neighbouring_targets_and_drop_small_products():
    cfg = {"macrotargets": {k: {"parts": [{"lowest": -0.01, "highest": 1.01, "low": f"{k}lo", "high": f"{k}hi"}]}
                            for k in ("gender", "age", "muscle", "weight", "proportions", "height", "cupsize", "firmness")}}
    macros = {"gender": 1.0, "age": 0.5, "muscle": 0.5, "weight": 0.5, "proportions": 0.5, "height": 0.5,
              "cupsize": 0.5, "firmness": 0.5, "race": {"r": 1.0}}
    w = dict(mm.macro_weights(cfg, macros))
    hi = round(1.01 / 1.02, 4)
    assert w["macrodetails/r-genderhi-agelo"] == pytest.approx(hi * 0.5)
    assert w["macrodetails/universal-genderhi-agelo-musclelo-weightlo"] == pytest.approx(hi * 0.5 ** 3)
    assert not any("genderlo" in k for k in w)          # 0.0098 * ... < 0.01


def test_one_catmull_clark_level_of_a_cube_on_the_limit_surface():
    v = np.array([[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)])
    idx = {tuple(p): i for i, p in enumerate(v)}
    faces = []
    for ax in range(3):
        for s in (-1.0, 1.0):
            o = [a for a in range(3) if a != ax]
            ring = [(-1, -1), (1, -1), (1, 1), (-1, 1)] if s > 0 else [(-1, -1), (-1, 1), (1, 1), (1, -1)]
            q = []
            for a, b in ring:
                p = [0.0, 0.0, 0.0]
                p[ax], p[o[0]], p[o[1]] = s, a, b
                q.append(idx[tuple(p)])
            faces.append(q)
    V, Q, ref = mm.subdivide(v, np.array(faces))
    assert len(V) == 8 + 12 + 6 and len(Q) == 24
    assert np.allclose(V.mean(axis=0), 0.0, atol=1e-12)
    assert np.abs(V).max() < 1.0                                      # inside the cage
    r = np.linalg.norm(V, axis=1)
    assert np.allclose(r[:8], r[0]) and np.allclose(r[8:20], r[8]) and np.allclose(r[20:], r[20])
    w = ref.carry(np.arange(8, dtype=float))
    assert np.allclose(w[:8], np.arange(8)) and len(w) == len(V)


def test_measurement_profiles_find_a_bony_prominence_and_reject_a_monotone_width():
    rising = [[0.005 * i, 0.08 + 0.001 * i, 0.0, 0.0] for i in range(20)]
    assert landmarks.prominence(rising, 0.002) == {"found": False}
    bump = [[0.005 * i, 0.08 + (0.004 if i == 10 else 0.0), 0.0, 0.0] for i in range(20)]
    res = landmarks.prominence(bump, 0.002)
    assert res["found"] and res["offset_m"] == pytest.approx(0.05) and res["prominence_m"] == pytest.approx(0.004)


@needs_data
def test_measuring_twice_gives_the_same_bytes_as_the_committed_files():
    """Determinism of the measurement: two rebuilds, byte for byte, and the committed files."""
    for sex in fit.SEXES:
        a = mm.doc_bytes(mm.measurement_doc(DATA, sex))
        b = mm.doc_bytes(mm.measurement_doc(DATA, sex))
        assert a == b
        assert (fit.CAL_DIR / switch.manifest(SET)["measurements"][sex]).read_bytes() == a


@needs_data
def test_the_measure_command_checks_the_committed_files(capsys):
    assert cli.main(["measure", "--set", SET, "--mpfb2-data", DATA, "--check"]) == 0
    assert capsys.readouterr().out.count("reproduced byte for byte") == 2
