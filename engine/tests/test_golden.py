"""Golden curves: 30 samples per joint (1 deg) and per effector (5 mm); store and diff."""

import os
import subprocess
import sys

import numpy as np
import pytest

import handbuilt as hb
from conftest import ENGINE, EXAMPLES
from titere_motion import golden
from titere_motion.motion import dumps, loads


def _shift(mo, dof=None, deg=0.0, root=(0.0, 0.0, 0.0)):
    m = loads(dumps(mo))
    if dof:
        m.joints[dof] = m.joints[dof] + deg * np.sin(np.linspace(0, np.pi, m.n))
    m.root_pos = m.root_pos + np.asarray(root) * np.sin(np.linspace(0, np.pi, m.n))[:, None]
    return m


def test_curves_have_thirty_samples_for_every_joint_and_effector():
    c = golden.curves(hb.squat("male"))
    assert c["samples"] == 30 and len(c["joints"]) == 45
    assert all(len(v) == 30 for v in c["joints"].values())
    assert {"palm_center.L", "sole.R", "pelvis"} <= set(c["effectors"])
    assert c["joints"]["knee_flex.L"][0] == 0.0 and max(c["joints"]["knee_flex.L"]) > 99.0


def test_same_motion_diffs_clean(tmp_path):
    mo = hb.squat("female")
    p = golden.save(golden.curves(mo), tmp_path / "g.json")
    d = golden.diff(golden.load(p), golden.curves(loads(dumps(mo))))
    assert d["pass"] and max(d["joints"].values()) == 0.0 and max(d["effectors"].values()) == 0.0


@pytest.mark.parametrize("deg,ok", [(0.9, True), (1.2, False)])
def test_joint_tolerance_is_one_degree(deg, ok):
    mo = hb.squat("male")
    d = golden.diff(golden.curves(mo), golden.curves(_shift(mo, "cervical_flex", deg)))
    assert d["pass"] is ok
    if not ok:
        assert d["failures"][0]["curve"] == "joints.cervical_flex"


@pytest.mark.parametrize("mm,ok", [(4.0, True), (6.0, False)])
def test_effector_tolerance_is_five_millimetres(mm, ok):
    mo = hb.standing("male")
    d = golden.diff(golden.curves(mo), golden.curves(_shift(mo, root=(mm / 1000.0, 0.0, 0.0))))
    assert d["pass"] is ok
    if not ok:
        assert any(f["curve"].startswith("effectors.") for f in d["failures"])


def test_cli_golden_save_and_diff(tmp_path):
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    motion = EXAMPLES / "motions" / "squat_male.json"
    g = tmp_path / "squat.golden.json"

    def run(*a):
        return subprocess.run([sys.executable, "-m", "titere_motion", "golden", *map(str, a)],
                              capture_output=True, text=True, cwd=ENGINE, env=env)
    assert run("save", motion, g).returncode == 0
    assert run("diff", motion, g).returncode == 0
    other = tmp_path / "lean.json"
    other.write_text((EXAMPLES / "motions" / "lean_male.json").read_text())
    out = run("diff", other, g)
    assert out.returncode == 3 and '"pass": false' in out.stdout


# ------------------------------------------------------------------ F1a review carry-over

def test_diff_uses_the_module_tolerances_not_the_stored_ones():
    """A golden file that claims a 10 deg / 5 cm tolerance cannot widen the gate."""
    mo = hb.squat("male")
    g = golden.curves(mo)
    g["tolerance"] = {"joint_deg": 10.0, "effector_m": 0.05}
    d = golden.diff(g, golden.curves(_shift(mo, "cervical_flex", 1.2)))
    assert not d["pass"] and d["failures"][0]["tolerance"] == golden.JOINT_TOL_DEG


@pytest.mark.parametrize("field,value", [("slug", "other"), ("profile", "female")])
def test_diff_fails_when_the_golden_belongs_to_another_slug_or_profile(field, value):
    mo = hb.squat("male")
    g = golden.curves(mo)
    g[field] = value
    d = golden.diff(g, golden.curves(mo))
    assert not d["pass"] and {"curve": f"identity.{field}", "golden": value, "new": getattr(mo, field)} \
        in d["identity_failures"]


def test_diff_reports_a_changed_motion_key():
    mo = hb.squat("male")
    g = golden.curves(mo)
    g["motion_key"] = "0" * 64
    d = golden.diff(g, golden.curves(mo))
    assert d["pass"] and d["motion_key_changed"] is True
    assert golden.diff(golden.curves(mo), golden.curves(mo))["motion_key_changed"] is False
