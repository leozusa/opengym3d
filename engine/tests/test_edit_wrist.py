"""A physiotherapist turns a wrist or a forearm in the scene's editor: the correction, its checks and what
the solver makes of it with the palm locked on what it holds."""

import json
import shutil

import numpy as np
import pytest
from conftest import ENGINE

from titere_motion import compile as compile_mod
from titere_motion import paths, validate
from titere_motion.gates import Context


def corrected(tmp_path, slug, targets):
    """The slug's spec in a root of its own with one human correction per target of the keypose ``kp``."""
    root = tmp_path / "root"
    for d in ("specs", "corrections"):
        (root / d).mkdir(parents=True, exist_ok=True)
    shutil.copy(ENGINE / "examples" / "specs" / f"{slug}.json", root / "specs")
    rev = json.loads((root / "specs" / f"{slug}.json").read_text())["rev"]
    lines = [{"op": "set", "path": f"/keyposes/{kp}/targets/{name}", "value": v, "base_rev": rev, "source": "web_editor",
              "author": "test", "ts": f"2026-12-31T12:00:{i:02d}Z", "evidence_sha": None, "cid": f"c{i}"}
             for i, (kp, name, v) in enumerate(targets)]
    f = root / "corrections" / f"{slug}.jsonl"
    f.write_text("".join(json.dumps(x) + "\n" for x in lines))
    return root, f


def errors(root, f):
    return validate.validate_file(f, paths.discover(str(root), env={})).errors


@pytest.mark.parametrize("name, v, ok", [
    ("wrist_flex.L", -20, True), ("wrist_ulnar_dev.R", 12, True), ("forearm_pro.L", -60, True),
    ("wrist_flex.L", 88, False), ("wrist_ulnar_dev.R", -30, False), ("forearm_pro.L", 95, False)])
def test_a_wrist_correction_is_checked_like_any_other(tmp_path, name, v, ok):
    root, f = corrected(tmp_path, "example_dumbbell_curl", [("top", name, v)])
    assert (errors(root, f) == []) == ok


def test_a_corrected_wrist_is_reached_with_a_dumbbell_in_the_hand(tmp_path):
    want = {"wrist_flex": -25, "wrist_ulnar_dev": 10}
    root, f = corrected(tmp_path, "example_dumbbell_curl", [("top", f"{k}.{s}", v) for k, v in want.items() for s in "LR"])
    assert errors(root, f) == []
    res = compile_mod.compile_target("example_dumbbell_curl", "male", str(root), tmp_path / "out")
    assert res.exit_code == 0 and res.qa["qa_green"], [it["target"] for it in res.infeasible["items"]][:5]
    ctx = Context(res.motion)
    i = res.motion.keypose_frames()["top"][0]
    for k, v in want.items():
        for s in "LR":
            assert abs(ctx.measures()[f"{k}.{s}"][i] - v) < 2.0


@pytest.mark.parametrize("name, v", [("wrist_flex", -25), ("elbow_flex", 8)])
def test_with_both_palms_on_a_bar_a_wrist_is_corrected_as_an_elbow_is(tmp_path, name, v):
    """The palms stay where they are on the bar and it stays on its path: the rest of the arm gives."""
    root, f = corrected(tmp_path, "example_deadlift", [("lockout", f"{name}.{s}", v) for s in "LR"])
    assert errors(root, f) == []
    res = compile_mod.compile_target("example_deadlift", "male", str(root), tmp_path / "out")
    assert res.exit_code == 0 and res.qa["qa_green"], [it["target"] for it in res.infeasible["items"]][:5]
    mo = res.motion
    ctx = Context(mo)
    i = mo.keypose_frames()["lockout"][0]
    assert abs(ctx.measures()[f"{name}.L"][i] - v) < 2.0
    grips = [c for k, c in res.qa["gates"]["contact"]["checks"].items() if k.startswith("grip.")]
    assert len(grips) == 2 and all(c["status"] == "PASS" for c in grips)
    assert np.ptp(mo.prop_poses["bar"][0][:, 1]) < 0.01
