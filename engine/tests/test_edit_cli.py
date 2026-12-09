"""python -m titere_motion edit: JSON request in, structural ops out."""

import io
import json

from conftest import SPEC, TPL_BASE, TPL_CHILD
from titere_motion import edit_cli

SLUG = "demo_squat"


def call(root, **req):
    out = io.StringIO()
    code = edit_cli.run(str(root), json.dumps({"slug": SLUG, **req}), out)
    return code, json.loads(out.getvalue())


def phases(root):
    from titere_motion import resolve
    from titere_motion.paths import SpecRoot
    doc = resolve.resolve_slug(SLUG, [SpecRoot(root)]).doc
    rep = doc["params"]["rep_duration"]["v"]
    return [{"name": p.get("hold", p.get("to")), "dur": round(p["dur"] * rep, 2)} for p in doc["phases"]]


def test_add_names_the_new_point_and_splits_a_movement_phase(make_root):
    root = make_root(templates=[TPL_BASE, TPL_CHILD], specs=[SPEC])
    before = phases(root)
    code, ans = call(root, action="add", frame=1, fps=2)
    assert code == 0 and ans["keypose"] == "edit_1"
    assert [o["path"] for o in ans["ops"]] == ["/keyposes/edit_1", "/phases"]
    assert len(ans["ops"][1]["value"]) == len(before) + 1


def test_add_inside_a_hold_or_outside_the_rep_is_an_error(make_root):
    root = make_root(templates=[TPL_BASE, TPL_CHILD], specs=[SPEC])
    code, ans = call(root, action="add", frame=10_000)
    assert code == 1 and ans["code"] == "invalid"


def test_retime_checks_the_sum_and_the_base(make_root):
    root = make_root(templates=[TPL_BASE, TPL_CHILD], specs=[SPEC])
    cur = phases(root)
    moved = [dict(p) for p in cur]
    moved[0]["dur"] = round(moved[0]["dur"] + 0.2, 2)
    code, ans = call(root, action="retime", phases=moved, base_phases=cur)
    assert code == 1 and "add up" in ans["error"]
    moved[1]["dur"] = round(moved[1]["dur"] - 0.2, 2)
    code, ans = call(root, action="retime", phases=moved, base_phases=cur)
    assert code == 0 and [o["path"] for o in ans["ops"]] == ["/phases"]
    code, ans = call(root, action="retime", phases=cur, base_phases=cur)
    assert code == 1 and ans["code"] == "invalid"            # nothing to move any more
    code, ans = call(root, action="retime", phases=moved, base_phases=[{"name": "x", "dur": 1}])
    assert code == 1 and ans["code"] == "stale"


def test_unknown_action_and_bad_request(make_root):
    root = make_root(templates=[TPL_BASE, TPL_CHILD], specs=[SPEC])
    assert call(root, action="nope")[0] == 1
    out = io.StringIO()
    assert edit_cli.run(str(root), "not json", out) == 1
