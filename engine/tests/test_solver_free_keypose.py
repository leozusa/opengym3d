"""An edit point added with no targets is solved through the blend of its neighbours (a bench J included)."""

import json

from conftest import ENGINE
from titere_motion import compile as compile_mod
from titere_motion import edit_ops, resolve


def test_a_target_free_edit_point_adds_no_target_and_keeps_the_rep_green(tmp_path):
    spec = json.loads((ENGINE / "examples" / "specs" / "example_bench_press.json").read_text())
    base = resolve.resolve_doc(spec, []).doc
    t = next(lo + (hi - lo) / 2 for (lo, hi), p in zip(edit_ops._bounds(base), base["phases"]) if "to" in p)
    ops = edit_ops.insert_keypose(base, t, "edit_1")
    (tmp_path / "specs").mkdir()
    (tmp_path / "corrections").mkdir()
    (tmp_path / "specs" / "example_bench_press.json").write_text(json.dumps(spec))
    with open(tmp_path / "corrections" / "example_bench_press.jsonl", "w") as f:
        for o in ops:
            f.write(json.dumps({**o, "base_rev": spec["rev"], "source": "web_editor", "author": "t",
                                "ts": "2026-12-07T12:00:00Z", "evidence_sha": None, "cid": "c1"}) + "\n")
    res = compile_mod.compile_target("example_bench_press", "male", specs_dir=str(tmp_path), out_dir=str(tmp_path / "out"))
    assert res.exit_code == 0                              # the unedited example is green too
    text = compile_mod.summary(res)
    assert "edit_1" not in text                            # no QA line about a point the user never set
    assert "edit_1" not in json.dumps(res.qa["gates"]["targets"]["checks"])
