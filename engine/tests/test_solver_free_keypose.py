"""An edit point added in the studio is solved through the time blend of its neighbours in the rep's
phase sequence (a bench J included), with or without targets of its own."""

import json

import pytest

from conftest import ENGINE
from titere_motion import compile as compile_mod
from titere_motion import edit_ops, resolve
from titere_motion.solver import run, timing


def _spec(slug):
    return json.loads((ENGINE / "examples" / "specs" / f"{slug}.json").read_text())


def _mid_of_move(doc, k):
    """Middle (s) of the k-th 'to' phase of a resolved spec."""
    spans = [(lo, hi) for (lo, hi), p in zip(edit_ops._bounds(doc), doc["phases"]) if "to" in p]
    lo, hi = spans[k]
    return lo + (hi - lo) / 2


def _compile(root, slug, ops):
    spec = _spec(slug)
    (root / "specs").mkdir(parents=True, exist_ok=True)
    (root / "corrections").mkdir(exist_ok=True)
    (root / "specs" / f"{slug}.json").write_text(json.dumps(spec))
    with open(root / "corrections" / f"{slug}.jsonl", "w") as f:
        for n, o in enumerate(ops):
            f.write(json.dumps({**o, "base_rev": spec["rev"], "source": "web_editor", "author": "t",
                                "ts": f"2026-12-07T12:00:{n:02d}Z", "evidence_sha": None, "cid": f"c{n}"}) + "\n")
    return compile_mod.compile_target(slug, "male", specs_dir=str(root), out_dir=str(root / "out"))


_UNEDITED = {}


def _unedited(tmp_path_factory, slug):
    if slug not in _UNEDITED:
        res = _compile(tmp_path_factory.mktemp(slug), slug, [])
        _UNEDITED[slug] = (res.exit_code, res.qa["verdict"])
    return _UNEDITED[slug]


def test_a_target_free_edit_point_adds_no_target_and_keeps_the_rep_green(tmp_path):
    base = resolve.resolve_doc(_spec("example_bench_press"), []).doc
    ops = edit_ops.insert_keypose(base, _mid_of_move(base, 0), "edit_1")
    res = _compile(tmp_path, "example_bench_press", ops)
    assert res.exit_code == 0                              # the unedited example is green too
    text = compile_mod.summary(res)
    assert "edit_1" not in text                            # no QA line about a point the user never set
    assert "edit_1" not in json.dumps(res.qa["gates"]["targets"]["checks"])


def test_neighbours_follow_the_phase_sequence_not_the_first_appearance():
    # hold top, to bottom, hold bottom, to edit_1, to top, hold top over 4 s at 30 fps
    phases = [{"hold": "top", "dur": 0.05}, {"to": "bottom", "dur": 0.5}, {"hold": "bottom", "dur": 0.075},
              {"to": "edit_1", "dur": 0.1625}, {"to": "top", "dur": 0.1625}, {"hold": "top", "dur": 0.05}]
    tm = timing.layout(phases, 4.0)
    prev, nxt, alpha = run.blend_neighbours(tm, {"edit_1"})["edit_1"]
    assert (prev, nxt) == ("bottom", "top")
    # leaves the bottom at the end of its hold, reaches the top at the end of the next move
    frac = (tm.spans[3].end - tm.spans[2].end) / (tm.spans[4].end - tm.spans[2].end)
    assert alpha == pytest.approx(frac)
    # a phase split in two keeps its ease on both sides: the point sits where the unsplit phase was then
    eased = [{**p, "ease": "concentric_drive"} if k in (3, 4) else p for k, p in enumerate(phases)]
    tm = timing.layout(eased, 4.0)
    assert run.blend_neighbours(tm, {"edit_1"})["edit_1"][2] == pytest.approx(timing.ease("concentric_drive", frac))
    # different eases on the two sides: the plain time fraction
    mixed = [{**p, "ease": "smooth"} if k == 4 else p for k, p in enumerate(eased)]
    assert run.blend_neighbours(timing.layout(mixed, 4.0), {"edit_1"})["edit_1"][2] == pytest.approx(frac)


def test_neighbours_wrap_around_the_rep_and_skip_other_blended_points():
    phases = [{"to": "bottom", "dur": 0.4}, {"to": "edit_1", "dur": 0.2}, {"to": "edit_2", "dur": 0.2},
              {"to": "top", "dur": 0.2}]
    tm = timing.layout(phases, 3.0)
    nb = run.blend_neighbours(tm, {"edit_1", "edit_2"})
    assert nb["edit_1"][:2] == ("bottom", "top") and nb["edit_2"][:2] == ("bottom", "top")
    assert 0 < nb["edit_1"][2] < nb["edit_2"][2] < 1
    # the first keypose of the rep is never blended; a point after the last one blends towards it
    phases = [{"hold": "top", "dur": 0.2}, {"to": "bottom", "dur": 0.4}, {"to": "edit_1", "dur": 0.4}]
    tm = timing.layout(phases, 3.0)
    assert "top" not in run.blend_neighbours(tm, {"top", "edit_1"})
    prev, nxt, alpha = run.blend_neighbours(tm, {"edit_1"})["edit_1"]
    assert (prev, nxt) == ("bottom", "top") and alpha == pytest.approx(1.0)


def test_insert_marks_the_point_as_interpolated():
    base = resolve.resolve_doc(_spec("example_bench_press"), []).doc
    ops = edit_ops.insert_keypose(base, _mid_of_move(base, 0), "edit_1")
    assert next(o for o in ops if o["path"] == "/keyposes/edit_1")["value"] == {"targets": {}, "interpolate": True}


@pytest.mark.parametrize("slug", ["example_bench_press", "example_pushup"])
def test_a_point_added_in_the_return_phase_keeps_the_unedited_status(tmp_path, tmp_path_factory, slug):
    base = resolve.resolve_doc(_spec(slug), []).doc
    ops = edit_ops.insert_keypose(base, _mid_of_move(base, 1), "edit_1")
    res = _compile(tmp_path, slug, ops)
    assert (res.exit_code, res.qa["verdict"]) == _unedited(tmp_path_factory, slug)
    assert "edit_1" not in compile_mod.summary(res)


def test_a_target_set_to_the_free_value_changes_nothing(tmp_path):
    slug = "example_bench_press"
    base = resolve.resolve_doc(_spec(slug), []).doc
    ops = edit_ops.insert_keypose(base, _mid_of_move(base, 0), "edit_1")
    free = _compile(tmp_path / "free", slug, ops)
    tm = timing.layout(edit_ops.apply_to_doc(base, ops)["phases"], base["params"]["rep_duration"]["v"])
    frame = next(sp.end for sp in tm.spans if sp.keypose == "edit_1")
    motion = json.loads((tmp_path / "free" / "out" / f"{slug}.male.compiled.json").read_text())
    value = round(motion["joints"]["elbow_flex.L"][frame], 1)
    # what a ring drag on the point writes (the studio's targets edit)
    ring = {"op": "set", "path": "/keyposes/edit_1/targets/elbow_flex/by_profile/male",
            "value": {"v": value, "unit": "deg"}}
    res = _compile(tmp_path / "ring", slug, ops + [ring])
    assert (res.exit_code, res.qa["verdict"]) == (free.exit_code, free.qa["verdict"])
    edited = json.loads((tmp_path / "ring" / "out" / f"{slug}.male.compiled.json").read_text())
    assert edited["joints"]["elbow_flex.L"][frame] == pytest.approx(value, abs=1.0)


@pytest.mark.parametrize("move", [0, 1])
def test_a_point_added_to_a_dumbbell_press_stays_on_the_press_path(tmp_path, tmp_path_factory, move):
    # the balance gate judges the path on every frame between rack and lockout, an added point included
    slug = "example_seated_dumbbell_press"
    base = resolve.resolve_doc(_spec(slug), []).doc
    ops = edit_ops.insert_keypose(base, _mid_of_move(base, move), "edit_1")
    res = _compile(tmp_path, slug, ops)
    checks = res.qa["gates"]["balance"]["checks"]
    for prop in ("db_l", "db_r"):
        assert checks[f"dumbbell_path.{prop}"]["status"] == "PASS", checks[f"dumbbell_path.{prop}"]["worst"]
    assert (res.exit_code, res.qa["verdict"]) == _unedited(tmp_path_factory, slug)
    assert "edit_1" not in compile_mod.summary(res)
