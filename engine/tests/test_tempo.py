"""The project owner's decision of 2026-12-08: every spec moves at a controlled didactic tempo, an
eccentric phase of about 2 s, a short pause, a concentric phase of about 1-1.5 s. The public
example specs follow it (the designed-to-fail specs keep the tempo they are built to fail with)."""

import json

import pytest

from conftest import EXAMPLES
from titere_motion import paths, resolve
from titere_motion.tempo import is_static_hold, phase_seconds, tempo_problems

ROOTS = paths.discover(None, env={})
SPECS = sorted(p.stem for p in (EXAMPLES / "specs").glob("*.json"))


def test_phase_seconds_of_a_rep():
    phases = [{"hold": "top", "dur": 0.05}, {"to": "bottom", "dur": 0.5, "ease": "eccentric_ctl"},
              {"hold": "bottom", "dur": 0.075}, {"to": "top", "dur": 0.325, "ease": "concentric_drive"},
              {"hold": "top", "dur": 0.05}]
    out = phase_seconds({"params": {"rep_duration": {"v": 4.0, "unit": "s"}}, "phases": phases})
    assert out["eccentric"] == pytest.approx([2.0]) and out["concentric"] == pytest.approx([1.3])
    assert out["pause"] == pytest.approx([0.3])
    assert tempo_problems({"params": {"rep_duration": {"v": 4.0, "unit": "s"}}, "phases": phases}) == []


def test_a_fast_rep_breaks_the_controlled_tempo():
    phases = [{"hold": "top", "dur": 0.06}, {"to": "bottom", "dur": 0.44, "ease": "eccentric_ctl"},
              {"hold": "bottom", "dur": 0.08}, {"to": "top", "dur": 0.36, "ease": "concentric_drive"},
              {"hold": "top", "dur": 0.06}]
    probs = tempo_problems({"params": {"rep_duration": {"v": 3.0, "unit": "s"}}, "phases": phases})
    assert any("eccentric" in p for p in probs)


@pytest.mark.parametrize("slug", SPECS)
def test_public_example_specs_move_at_the_controlled_tempo(slug):
    doc = resolve.resolve_slug(slug, ROOTS).doc
    assert tempo_problems(doc) == []


def test_a_movement_split_by_an_added_point_counts_as_one():
    phases = [{"hold": "top", "dur": 0.05}, {"to": "mid", "dur": 0.2, "ease": "eccentric_ctl"},
              {"to": "bottom", "dur": 0.3, "ease": "eccentric_ctl"},
              {"hold": "bottom", "dur": 0.075}, {"to": "top", "dur": 0.325, "ease": "concentric_drive"},
              {"hold": "top", "dur": 0.05}]
    doc = {"params": {"rep_duration": {"v": 4.0, "unit": "s"}}, "phases": phases}
    out = phase_seconds(doc)
    assert out["eccentric"] == pytest.approx([2.0])
    assert tempo_problems(doc) == []


def held(hold_s, move_s, ease="smooth"):
    rep = hold_s + 2 * move_s + 1.0
    phases = [{"hold": "start", "dur": 0.5 / rep}, {"to": "held", "dur": move_s / rep, "ease": ease},
              {"hold": "held", "dur": hold_s / rep}, {"to": "start", "dur": move_s / rep, "ease": "smooth"},
              {"hold": "start", "dur": 0.5 / rep}]
    return {"params": {"rep_duration": {"v": rep, "unit": "s"}}, "phases": phases}


def test_a_static_hold_is_one_long_hold_entered_and_left_slowly():
    assert is_static_hold(held(5.0, 2.0)) and tempo_problems(held(5.0, 2.0)) == []
    assert any("entry or exit" in p for p in tempo_problems(held(5.0, 0.8)))
    # too short to be a hold: judged as a rep, which needs its eccentric and concentric phases
    assert not is_static_hold(held(1.0, 2.0)) and "no eccentric phase" in tempo_problems(held(1.0, 2.0))
    # a rep with a long pause is still a rep: the pause rule holds
    assert not is_static_hold(held(5.0, 2.0, "eccentric_ctl"))
