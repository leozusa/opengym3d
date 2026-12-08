"""Rep timing: phases over the rep at 30 fps, eases from the easing table."""

import pytest

from titere_motion import hashing, tables
from titere_motion.solver import timing

PUSH = [{"hold": "top", "dur": 0.06}, {"to": "bottom", "dur": 0.44, "ease": "eccentric_ctl"},
        {"hold": "bottom", "dur": 0.08}, {"to": "top", "dur": 0.36, "ease": "concentric_drive"},
        {"hold": "top", "dur": 0.06}]


def test_three_second_rep_has_ninety_one_frames_and_rounded_phase_boundaries():
    t = timing.layout(PUSH, 3.0)
    assert t.n == 91 and t.fps == 30
    assert [(s.name, s.keypose, s.start, s.end) for s in t.spans] == [
        ("hold", "top", 0, 5), ("to", "bottom", 6, 45), ("hold", "bottom", 46, 52), ("to", "top", 53, 85),
        ("hold", "top", 86, 90)]


def test_a_transition_ends_exactly_on_its_keypose_and_starts_from_the_previous_one():
    t = timing.layout(PUSH, 3.0)
    assert t.frame(45)[:3] == ("top", "bottom", 1.0)
    a, b, p, _ = t.frame(6)
    assert (a, b) == ("top", "bottom") and 0.0 < p < 0.01
    assert t.frame(50)[:3] == ("bottom", "bottom", 1.0)
    assert t.keypose_order() == ["top", "bottom"]


def test_first_phase_transition_starts_from_the_last_keypose():
    t = timing.layout([{"to": "b", "dur": 0.5, "ease": "smooth"}, {"to": "a", "dur": 0.5, "ease": "smooth"}], 1.0)
    assert t.spans[0].source == "a" and t.frame(0)[:3] == ("a", "b", 0.0)


@pytest.mark.parametrize("name", ["linear", "smooth", "eccentric_ctl", "concentric_drive"])
def test_every_ease_runs_from_zero_to_one_and_increases(name):
    vals = [timing.ease(name, i / 100) for i in range(101)]
    assert vals[0] == 0.0 and vals[-1] == 1.0 and all(b > a for a, b in zip(vals, vals[1:]))


def test_smooth_is_minimum_jerk_and_linear_is_identity():
    for s in (0.1, 0.37, 0.5, 0.9):
        assert timing.ease("smooth", s) == pytest.approx(10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5, abs=1e-12)
        assert timing.ease("linear", s) == pytest.approx(s, abs=1e-12)


def test_controlled_eccentric_peaks_early_and_the_drive_late():
    def peak(name):
        v = [timing.ease(name, (i + 1) / 1000) - timing.ease(name, i / 1000) for i in range(1000)]
        return v.index(max(v)) / 1000
    assert peak("eccentric_ctl") == pytest.approx(0.4, abs=0.01)
    assert peak("concentric_drive") == pytest.approx(0.6, abs=0.01)
    assert peak("smooth") == pytest.approx(0.5, abs=0.01)


def test_phase_shorter_than_a_frame_is_an_infeasible_tempo():
    """No frame can sample it: the layout says which phase and by how much it is too short."""
    with pytest.raises(timing.TempoInfeasible, match="shorter than one frame") as e:
        timing.layout([{"hold": "a", "dur": 0.001}, {"to": "a", "dur": 0.999, "ease": "linear"}], 1.0)
    assert e.value.phase == 0 and e.value.duration_s == pytest.approx(0.001)
    assert e.value.shortfall_s == pytest.approx(1.0 / 30.0 - 0.001)


def test_a_rep_without_duration_is_not_a_tempo():
    with pytest.raises(ValueError, match="positive") as e:
        timing.layout([{"hold": "a", "dur": 1.0}], 0.0)
    assert not isinstance(e.value, timing.TempoInfeasible)


def test_easing_table_is_in_the_compiler_identity():
    assert "easing" in hashing.compiler_identity()["solver_tables"]
    assert tables.load("easing")["eases"]["smooth"]["source"] == ["Flash & Hogan 1985"]
