"""Timing of one rep: phases over the rep duration at a fixed frame rate, eased progress.

A spec's phases are ``{hold: kp, dur}`` and ``{to: kp, dur, ease}`` with durations as
fractions of ``params.rep_duration`` (they sum to 1). A rep of T seconds at f fps has
n = round(T f) + 1 frames (frame 0 and frame n - 1 are the same instant of consecutive
reps, so a closed loop starts and ends on the same pose).

Phase boundaries are the cumulative durations rounded to frames: F_0 = 0 < F_1 < ... <
F_m = n - 1. Phase 0 owns frames [0, F_1]; phase k > 0 owns [F_{k-1} + 1, F_k]. A 'to'
phase goes from the keypose of the phase before it (the last phase's, for the first) to its
own, with phase time s = (i - F_{k-1}) / (F_k - F_{k-1}) (s = i / F_1 for the first
phase), so its last frame is exactly the keypose. Progress is the ease e(s) of the
``easing`` table.
"""

from __future__ import annotations

import dataclasses

from scipy.special import betainc

from titere_motion import tables

FPS = 30


def ease(name: str | None, s: float) -> float:
    """Progress in [0, 1] of an ease at phase time s in [0, 1] (easing table; None is linear)."""
    e = tables.load("easing")["eases"][name or "linear"]
    s = min(max(float(s), 0.0), 1.0)
    if s in (0.0, 1.0):
        return s
    return float(betainc(e["alpha"] + 1.0, e["beta"] + 1.0, s))


@dataclasses.dataclass(frozen=True)
class PhaseSpan:
    name: str            # hold | to
    keypose: str
    start: int           # first frame owned
    end: int             # last frame owned (inclusive)
    origin: int          # frame where the phase time is 0 (the previous boundary)
    source: str          # keypose the phase starts from
    ease: str | None


@dataclasses.dataclass(frozen=True)
class Timing:
    fps: int
    duration_s: float
    n: int
    spans: tuple

    def frame(self, i: int) -> tuple[str, str, float, PhaseSpan]:
        """(from keypose, to keypose, eased progress, phase) of frame i."""
        for sp in self.spans:
            if sp.start <= i <= sp.end:
                if sp.name == "hold":
                    return sp.keypose, sp.keypose, 1.0, sp
                s = (i - sp.origin) / (sp.end - sp.origin)
                return sp.source, sp.keypose, ease(sp.ease, s), sp
        raise IndexError(i)

    def keypose_order(self) -> list[str]:
        out = []
        for sp in self.spans:
            if sp.keypose not in out:
                out.append(sp.keypose)
        return out


def layout(phases: list, duration_s: float, fps: int = FPS) -> Timing:
    """Frames of each phase of a resolved spec's ``phases`` over ``duration_s`` seconds."""
    if duration_s <= 0:
        raise ValueError("rep duration must be positive")
    n = int(round(duration_s * fps)) + 1
    cum, bounds = 0.0, [0]
    for ph in phases:
        cum += float(ph["dur"])
        bounds.append(int(round(cum * (n - 1))))
    bounds[-1] = n - 1
    for k in range(1, len(bounds)):
        if bounds[k] <= bounds[k - 1]:
            raise ValueError(f"phase {k} ({phases[k - 1]}) is shorter than one frame at {fps} fps")
    spans = []
    for k, ph in enumerate(phases):
        name = "hold" if "hold" in ph else "to"
        kp = ph[name]
        prev = phases[k - 1] if k > 0 else phases[-1]
        source = prev.get("hold", prev.get("to"))
        start = 0 if k == 0 else bounds[k] + 1
        spans.append(PhaseSpan(name, kp, start, bounds[k + 1], bounds[k], source, ph.get("ease")))
    return Timing(fps, float(duration_s), n, tuple(spans))
