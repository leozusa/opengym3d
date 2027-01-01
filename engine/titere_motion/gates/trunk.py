"""The trunk bent to a side or turned where the spec never said so.

twist.<measure>   the lumbar and the thoracic spine's side bend and turn (the model's own joints) on every
                  frame, against what the spec asks: from zero to the farthest value or bound its
                  targets give that measure, or the same one of the other level (a side bend asked of
                  the lumbar spine reaches the ribs). Beyond it by more than twist_warn_deg WARNs, by more
                  than twist_fail_deg FAILs (P3)
twist.trunk_<turn>   the two levels together against what the targets ask of them together
                  (twist_trunk_warn_deg, twist_trunk_fail_deg): half of a limit in each is a trunk as bent
twist.cervical_<turn>  the neck against its own targets (twist_neck_warn_deg, twist_neck_fail_deg)

These joints are judged by no other gate unless a target names them: a load in one hand, or a band pulling
from a side, bent or turned the upper back 8 to 35 deg with every gate green."""

from __future__ import annotations

import numpy as np

from titere_motion import skeleton
from titere_motion.gates.common import FAIL, PASS, WARN, check, th

LEVELS = ("lumbar", "thoracic")
TURNS = ("lat_bend", "axial_rot")


def _span(t: dict) -> tuple[float, float]:
    """(least, most) deg one target asks for, zero included. A bound alone asks for what it forces:
    {min: -5, max: 5} leaves the spine straight."""
    v = (0.0, t.get("v", 0.0), max(t.get("min", 0.0), 0.0), min(t.get("max", 0.0), 0.0))
    return min(v), max(v)


def asked(targets: dict, turn: str, levels=LEVELS) -> tuple[float, float]:
    """(least, most) deg of a turn that the keypose targets ask of any of the levels, zero included."""
    spans = [_span(tg[f"{level}_{turn}"]) for tg in targets.values() for level in levels if f"{level}_{turn}" in tg]
    return min([0.0, *(s[0] for s in spans)]), max([0.0, *(s[1] for s in spans)])


def asked_together(targets: dict, turn: str) -> tuple[float, float]:
    """(least, most) deg of a turn that one keypose asks of the lumbar and the thoracic spine together."""
    sums = [[sum(x) for x in zip(*(_span(tg.get(f"{level}_{turn}") or {}) for level in LEVELS))] for tg in targets.values()]
    return min([0.0, *(s[0] for s in sums)]), max([0.0, *(s[1] for s in sums)])


def checks(ctx) -> dict:
    """The twist checks of a motion that carries targets; none for one that does not say what it is asked."""
    mo = ctx.motion
    if not mo.targets:
        return {}
    out = {}

    def judge(name, v, lo, hi, kind):
        warn, fail = th("geometry", f"twist{kind}_warn_deg"), th("geometry", f"twist{kind}_fail_deg")
        over = np.maximum(np.maximum(v - hi, lo - v), 0.0)
        i = int(np.argmax(over))
        status = FAIL if over[i] > fail else WARN if over[i] > warn else PASS
        out[f"twist.{name}"] = check(
            status, threshold={"asked_min": lo, "asked_max": hi, "warn_deg": warn, "fail_deg": fail}, values=v,
            worst_value=float(v[i]), worst_frame=i, fail_mask=over > fail if status == FAIL else None,
            warn_mask=over > warn if status == WARN else None, unit="deg", target=f"trunk:twist.{name}",
            priority="P3", residual=float(over[i] - fail), detail={"beyond_asked_deg": round(float(over[i]), 6)})

    for turn in TURNS:
        lo, hi = asked(mo.targets, turn)
        both = np.zeros(mo.n)
        for level in LEVELS:
            name = f"{level}_{turn}"
            assert name in skeleton.SPINE_TURNS
            v = np.asarray(ctx.joint_deg(name), float)
            both = both + v
            judge(name, v, lo, hi, "")
        judge(f"trunk_{turn}", both, *asked_together(mo.targets, turn), "_trunk")
        judge(f"cervical_{turn}", np.asarray(ctx.joint_deg(f"cervical_{turn}"), float),
              *asked(mo.targets, turn, ("cervical",)), "_neck")
    return out
