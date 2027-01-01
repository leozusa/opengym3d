"""The trunk bent to a side or turned where the spec never said so.

twist.<measure>   the lumbar and the thoracic spine's side bend and turn (the model's own joints) on every
                  frame, against what the spec asks: from zero to the farthest value or bound its
                  targets give that measure, or the same one of the other level (a side bend asked of
                  the lumbar spine reaches the ribs). Beyond it by more than twist_warn_deg WARNs, by more
                  than twist_fail_deg FAILs (P3)

These joints are judged by no other gate unless a target names them: a load in one hand, or a band pulling
from a side, bent or turned the upper back 8 to 35 deg with every gate green."""

from __future__ import annotations

import numpy as np

from titere_motion import skeleton
from titere_motion.gates.common import FAIL, PASS, WARN, check, th

LEVELS = ("lumbar", "thoracic")
TURNS = ("lat_bend", "axial_rot")


def asked(targets: dict, turn: str) -> tuple[float, float]:
    """(least, most) deg of a turn that the keypose targets ask of any of the levels, zero included. A bound
    alone asks for what it forces: {min: -5, max: 5} leaves the spine straight."""
    lo = hi = 0.0
    for tg in targets.values():
        for level in LEVELS:
            t = tg.get(f"{level}_{turn}")
            if t is None:
                continue
            for v in (t.get("v", 0.0), max(t.get("min", 0.0), 0.0), min(t.get("max", 0.0), 0.0)):
                lo, hi = min(lo, v), max(hi, v)
    return lo, hi


def checks(ctx) -> dict:
    """The twist checks of a motion that carries targets; none for one that does not say what it is asked."""
    mo = ctx.motion
    if not mo.targets:
        return {}
    warn, fail = th("geometry", "twist_warn_deg"), th("geometry", "twist_fail_deg")
    out = {}
    for turn in TURNS:
        lo, hi = asked(mo.targets, turn)
        for level in LEVELS:
            name = f"{level}_{turn}"
            assert name in skeleton.SPINE_TURNS
            v = np.asarray(ctx.joint_deg(name), float)
            over = np.maximum(np.maximum(v - hi, lo - v), 0.0)
            i = int(np.argmax(over))
            status = FAIL if over[i] > fail else WARN if over[i] > warn else PASS
            out[f"twist.{name}"] = check(
                status, threshold={"asked_min": lo, "asked_max": hi, "warn_deg": warn, "fail_deg": fail}, values=v,
                worst_value=float(v[i]), worst_frame=i, fail_mask=over > fail if status == FAIL else None,
                warn_mask=over > warn if status == WARN else None, unit="deg", target=f"trunk:twist.{name}",
                priority="P3", residual=float(over[i] - fail), detail={"beyond_asked_deg": round(float(over[i]), 6)})
    return out
