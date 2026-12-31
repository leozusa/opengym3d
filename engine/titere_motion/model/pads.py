"""Static support pads of a prop (a bench's pad, an exercise mat's surface, an adjustable
bench's seat and backrest), each a finite rectangle with its own frame in the prop's frame
(mjcf._pad): the gates, the dynamics and the solver place a support contact on the pad its
``on`` names (``prop.<name>.<part>``)."""

from __future__ import annotations

import numpy as np


def pad_of(data: dict, part: str | None) -> tuple[str, dict]:
    """(part, pad) of a static prop's data for a contact's part: the named pad, else the prop's
    support part (a contact written ``prop.<name>`` alone)."""
    pads = data.get("pads") or {}
    if part in pads:
        return part, pads[part]
    if part is not None and part not in pads and pads:
        raise ValueError(f"prop part {part!r} is not a support pad (pads: {', '.join(sorted(pads))})")
    sp = data.get("support_part")
    return sp, pads[sp]


def is_identity(pad: dict) -> bool:
    return tuple(pad["origin"]) == (0.0, 0.0, 0.0) and \
        [list(r) for r in pad["R"]] == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def frame(pad: dict, body_pos, body_R) -> tuple[np.ndarray, np.ndarray]:
    """World origin (centre of the pad's surface) and axes (columns: across, along, normal) of a
    pad on a prop at ``body_pos`` with rotation ``body_R``. A pad on the prop's own frame (a flat
    bench, a mat) returns the prop's frame itself, bit for bit."""
    body_pos = np.asarray(body_pos, float)
    body_R = np.asarray(body_R, float).reshape(3, 3)
    if is_identity(pad):
        return body_pos.copy(), body_R.copy()
    return body_pos + body_R @ np.asarray(pad["origin"], float), body_R @ np.asarray(pad["R"], float)


def box_sdf(points, o, R, pad: dict) -> np.ndarray:
    """Signed distance (m, negative inside) of world points (..., 3) to a pad's box: the
    rectangle with its thickness below the surface (o, R from ``frame``)."""
    t = pad["thickness_m"]
    centre = o - 0.5 * t * R[:, 2]
    half = np.array([0.5 * pad["width_m"], 0.5 * pad["length_m"], 0.5 * t])
    loc = (np.asarray(points, float) - centre) @ R
    qd = np.abs(loc) - half
    return np.linalg.norm(np.maximum(qd, 0.0), axis=-1) + np.minimum(qd.max(axis=-1), 0.0)
