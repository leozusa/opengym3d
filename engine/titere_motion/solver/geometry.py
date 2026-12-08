"""Vectorized geometry for the solver: segment-segment distance, capsule ends, convex hull."""

from __future__ import annotations

import numpy as np


def seg_dist(p1, q1, p2, q2) -> np.ndarray:
    """Distance between segments [p1, q1] and [p2, q2], arrays (..., 3) -> (...,). Degenerate
    segments (spheres) are points. Ericson, Real-Time Collision Detection, 5.1.9."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a = np.sum(d1 * d1, axis=-1)
    e = np.sum(d2 * d2, axis=-1)
    f = np.sum(d2 * r, axis=-1)
    c = np.sum(d1 * r, axis=-1)
    b = np.sum(d1 * d2, axis=-1)
    tiny = 1e-12
    denom = a * e - b * b
    s = np.where(denom > tiny, np.clip((b * f - c * e) / np.where(denom > tiny, denom, 1.0), 0.0, 1.0), 0.0)
    s = np.where(a <= tiny, 0.0, s)
    t = np.where(e > tiny, (b * s + f) / np.where(e > tiny, e, 1.0), 0.0)
    # clamp t and recompute s
    t_lo, t_hi = t < 0.0, t > 1.0
    t = np.clip(t, 0.0, 1.0)
    s_lo = np.where(a > tiny, np.clip(-c / np.where(a > tiny, a, 1.0), 0.0, 1.0), 0.0)
    s_hi = np.where(a > tiny, np.clip((b - c) / np.where(a > tiny, a, 1.0), 0.0, 1.0), 0.0)
    s = np.where(t_lo, s_lo, np.where(t_hi, s_hi, s))
    c1 = p1 + d1 * s[..., None]
    c2 = p2 + d2 * t[..., None]
    return np.linalg.norm(c1 - c2, axis=-1)


def capsule_ends(geom_xpos, geom_xmat, half) -> tuple[np.ndarray, np.ndarray]:
    """World end points of capsules (B, k, 3) from centres, orientations (B, k, 9) and
    half-lengths (k,) (0 for a sphere)."""
    ax = geom_xmat[..., [2, 5, 8]]
    h = np.asarray(half, float)[None, :, None]
    return geom_xpos - h * ax, geom_xpos + h * ax


def hull(points: np.ndarray) -> np.ndarray:
    """2-D convex hull, counter-clockwise (monotone chain)."""
    pts = sorted({(round(float(x), 12), round(float(y), 12)) for x, y in points})
    if len(pts) <= 2:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def turns(q_from, q_to) -> np.ndarray:
    """World-frame rotation vectors (rad) taking orientation q_from to q_to (unit quaternions
    w x y z, broadcast over leading axes): rotvec(q_to * conj(q_from)), the short way round.
    The same convention as the geometry gate's root_turns."""
    a = np.asarray(q_to, float)
    b = np.asarray(q_from, float) * np.array([1.0, -1.0, -1.0, -1.0])
    a, b = np.broadcast_arrays(a, b)
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    v = np.stack([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                  w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], axis=-1)
    sign = np.where(w < 0.0, -1.0, 1.0)
    w, v = w * sign, v * sign[..., None]
    s = np.linalg.norm(v, axis=-1)
    scale = np.where(s > 1e-12, 2.0 * np.arctan2(s, w) / np.where(s > 1e-12, s, 1.0), 2.0)
    return v * scale[..., None]
