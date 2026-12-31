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
    # a point against a segment: its projection on it (the second segment a point has no slope to set s by)
    to_p2 = np.where(a > tiny, np.clip(-c / np.where(a > tiny, a, 1.0), 0.0, 1.0), 0.0)
    s = np.where(a <= tiny, 0.0, np.where(e <= tiny, to_p2, s))
    t = np.where(e > tiny, (b * s + f) / np.where(e > tiny, e, 1.0), 0.0)
    # clamp t and recompute s
    t_lo, t_hi = t < 0.0, t > 1.0
    t = np.clip(t, 0.0, 1.0)
    s_hi = np.where(a > tiny, np.clip((b - c) / np.where(a > tiny, a, 1.0), 0.0, 1.0), 0.0)
    s = np.where(t_lo, to_p2, np.where(t_hi, s_hi, s))
    c1 = p1 + d1 * s[..., None]
    c2 = p2 + d2 * t[..., None]
    return np.linalg.norm(c1 - c2, axis=-1)


def seg_dist_any(p1, q1, p2, q2) -> np.ndarray:
    """The smaller of seg_dist in both orders: each gives the distance between two points of the segments, so
    the smaller is the true one also where rounding leaves them apart (nearly parallel segments)."""
    return np.minimum(seg_dist(p1, q1, p2, q2), seg_dist(p2, q2, p1, q1))


def cylinder_sdf(S, a, b, r) -> np.ndarray:
    """Signed distance (m, negative inside) of points S (B, ..., 3) to solid cylinders with axis
    from a to b (B, 3) and radius r (scalar)."""
    axis = b - a
    h = 0.5 * np.linalg.norm(axis, axis=-1)                                     # (B,)
    u = axis / (2.0 * h[:, None])
    extra = S.ndim - 2
    sh = (slice(None),) + (None,) * extra
    q = S - (0.5 * (a + b))[sh]
    x = np.einsum("b...j,bj->b...", q, u)
    radial = np.linalg.norm(q - x[..., None] * u[sh], axis=-1)
    dd = np.stack([radial - r, np.abs(x) - h[sh]], axis=-1)
    return np.minimum(dd.max(axis=-1), 0.0) + np.linalg.norm(np.maximum(dd, 0.0), axis=-1)


# angles of the rings sampled on a cylinder's surface: 24, so a rim sampled between two points
# sits within r (1 - cos 7.5 deg), 0.9 % of the radius (0.55 mm for a 6.4 cm dumbbell head)
_RING = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)


def cylinder_surface(a, b, r) -> np.ndarray:
    """(B, 122, 3) points on the surface of solid cylinders (axis a to b (B, 3), radius r): each
    flat face's centre and two rings (half the radius and the rim), and a ring round the middle."""
    axis = b - a
    u = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    helper = np.where(np.abs(u[:, 0:1]) < 0.9, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]))
    v = np.cross(u, helper)
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    w = np.cross(u, v)
    ring = np.cos(_RING)[None, :, None] * v[:, None] + np.sin(_RING)[None, :, None] * w[:, None]   # (B, 24, 3)
    pts = []
    for c in (a, b):
        pts += [c[:, None], c[:, None] + 0.5 * r * ring, c[:, None] + r * ring]
    pts.append((0.5 * (a + b))[:, None] + r * ring)
    return np.concatenate(pts, axis=1)


def part_distance(p, q) -> np.ndarray:
    """(B,) signed distance (m, negative: overlap) between two solid parts, each (end a (B, 3),
    end b (B, 3), radius, shape 'capsule' or 'cylinder'). Capsule to capsule exact; a cylinder
    against a capsule: the cylinder's signed distance field at 33 points along the capsule's axis,
    less its radius (convex along a segment: the sampled least is within a fraction of a
    millimetre); cylinder to cylinder: the least of each one's field on the other's sampled
    surface (cylinder_surface): within about a millimetre for heads of a few centimetres when they
    are clear or barely touching; deeper, still negative and no deeper than the true penetration
    depth (the deepest sampled point must leave the other solid to separate them)."""
    (a1, b1, r1, s1), (a2, b2, r2, s2) = p, q
    if s1 == "capsule" and s2 == "capsule":
        return seg_dist(a1, b1, a2, b2) - r1 - r2
    if s1 == "capsule":
        (a1, b1, r1, s1), (a2, b2, r2, s2) = q, p
    if s2 == "capsule":
        t = np.linspace(0.0, 1.0, 33)
        S = a2[:, None] + (b2 - a2)[:, None] * t[None, :, None]
        return cylinder_sdf(S, a1, b1, r1).min(axis=1) - r2
    return np.minimum(cylinder_sdf(cylinder_surface(a2, b2, r2), a1, b1, r1).min(axis=1),
                      cylinder_sdf(cylinder_surface(a1, b1, r1), a2, b2, r2).min(axis=1))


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
