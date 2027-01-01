"""Where a back rolls between two of its contact patches.

The small of the back between the sacrum's patch and the lower back's has no patch of its own: with the
spine straight it arches off the floor. Curled (a reverse crunch, hips up) it is round: as the pelvis
tilts, the place that bears travels from the sacrum's edge up to the lower back's, and the body rolls
over it with nothing jumping. Without it a body whose sacrum had left the floor had no support below
the lower back's patch, 18 cm further up, and could not curl its hips up unless the hands held it.

Between two patches that the spine bends from one to the other, the round of the back is a circular arc
tangent to both (model_geometry ``rolls``): it touches the surface where its tangent lies along it, at
the share of the way from the first patch to the second that the first is tilted of the whole bend."""

from __future__ import annotations

import numpy as np

from titere_motion import tables


def table() -> dict:
    """site whose contact the roll belongs to -> its entry (empty in a table without rolls)."""
    return {e["to"]: e for e in tables.load("model_geometry").get("rolls", {}).get("between", [])}


def edges(model, site: str) -> tuple:
    """((left, right) of a patch's edge toward the feet, the same toward the head): indices in its points."""
    z = [round(float(lc[2]), 9) for _, lc in model.patch(site)]
    x = [float(lc[0]) for _, lc in model.patch(site)]
    return tuple(tuple(sorted((k for k in range(len(z)) if z[k] == v), key=lambda k: x[k])) for v in (min(z), max(z)))


def entry_of(site: str, on: str, active) -> dict | None:
    """The roll a contact brings: its table entry, unless the other patch has an active contact on the same
    surface too (then the two patches bear). ``active``: (site, surface) of the active contacts."""
    e = table().get(site)
    return None if e is None or (e["from"], on) in active else e


def points(model, entry: dict, at, height, normal) -> tuple:
    """((B, 2, 3) world points, left and right, where the round of the back touches the surface; (B,) whether
    the pose rolls on it, (B,) the bend (deg) from one patch to the other). ``at(body, local)``: (B, 3) world points; ``height``: (B, k, 3) -> (B, k) over the
    surface, whose unit ``normal`` this is."""
    a, b = (np.stack([at(body, lc) for body, lc in model.patch(s)], axis=1) for s in (entry["from"], entry["to"]))
    (a0, a1), (b0, b1) = edges(model, entry["from"]), edges(model, entry["to"])
    a0, a1, b0, b1 = (p[:, list(k)] for p, k in ((a, a0), (a, a1), (b, b0), (b, b1)))

    def tilt(p, q):
        """How much (deg) the edge ``p`` lies over the edge ``q``."""
        d = p.mean(axis=1) - q.mean(axis=1)
        return np.degrees(np.arcsin(np.clip(d @ normal / np.linalg.norm(d, axis=1), -1.0, 1.0)))

    first, second = tilt(a0, a1), np.maximum(tilt(b1, b0), 0.0)
    bend = first + second
    share = first / np.maximum(bend, 1e-9)
    out = a1 + share[:, None, None] * (b0 - a1)
    # how high the lowest place of that arc is over the surface, from each of its ends
    chord = np.linalg.norm(b0.mean(axis=1) - a1.mean(axis=1), axis=1)
    radius = chord / (2.0 * np.sin(np.radians(np.maximum(bend, 1.0)) / 2.0))
    gap = 0.5 * (height(a1).mean(axis=1) - radius * (1.0 - np.cos(np.radians(first)))
                 + height(b0).mean(axis=1) - radius * (1.0 - np.cos(np.radians(second))))
    out = out - height(out)[..., None] * normal
    return out, (first >= 0.0) & (bend >= entry["min_bend_deg"]) & (gap <= entry["max_gap_m"]), bend
