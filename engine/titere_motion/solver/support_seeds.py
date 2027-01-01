"""Where a body lying on a decline bench starts (run._posture_seed).

The flat bench's seed (run._supine_seed) turned with the pad: the back along it, the head at its low end, the sacrum
at its place near the foot end. Arms that hold a bar are fitted again to hold it over the shoulders, straight up
and not square to the pad."""

from __future__ import annotations

import numpy as np

from titere_motion.motion import compose

SIDES = ("L", "R")
BACK_SITES = ("sacrum", "upper_back", "mid_back", "lower_back")


def back_pad(solver):
    """(contact, world origin, axes) of the leaning pad the back lies on, or None."""
    for c in solver.supports:
        if solver.special and c.site in BACK_SITES and c.on != "floor" and solver.shape(c) is None:
            _, o, R = solver.support_frame(c)
            if abs(R[2, 2]) < 1.0 - 1e-9:
                return c, o, R
    return None


def pitch_on(R) -> float:
    """Pitch (deg about x) that lays the back of an upright body on a surface with axes ``R``, head toward +Y."""
    n = R[:, 2]
    return float(np.degrees(np.arctan2(-n[2], -n[1])))


def tilted(solver, q: np.ndarray) -> np.ndarray:
    """A lying seed laid on the leaning pad its back is on; any other comes back as it is."""
    on = back_pad(solver)
    if on is None:
        return q
    from titere_motion.solver import run
    _, o, R = on
    model, p = solver.model, solver.p
    quat = compose.axis_angle_quat((1.0, 0.0, 0.0), pitch_on(R))
    j = {n: float(np.degrees(q[model.qadr[n]])) for n in model.dof_names}
    if solver.bar and "hands" not in model.props[solver.bar].data:
        d = model.forward(model.qpos(np.zeros(3), quat, j))
        sh = d.xpos[model.segments["humerus.L"]].copy()
        arm = sum(float(np.linalg.norm(d.xpos[model.segments[a]] - d.xpos[model.segments[b]]))
                  for a, b in (("ulna.L", "humerus.L"), ("hand.L", "ulna.L")))
        palm = sh + np.array([0.0, 0.0, 0.98 * (arm + 0.04 * solver.H)])
        palm[0] = p.grip_half_width_m or 1.6 * abs(float(sh[0]))
        j.update(run._fit_arms(solver, j, np.zeros(3), quat, palm))
    out = model.qpos(np.zeros(3), quat, j)
    d = model.forward(out)
    pts = np.array([model.world(d, bd, x) for c in solver.supports if c.site in BACK_SITES for bd, x in model.patch(c.site)])
    place = p.placement.get("sacrum", {})
    along = R[:, 1]
    shift = (float(((o - pts) @ R[:, 2]).max())) * R[:, 2]
    if "y" in place:
        s = d.site_xpos[model.sites["sacrum"]] + shift
        shift = shift + (place["y"] - s[1]) / along[1] * along
    out[0:3] += shift
    return out
