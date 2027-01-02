"""Where a body lying on a decline bench starts (run._posture_seed).

The flat bench's seed (run._supine_seed) turned with the pad: the back along it, the head at its low end, the sacrum
at its place near the foot end. Arms that hold a bar are fitted again to hold it over the shoulders, straight up
and not square to the pad."""

from __future__ import annotations

import numpy as np

from titere_motion.motion import compose

SIDES = ("L", "R")
STRAP_LEAN_DEG = 40.0              # how far from plumb the straps of a body leaning back from them start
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


def hands_at(solver, anchored: bool = False) -> list:
    """[(contact, world point)] where the hands or feet of a body that hangs face up from a fixed bar (posture
    supine_hang), or from straps of a known length, start: on the bar, or straight under where the strap is tied;
    leaning back from straps, behind that point: the lifter faces it.
    ``anchored``: only those a keypose has fixed in place."""
    out = []
    if solver.p.posture == "supine_hang":
        hw = solver.p.grip_half_width_m or 1.3 * abs(float(solver.model.anth.landmarks["sjc"][0]))
        for c in solver.active_holds():
            if c.site in solver.anchors:
                out.append((c, solver.anchors[c.site]))
            elif not anchored:
                out.append((c, solver.hold_line(c)[0] + (hw if c.site.endswith(".L") else -hw) * solver.hold_line(c)[1]))
    if not anchored:
        a = np.radians(STRAP_LEAN_DEG if solver.p.posture == "supine_hang" else 0.0)
        out += [(c, solver.tied(c) + solver.lengths[c.site] * np.array([0.0, np.sin(a), -np.cos(a)]))
                for c in solver.active_tethers() if c.site in solver.lengths]
    return out


def on_ball(solver, c) -> bool:
    on = solver.rounded(c)
    return on is not None and on[0]["kind"] == "sphere"


def levelled(solver, q: np.ndarray) -> np.ndarray:
    """A starting pose of a body partly on a ball, tipped (whole steps of 5 deg about x) until what lies on the
    ball and what stands on the floor are as far apart in height as the ball is high: laid down as the
    posture starts, level, the feet hung half a metre over the floor and the fit turned the body over to reach it. Any
    other pose comes back as it is."""
    cs = [c for c in solver.active_supports() if not solver.unset(c)]
    if not any(on_ball(solver, c) for c in cs) or all(on_ball(solver, c) for c in cs):
        return q
    model = solver.model

    def tipped(a):
        out = q.copy()
        out[3:7] = compose.quat_mul(compose.axis_angle_quat((1.0, 0.0, 0.0), float(a)), q[3:7])
        return out

    def spread(a):
        b = solver.kin.batch(tipped(a), perturb=False)
        z = [float(b.site_xpos[0, model.sites[c.site], 2]) - (float(solver.support_frame(c)[1][2]) if on_ball(solver, c) else 0.0)
             for c in cs]
        return round(float(np.ptp(z)), 4) + 1e-4 * abs(a)

    return tipped(min(range(-75, 80, 5), key=spread))
