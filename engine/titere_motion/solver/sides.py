"""Two keyposes on opposite sides of a limb.

Each keypose is solved on its own. An arm that reaches past a leg may pass it on either side, and both are
good poses; but from one side to the other there is no way that keeps out of the leg. Every transition frame
then left the blend of its keyposes on the side nearest to it, and where that changed the arms hopped 3 cm
through the shin from one frame to the next, with 200 N m nothing held (sitting with the soles together, the
hands at the feet).

``crossing`` measures it on the straight blend of the two poses (how deep one limb goes into another that
neither keypose touches so) and ``same_side`` finds the second keypose again by walking from the first, so
it ends on its side."""

from __future__ import annotations

import dataclasses

import numpy as np

from titere_motion.solver import geometry, settings


def _depths(solver, q) -> np.ndarray:
    """(pairs,) how far (m) each proxy pair of the body is past the overlap the collision gate allows."""
    ia, ib = solver.self_pairs_arr[:, 0], solver.self_pairs_arr[:, 1]
    b = solver.kin.batch(q, perturb=False)
    P1, P2 = geometry.capsule_ends(b.geom_xpos[:, solver.geom_ids], b.geom_xmat[:, solver.geom_ids], solver.geom_half)
    gap = geometry.seg_dist(P1[0, ia], P2[0, ia], P1[0, ib], P2[0, ib]) - solver.geom_r[ia] - solver.geom_r[ib]
    return -gap - solver.self_lim


def crossing(solver, qa, qb) -> float:
    """How deep (m) the body goes into itself halfway along the straight blend of two poses."""
    if not len(solver.self_pairs_arr):
        return 0.0
    out = 0.0
    for t in np.linspace(0.1, 0.9, 9):
        q = (1.0 - t) * np.asarray(qa) + t * np.asarray(qb)
        q[3:7] /= np.linalg.norm(q[3:7])
        out = max(out, float(_depths(solver, q).max()))
    return out


def same_side(solver, qa, mode: dict) -> np.ndarray:
    """The keypose of ``mode`` found by walking from the pose ``qa``: its weighted angle targets come from where
    they are in ``qa`` a step at a time, each step solved from the one before."""
    b = solver.kin.batch(qa, perturb=False)
    meas = solver.measures(b)
    q = np.asarray(qa, float).copy()
    for t in np.linspace(0.0, 1.0, settings.WALK_STEPS + 1)[1:]:
        rows = []
        for name, target, v, hard in mode["targets"]:
            if hard or v is None or target.unit != "deg":
                rows.append((name, target, v, hard))
                continue
            for row, x in solver.target_values(b, meas, name):
                at = v if np.isnan(x[0]) else (1.0 - t) * float(x[0]) + t * v
                rows.append((row, dataclasses.replace(target, name=row, v=at), at, hard))
        q = solver.solve_pose(q, {**mode, "targets": rows, "prior": q.copy()}, settings.FRAME_ITERS)
    return solver.solve_pose(q, {**mode, "prior": q.copy()}, settings.KEYPOSE_ITERS)
