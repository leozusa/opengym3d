"""What a support carries of an arm that rests on it (an arm pad, a bench, the lifter's own thigh).

The rest of the body does not settle it: the feet and a seat hold the body with or without the pad, and an arm on
the thigh pushes both with a pair of forces the root never feels. The lifter does: an arm laid on a support relaxes
on it. So the forces of each support, inside its friction pyramids, are the ones that leave the least torque (least
squares, N m) at the joints between the trunk and the resting segment; a small cost per newton shares them over the
points and a larger one on their horizontal part keeps the arm lying on its support rather than pushing it away. They then join the known loads, the opposite ones on what the arm rests on, and the feet, the seat and the
trunk supports carry what remains (physics.contacts.distribute). Forces at the upper arm leave the elbow's
torque as it is.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import nnls

from titere_motion.physics import contacts

FORCE_COST_M = 0.02          # a newton of support weighs like this many N m of joint torque
PUSH_COST_M = 0.2            # and a newton of a side's horizontal push on its support like this many: the trunk and the
                             # legs would have to hold it, so friction takes it where it can
CHAIN = {"humerus": ("scap_", "gh_"), "ulna": ("scap_", "gh_", "elbow_"),
         "hand": ("scap_", "gh_", "elbow_", "forearm_", "wrist_")}


def spared(model, sites) -> set:
    """The DOFs whose torque the supports of arms resting at these sites leave as small as they can: what the
    inverse dynamics gives there is a lower bound of what the lifter's muscles do."""
    out = set()
    for site in sites:
        seg, side = model.site_segment(site).split(".")
        out |= {n for n in model.dof_names if n.endswith(f".{side}") and n.startswith(CHAIN[seg])}
    return out


def relax(model, d, points: list, mu: float, b: np.ndarray) -> dict:
    """``points``: [(key, arm body id, world point, normal toward the arm, body id it rests on or None)];
    ``b``: generalized force the joints and all supports must supply (kinematics in ``d``). Returns
    ``generalized`` (nv,), what the rests supply, ``forces`` key -> force (3,) on the arm, and ``outside``
    [(world point, force on the arm)] of the supports that are not the body itself."""
    m = model.mj
    out = {"generalized": np.zeros(m.nv), "forces": {}, "outside": []}
    by_side: dict = {}
    for p in points:
        seg, side = m.body(p[1]).name.split(".")
        by_side.setdefault(side, []).append((seg, p))
    for side, items in sorted(by_side.items()):
        names = {n for seg, _ in items for n in model.dof_names if n.endswith(f".{side}") and n.startswith(CHAIN[seg])}
        dofs = np.array(sorted(model.dadr[n] for n in names))
        cols, own = [], []
        for _, (key, body, w, normal, other) in items:
            J = contacts.point_jacobian(m, d, body, w)
            if other is not None:
                J = J - contacts.point_jacobian(m, d, other, w)
            for e in contacts.pyramid(mu, normal):
                cols.append(J.T @ e)
                own.append((key, w, other, e))
        A = np.array(cols).T
        k = A.shape[1]
        push = PUSH_COST_M * np.array([o[3][:2] for o in own]).T
        x, _ = nnls(np.vstack([A[dofs], push, FORCE_COST_M * np.eye(k)]), np.concatenate([b[dofs], np.zeros(2 + k)]), maxiter=50 * k)
        out["generalized"] += A @ x
        for j in range(0, k, 4):
            key, w, other, _ = own[j]
            f = sum(v * o[3] for o, v in zip(own[j:j + 4], x[j:j + 4]))
            out["forces"][key] = out["forces"].get(key, np.zeros(3)) + f
            if other is None:
                out["outside"].append((np.asarray(w, float), f))
    return out
