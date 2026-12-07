"""Whole-body inverse dynamics of a pose sequence with gravity, barbell and foot contacts.

Per frame:
  1. ``mj_inverse`` with constraints disabled: generalized force of the motion.
  2. Barbell: a declared mass held at both palms exerts m (g - a_bar) / 2 on each
     hand (g = (0, 0, -9.81)); its J^T F is moved to the right-hand side.
  3. Foot contacts (4 points per foot, friction pyramid mu = 0.8) supply the root
     rows by NNLS; the remainder is the root residual.
  4. Joint torques in independent coordinates: coupled joints are reduced by
     virtual work, tau_ind = G^T tau, with G = d qdot / d qdot_independent.
"""

from __future__ import annotations

import mujoco
import numpy as np
from scipy.optimize import brentq

from . import contacts, poses
from .model import Body, root_body

MU = 0.8
GRAVITY = np.array([0.0, 0.0, -9.81])


def independent_dofs(body: Body) -> list[int]:
    m = body.model
    c = body.couplings
    dep = set(c.dep_dof.tolist()) | set(c.locked_dof.tolist())
    root = set(contacts.root_dofs(m).tolist())
    return [i for i in range(m.nv) if i not in dep and i not in root]


def coupling_jacobian(body: Body, qpos: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """G (nv x n_ind) such that qvel = G qvel_ind for motions along the couplings.

    Root dofs are left out (zero rows); locked joints are zero rows.
    """
    m = body.model
    c = body.couplings
    cols = independent_dofs(body)
    G = np.zeros((m.nv, len(cols)))
    for k, i in enumerate(cols):
        G[i, k] = 1.0
    start = 0
    for end in c.level_ends:
        for r in range(start, end):
            x = qpos[c.master_qpos[r]] - c.master_ref[r]
            co = c.coef[r]
            slope = co[1] + 2 * co[2] * x + 3 * co[3] * x**2 + 4 * co[4] * x**3
            G[c.dep_dof[r]] = slope * G[c.master_dof[r]]
        start = end
    return G, cols


def frame_physics(body: Body, qpos, qvel, qacc, bar_mass: float = 0.0,
                  bar_acc=np.zeros(3), points=None, mu: float = MU) -> dict:
    m, d = body.model, body.data
    body.check_couplings(qpos)
    points = poses.foot_contact_points(body) if points is None else points
    qfrc = contacts.inverse_dynamics(m, d, qpos, qvel, qacc)  # leaves kinematics of qpos in d
    ext = np.zeros(m.nv)
    hands = []
    if bar_mass > 0.0:
        f_hand = 0.5 * bar_mass * (GRAVITY - np.asarray(bar_acc, float))
        for side in poses.SIDES:
            p = 0.5 * (_xpos(m, d, f"thirdmc_{side}") + _xpos(m, d, f"3proxph_{side}"))
            ext += contacts.generalized_force(m, d, m.body(f"thirdmc_{side}").id, p, f_hand)
            hands.append(p)
    b = qfrc - ext
    sol = contacts.distribute(m, d, points, mu, b)
    tau = b - sol["generalized"]
    return {
        "qfrc_inverse": qfrc,
        "tau": tau,  # root rows hold the residual
        "residual": sol["residual"],
        "residual_force_N": sol["residual_force"],
        "residual_moment_Nm": sol["residual_moment"],
        "required_force_N": sol["required_force"],
        "contact_forces": sol["forces"],
        "com": d.subtree_com[root_body(m)].copy(),
        "hands": np.array(hands),
    }


def _xpos(m, d, name):
    return d.xpos[m.body(name).id].copy()


def gate(frames: list[dict], body: Body) -> dict:
    """Hicks et al. 2015 residual gate; CoM height of the subject at quiet standing."""
    h = float(body.com(body.standing_qpos())[2])
    g = contacts.hicks_gate([f["residual_force_N"] for f in frames],
                            [f["residual_moment_Nm"] for f in frames],
                            [f["required_force_N"] for f in frames], h)
    g["com_height_m"] = h
    return g


def pelvis_ahead_of_toes(body: Body, ahead: float) -> np.ndarray:
    """Straight body leaning on the ankles until the pelvis is ``ahead`` m in front of the toes."""
    target = poses.toe_line_y(body) - ahead

    def f(ankle):
        return body.point(poses.pose(body, {"ankle": ankle}), "pelvis")[1] - target

    return poses.pose(body, {"ankle": brentq(f, 0.0, 85.0, xtol=1e-12)})
