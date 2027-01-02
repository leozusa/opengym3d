"""Hierarchical (lexicographic) least squares with inequalities.

Each level holds equality rows ``A dq = b`` (objectives) and inequality rows ``G dq <= h``.
Levels are solved in order, highest first. Level k:

    minimize   ||A_k (dq + N z) - b_k||^2 + lam^2 ||z||^2 + w ||t||^2
    subject to G_k (dq + N z) - t <= h_k,  t >= 0                 (its own inequalities, slack t)
               G_j (dq + N z) <= h_j + s_j   for every level j < k (what each level above achieved)

where dq is the step of the levels above and N the projector onto the null space of their
equality rows. The slack weight w is large, so a level meets its inequalities whenever the
levels above leave room, and otherwise gets as close as it can; s_k = max(0, G_k dq - h_k) is
then frozen for every level below, which may never make it worse. Equalities of a level move
the step only in the null space of the levels above (N), so a lower level can never undo a
higher one to first order, and its inequalities bind it exactly (an inequality at its bound
still lets the step move back inside).

Each level is an inequality-constrained least-squares problem (LSI), solved exactly by the
Lawson & Hanson reduction LSI -> LDP -> NNLS (Solving Least Squares Problems, 1974, ch. 23;
scipy.optimize.nnls): deterministic, no random start.
"""

from __future__ import annotations

import dataclasses

import numpy as np
from scipy.optimize import nnls

from titere_motion.solver import settings

SLACK_WEIGHT = 1.0e4


@dataclasses.dataclass
class Level:
    A: np.ndarray            # (m, nv)
    b: np.ndarray            # (m,)
    G: np.ndarray            # (p, nv)
    h: np.ndarray            # (p,)
    max_step: float = np.inf # cap on the norm of this level's own step

    @classmethod
    def empty(cls, nv: int, max_step: float = np.inf) -> "Level":
        return cls(np.zeros((0, nv)), np.zeros(0), np.zeros((0, nv)), np.zeros(0), max_step)


def svd(M: np.ndarray):
    """Thin SVD (U, S, Vt). LAPACK's divide-and-conquer driver (numpy's) can fail to converge on a
    finite, badly scaled matrix; the QR-iteration driver (gesvd) is then used instead."""
    try:
        return np.linalg.svd(M, full_matrices=False)
    except np.linalg.LinAlgError:
        import scipy.linalg
        return scipy.linalg.svd(M, full_matrices=False, lapack_driver="gesvd")


def lstsq(M: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The least-squares solution of M x = y, by the same two drivers as ``svd``: numpy's divide and conquer, and the
    QR iteration (gelss) where that one does not converge."""
    try:
        return np.linalg.lstsq(M, y, rcond=None)[0]
    except np.linalg.LinAlgError:
        import scipy.linalg
        return scipy.linalg.lstsq(M, y, lapack_driver="gelss")[0]


def lsi(E: np.ndarray, f: np.ndarray, C: np.ndarray, d: np.ndarray, candidate: list | None = None) -> np.ndarray:
    """argmin ||E x - f|| subject to C x >= d, for E of full column rank (Lawson & Hanson);
    None when no feasible point is found. ``candidate``: a list that receives the point the
    reduction ended on (the unconstrained optimum when it judged the problem infeasible), for
    a caller that can back off from it toward a feasible point."""
    n = E.shape[1]
    U, S, Vt = svd(E)
    K = Vt.T / S                                    # x = K (y + U^T f)
    x0 = K @ (U.T @ f)
    if C.shape[0] == 0:
        return x0
    Gh = C @ K
    hh = d - C @ x0
    if np.all(hh <= 0.0):
        return x0
    E2 = np.vstack([Gh.T, hh[None, :]])            # (n + 1, p)
    f2 = np.zeros(n + 1)
    f2[-1] = 1.0
    u, _ = nnls(E2, f2, maxiter=50 * E2.shape[1] + 100)
    r = E2 @ u - f2
    if abs(r[-1]) < 1e-12:
        if candidate is not None:
            candidate.append(x0)
        return None                                 # infeasible (numerically): no step
    y = -r[:n] / r[-1]
    x = K @ y + x0
    if C.shape[0] and np.min(C @ x - d) < -1e-6 * (1.0 + np.abs(d).max()):
        if candidate is not None:
            candidate.append(x)
        return None                                 # NNLS did not reach a feasible point
    return x


def back_off(base: np.ndarray, cand: np.ndarray, C: np.ndarray, d: np.ndarray) -> np.ndarray:
    """The point of the segment from a feasible ``base`` (C base >= d) toward ``cand`` farthest
    along it that keeps C x >= d: base + alpha (cand - base), alpha in [0, 1]."""
    step = cand - base
    cs = C @ step
    slack = C @ base - d
    lim = cs < -1e-15
    alpha = 1.0 if not lim.any() else float(np.clip(np.min(np.maximum(slack[lim], 0.0) / -cs[lim]), 0.0, 1.0))
    return base + alpha * step


def held_rhs(G: np.ndarray, dq: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Right-hand side d of a held inequality G (dq + N z) <= h for the next level, written
    -G N z >= d: no worse than its frozen bound h or than where it stands now, whichever is
    larger, d = min(G dq - h, 0). Roundoff in the steps of the levels between can leave a held
    row a hair past h; asking the next level to bring it back would make an LSI with a zero row
    (a direction no lower level can move) infeasible, and the level would take no step."""
    return np.minimum(G @ dq - h, 0.0)


def solve(levels: list, nv: int, lam: float = settings.DAMPING, tol: float = settings.RANK_TOL,
          weights: np.ndarray | None = None) -> np.ndarray:
    """The step of the whole hierarchy (tangent space, nv). ``weights`` (nv,): the cost of moving
    each direction in the damping term (1 by default); a level with only inequalities moves
    the cheapest directions first."""
    dq = np.zeros(nv)
    W = np.eye(nv) if weights is None else np.diag(np.asarray(weights, float))
    N = np.eye(nv)
    held_G, held_h = [], []                         # inequalities of the levels above, with slack
    for lv in levels:
        p = lv.G.shape[0]
        m = lv.A.shape[0]
        if m == 0 and p == 0:
            continue
        own_viol = lv.G @ dq - lv.h if p else np.zeros(0)
        HG = np.vstack(held_G) if held_G else np.zeros((0, nv))
        Hh = np.concatenate(held_h) if held_h else np.zeros(0)
        if m == 0 and np.all(own_viol <= 0.0):
            # nothing to minimise and nothing violated: no step, keep the inequalities
            held_G.append(lv.G)
            held_h.append(lv.h.copy())
            continue
        # unknowns: z (nv) and the slack t (p) of this level's inequalities
        E = np.zeros((m + nv + p, nv + p))
        f = np.zeros(m + nv + p)
        if m:
            E[:m, :nv] = lv.A @ N
            f[:m] = lv.b - lv.A @ dq
        E[m:m + nv, :nv] = lam * W
        if p:
            E[m + nv:, nv:] = np.sqrt(SLACK_WEIGHT) * np.eye(p)
        rows, rhs = [], []
        if p:
            # -G N z + t >= G dq - h ;  t >= 0
            rows.append(np.hstack([-lv.G @ N, np.eye(p)]))
            rhs.append(own_viol)
            rows.append(np.hstack([np.zeros((p, nv)), np.eye(p)]))
            rhs.append(np.zeros(p))
        if HG.shape[0]:
            rows.append(np.hstack([-HG @ N, np.zeros((HG.shape[0], p))]))
            rhs.append(held_rhs(HG, dq, Hh))
        C = np.vstack(rows) if rows else np.zeros((0, nv + p))
        d = np.concatenate(rhs) if rhs else np.zeros(0)
        cand = []
        x = lsi(E, f, C, d, cand)
        if x is None:
            # z = 0 with the slack at the current violation is always feasible: back off from the
            # point the reduction ended on toward it, as far as the inequalities allow (no step
            # at worst), rather than take one that ignores the levels above
            base = np.zeros(nv + p)
            if p:
                base[nv:] = np.maximum(own_viol, 0.0)
            x = back_off(base, cand[0], C, d) if cand else base
        step = N @ x[:nv]
        n = float(np.linalg.norm(step))
        if n > lv.max_step:
            step *= lv.max_step / n
        dq = dq + step
        if p:
            held_G.append(lv.G)
            held_h.append(lv.h + np.maximum(lv.G @ dq - lv.h, 0.0))
        if m:
            M = lv.A @ N
            _, S, Vt = svd(M)
            keep = S > tol
            if keep.any():
                V = Vt[keep]
                N = N - V.T @ V
    return dq
