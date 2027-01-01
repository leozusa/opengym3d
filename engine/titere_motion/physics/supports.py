"""Forces of a body whose supports are not all flat ground under it (model.supports): what holds the feet down, a pad
that leans, straps, a ball.

A support is a set of points, each pushing along its own normal inside its friction pyramid (``Point``).
``distribute`` is physics.contacts.distribute over them. What holds the feet down costs
contacts.REST_COST times as much as what carries weight, so it gives what balance needs of it and no more: the
force judged against its cap is then the least that will do.

A BALL is between the body and the floor and holds nothing by itself: what the body puts on it, its weight and what
the floor gives it over a small patch under its middle balance. Those six equations stand beside the body's
six, with the floor's forces on the ball as unknowns of their own, so a force on the body that the ball could not pass to the floor
does not exist. What is missing there counts as the body's residual.

STANDING STILL. With a roller over the feet the supports have no polygon: the ground reaction may act far
outside the ground the body touches. What takes the polygon's place is the set of places the centre of mass may
stand over with some contact forces, all inside their pyramids, holding the body still: a convex
set (Bretl & Lall 2008), here with a cap on what holds down. ``region`` gives it, by one linear programme per direction; on
flat ground it is the polygon itself.
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import numpy as np
from scipy.optimize import linprog, nnls

from titere_motion.physics import contacts

CAP_W = 20.0                       # no support pushes harder than this many times the weight: keeps ``region`` bounded
FLOOR_COST = 1.0e-3                # the floor under a ball is not shared with anything: its force is what the ball needs
ROUND = 4                          # decimals (m) at which ``region`` takes two sets of points for the same


class Point(NamedTuple):
    body: int
    at: np.ndarray                 # world
    normal: np.ndarray             # into the body
    cost: float = 1.0
    mu: float = 0.8
    hold: str = ""                 # what it holds down: the points of one name share a cap
    ball: str = ""                 # the ball it is on


class Ball(NamedTuple):
    under: np.ndarray              # the floor under its middle (world)
    weight: float                  # N
    patch: float                   # m


def _floor_points(ball: Ball) -> np.ndarray:
    return ball.under + ball.patch * np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])


def _ball_rows(points: list, balls: dict, mu: float, scale: float = 1.0) -> tuple:
    """(rows (6 per ball) of the points' pyramid columns, rows of the floor's own columns, right side): each ball's
    forces, then its moments about the floor under it; ``scale`` divides the weight."""
    names = sorted(balls)
    A = np.zeros((6 * len(names), 4 * len(points)))
    for i, p in enumerate(points):
        if p.ball:
            j = 6 * names.index(p.ball)
            for k, e in enumerate(contacts.pyramid(p.mu, p.normal)):
                A[j:j + 6, 4 * i + k] = -np.concatenate([e, contacts.cross(np.asarray(p.at) - balls[p.ball].under, e)])
    F = np.zeros((6 * len(names), 16 * len(names)))
    rhs = np.zeros(6 * len(names))
    for j, name in enumerate(names):
        for i, w in enumerate(_floor_points(balls[name])):
            for k, e in enumerate(contacts.pyramid(mu, (0.0, 0.0, 1.0))):
                F[6 * j:6 * j + 6, 16 * j + 4 * i + k] = np.concatenate([e, contacts.cross(w - balls[name].under, e)])
        rhs[6 * j + 2] = balls[name].weight / scale
    return A, F, rhs


def distribute(m, d, points: list, mu: float, b: np.ndarray, free: list | None = None, balls: dict | None = None) -> dict:
    """contacts.distribute over ``points`` [Point], plus ``holds`` {name: force (N) on the body}."""
    rd = contacts.root_dofs(m)
    cols, units, cost = [], [], []
    for p in points:
        J = contacts.point_jacobian(m, d, p.body, p.at)
        for e in contacts.pyramid(p.mu, p.normal):
            cols.append(J.T @ e)
            units.append(e)
            cost.append(p.cost)
    for col in free or ():
        cols += [col, -col]
        cost += [1.0, 1.0]
    if not cols:
        return {**contacts.distribute(m, d, [], mu, b), "holds": {}}
    A, k = np.array(cols).T, len(cols)
    Ar, br, cost = A[rd], b[rd], np.array(cost)
    if balls:
        B, Fl, rhs = _ball_rows(points, balls, mu)
        pad = np.zeros((len(B), k - B.shape[1]))
        Ar = np.vstack([np.hstack([Ar, np.zeros((6, Fl.shape[1]))]), np.hstack([B, pad, Fl])])
        br, cost = np.concatenate([br, rhs]), np.concatenate([cost, np.full(Fl.shape[1], FLOOR_COST)])
    full = Ar.shape[1]
    beta, _ = nnls(Ar, br, maxiter=50 * full)
    beta, _ = nnls(np.vstack([contacts.TIE_BREAK_WEIGHT * Ar, np.diag(cost)]),
                   np.concatenate([contacts.TIE_BREAK_WEIGHT * (Ar @ beta), np.zeros(full)]), maxiter=50 * full)
    short = (br - Ar @ beta)[6:].reshape(-1, 6)             # what the balls lack
    beta = beta[:k]
    supplied = A @ beta
    r = b[rd] - supplied[rd]
    F = np.array([beta[4 * i:4 * i + 4] @ np.array(units[4 * i:4 * i + 4]) for i in range(len(points))]).reshape(-1, 3)
    k0 = 4 * len(points)
    out = {"forces": F, "generalized": supplied, "residual": r,
           "residual_force": float(np.linalg.norm(r[:3]) + np.linalg.norm(short[:, :3], axis=1).sum()),
           "residual_moment": float(np.linalg.norm(r[3:]) + np.linalg.norm(short[:, 3:], axis=1).sum()), "required_force": float(np.linalg.norm(b[rd][:3])), "holds": {}}
    for p, f in zip(points, F):
        if p.hold:
            out["holds"][p.hold] = out["holds"].get(p.hold, np.zeros(3)) + f
    if free:
        out["free"] = [float(beta[k0 + 2 * i] - beta[k0 + 2 * i + 1]) for i in range(len(free))]
    return out


def region(points: list, weight: float, cap: float, forces=(), rails=(), ways: int = 12, balls: dict | None = None,
           mu: float = 0.8) -> np.ndarray:
    """(k, 2) corners of the places (x, y) the centre of mass of a body of ``weight`` (N, with what it holds) may stand
    over and be held still by ``points``; empty when there is none.

    ``cap`` (N): the most the points of one ``hold`` push with along their normals. ``forces`` [(point, force)]:
    outside forces on it. ``rails`` [(point, unit way, most (N))]: a guided bar's rail, pushing it either way."""
    F, M = np.zeros(3), np.zeros(3)
    for p, f in forces:
        F += f
        M += contacts.cross(p, f)
    key = (tuple((tuple(np.round(p.at, ROUND)), tuple(np.round(p.normal, 3)), p.mu, p.hold, p.ball) for p in points), round(weight, 1),
           round(cap, 1), tuple(np.round(F, 0)), tuple(np.round(M, 0)),
           tuple((tuple(np.round(p, 2)), tuple(np.round(n, 3)), round(c, 0)) for p, n, c in rails), ways,
           tuple((k, tuple(np.round(x.under, ROUND)), round(x.weight, 1), x.patch) for k, x in sorted((balls or {}).items())), mu)
    return _region(key).copy()


@lru_cache(maxsize=4096)
def _region(key) -> np.ndarray:
    points, W, cap, F, M, rails, ways, balls, mu_floor = key
    cols = []
    for at, normal, mu, *_ in points:
        cols += [np.concatenate([e, contacts.cross(at, e)]) for e in contacts.pyramid(mu, normal)]
    bound = [(0.0, CAP_W)] * len(cols)
    for p, n, most in rails:
        cols.append(np.concatenate([n, contacts.cross(p, n)]))
        bound.append((-most / W, most / W))
    k = len(cols)
    if not k:
        return np.zeros((0, 2))
    # unknowns: the contacts' forces over the weight, then the place (x, y) the centre of mass is over
    A = np.zeros((6, k + 2))
    A[:, :k] = np.array(cols).T
    A[3, k + 1], A[4, k] = -1.0, 1.0
    rhs = np.concatenate([np.array([0.0, 0.0, 1.0]) - np.asarray(F) / W, -np.asarray(M) / W])
    if balls:
        on = {name: Ball(np.array(under), w, patch) for name, under, w, patch in balls}
        B, Fl, more = _ball_rows([Point(0, np.array(a_), np.array(n_), mu=m_, ball=bl) for a_, n_, m_, _, bl in points], on, mu_floor, W)
        rest = np.zeros((len(B), k + 2 - B.shape[1]))
        A = np.hstack([np.vstack([A, np.hstack([B, rest])]), np.vstack([np.zeros((6, Fl.shape[1])), Fl])])
        rhs = np.concatenate([rhs, more])
    extra = A.shape[1] - (k + 2)
    names = sorted({h for _, _, _, h, _ in points if h})
    G = np.zeros((len(names), k + 2 + extra))
    for j, (_, normal, mu, h, _) in enumerate(points):
        if h:
            G[names.index(h), 4 * j:4 * j + 4] = contacts.pyramid(mu, normal) @ np.asarray(normal)
    bound += [(None, None)] * 2 + [(0.0, CAP_W)] * extra
    out = []
    for a in np.arange(ways) * 2.0 * np.pi / ways:
        c = np.zeros(k + 2 + extra)
        c[k:k + 2] = -np.cos(a), -np.sin(a)
        got = linprog(c, A_ub=G if names else None, b_ub=np.full(len(names), cap / W) if names else None, A_eq=A, b_eq=rhs,
                      bounds=bound, method="highs")
        if got.status != 0:
            return np.zeros((0, 2))
        out.append(got.x[k:k + 2])
    return np.array(out)
