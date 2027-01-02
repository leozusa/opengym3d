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

A MACHINE BESIDE THEM (physics.machines) brings the contacts on its moving part, each with its share of the
part's one equation, and the hands on its fixed handles. ``distribute`` and ``region`` take both as they take a ball: more
unknowns and one equation more. So a motion with both is judged by the region, and its load, its ball and its caps
all count at once.
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import numpy as np
from scipy.optimize import linprog, nnls

from titere_motion.physics import contacts, machines

CAP_W = 20.0                       # no support pushes harder than this many times the weight: keeps ``region`` bounded
FLOOR_COST = 1.0e-3                # the floor under a ball is not shared with anything: its force is what the ball needs
ROUND = 4                          # decimals (m) at which ``region`` takes two sets of points for the same
CLOSER_M = 0.02                    # ``region`` looks closer at the sides this much nearer than the margin asked for
CLOSER_ROUNDS = 8                  # and at most so many times; each finds the corner farthest past a side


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


def distribute(m, d, points: list, mu: float, b: np.ndarray, free: list | None = None, balls: dict | None = None,
               loads=(), hands=()) -> dict:
    """contacts.distribute over ``points`` [Point], plus ``holds`` {name: force (N) on the body} and ``pressed`` {name: N
    along the normals, what ``region`` caps}. ``loads``, ``hands``: of a
    machine, as physics.machines.distribute takes them, and ``machines`` and ``hands`` as it gives them."""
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
    first = len(cols)
    extra = attached(loads, hands)
    for x in extra:
        cols.append(contacts.point_jacobian(m, d, x.body, x.at).T @ x.way)
        cost.append(x.cost)
    if not cols:
        return {**contacts.distribute(m, d, [], mu, b), "holds": {}, "pressed": {}, "hands": [],
                "machines": {ld.prop: machines._share(ld, abs(ld.need) / ld.scale) for ld in loads}}
    A, k = np.array(cols).T, len(cols)
    Ar, br, cost = A[rd], b[rd], np.array(cost)
    if balls:
        B, Fl, rhs = _ball_rows(points, balls, mu)
        pad = np.zeros((len(B), k - B.shape[1]))
        Ar = np.vstack([np.hstack([Ar, np.zeros((6, Fl.shape[1]))]), np.hstack([B, pad, Fl])])
        br, cost = np.concatenate([br, rhs]), np.concatenate([cost, np.full(Fl.shape[1], FLOOR_COST)])
    bodies = len(br)
    if loads:
        M = np.zeros((len(loads), Ar.shape[1]))
        for j, x in enumerate(extra):
            if x.machine is not None:
                M[x.machine, first + j] = x.share
        Ar, br = np.vstack([Ar, M]), np.concatenate([br, [ld.need / ld.scale for ld in loads]])
    full = Ar.shape[1]
    beta, _ = nnls(Ar, br, maxiter=50 * full)
    beta, _ = nnls(np.vstack([contacts.TIE_BREAK_WEIGHT * Ar, np.diag(cost)]),
                   np.concatenate([contacts.TIE_BREAK_WEIGHT * (Ar @ beta), np.zeros(full)]), maxiter=50 * full)
    short = (br - Ar @ beta)[6:bodies].reshape(-1, 6)       # what the balls lack
    off = (br - Ar @ beta)[bodies:]                         # and the machines
    beta = beta[:k]
    supplied = A @ beta
    r = b[rd] - supplied[rd]
    F = np.array([beta[4 * i:4 * i + 4] @ np.array(units[4 * i:4 * i + 4]) for i in range(len(points))]).reshape(-1, 3)
    k0 = 4 * len(points)
    out = {"forces": F, "generalized": supplied, "residual": r,
           "residual_force": float(np.linalg.norm(r[:3]) + np.linalg.norm(short[:, :3], axis=1).sum()),
           "residual_moment": float(np.linalg.norm(r[3:]) + np.linalg.norm(short[:, 3:], axis=1).sum()), "required_force": float(np.linalg.norm(b[rd][:3])),
           "holds": {}, "pressed": {}}
    for p, f in zip(points, F):
        if p.hold:
            out["holds"][p.hold] = out["holds"].get(p.hold, np.zeros(3)) + f
            out["pressed"][p.hold] = out["pressed"].get(p.hold, 0.0) + float(f @ p.normal)
    if free:
        out["free"] = [float(beta[k0 + 2 * i] - beta[k0 + 2 * i + 1]) for i in range(len(free))]
    out["machines"] = {ld.prop: machines._share(ld, abs(float(off[j]))) for j, ld in enumerate(loads)}
    out["hands"] = []
    got: dict = {}
    for x, v in zip(extra, beta[first:]):
        got.setdefault(x.of, [x, np.zeros(3)])[1] += v * x.way
    for x, f in got.values():
        (out["hands"] if x.machine is None else out["machines"][loads[x.machine].prop]["forces"]).append((x.site, x.at, f))
    return out


class Extra(NamedTuple):
    """One way a machine's contact, or a hand on its fixed handle, can push the body."""
    of: int                        # which contact point
    site: str
    body: int
    at: np.ndarray
    way: np.ndarray                # unit force on the body
    cost: float
    machine: int | None            # the load whose equation it enters; None for a hand
    share: float                   # what one newton gives that equation


def attached(loads, hands=()) -> list:
    """[Extra] of the contacts on the moving parts of ``loads`` [physics.machines.Load] and of ``hands`` [(site, body,
    point)], with the ways and the costs physics.machines.distribute gives them."""
    out, n = [], 0
    for site, body, p in hands:
        out += [Extra(n, site, body, p, e, contacts.REST_COST, None, 0.0) for e in (*np.eye(3), *-np.eye(3))]
        n += 1
    for k, ld in enumerate(loads):
        for p in ld.pushes:
            out += [Extra(n, p.site, p.body, p.point, np.asarray(e, float), c, k, float(e @ p.way) / ld.scale)
                    for e, c in zip(*machines._columns(p))]
            n += 1
    return out


def region(points: list, weight: float, cap: float, forces=(), rails=(), ways: int = 12, balls: dict | None = None,
           mu: float = 0.8, loads=(), hands=(), hand_cap: float = np.inf, near=None, room: float = 0.0) -> np.ndarray:
    """(k, 2) corners of the places (x, y) the centre of mass of a body of ``weight`` (N, with what it holds) may stand
    over and be held still by ``points``; empty when there is none.

    ``cap`` (N): the most the points of one ``hold`` push with along their normals. ``forces`` [(point, force)]:
    outside forces on it. ``rails`` [(point, unit way, most (N))]: a guided bar's rail, pushing it either way. ``loads``,
    ``hands``: of a machine held still, as ``distribute`` takes them; a hand pulls at most ``hand_cap`` (N) each way.

    ``ways`` directions leave out the corners between two of them, and where a side is square to one of them either of
    its ends is as good an answer: a belly on a ball with the feet behind had 2 cm of room where there were 5. So the
    sides less than ``room`` (m) from ``near`` (x, y), the centre of mass, are looked at again along their own normal
    until nothing is past them."""
    F, M = np.zeros(3), np.zeros(3)
    for p, f in forces:
        F += f
        M += contacts.cross(p, f)
    key = (tuple((tuple(np.round(p.at, ROUND)), tuple(np.round(p.normal, 3)), p.mu, p.hold, p.ball) for p in points), round(weight, 1),
           round(cap, 1), tuple(np.round(F, 0)), tuple(np.round(M, 0)),
           tuple((tuple(np.round(p, 2)), tuple(np.round(n, 3)), round(c, 0)) for p, n, c in rails), ways,
           tuple((k, tuple(np.round(x.under, ROUND)), round(x.weight, 1), x.patch) for k, x in sorted((balls or {}).items())), mu,
           tuple((tuple(np.round(x.at, ROUND)), tuple(np.round(x.way, 4)), x.machine, round(x.share, 4)) for x in attached(loads, hands)),
           tuple(round(ld.need / ld.scale, 1) for ld in loads), round(min(hand_cap, CAP_W * weight), 1))
    corners = _region(key)
    return corners.copy() if near is None or not len(corners) else _closer(key, corners, np.asarray(near, float), room + CLOSER_M)


def _closer(key, corners: np.ndarray, near: np.ndarray, room: float) -> np.ndarray:
    """``corners`` and those past the sides less than ``room`` from ``near``."""
    from titere_motion.solver.geometry import hull
    known = set()
    for _ in range(CLOSER_ROUNDS):
        poly, more = hull(corners), []
        for p, q in zip(poly, np.roll(poly, -1, axis=0)):
            out = np.array([q[1] - p[1], p[0] - q[0]])
            if not out.any():
                continue                     # one point
            out /= np.linalg.norm(out)
            way = round(float(np.arctan2(out[1], out[0])), 6)
            if (p - near) @ out >= room or way in known:
                continue
            known.add(way)
            x = _farthest(key, way)
            if x is not None and (x - p) @ out > 10.0 ** -ROUND:
                more.append(x)
        if not more:
            break
        corners = np.vstack([corners, more])
    return corners.copy()


@lru_cache(maxsize=4096)
def _region(key) -> np.ndarray:
    """The farthest corner each of the key's ways finds."""
    ways = key[6]
    found = [_farthest(key, a) for a in np.arange(ways) * 2.0 * np.pi / ways]
    return np.zeros((0, 2)) if any(x is None for x in found) else np.array(found).reshape(-1, 2)


@lru_cache(maxsize=16384)
def _farthest(key, a: float):
    """The place farthest along the way ``a`` (rad) the centre of mass may stand over; None when there is none."""
    programme = _programme(key)
    if programme is None:
        return None
    k, size, limits = programme
    c = np.zeros(size)
    c[k:k + 2] = -np.cos(a), -np.sin(a)
    got = linprog(c, method="highs", **limits)
    return got.x[k:k + 2] if got.status == 0 else None


@lru_cache(maxsize=512)
def _programme(key):
    """(where the place is among the unknowns, how many they are, linprog's constraints) of a region; None without forces."""
    points, W, cap, F, M, rails, _, balls, mu_floor, extra, needs, hand_cap = key
    cols = []
    for at, normal, mu, *_ in points:
        cols += [np.concatenate([e, contacts.cross(at, e)]) for e in contacts.pyramid(mu, normal)]
    bound = [(0.0, CAP_W)] * len(cols)
    for p, n, most in rails:
        cols.append(np.concatenate([n, contacts.cross(p, n)]))
        bound.append((-most / W, most / W))
    first = len(cols)
    for at, way, machine, _ in extra:
        cols.append(np.concatenate([way, contacts.cross(at, way)]))
        bound.append((0.0, CAP_W if machine is not None else hand_cap / W))
    k = len(cols)
    if not k:
        return None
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
    if needs:
        E = np.zeros((len(needs), A.shape[1]))
        for j, (_, _, machine, share) in enumerate(extra):
            if machine is not None:
                E[machine, first + j] = share
        A, rhs = np.vstack([A, E]), np.concatenate([rhs, np.array(needs) / W])
    more = A.shape[1] - (k + 2)
    names = sorted({h for _, _, _, h, _ in points if h})
    G = np.zeros((len(names), k + 2 + more))
    for j, (_, normal, mu, h, _) in enumerate(points):
        if h:
            G[names.index(h), 4 * j:4 * j + 4] = contacts.pyramid(mu, normal) @ np.asarray(normal)
    bound += [(None, None)] * 2 + [(0.0, CAP_W)] * more
    return k, k + 2 + more, {"A_ub": G if names else None, "b_ub": np.full(len(names), cap / W) if names else None, "A_eq": A,
                             "b_eq": rhs, "bounds": bound}
