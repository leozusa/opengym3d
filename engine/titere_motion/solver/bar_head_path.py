"""A barbell pressed around the head (params.bar_path {kind: around_head}).

Behind the neck to overhead, or from the front of the neck over the head to behind it, the straight line
between two keyposes runs through the skull: the blend of their arms pushes the bar into it and the frames,
kept out, jump. Each transition whose line does so passes via poses instead (run.frame_modes follows them
through a cubic spline, as on a floor pull): the bar's centre on the shortest way over or behind the head
in the sagittal plane, CLEAR_M clear of it, at the FRACTIONS of its length; the body at the blend of the
keyposes and the arms fitted to the bar (bar_seeds). Where the
straight line is already clear the bar keeps to it: a blend of the arms' joints alone swings a press that starts
at the front of the shoulders some 10 cm farther forward half way up.

The path is around the head as the keyposes hold it: it does not move the head out of the way. ``behind`` and
``in_front`` name the keypose that holds the bar on that side: wholly past the skull and, behind it, no higher than
its middle (rows of that keypose, its arms started there; judged by the balance gate, bar_path). Without them the
bar of a keypose may be on either side."""

from __future__ import annotations

import numpy as np

from titere_motion.solver import bar_seeds, geometry, settings
from titere_motion.solver.problem import Target

KIND = "around_head"
CLEAR_M = 0.025
START_GAP_M = 0.006
SIDES = ("behind", "in_front")
FRACTIONS = (0.25, 0.5, 0.75)
ARC_POINTS = 48
PULLED, PULL_WEIGHT = ("forearm_pro", "wrist_flex", "wrist_ulnar_dev", "scap_retract", "scap_elev"), 0.5


def beyond(side: str, skull, radius: float, bar, r_bar: float) -> np.ndarray:
    """(..., k) how far (m) a bar's axis is short of being wholly on that ``side`` of a skull and, behind it, how
    far above its middle: at most 0 where it belongs. ``skull`` and ``bar``: world positions of their centres."""
    if side == "in_front":
        return (bar[..., 1] - skull[..., 1] + radius + r_bar)[..., None]
    return np.stack([skull[..., 1] + radius + r_bar - bar[..., 1], bar[..., 2] - skull[..., 2]], axis=-1)


def side_of(solver, kp) -> str | None:
    """The side of the head the bar of a keypose is declared on."""
    return next((s for s in SIDES if applies(solver) and kp is not None and solver.p.bar_path.get(s) == kp), None)


def offsets(solver, b, kp) -> np.ndarray:
    """(B, k) ``beyond`` on these poses for the side of keypose ``kp``."""
    g, r = solver.model.skull()
    return beyond(side_of(solver, kp), b.geom_xpos[:, g], r, solver.grip_frame(b)[0],
                  solver.model.props[solver.bar].data["geoms"][0][3])


def centre(solver, kp, targets: dict, q) -> np.ndarray | None:
    """Where the arms of a keypose behind the head start holding the bar: START_GAP_M clear of the skull, at the
    height the keypose asks for or the skull's middle."""
    if side_of(solver, kp) != "behind":                      # in front is where the arms start by themselves
        return None
    y, z, r = _skull(solver, q)[0]
    t = targets.get(f"prop.{solver.bar}.z")
    if t is not None and t.v is not None:
        z = min(z, float(t.v))
    return np.array([0.0, y + r + solver.model.props[solver.bar].data["geoms"][0][3] + START_GAP_M, z])


def applies(solver) -> bool:
    return (solver.p.bar_path or {}).get("kind") == KIND


def _skull(solver, q) -> np.ndarray:
    """(k, 3): the ends of the head's widest proxy seen from the side, as y, z and radius."""
    b = solver.kin.batch(q, perturb=False)
    P1, P2 = geometry.capsule_ends(b.geom_xpos[:, solver.geom_ids], b.geom_xmat[:, solver.geom_ids], solver.geom_half)
    ks = [k for k, (g, _) in enumerate(solver.geoms) if g == solver.model.skull()[0]]
    return np.array([[*P[0, k, 1:], solver.geom_r[k]] for k in ks for P in (P1, P2)])


def way_round(a: np.ndarray, b: np.ndarray, discs: np.ndarray) -> np.ndarray | None:
    """The corners of the shortest way from ``a`` to ``b`` (y, z) round ``discs`` that keeps higher, or None when
    the straight line is clear of them."""
    c, d = discs[:, :2], b - a
    t = np.clip((c - a) @ d / max(float(d @ d), 1e-12), 0.0, 1.0)
    if (np.linalg.norm(a + t[:, None] * d - c, axis=1) >= discs[:, 2] - 1e-6).all():
        return None
    th = np.linspace(0.0, 2.0 * np.pi, ARC_POINTS, endpoint=False)
    ring = np.concatenate([y[:2] + y[2] * np.stack([np.cos(th), np.sin(th)], axis=1) for y in discs])
    hull = geometry.hull(np.vstack([a, b, ring]))
    ia, ib = (int(np.argmin(np.linalg.norm(hull - p, axis=1))) for p in (a, b))
    if np.linalg.norm(hull[ia] - a) > 1e-6 or np.linalg.norm(hull[ib] - b) > 1e-6:
        return None                                          # an end among the discs: no way round to follow
    n = len(hull)
    ways = [hull[[(ia + k) % n for k in range((ib - ia) % n + 1)]],
            hull[[(ia - k) % n for k in range((ia - ib) % n + 1)]]]
    return max(ways, key=lambda w: float(_along(w, np.linspace(0.0, 1.0, 41))[:, 1].mean()))


def _along(way: np.ndarray, fractions) -> np.ndarray:
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1))])
    return np.stack([np.interp(np.asarray(fractions) * s[-1], s, way[:, k]) for k in (0, 1)], axis=1)


def vias(solver, Q: dict, measure, activate) -> dict:
    """Via poses as run.floor_pull_vias gives them: (a, b) -> ([alpha, ...], [qpos, ...], [measured, ...]).
    ``measure(q)``: a pose's values of the specs' measures; ``activate(kp)``: the contacts of a keypose."""
    out = {}
    if not applies(solver):
        return out
    r_bar = solver.model.props[solver.bar].data["geoms"][0][3]
    for sp in solver.p.timing.spans:
        a, b = sp.source, sp.keypose
        if sp.name != "to" or a == b or (a, b) in out:
            continue
        if (b, a) in out:                                    # the same way back
            al, qs, mv = out[(b, a)]
            out[(a, b)] = ([1.0 - x for x in al[::-1]], qs[::-1], mv[::-1])
            continue
        activate(b)
        # measured from the head, which moves a few centimetres between keyposes
        discs = [_skull(solver, Q[k]) for k in (a, b)]
        at = [solver.grip_frame(solver.kin.batch(Q[k], perturb=False))[0][0, 1:] - d[0, :2] for k, d in zip((a, b), discs)]
        room = r_bar + CLEAR_M
        for p, d in zip(at, discs):                          # an end nearer than that keeps its own distance
            d[:, :2] -= d[0, :2]
            room = min(room, float((np.linalg.norm(d[:, :2] - p, axis=1) - d[:, 2]).min()) - 1e-4)
        ring = 0.5 * (discs[0] + discs[1])
        ring[:, 2] += room
        way = way_round(at[0], at[1], ring)
        if way is None:
            way = np.array(at)                               # clear of it: the straight line itself
        ends = [solver.measures(solver.kin.batch(Q[k], perturb=False)) for k in (a, b)]
        arms = [n for n in PULLED if not any(np.isnan(e[f"{n}.L"]).any() for e in ends)]
        ends = [{n: float(e[f"{n}.L"][0]) for n in arms} for e in ends]
        # the body stays over its feet as between the keyposes: left free, each via pose leaned its own way
        com = [solver.balance_com(solver.kin.batch(Q[k], perturb=False))[0] for k in (a, b)]
        poses = []
        for f, (y, z) in zip(FRACTIONS, _along(way, FRACTIONS)):
            q = (1.0 - f) * Q[a] + f * Q[b]
            q[3:7] /= np.linalg.norm(q[3:7])
            y, z = np.array([y, z]) + _skull(solver, q)[0, :2]
            # weakly toward the straight line between the keyposes' arms: the forearms turn along the way,
            # not all at its end
            pull = {n: Target(n, "deg", v=float((1.0 - f) * ends[0][n] + f * ends[1][n]), w=PULL_WEIGHT) for n in arms}
            q = bar_seeds.with_arms(solver, pull, q, near=True, centre=np.array([0.0, y, z]), force=True)
            rows = [(f"prop.{solver.bar}.{k}", Target(f"prop.{solver.bar}.{k}", "m", v=float(v)), float(v), True)
                    for k, v in (("y", y), ("z", z))] + [(n, t, t.v, False) for n, t in pull.items()]
            mode = {"kp": f"{b}:via", "targets": rows, "prior": q.copy(), "prior_weight": settings.SEED_PRIOR_WEIGHT,
                    "com": None if solver.p.posture == "seated" else (1.0 - f) * com[0] + f * com[1]}
            q = solver.solve_pose(q, mode, settings.KEYPOSE_ITERS)
            poses.append(solver.solve_pose(q, {**mode, "polish": True}, settings.FRAME_ITERS))
        out[(a, b)] = (list(FRACTIONS), poses, [measure(q) for q in poses])
    return out


def widened(lo, hi, values) -> tuple:
    """The envelope of two keyposes' bounds, opened to the via poses between them: the bar passes over the head
    with the arms higher than either end holds them."""
    v = [float(x) for x in values if x is not None and not np.isnan(x)]
    return (lo if lo is None else min([lo, *v])), (hi if hi is None else max([hi, *v]))
