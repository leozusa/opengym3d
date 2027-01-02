"""Solve and audit of a dynamic spec (params.dynamics): its keyposes as any posture of the table, then every
frame at once (solver.trajectory), then the solver's audit with what a moving body is judged by.

The keyposes here only say the shape the body passes through: the curve through them is where the trajectory
starts, and their targets are asked of their own frames again. Each is found twice, from the posture's start and from
the keypose before it (two legs that change places are not reached from each other), and the better one is kept.

The audit is the one of every spec (run.audit) less what only a slow body has to keep: the centre of mass over its feet,
the torque of the pose held still, the caps of the controlled lifts and the eased path between keyposes. In their
place, the caps of the ``dynamics`` table; the forces are the gates' to judge (gates.dynamic, gates.dynamics)."""

from __future__ import annotations

import numpy as np

from titere_motion.gates.common import runs
from titere_motion.solver import dynamic_spec, geometry, poses, settings, trajectory

STILL = ("balance:com_", "torque:", "trajectory:", "target:transition.", "loop:arms")


KEYPOSE_ITERS = 60


def identity() -> dict:
    return {"KEYPOSE_ITERS": KEYPOSE_ITERS}


def keyposes(solver) -> dict:
    """Every keypose (kp -> qpos) in order of first appearance, and the anchors of the contacts it puts down."""
    from titere_motion.solver import run
    p = solver.p
    Q, before = {}, None
    for kp in p.timing.keypose_order():
        solver.set_active(run.keypose_active(p, kp))
        targets = p.keyposes.get(kp, {})
        rows = [(n, t, t.v, t.hard) for n, t in targets.items()]
        found = []
        for q0 in [None] + ([before] if before is not None else []):
            q = poses.start(solver, kp, targets, rows, q0)
            mode = {"kp": kp, "targets": rows, "prior": q.copy(), "prior_weight": settings.PRIOR_WEIGHT, "fit": True}
            q = solver.solve_pose(q, mode, KEYPOSE_ITERS)
            found.append((misfit(solver, q, mode), len(found), q, mode))
        _, _, q, mode = min(found, key=lambda x: x[:2])
        if solver.fix_anchors(q, kp):
            q = solver.solve_pose(q, mode, settings.FRAME_ITERS)
        Q[kp] = before = q
    return Q


def misfit(solver, q, mode) -> float:
    """How far a pose is from everything its keypose asks: the weighted squares of its rows, as poses.fit weighs them."""
    from titere_motion.solver.solve import LEVEL
    solver._sel = {}
    out = 0.0
    for r in solver.rows(q, mode):
        if r.name != "prior":
            v = np.maximum(r.r, 0.0) if r.kind == "le" else r.r
            out += settings.FIT_LEVEL_WEIGHTS[LEVEL[r.level]] ** 2 * r.w * float(v @ v)
    return round(out, 6)


def partner(problem, c):
    """The sole contact of the same foot that stands on the floor together with a forefoot's or a heel's, or None."""
    base, _, side = c.site.partition(".")
    if base not in ("forefoot", "heel") or c.on != "floor":
        return None
    return next((o for o in problem.contacts if o.site == f"sole.{side}" and o.on == c.on and
                 any(o.active_in(k) and c.active_in(k) for k in problem.keyposes)), None)


def place_feet(problem) -> None:
    """The places the spec leaves out because others say them. A foot that lands on its ball or its heel (contact
    ``forefoot`` or ``heel`` first, then ``sole``) lands where its sole's own place puts that part of it; and in a rep
    that advances, a contact of the first frame and the same one of the last are the advance apart."""
    p, model, shift = problem, problem.model, problem.dynamics.shift
    d = model.forward(model.rest_qpos())
    for c in p.contacts:
        own, sole = p.placement.get(c.anchor, {}), partner(p, c)
        at = p.placement.get(sole.anchor, {}) if sole is not None else {}
        if "x" in own and "y" in own or "x" not in at or "y" not in at or not any(shift) and sole.active_in(first(p, c)):
            continue                     # put down with its sole, the sole's place is enough
        off = d.site_xpos[model.sites[c.site]] - d.site_xpos[model.sites[sole.site]]
        yaw = np.radians(at.get("yaw", 0.0))
        p.placement[c.anchor] = {**({"yaw": at["yaw"]} if "yaw" in at else {}),
                                 "x": at["x"] + np.cos(yaw) * off[0] - np.sin(yaw) * off[1],
                                 "y": at["y"] + np.sin(yaw) * off[0] + np.cos(yaw) * off[1]}
    if any(shift):
        begin, end = ({c.site: c for c in p.contacts if c.active_in(p.timing.spans[k].keypose)} for k in (0, -1))
        for site in sorted(set(begin) & set(end)):
            a, b = begin[site], end[site]
            pa, pb = p.placement.get(a.anchor, {}), p.placement.get(b.anchor, {})
            if a is b or ("y" in pa) == ("y" in pb):
                continue
            src, sg, dst = (pa, 1.0, b) if "y" in pa else (pb, -1.0, a)
            p.placement[dst.anchor] = {**src, "x": src["x"] + sg * shift[0], "y": src["y"] + sg * shift[1]}


def first(problem, c) -> str:
    return next(k for k in problem.timing.keypose_order() if c.active_in(k))


def solve(problem):
    from titere_motion.solver import run
    from titere_motion.solver.solve import Solution, Solver
    solver = Solver(problem)
    place_feet(problem)
    Q = keyposes(solver)
    problem.carry = dynamic_spec.heel_carry(problem)
    frames, diag = trajectory.solve(solver, Q)
    at = {}
    for sp in problem.timing.spans:
        at.setdefault(sp.keypose, sp.end)
    reached = {kp: frames[i].copy() for kp, i in at.items()}
    names = sorted({n for t in problem.keyposes.values() for n in t})
    measured = {}
    for kp, q in reached.items():
        solver.set_active(run.keypose_active(problem, kp))
        measured[kp] = run._measured(solver, q, names)
    sol = Solution(frames=frames, keyposes=reached, anchors=dict(solver.anchors), measured=measured, items=[],
                   diagnostics={"unused_params": problem.unused_params, "descriptive_params": problem.descriptive_params,
                                "frame_targets": {}, "anchored_at": dict(solver.anchored_at), "frame_priors": {},
                                "vias": {}, "trajectory": diag})
    sol.items = [it for it in run.audit(solver, sol) if not it["target"].startswith(STILL)] + caps(solver, sol)
    order = {f"P{k}": k for k in range(5)}
    sol.items.sort(key=lambda it: (order[it["priority"]], it.get("weighted", False), it["target"]))
    return sol


def caps(solver, sol) -> list:
    """P1 items of the frames past a speed or acceleration cap of the ``dynamics`` table."""
    fps, names = solver.p.timing.fps, solver.model.dof_names
    q = np.array(sol.frames)
    j = np.degrees(q[:, solver.hinge_q])
    n = len(q)
    turn = np.degrees(geometry.turns(q[:-1, 3:7], q[1:, 3:7])) * fps
    vel = np.vstack([np.zeros(j.shape[1]), np.abs(np.diff(j, axis=0)) * fps])
    acc = np.zeros(j.shape)
    acc[1:-1] = np.abs(np.diff(j, 2, axis=0)) * fps ** 2
    th = trajectory.threshold
    series = [(f"joint_speed.{nm}", vel[:, k], th("caps", "joint_speed_max_deg_s"), "deg/s") for k, nm in enumerate(names)]
    series += [(f"joint_acceleration.{nm}", acc[:, k], th("caps", "joint_acceleration_max_deg_s2"), "deg/s^2")
               for k, nm in enumerate(names)]
    series.append(("root_turn", np.concatenate([[0.0], np.linalg.norm(turn, axis=1)]), th("caps", "root_turn_max_deg_s"), "deg/s"))
    out = []
    for name, v, cap, unit in series:
        bad = v > cap
        if n and bad.any():
            out.append({"target": f"trajectory:{name}", "priority": "P1", "residual": round(float(v.max() - cap), 6),
                        "unit": unit, "frame_ranges": runs(bad), "gate": "solver", "check": "trajectory", "blocking": True})
    return out
