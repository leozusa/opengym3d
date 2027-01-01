"""Starting poses of the whole body for a barbell held in both hands where the seeds of run do not reach.

    a wide-stance pull          a keypose that lowers the bar to a height with params.stance sumo (run._hinge_seed
                                is sagittal: it neither opens nor turns the hips)
    a bar behind the legs       the same with params.bar_position behind_body, whatever the stance
    a squat under a held bar    the bottom of a squat with the bar overhead

A least-squares fit of the root (height, fore-aft place and pitch, on the midline), the legs, the spine and the
hanging or raised arms with both feet on their anchors, the bar at its height (or overhead) and, with a
vertical bar path, over the midfoot; every limit, posture band and bound of the keypose with a degree to spare; the
bar clear of the legs, on its own side of them; the centre of mass within the balance tolerance; the
keypose's weighted targets pulling weakly. Then the arms alone, fitted to the bar where that put it (bar_seeds).
Deterministic: fixed starts, the best fit wins, ties to the earliest."""

from __future__ import annotations

import numpy as np

from titere_motion import tables
from titere_motion.model import bar_places
from titere_motion.motion import compose
from titere_motion.solver import bar_seeds, geometry, settings

SIDES = ("L", "R")
MARGIN_DEG = 1.0
LEGS = ("ankle_dorsi", "subtalar_inv", "knee_flex", "hip_flex", "hip_add", "hip_rot")
SPINE = ("lumbar_flex", "thoracic_flex")
ARMS = ("scap_elevation", "scap_abduction", "gh_elevation", "gh_plane_of_elevation")
# LEGS, SPINE: a wide pull from high and from low hips; a bar behind the legs; a squat under a bar
WIDE = ((15.0, 5.0, 75.0, 95.0, -28.0, -25.0, 5.0, 0.0), (10.0, 5.0, 60.0, 100.0, -25.0, -20.0, 8.0, 5.0))
BEHIND = ((30.0, 0.0, 95.0, 85.0, -8.0, 0.0, 5.0, 0.0), (25.0, 0.0, 80.0, 75.0, -8.0, 0.0, 8.0, 5.0))
UNDER = ((34.0, 0.0, 105.0, 95.0, -12.0, -5.0, 0.0, -8.0), (30.0, 0.0, 95.0, 90.0, -15.0, -5.0, -5.0, -10.0))


def behind(solver) -> bool:
    return bar_seeds.in_both_hands(solver) and solver.p.params.get("bar_position") == "behind_body"


def wide(solver) -> bool:
    """A stance that a sagittal hinge cannot reach the bar from (params.stance sumo)."""
    return bar_seeds.in_both_hands(solver) and bar_places.sumo(solver.p.params)


def overhead(solver, q) -> bool:
    """Both hands hold the bar over the head, the feet on their anchors."""
    if not bar_seeds.in_both_hands(solver) or not {"sole.L", "sole.R"} <= set(solver.anchors):
        return False
    b = solver.kin.batch(q, perturb=False)
    top = float(b.xpos[0, solver.model.segments["head"], 2])
    return float(solver.grip_frame(b)[0][0, 2]) > top + 0.1 * solver.H


def fit(solver, targets: dict, q0: np.ndarray, starts, z_bar: float | None = None, clearance: float = 0.0) -> np.ndarray:
    """The pose (module docstring) from ``q0``, whose other joints it keeps; ``z_bar`` None: the arms stay raised."""
    from scipy.optimize import least_squares

    p, m = solver.p, solver.model
    base = {n: float(np.degrees(q0[m.qadr[n]])) for n in m.dof_names}
    names = LEGS + SPINE + ARMS
    sided = [f"{k}.L" in m.range_deg for k in names]
    rng = np.array([m.range_deg[f"{k}.L" if s else k] for k, s in zip(names, sided)], float)
    lo = np.concatenate([[-30.0, -0.6, 0.15], rng[:, 0] + MARGIN_DEG])
    hi = np.concatenate([[90.0, 0.6, 1.3], rng[:, 1] - MARGIN_DEG])
    bands = (tables.load("postures")["postures"].get(p.posture) or {}).get("bands", {})
    bounds = [(n, t.lo, t.hi) for n, t in targets.items() if not n.startswith("prop.") and (t.lo is not None or t.hi is not None)]
    valued = [(n, t) for n, t in targets.items() if t.v is not None and not n.startswith("prop.")]
    hw = p.grip_half_width_m or 1.35 * abs(float(m.anth.landmarks["sjc"][0]))
    r_bar = m.props[solver.bar].data["geoms"][0][3]
    leg = [k for k, (_, seg) in enumerate(solver.geoms) if seg.split(".")[0] in ("femur", "tibia", "pelvis")]
    bal, bp = p.balance or {}, p.bar_path or {}
    tol = float(bal["tol_H"]) * solver.H if bal.get("com_over") == "midfoot" and "tol_H" in bal else None
    over = bp.get("kind") == "vertical" and bp.get("over") == "midfoot"
    back = behind(solver)
    arms0 = np.array([base[f"{k}.L"] for k in ARMS])

    def pose(x):
        j = dict(base)
        for k, s, v in zip(names, sided, x[3:]):
            j.update({f"{k}.{e}": float(v) for e in SIDES} if s else {k: float(v)})
        if z_bar is None:
            j.update({f"scap_upward_rot.{e}": base["scap_upward_rot.L"] for e in SIDES})
        return m.qpos(np.array([0.0, x[1], x[2]]), compose.axis_angle_quat((1.0, 0.0, 0.0), float(x[0])), j), j

    def residual(x):
        q, j = pose(x)
        b = solver.kin.batch(q, perturb=False)
        meas = solver.measures(b)
        mid = 0.5 * sum(b.site_xpos[0, m.sites[f"midfoot.{s}"]] for s in SIDES)
        now = np.stack([b.points(body, local)[0] for body, local in m.patch("sole.L")])
        out = [10.0 * (now - solver.anchors["sole.L"])]
        pc = b.site_xpos[0, m.sites["palm_center.L"]]
        out.append([5.0 * (pc[0] - hw), 10.0 * (pc[1] - mid[1] + solver.bar_ahead()) if over else 0.0, 10.0 * (pc[2] - z_bar) if z_bar is not None else 0.0])
        pen = []
        for nm, a, c in solver.limits:
            v = float(meas[nm][0])
            if back and nm == "shoulder_plane.L":
                a = float(solver.limit_low(nm, a, meas)[0])
            if not nm.endswith(".R"):
                pen += [0.0, 0.0] if np.isnan(v) else [a + MARGIN_DEG - v, v - c + MARGIN_DEG]
        for n, a, c in bounds:
            for _, v in solver.target_values(b, meas, n)[:1]:
                v = float(v[0])
                pen.append(0.0 if a is None or np.isnan(v) else a + 0.5 * MARGIN_DEG - v)
                pen.append(0.0 if c is None or np.isnan(v) else v - c + 0.5 * MARGIN_DEG)
        for dof, bd in bands.items():
            v = float(j.get(dof, j.get(f"{dof}.L", 0.0)))
            pen += [bd["min"] + MARGIN_DEG - v, v - bd["max"] + MARGIN_DEG]
        out.append(0.05 * np.maximum(0.0, pen))
        weak = []
        if z_bar is not None:
            P1, P2 = geometry.capsule_ends(b.geom_xpos[:, solver.geom_ids], b.geom_xmat[:, solver.geom_ids], solver.geom_half)
            a0, a1 = np.array([[-hw, pc[1], pc[2]]]), np.array([[hw, pc[1], pc[2]]])
            gaps = [float(geometry.seg_dist(a0, a1, P1[0, k][None], P2[0, k][None])[0]) - r_bar - solver.geom_r[k] for k in leg]
            room = settings.PENETRATION_MARGIN_M + clearance
            out.append(10.0 * np.maximum(0.0, room - np.array(gaps)))
            # on its own side of the shank and the thigh
            for up, down in (("tibia", "talus"), ("femur", "tibia")):
                u, d = b.xpos[0, m.segments[f"{up}.L"]], b.xpos[0, m.segments[f"{down}.L"]]
                f = np.clip((pc[2] - d[2]) / max(u[2] - d[2], 1e-3), 0.0, 1.0)
                off = pc[1] - (d[1] + f * (u[1] - d[1]))
                out.append([10.0 * max(0.0, -off if back else off)])
            if not wide(solver):                # between open legs no shin is near the hands
                weak.append(min(gaps) - room)
        if tol is not None:
            com = solver.system_com(b)[0]
            out.append([10.0 * max(0.0, float(np.linalg.norm(com[:2] - mid[:2])) - 0.75 * tol)])
        weak += [0.002 * j["lumbar_flex"], 0.002 * j["thoracic_flex"], 0.001 * j["hip_rot.L"], 0.003 * j["subtalar_inv.L"]]
        weak += list(0.001 * (x[3 + len(LEGS + SPINE):] - arms0))
        for n, t in valued:
            v = float(solver.target_values(b, meas, n)[0][1][0])
            k = 0.006 * np.sqrt(float(t.w if t.w is not None else 1.0))
            weak.append(0.0 if np.isnan(v) else k * (1.0 if t.unit == "deg" else 100.0) * (v - t.v))
        out.append(weak)
        return np.concatenate([np.ravel(o) for o in out])

    best = None
    for st in starts:
        lean = st[3] - st[2] + st[0]
        x0 = np.clip(np.concatenate([[lean, 0.12, 0.6 * solver.H * 0.5 + 0.1], st, arms0]), lo, hi)
        f = least_squares(residual, x0, bounds=(lo, hi), max_nfev=200, x_scale=np.concatenate([[10.0, 0.1, 0.1], np.full(len(names), 10.0)]))
        if best is None or f.cost < best.cost - 1e-9:
            best = f
    q, _ = pose(np.round(best.x, 6))
    centre = solver.grip_frame(solver.kin.batch(q, perturb=False))[0][0]
    if z_bar is not None:
        centre[2] = z_bar
    centre[0] = 0.0
    return bar_seeds.with_arms(solver, targets, q, near=True, centre=centre, force=True)


def pull(solver, targets: dict, z_bar: float, clearance: float) -> np.ndarray | None:
    """The seed of a pull to a bar at ``z_bar``, or None when run's sagittal one does."""
    if not behind(solver) and not wide(solver):
        return None
    arms = bar_seeds.BEHIND[0] if behind(solver) else bar_seeds.OPEN[0]
    j = {**compose.zero_joints(), **bar_seeds.both(**dict(zip(bar_seeds.ARM_DOFS, arms)))}
    q0 = solver.model.qpos(np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]), j)
    return fit(solver, targets, q0, BEHIND if behind(solver) else WIDE, z_bar, clearance)


def squat_under(solver, targets: dict, q0) -> np.ndarray:
    return fit(solver, targets, q0, UNDER)
