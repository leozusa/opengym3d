"""Two synthetic slow reps (4 s, 30 Hz) and their inverse dynamics + static optimization.

Keyposes are a few joint angles (deg). Feet stay flat and fixed (closed-chain
solve); at each keypose the ankle is solved so the system CoM (body + bar) is
over the midfoot. Frames blend top -> bottom -> top with s = (1 - cos 2 pi t/T)/2.
For the deadlift the arms hang with the shoulder-to-palm load line vertical.

No joint goes past its range (tested). Joints held on a range end (locked knees and
elbows, straight fingers) get an end-stop reaction in the static optimization, because
inverse dynamics runs with constraints disabled and drops joint-limit forces.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import re
import time

import mujoco
import numpy as np
from scipy.optimize import brentq

from . import dynamics, muscles, poses, static_opt
from .model import Body

FPS = 30
DURATION_S = 4.0
PLATE_RADIUS = 0.225
NUMERIC = ("hip", "knee", "lumbar", "ankle", "elbow")


@dataclasses.dataclass(frozen=True)
class RepSpec:
    name: str
    top: dict
    bottom: dict
    bar_mass: float = 0.0
    bottom_bar_height: float | None = None


REPS = {
    # Hip 110 deg at the bottom: with hip 95 deg the balanced ankle needs 33 deg of
    # dorsiflexion, past the model's 30 deg limit.
    "squat": RepSpec("squat", top={"arms": "forward"},
                     bottom={"knee": 100.0, "hip": 110.0, "lumbar": 10.0, "arms": "forward"}),
    # The floor (bar centre at plate radius, 0.225 m) is out of reach for this model with
    # hanging arms and a palm-centre grip inside the hip range (see the report); the rep
    # starts a few centimetres higher, like a short block pull.
    "deadlift": RepSpec("deadlift", top={"arms": "hang"},
                        bottom={"knee": 100.0, "hip": 115.0, "lumbar": 25.0, "arms": "hang"},
                        bar_mass=60.0),
}

# Joint groups for the per-joint reserve report: (regex on the dof's joint name, group).
JOINT_GROUPS: list[tuple[str, str]] = [
    (r"(flex_extension|lat_bending|axial_rotation)$", "lumbar"),
    (r"hip_(flexion|adduction|rotation)_(?P<s>[rl])$", "hip_{s}"),
    (r"knee_angle_(?P<s>[rl])$", "knee_{s}"),
    (r"(ankle|subtalar|mtp)_angle_(?P<s>[rl])$", "ankle_{s}"),
    (r"(elv_angle|shoulder_elv|shoulder_rot)_(?P<s>[rl])$", "shoulder_{s}"),
    (r"elbow_flexion_(?P<s>[rl])$", "elbow_{s}"),
    (r"pro_sup_(?P<s>[rl])$", "forearm_{s}"),
    (r"(deviation|flexion)_(?P<s>[rl])$", "wrist_{s}"),
    (r".*_(?P<s>[rl])$", "hand_{s}"),
    (r".*", "hand_r"),  # a few right-hand joints carry no side suffix (cmc_flexion, md3_flexion)
]
# Reserve gate: per joint group, reserve RMS <= RESERVE_RATIO x joint torque RMS. Groups
# whose reserve RMS is below RESERVE_FLOOR_NM are not judged (fingers carry milli-N m).
RESERVE_RATIO = 0.10
RESERVE_FLOOR_NM = 1.0


def joint_group(dof_joint: str) -> str:
    for pat, group in JOINT_GROUPS:
        mt = re.match(pat, dof_joint)
        if mt:
            return group.format(**mt.groupdict())
    raise AssertionError("unreachable")


def reserve_by_joint(dof_names: list[str], reserve: np.ndarray, tau: np.ndarray) -> dict:
    """Reserve and torque RMS per joint group (over frames and the group's dofs)."""
    out: dict = {}
    for k, n in enumerate(dof_names):
        out.setdefault(joint_group(n), []).append(k)
    rms = lambda a: float(np.sqrt(np.mean(a**2)))  # noqa: E731
    table = {}
    for g, ks in out.items():
        r, t = rms(reserve[:, ks]), rms(tau[:, ks])
        table[g] = {
            "dofs": [dof_names[k] for k in ks],
            "reserve_rms_Nm": r,
            "tau_rms_Nm": t,
            "ratio": r / max(t, 1e-9),
            "judged": r >= RESERVE_FLOOR_NM,
            "pass": r < RESERVE_FLOOR_NM or r <= RESERVE_RATIO * t,
            "per_dof": {dof_names[k]: {"reserve_rms_Nm": rms(reserve[:, k]), "tau_rms_Nm": rms(tau[:, k]),
                                       "ratio": rms(reserve[:, k]) / max(rms(tau[:, k]), 1e-9)} for k in ks},
        }
    return table


@dataclasses.dataclass
class RepResult:
    spec: RepSpec
    fps: int
    qpos: np.ndarray
    qvel: np.ndarray
    qacc: np.ndarray
    bar: np.ndarray
    activation: np.ndarray
    reserve: np.ndarray
    stop_torque: np.ndarray
    tau_ind: np.ndarray
    residual: np.ndarray
    contact_forces: np.ndarray
    keyposes: dict
    summary: dict

    def sha256(self) -> str:
        h = hashlib.sha256()
        for a in (self.qpos, self.qvel, self.qacc, self.activation, self.reserve, self.stop_torque,
                  self.tau_ind, self.residual, self.contact_forces):
            h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
        return h.hexdigest()


def bar_centre(body: Body, q: np.ndarray) -> np.ndarray:
    return 0.5 * (poses.grip_point(body, q, "r") + poses.grip_point(body, q, "l"))


def solve_keyposes(body: Body, spec: RepSpec) -> dict:
    top = poses.balanced(body, spec.top, spec.bar_mass)
    top_angles = dict(spec.top, ankle=poses.ankle_angle_deg(body, top))
    if spec.bottom_bar_height is None:
        bot = poses.balanced(body, spec.bottom, spec.bar_mass)
        bot_angles = dict(spec.bottom, ankle=poses.ankle_angle_deg(body, bot))
    else:
        def f(hip):
            q = poses.balanced(body, dict(spec.bottom, hip=hip), spec.bar_mass)
            return bar_centre(body, q)[2] - spec.bottom_bar_height
        hip = brentq(f, 30.0, 120.0, xtol=1e-9)
        bot = poses.balanced(body, dict(spec.bottom, hip=hip), spec.bar_mass)
        bot_angles = dict(spec.bottom, hip=hip, ankle=poses.ankle_angle_deg(body, bot))
    return {"top": top_angles, "bottom": bot_angles}


def frames(body: Body, keyposes: dict, n: int) -> np.ndarray:
    top, bot = keyposes["top"], keyposes["bottom"]
    qs = []
    for i in range(n):
        s = 0.5 * (1.0 - math.cos(2.0 * math.pi * i / n))
        a = {k: top.get(k, 0.0) + s * (bot.get(k, 0.0) - top.get(k, 0.0)) for k in NUMERIC}
        a["arms"] = top.get("arms", "side")
        qs.append(poses.pose(body, a))
    return np.array(qs)


def derivatives(m: mujoco.MjModel, qpos: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Periodic central differences on the configuration manifold."""
    n = len(qpos)
    fwd = np.zeros((n, m.nv))
    for i in range(n):
        mujoco.mj_differentiatePos(m, fwd[i], dt, qpos[i], qpos[(i + 1) % n])
    qvel = 0.5 * (fwd + np.roll(fwd, 1, axis=0))
    qacc = (fwd - np.roll(fwd, 1, axis=0)) / dt
    return qvel, qacc


def run(body: Body, spec: RepSpec, strength: dict[str, float] | None = None) -> RepResult:
    n = int(round(FPS * DURATION_S))
    dt = 1.0 / FPS
    keys = solve_keyposes(body, spec)
    qpos = frames(body, keys, n)
    qvel, qacc = derivatives(body.model, qpos, dt)
    bar = np.array([bar_centre(body, q) for q in qpos])
    bar_acc = (np.roll(bar, -1, axis=0) - 2 * bar + np.roll(bar, 1, axis=0)) / dt**2
    for i in range(n):
        body.project(qpos[i], qvel[i])  # velocities along the couplings

    t0 = time.perf_counter()
    acts, res_, stops, taus, resid, cf, fr_all = [], [], [], [], [], [], []
    for i in range(n):
        fr = dynamics.frame_physics(body, qpos[i], qvel[i], qacc[i], spec.bar_mass, bar_acc[i])
        sys = static_opt.muscle_system(body, qpos[i], qvel[i], strength)
        G, cols = dynamics.coupling_jacobian(body, qpos[i])
        tau = G.T @ fr["tau"]
        sol = static_opt.solve(sys, tau)
        acts.append(sol.activation)
        res_.append(sol.reserve)
        stops.append(sol.stop_torque)
        taus.append(tau)
        resid.append(fr["residual"])
        cf.append(fr["contact_forces"])
        fr_all.append(fr)
        if i == 0:
            names = sys.names
            dTs = []
        dTs.append(sys.T1 - sys.T0)
    elapsed = time.perf_counter() - t0

    act = np.array(acts)
    reserve = np.array(res_)
    stop = np.array(stops)
    tau_ind = np.array(taus)
    active = act * np.array(dTs)
    groups = [muscles.group_of(nm) for nm in names]
    group_force = {g: 0.0 for g in muscles.GROUPS}
    for j, g in enumerate(groups):
        group_force[g] += float(active[:, j].mean())
    ranked = sorted(group_force, key=lambda g: -group_force[g])
    tau_rms = float(np.sqrt(np.mean(tau_ind**2)))
    per_dof = np.sqrt(np.mean(reserve**2, axis=0)) / np.maximum(np.sqrt(np.mean(tau_ind**2, axis=0)), 1e-9)
    worst = np.argsort(-np.sqrt(np.mean(reserve**2, axis=0)))[:5]
    m = body.model
    dof_name = lambda k: m.joint(m.dof_jntid[cols[k]]).name  # noqa: E731
    summary = {
        "frames": n,
        "inverse_plus_so_s": elapsed,
        "max_activation": float(act.max()),
        "reserve_rms_Nm": float(np.sqrt(np.mean(reserve**2))),
        "tau_rms_Nm": tau_rms,
        "reserve_rms_over_torque_rms": float(np.sqrt(np.mean(reserve**2)) / tau_rms),
        "end_stops": {dof_name(k): {"frames": int(np.count_nonzero(stop[:, k])),
                                    "rms_Nm": float(np.sqrt(np.mean(stop[:, k] ** 2))),
                                    "peak_Nm": float(np.abs(stop[:, k]).max())}
                      for k in range(len(cols)) if np.any(stop[:, k])},
        "reserve_gate_aggregation": "global RMS over all independent dofs and frames; "
                                    "reserve_by_joint gives the same ratio per joint group",
        "reserve_by_joint": reserve_by_joint([dof_name(k) for k in range(len(cols))], reserve, tau_ind),
        "worst_reserve_dofs": [{"dof": dof_name(k), "reserve_rms_Nm": float(np.sqrt(np.mean(reserve[:, k] ** 2))),
                                "tau_rms_Nm": float(np.sqrt(np.mean(tau_ind[:, k] ** 2))),
                                "ratio": float(per_dof[k])} for k in worst],
        "hicks": dynamics.gate(fr_all, body),
        "group_force": group_force,
        "top_groups": ranked,
        "top_muscles": [names[j] for j in np.argsort(-active.mean(axis=0))[:12]],
        "muscle_force": {names[j]: float(active[:, j].mean()) for j in range(len(names))},
        "muscle_peak_activation": {names[j]: float(act[:, j].max()) for j in range(len(names))},
        "strength_scale": dict(strength or {}),
        "ankle_range_deg": [math.degrees(x) for x in m.jnt_range[m.joint("ankle_angle_r").id]],
        "peak_activation_by_group": {g: float(max(act[:, j].max() for j in range(len(names)) if groups[j] == g))
                                     for g in muscles.GROUPS},
        "keyposes": keys,
        "bar_bottom_z": float(bar[:, 2].min()),
        "peak_torque_Nm": {dof_name(k): float(np.abs(tau_ind[:, k]).max()) for k in range(len(cols))
                           if np.abs(tau_ind[:, k]).max() > 20.0},
    }
    return RepResult(spec, FPS, qpos, qvel, qacc, bar, act, reserve, stop, tau_ind,
                     np.array(resid), np.array(cf), keys, summary)
