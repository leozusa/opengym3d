"""Measure every S0 criterion and write the numbers as JSON.

    uv run python -m s0_myofullbody.report --out numbers.json
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np

from . import collision, dynamics, licences, model as fb, muscles, poses, reps, shoulder, spine

LUMBAR_EXTENSORS = ("erector_spinae", "multifidus")


def _bar_clearance(scene: collision.BarScene, res: reps.RepResult) -> dict:
    worst = None
    for i, (q, bar) in enumerate(zip(res.qpos, res.bar)):
        c = scene.bar_clearance(q, bar)
        if worst is None or c["min_m"] < worst["min_m"]:
            worst = dict(c, frame=i, bar_z=float(bar[2]))
    return worst


def _rep_block(res: reps.RepResult, scene: collision.BarScene | None) -> dict:
    s = dict(res.summary)
    s["sha256"] = res.sha256()
    s["ankle_bottom_deg"] = res.keyposes["bottom"].get("ankle")
    if scene is not None:
        s["bar_leg_clearance"] = _bar_clearance(scene, res)
    return s


def measure() -> dict:
    t_all = time.perf_counter()
    body = fb.load()
    out: dict = {"inventory": fb.inventory(body)}

    # 2. lumbar
    q0 = body.standing_qpos()
    rows = []
    for deg in (0.0, 15.0, 30.0, 45.0):
        got = spine.measure(body, spine.with_lumbar_flexion(body, q0, deg))
        rows.append({"commanded_deg": deg, **got})
    skipped = spine.measure(body, spine.with_lumbar_flexion(body, q0, 30.0, project=False), check_couplings=False)
    out["lumbar"] = {"table": rows, "without_projection_at_30_deg": skipped,
                     "range": spine.flexion_range_within_limits(body),
                     "thoracic_cervical_dof": 0}

    # 3. shoulder
    out["shoulder"] = {
        "max_elevation": [shoulder.max_elevation_within_ranges(body, p) for p in ("abduction", "flexion")],
        "rhythm_abduction": shoulder.rhythm_table(body, "abduction"),
        "rhythm_flexion": shoulder.rhythm_table(body, "flexion"),
    }

    # 4. muscles (anatomical groups only; product mapping is elsewhere)
    table = muscles.group_table(body.model)
    out["muscles"] = {"n": len(table), "groups": {g: sorted(n for n, x in table.items() if x == g)
                                                  for g in muscles.GROUPS}}

    # 5. collision
    scene = collision.BarScene.load()
    qs = scene.body.standing_qpos()
    out["collision"] = {
        "bar_through_shin": scene.bar_clearance(qs, scene.shin_axis_point(qs, 0.20)),
        "bar_3cm_in_front": scene.bar_clearance(qs, scene.in_front_of_shin(qs, 0.20, 0.03)),
        "inventory": collision.inventory(scene.body.model),
        "rest_overlaps_over_1cm": collision.rest_penetrations(scene.body, qs),
    }

    # 6. physics consistency (static cases)
    z = np.zeros(body.model.nv)
    stand = dynamics.frame_physics(body, q0, z, z)
    ahead = dynamics.pelvis_ahead_of_toes(body, 0.30)
    lean = dynamics.frame_physics(body, ahead, z, z)
    out["physics"] = {
        "quiet_standing": dynamics.gate([stand], body),
        "pelvis_30cm_ahead_of_toes": dict(dynamics.gate([lean], body),
                                          ankle_deg=poses.ankle_angle_deg(body, ahead)),
    }

    # 7-8. reps
    out["reps"] = {}
    for name in ("squat", "deadlift"):
        res = reps.run(body, reps.REPS[name])
        out["reps"][name] = _rep_block(res, scene if res.spec.bar_mass > 0 else None)
    again = reps.run(body, reps.REPS["deadlift"])
    out["determinism"] = {"deadlift_sha_run1": out["reps"]["deadlift"]["sha256"],
                          "deadlift_sha_run2": again.sha256(),
                          "identical": again.sha256() == out["reps"]["deadlift"]["sha256"]}

    # what-if: sensitivity runs, never used for a verdict
    arms_side = reps.RepSpec("squat_arms_at_side", top={"arms": "side"},
                             bottom={"knee": 100.0, "hip": 95.0, "lumbar": 10.0, "arms": "side"})
    out["what_if"] = {
        "deadlift_lumbar_extensors_x3": _rep_block(
            reps.run(body, reps.REPS["deadlift"], {g: 3.0 for g in LUMBAR_EXTENSORS}), None),
        "squat_arms_at_side": _rep_block(reps.run(body, arms_side), None),
    }
    floor = []
    for hip, lumbar, knee in ((115, 25, 100), (118, 25, 115), (115, 30, 115), (120, 30, 120)):
        q = poses.balanced(body, {"knee": knee, "hip": hip, "lumbar": lumbar, "arms": "hang"}, 60.0)
        floor.append({"hip": hip, "lumbar": lumbar, "knee": knee, "bar_z_m": float(reps.bar_centre(body, q)[2]),
                      "ankle_deg": poses.ankle_angle_deg(body, q)})
    out["deadlift_floor_reach"] = {"target_bar_z_m": reps.PLATE_RADIUS, "probes": floor}

    out["licences"] = {"upstream": licences.UPSTREAM, "candidates": licences.CANDIDATES,
                       "myofullbody": licences.commercial_verdict("myofullbody")}
    out["wall_s"] = time.perf_counter() - t_all
    return out


def _default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and math.isnan(o):
        return None
    raise TypeError(type(o))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    data = measure()
    with open(args.out, "w") as f:
        json.dump(data, f, indent=1, default=_default, sort_keys=True)


if __name__ == "__main__":
    main()
