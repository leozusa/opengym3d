"""Whether a motion does what its spec says of the bar, the elbows and the feet (CompiledMotion.declared).

declared.bar_position   behind_body: on every frame the bar is held, its axis is behind the line of the legs
                        (hip, knee, ankle; the trunk above the hips) at its own height
declared.elbows         behind_trunk: both upper arms reach extension_min_deg of extension in the rep
declared.stance         sumo: on every frame the feet are as wide and as turned out as table bar_places sumo asks,
                        and at its lowest the bar is held between the knees
Each is a FAIL: a word that only opened a limit or chose a starting pose would describe another movement."""

from __future__ import annotations

import numpy as np

from titere_motion.gates.common import FAIL, PASS, argworst, check
from titere_motion.model import bar_places

SIDES = ("L", "R")
# how far (deg, and share of the width) a foot placed exactly at the bound may read inside it
TURN_ROOM_DEG, WIDTH_ROOM = 1.0, 0.01


def stands_wide(ctx) -> np.ndarray:
    """(n,) the frames of a declared sumo whose feet are wide apart and turned out."""
    if (ctx.motion.declared or {}).get("stance") != "sumo":
        return np.zeros(ctx.motion.n, bool)
    t = bar_places.sumo_table()
    width, turn = _stance(ctx)
    return (width >= t["stance_min_hip_widths"] * (1.0 - WIDTH_ROOM)) & (turn >= t["toe_out_min_deg"] - TURN_ROOM_DEG)


def _stance(ctx):
    """(distance between the feet in hip widths, the less turned-out foot's angle in deg) on each frame."""
    hips = np.linalg.norm(ctx.body_pos("femur.L") - ctx.body_pos("femur.R"), axis=1)
    feet = np.linalg.norm((ctx.site("sole.L") - ctx.site("sole.R"))[:, :2], axis=1)
    turn = []
    for s, lat in (("L", 1.0), ("R", -1.0)):
        d = 0.5 * (ctx.site(f"mt1_head.{s}") + ctx.site(f"mt5_head.{s}")) - ctx.site(f"heel.{s}")
        turn.append(np.degrees(np.arctan2(lat * d[:, 0], -d[:, 1])))
    return feet / hips, np.minimum(*turn)


def behind_legs(ctx, bar: str) -> np.ndarray:
    """(n,) how far (m) the bar's axis is behind the body's side line at its own height: the hips, knees and
    ankles, and the shoulders above the hips."""
    pts = np.stack([0.5 * (ctx.body_pos(f"{b}.L") + ctx.body_pos(f"{b}.R")) for b in ("humerus", "femur", "tibia", "talus")], axis=1)
    at = ctx.xpos[:, ctx.model.props[bar].body]
    out = np.zeros(len(at))
    for i, (p, c) in enumerate(zip(pts, at)):
        ys = [a[1] + (c[2] - a[2]) / (b[2] - a[2]) * (b[1] - a[1]) for a, b in zip(p, p[1:])
              if min(a[2], b[2]) <= c[2] <= max(a[2], b[2]) and abs(b[2] - a[2]) > 1e-6]
        out[i] = c[1] - (max(ys) if ys else p[int(np.argmin(np.abs(p[:, 2] - c[2]))), 1])
    return out


def checks(ctx, meas: dict) -> dict:
    said, n, out = ctx.motion.declared or {}, ctx.motion.n, {}
    bar = next((k for k, p in ctx.model.props.items() if p.kind == "barbell"), None)
    if "bar_position" in said and bar is not None:
        held = np.array([any(c.prop == bar for c in ctx.motion.active_contacts(i)) for i in range(n)])
        v = behind_legs(ctx, bar)
        bad = held & (v <= 0.0)
        w, wi = argworst(np.where(held, v, np.inf), larger_is_worse=False)
        out["declared.bar_position"] = check(
            FAIL if bad.any() else PASS, threshold={"behind_min_m": 0.0, "word": said["bar_position"]}, values=v,
            worst_value=w, worst_frame=wi, fail_mask=bad, unit="m", target="declared:bar_position", priority="P3",
            residual=None if w is None else max(-w, 0.0))
    if "elbows" in said:
        need = bar_places.table()["arm_behind"]["extension_min_deg"]
        v = np.minimum(*(np.nan_to_num(meas[f"shoulder_ext.{s}"], nan=-np.inf) for s in SIDES))
        wi = int(np.argmax(v))
        ok = v[wi] >= need
        out["declared.elbows"] = check(
            PASS if ok else FAIL, threshold={"extension_min_deg": need, "word": said["elbows"]}, values=v,
            worst_value=v[wi], worst_frame=wi, fail_mask=np.zeros(n, bool) if ok else np.ones(n, bool), unit="deg",
            target="declared:elbows", priority="P3", residual=max(need - v[wi], 0.0))
    if "stance" in said:
        t = bar_places.sumo_table()
        width, turn = _stance(ctx)
        bad = ~stands_wide(ctx)
        between = None
        if bar is not None:
            low = int(np.argmin(ctx.xpos[:, ctx.model.props[bar].body, 2]))
            between = min(abs(ctx.body_pos(f"tibia.{s}")[low, 0]) - abs(ctx.site(f"palm_center.{s}")[low, 0]) for s in SIDES)
            bad[low] |= between <= 0.0
        w, wi = argworst(width, larger_is_worse=False)
        out["declared.stance"] = check(
            FAIL if bad.any() else PASS, threshold={"width_min_hip_widths": t["stance_min_hip_widths"],
                                                    "toe_out_min_deg": t["toe_out_min_deg"], "word": said["stance"]},
            values=width, worst_value=w, worst_frame=wi, fail_mask=bad, unit="hip_width", target="declared:stance",
            priority="P3", residual=max(t["stance_min_hip_widths"] - w, 0.0),
            detail={"toe_out_least_deg": round(float(turn.min()), 6),
                    "hands_inside_knees_m": None if between is None else round(float(between), 6)})
    return out
