"""Where each foot is and how big it is, for a viewer to draw it (scene bundle, ``feet``).

Drawn only: the model keeps its two capsules per foot, and no joint, mass, contact or gate knows about it. Per side:

    body, geom      the hindfoot's body (the ankle is its origin) and the geom the drawn foot stands for
    toes, shank     the same two of the toes, which turn about the metatarsophalangeal hinge, and of the lower leg,
                    whose geom is the one that ends nearest the ankle
    forward, medial, up   the directions of the toes, the big toe's side and the instep in the hindfoot's frame
    points          the plantar points of the model in that frame with the toes straight (m): the sole's plane
    length          heel to toe tip (m)

Where the hinge and the ankle are is in the bundle's skeleton already.
"""

from __future__ import annotations

SIDES = ("L", "R")
PLANTAR = ("heel_med", "heel_lat", "mt1_head", "mt5_head")
DECIMALS = 5


def _lowest_geom(m, segment: str) -> int:
    """The geom of a segment that reaches furthest down at rest."""
    mj = m.mj
    return min((g for g, seg in m.body_geoms if seg == segment), key=lambda g: mj.geom_pos[g][2] - mj.geom_size[g][1])


def export(ctx) -> dict:
    m = ctx.model
    mj = m.mj

    def part(name):
        return {"body": name, "geom": int(_lowest_geom(m, name))}

    def rounded(v):
        return [round(float(x), DECIMALS) + 0.0 for x in v]

    out = {}
    for s in SIDES:
        toes = f"toes.{s}"
        points = {k: rounded(mj.site_pos[m.sites[f"{k}.{s}"]]) for k in PLANTAR}
        points["toe_tip"] = rounded(mj.body_pos[m.segments[toes]] + mj.site_pos[m.sites[f"toe_tip.{s}"]])
        out[s] = {**part(f"calcaneus.{s}"), "toes": part(toes), "shank": part(f"tibia.{s}"),
                  "forward": [0.0, -1.0, 0.0], "medial": [-1.0 if s == "L" else 1.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0],
                  "points": points, "length": round(float(m.anth.lengths["foot"]), DECIMALS)}
    return out
