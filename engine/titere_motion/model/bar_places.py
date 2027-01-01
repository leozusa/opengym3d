"""Where a barbell rests on the body, and where that puts it.

A bar is placed by what holds it, in this order:

    both palms          its axis runs through the two palm centres (as ever)
    both elbow crooks   its axis runs over the two crooks (a Zercher hold), the hands free
    one place           a bar carried by the trunk or the pelvis without the hands (the front of the
                        shoulders, the crease of the hips): it is fixed to that segment

The places are contact sites (table bar_places; the upper back, a high bar, keeps its own patch in
model_geometry). With the palms on the bar too, the place closes the loop: the solver brings the bar the
hands hold onto it.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from titere_motion import tables

SIDES = ("L", "R")
# how far (m) above the skin the solver rests the bar (solver.settings.BEARING_CLEARANCE_M)
CLEARANCE_M = 0.003
UPPER_BACK = "upper_back"
# params.bar_position -> the site that bears the bar (None: no site, the hands alone hold it)
POSITIONS = {"high_bar": "upper_back", "low_bar": "rear_shoulders", "front_rack": "front_shoulders",
             "zercher": "elbow_crook", "hip_crease": "hip_crease", "behind_body": None}
# places that can carry a bar no hand holds
FREE_OF_HANDS = ("front_shoulders", "hip_crease", "elbow_crook")


def table() -> dict:
    return tables.load("bar_places")


def names() -> tuple:
    """Every site that may bear a barbell without a grip."""
    out = [UPPER_BACK]
    for name, e in table()["places"].items():
        out += [f"{name}.{s}" for s in SIDES] if e.get("sided") else [name]
    return tuple(out)


def base(site: str) -> str:
    return site[:-2] if site[-2:] in (".L", ".R") else site


def rest_points(anth) -> dict:
    """site -> (segment, [rest-pose world points], unit normal): the places of the table on a subject."""
    from titere_motion.model.mjcf import landmark

    out = {}
    for name, e in table()["places"].items():
        n = np.asarray(e["normal"], float)
        n = n / np.linalg.norm(n)
        for side in SIDES if e.get("sided") else (None,):
            origin = landmark(anth, e["from"], side)
            if e.get("medial"):
                origin = origin * np.array([0.0, 1.0, 1.0])
            flip = np.array([-1.0 if side == "R" else 1.0, 1.0, 1.0])
            site = name if side is None else f"{name}.{side}"
            out[site] = (e["segment"] if side is None else f"{e['segment']}.{side}",
                         [origin + flip * np.asarray(p, float) * anth.H for p in e["points"]], flip * n)
    return out


@dataclasses.dataclass(frozen=True)
class Holder:
    """What a bar is placed by: a point of a body on each side, on the bar's axis, and the bodies whose long
    axis (their local z) gives the bar its roll."""
    points: tuple            # ((body, local) left, (body, local) right)
    roll: tuple              # body ids
    palms: bool


def holder(model, sites, prop: str) -> Holder:
    """The Holder of the bar ``prop`` with contacts on ``sites``."""
    sites = set(sites)
    m = model.mj
    borne = [s for s in names() if s in sites]
    if {"palm_center.L", "palm_center.R"} <= sites or not borne:
        return Holder(tuple((int(m.site_bodyid[model.sites[f"palm_center.{s}"]]),
                             tuple(m.site_pos[model.sites[f"palm_center.{s}"]])) for s in SIDES),
                      tuple(model.segments[f"hand.{s}"] for s in SIDES), True)

    radius = model.props[prop].data["geoms"][0][3]                # the shaft

    def over(site, k):
        body, local = model.patch(site, bearing=True)[k]
        return body, tuple(np.asarray(local, float) + (radius + CLEARANCE_M) * model.bar_normal(site))

    if {"elbow_crook.L", "elbow_crook.R"} <= sites:
        pts = tuple(over(f"elbow_crook.{s}", 0) for s in SIDES)
        return Holder(pts, tuple(b for b, _ in pts), False)
    site = borne[0]
    ends = sorted(range(len(model.patch(site, bearing=True))), key=lambda k: -model.patch(site, bearing=True)[k][1][0])
    pts = (over(site, ends[0]), over(site, ends[-1]))
    return Holder(pts, (pts[0][0],), False)


def bar_sites(contacts, prop: str) -> list:
    """The body sites with a contact on a prop."""
    return [c.site for c in contacts if c.on.startswith("prop.") and c.on.split(".")[1] == prop]


def pose(model, d, h: Holder) -> tuple[np.ndarray, np.ndarray]:
    """(centre, rotation) of the bar of a Holder at the kinematics in ``d``: columns its axis (toward the left),
    y and z (its roll, the mean long axis of the bodies that hold it), as compose.bar_between_palms."""
    pl, pr = (d.xpos[b] + d.xmat[b].reshape(3, 3) @ np.asarray(p) for b, p in h.points)
    x = pl - pr
    x /= np.linalg.norm(x)
    ref = sum(d.xmat[b].reshape(3, 3)[:, 2] for b in h.roll)
    z = ref - (ref @ x) * x
    if np.linalg.norm(z) < 1e-6:
        up = np.array([0.0, 0.0, 1.0]) if abs(x[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        z = up - (up @ x) * x
    z /= np.linalg.norm(z)
    return 0.5 * (pl + pr), np.column_stack([x, np.cross(z, x), z])


def rest() -> dict:
    """How closely a bar lies on a place of the table: ``gap_min_m``, ``gap_max_m``, ``tilt_max_deg``."""
    return table()["rest"]


def gap_band(site: str, lo: float, hi: float) -> tuple[float, float]:
    """The band (m) of the distance between a bar's surface and the place it rests on: (lo, hi), the contact
    gate's own, on the upper back."""
    if site == UPPER_BACK or site not in names():
        return lo, hi
    return float(rest()["gap_min_m"]), float(rest()["gap_max_m"])


# ---------------------------------------------------------- words a spec says of the bar, the elbows and the feet

# params word -> the value the compiled motion must show on its frames (gates.declared)
DECLARED = {"elbows": "behind_trunk", "stance": "sumo", "bar_position": "behind_body"}


def declared(params: dict | None, unused=()) -> dict | None:
    """The words of DECLARED that a spec says and the solver applied."""
    out = {k: v for k, v in DECLARED.items() if (params or {}).get(k) == v and k not in unused}
    return out or None


def arms_behind(params: dict | None) -> bool:
    """The spec takes the arms behind the trunk: a bar held behind the body, or elbows drawn back past it."""
    p = params or {}
    return any(p.get(k) == DECLARED[k] for k in ("bar_position", "elbows"))


def sumo(params: dict | None) -> bool:
    """The spec stands wide with the hips open and turned out, the knees over the toes (params.stance sumo)."""
    return (params or {}).get("stance") == DECLARED["stance"]


def sumo_table() -> dict:
    return table()["sumo"]
