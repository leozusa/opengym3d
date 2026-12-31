"""Collision proxies fitted to the measured MPFB2 skin (owner policy T4: the bar can never pass
through the knees, which the collision gate can only promise if the proxies contain the skin
that is rendered).

Input: the format-2 measurements (``landmarks.measure_v2``: per body the skin's radial envelope
around the rig's segment axis), the anatomical joint centres (``anatomy.joints``), the calibrated
anthropometry and the base ``model_geometry`` table. Output: a ``model_geometry`` table whose
capsules keep the base table's layout (same bodies, names, end points along the landmarks) with
per-sex radii, and for the central bodies per-sex offsets, that contain the skin.

The skin is first carried into the canonical rest pose, body by body, as a rest-aware retarget
would carry it: a limb segment is turned about its proximal anatomical joint from MPFB2's rest
direction (arms in an A-pose, legs apart) onto the canonical one and moved onto the canonical
joint; the foot is turned about the vertical to the canonical heading; the trunk and head take
the calibration's rest rotation (``fit.Subject``) and the canonical hip height. Then:

* a limb capsule's radius is the largest distance from its axis of the body's skin whose
  projection falls on the axis (the covering radius of its cylinder);
* the skull sphere's centre (on the midline) and radius are the smallest sphere containing the
  head's skin above the neck capsule;
* a trunk capsule (pelvis, abdomen, chest: a medio-lateral capsule) takes the half length,
  depth and height offsets and the radius of the smallest such capsule containing the skin of
  its body's height band (pelvis: below the omphalion; lumbar: up to the xiphion; thorax: above);
* the foot and toe capsules are not refitted: they sit on the sole, and a capsule containing the
  instep would go through the floor. Their skin coverage is reported like every body's.

``coverage`` reports, per body, how far its skin lies outside the union of all capsules (the
depth a prop could reach into the rendered skin without touching a proxy).
"""

from __future__ import annotations

import copy
import math

import numpy as np
from scipy.optimize import minimize

from titere_motion.calibration import fit, landmarks

LIMBS = {"humerus": ("humerus", "sjc", "ejc"), "ulna": ("forearm", "ejc", "wjc"), "hand": ("hand", "wjc", "met3"),
         "femur": ("femur", "hjc", "kjc"), "tibia": ("tibia", "kjc", "ajc")}
CENTRAL_ORIGIN = {"pelvis": "midh", "lumbar": "omph", "thorax": "xyph"}
BANDS = 3
# capsule ends moved along their segment in the calibrated layout: the upper arm's capsule reaches
# over the glenohumeral joint to contain the deltoid cap (the skin weighted to MPFB2's shoulder
# bone), so the chest capsules need not reach out to the deltoid; the forearm's capsule runs from
# the elbow joint to the wrist joint and the shin's down to the ankle joint, so their round ends contain
# the skin around those joints
EXTENDED = {"humerus": {"upper_arm": {"a": -0.12}}, "ulna": {"forearm": {"a": 0.0, "b": 1.0}},
            "tibia": {"shin": {"b": 1.0}}}
# limb capsules split into this many along their span: a capsule's radius must contain the widest
# skin of its span, so one capsule over a tapering limb bulges far beyond the skin at its narrow
# end (a capsule over the distal thigh would stand 6 cm proud of the drawn knee)
SPLIT = {"humerus": 3, "ulna": 2, "femur": 3, "tibia": 3}
NOT_REFITTED = ("calcaneus", "toes", "hand")
ROUND = 1e-5


def rh(x: float) -> float:
    return fit.rh(x)


def _rot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation taking direction a onto direction b."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(a @ b)
    s = float(np.linalg.norm(v))
    if s < 1e-12:
        return np.eye(3)
    k = v / s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K


def envelope_points(env: dict, sectors: int) -> np.ndarray:
    """The envelope's points (m, measurement frame): per row and sector, the largest radius at the
    sector's centre angle."""
    a, b = np.asarray(env["a"], float), np.asarray(env["b"], float)
    u = (b - a) / np.linalg.norm(b - a)
    e1, e2 = landmarks.limb_frame(u)
    L = float(np.linalg.norm(b - a))
    pts = []
    for row in env["rows"]:
        o = a + row["t"] * L * u
        for k, rad in enumerate(row["sectors_m"]):
            if rad is None:
                continue
            th = 2.0 * math.pi * k / sectors
            pts.append(o + rad * (math.cos(th) * e1 + math.sin(th) * e2))
    return np.array(pts)


def canonical_skin(doc: dict, sub: "fit.Subject", jts: dict, lm: dict) -> dict:
    """body -> (n, 3) skin points in the canonical rest pose, fractions of stature (left side and
    the central bodies). ``lm``: the calibrated skeleton's landmarks over its stature."""
    env = doc["measurement"]["envelopes"]
    S = env["sectors"]
    B = env["bodies"]
    P = {k: sub.canon(v["point"]) for k, v in jts.items()}
    out = {}
    for body, (eb, j0, j1) in LIMBS.items():
        x = np.array([sub.canon(p) for p in envelope_points(B[eb], S)])
        R = _rot(P[j1] - P[j0], lm[j1] - lm[j0])
        out[body] = lm[j0] + (x - P[j0]) @ R.T
    x = np.array([sub.canon(p) for p in envelope_points(B["foot"], S)])
    mtp = 0.5 * (P["mtp1"] + P["mtp5"])
    vm = mtp - P["ajc"]
    yaw = math.atan2(vm[0], -vm[1])                  # canonical foot points along -Y
    c, s = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    foot = lm["ajc"] + (x - P["ajc"]) @ Rz.T
    out["calcaneus"] = foot[foot[:, 1] >= lm["mtp"][1]]
    out["toes"] = foot[foot[:, 1] < lm["mtp"][1]]
    shift = np.array([0.0, 0.0, lm["hjc"][2] - P["hjc"][2]])
    trunk = np.array([sub.canon(p) for p in envelope_points(B["trunk"], S)]) + shift
    z = trunk[:, 2]
    out["pelvis"] = trunk[z < lm["omph"][2]]
    out["lumbar"] = trunk[(z >= lm["omph"][2]) & (z < lm["xyph"][2])]
    out["thorax"] = trunk[z >= lm["xyph"][2]]
    neck = np.array([sub.canon(p) for p in envelope_points(B["neck"], S)]) + shift
    head = np.array([sub.canon(p) for p in envelope_points(B["head"], S)]) + shift
    out["head"] = np.vstack([neck, head])
    out["head:neck"] = neck
    out["head:skull"] = head
    return out


def _seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    t = np.clip((p - a) @ ab / (ab @ ab), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def _ends(spec: dict, lm: dict, d_override=None) -> tuple:
    """Capsule end points (H) of a base-table spec on the landmarks over stature (left side)."""
    def pt(end, d):
        frm = lm[spec["from"]]
        base = frm + end.get("t", 0.0) * (lm[spec["to"]] - frm) if spec.get("to") else frm.copy()
        if end.get("medial"):
            base = base * np.array([0.0, 1.0, 1.0])
        return base + np.asarray(d, float)

    da = spec["a"].get("d", [0.0, 0.0, 0.0]) if d_override is None else d_override[0]
    pa = pt(spec["a"], da)
    if spec.get("sphere"):
        return pa, None
    db = spec["b"].get("d", [0.0, 0.0, 0.0]) if d_override is None else d_override[1]
    return pa, pt(spec["b"], db)


def _minimize(f, x0: np.ndarray, step: float = 0.01) -> np.ndarray:
    """Nelder-Mead from a fixed simplex (deterministic)."""
    x0 = np.asarray(x0, float)
    simplex = np.vstack([x0] + [x0 + step * e for e in np.eye(len(x0))])
    res = minimize(f, x0, method="Nelder-Mead",
                   options={"initial_simplex": simplex, "xatol": 1e-7, "fatol": 1e-8, "maxiter": 6000})
    return res.x


def _fit_limb(pts: np.ndarray, spec: dict, lm: dict) -> tuple[list, list, float, int]:
    """Smallest capsule with the spec's ends moved together across the (vertical) segment that
    contains the skin projecting onto its axis: (d of a, d of b, radius, points)."""
    pa, pb = _ends(spec, lm)
    ab = pb - pa
    t = (pts - pa) @ ab / (ab @ ab)
    sel = pts[(t >= 0.0) & (t <= 1.0)]
    if len(sel) == 0:
        return None, None, float("nan"), 0

    def radius(p):
        off = np.array([p[0], p[1], 0.0])
        return float(_seg_dist(sel, pa + off, pb + off).max())

    x = _minimize(radius, [0.0, 0.0])
    da = np.asarray(spec["a"].get("d", [0.0, 0.0, 0.0]), float) + [x[0], x[1], 0.0]
    db = np.asarray(spec["b"].get("d", [0.0, 0.0, 0.0]), float) + [x[0], x[1], 0.0]
    return list(da), list(db), radius(x), int(len(sel))


def _fit_band(pts: np.ndarray, origin: np.ndarray) -> tuple[list, list, float]:
    """Smallest medio-lateral capsule containing the points: (d of a, d of b, radius) from the
    origin landmark; free: half length, depth and height."""
    def ends(p):
        h = abs(p[0])
        return origin + [-h, p[1], p[2]], origin + [h, p[1], p[2]]

    def radius(p):
        pa, pb = ends(p)
        return float(_seg_dist(pts, pa, pb).max())

    c = pts.mean(axis=0) - origin
    x = _minimize(radius, [0.03, c[1], c[2]])
    h = abs(x[0])
    return [-h, x[1], x[2]], [h, x[1], x[2]], radius(x)


def _fit_sphere(pts: np.ndarray, centre0: np.ndarray) -> tuple[np.ndarray, float]:
    """Smallest sphere centred on the midline containing the points: (centre, radius)."""
    def radius(p):
        return float(np.linalg.norm(pts - np.array([0.0, p[0], p[1]]), axis=1).max())

    x = _minimize(radius, [centre0[1], centre0[2]])
    return np.array([0.0, x[0], x[1]]), radius(x)


def layout(base_geo: dict) -> dict:
    """The calibrated table's capsule layout: the base table's, with each trunk capsule (pelvis,
    abdomen, chest) split into BANDS medio-lateral capsules stacked over its body's height (one
    capsule cannot follow the trunk's depth over its whole height without bulging far beyond it),
    the ends listed in EXTENDED moved and the limb capsules split as SPLIT says."""
    caps = copy.deepcopy(base_geo["proxies"]["capsules"])
    for body, ends in EXTENDED.items():
        for spec in caps[body]:
            for k, t in ends.get(spec["name"], {}).items():
                spec[k]["t"] = t
    for body, n in SPLIT.items():
        pieces = []
        for spec in caps[body]:
            ta, tb = spec["a"]["t"], spec["b"]["t"]
            for i in range(n):
                p = copy.deepcopy(spec)
                p["name"] = f"{spec['name']}{i + 1}"
                p["a"]["t"] = round(ta + (tb - ta) * i / n, 6)
                p["b"]["t"] = round(ta + (tb - ta) * (i + 1) / n, 6)
                pieces.append(p)
        caps[body] = pieces
    for body, origin in CENTRAL_ORIGIN.items():
        (spec,) = caps[body]
        caps[body] = [{"name": f"{spec['name']}{i + 1}", "from": origin, "a": {"d": [0.0, 0.0, 0.0]},
                       "b": {"d": [0.0, 0.0, 0.0]}, "radius": spec["radius"], "band": [i, BANDS]}
                      for i in range(BANDS)]
    return caps


def fit_capsules(skin: dict, base_geo: dict, lm: dict) -> dict:
    """body -> [{name, radius, d_a, d_b, points, base_radius, refitted}] for one subject (H), in the
    order of ``layout(base_geo)``."""
    caps = layout(base_geo)
    base = base_geo["proxies"]["capsules"]
    out = {}
    for body, specs in caps.items():
        rows = []
        for spec in specs:
            pts = skin.get(f"{body}:{spec['name']}", skin.get(body))
            row = {"name": spec["name"], "base_radius": spec["radius"] if body not in CENTRAL_ORIGIN else base[body][0]["radius"]}
            if body in NOT_REFITTED or pts is None or len(pts) == 0:
                row.update(radius=float(spec["radius"]), refitted=False)
            elif body in CENTRAL_ORIGIN:
                i, n = spec["band"]
                z = pts[:, 2]
                lo, hi = z.min() + (z.max() - z.min()) * np.array([i, i + 1]) / n
                sel = pts[(z >= lo) & (z <= hi)]
                da, db, rad = _fit_band(sel, lm[spec["from"]])
                row.update(radius=rad, d_a=da, d_b=db, points=int(len(sel)), refitted=True)
            elif spec.get("sphere"):
                pa, _ = _ends(spec, lm, ([0.0, 0.0, 0.0], None))
                c, rad = _fit_sphere(pts, _ends(spec, lm)[0])
                row.update(radius=rad, d_a=list(c - pa), points=int(len(pts)), refitted=True)
            else:
                da, db, rad, n = _fit_limb(pts, spec, lm)
                if n == 0:
                    row.update(radius=float(spec["radius"]), refitted=False)
                else:
                    row.update(radius=rad, d_a=da, d_b=db, points=n, refitted=True)
            rows.append(row)
        out[body] = rows
    return out


def capsules_world(fitted: dict, caps: dict, lm: dict) -> list:
    """[(body, name, a, b or None, radius)] of fitted capsules (H, left side and central) on the
    layout ``caps``."""
    out = []
    for body, specs in caps.items():
        for spec, row in zip(specs, fitted[body]):
            if "d_a" in row:
                pa, pb = _ends(spec, lm, (row["d_a"], row.get("d_b")))
            else:
                pa, pb = _ends(spec, lm)
            out.append((body, spec["name"], pa, pb, row["radius"]))
    return out


def _surface_distance(p: np.ndarray, caps: list) -> float:
    """Signed distance (H, negative inside) of a point to the union of capsules (body, name, a, b, r)."""
    return min(float(np.linalg.norm(p - a) if b is None else _seg_dist(p[None], a, b)[0]) - r
               for _, _, a, b, r in caps)


def _site_point(spec: dict, lm: dict) -> np.ndarray:
    p = lm[spec["from"]].copy()
    if spec.get("to"):
        p = p + spec["t"] * (lm[spec["to"]] - p)
    return p + np.asarray(spec["d"], float)


def fit_sites(base_geo: dict, base_caps: list, base_lm: dict, caps: list, lm: dict, lying: dict) -> dict:
    """site -> how far (H) along its outward side the calibrated table moves each data-defined contact
    site with its whole patch (which stays flat), so that it lies on the fitted proxies as it lay on
    the base table's: the largest move any of its points needs to be as far from its segment's fitted
    capsules (``caps``, on the landmarks ``lm``) as it was from the base ones (``base_caps``, ``base_lm``: the
    default skeleton's). A site ``level_with`` the patches a body lies on beside it
    follows them instead: ``lying`` is (their height, posterior offset in the base and in the calibrated
    skeleton) by name."""
    out = {}
    for name, e in base_geo["contact_sites"]["sites"].items():
        o = np.asarray(e["outward"], float)
        o = o / np.linalg.norm(o)
        own0 = [c for c in base_caps if c[0] == e["segment"]]
        own1 = [c for c in caps if c[0] == e["segment"]]
        if "level_with" in e:
            ref = [lying[k] for k in e["level_with"]]
            z = float(_site_point(e["site"], lm)[2])
            line = [np.interp(z, *zip(*sorted((r[0], r[k]) for r in ref))) if len(ref) > 1 else ref[0][k] for k in (1, 2)]
            out[name] = {"move": float(line[1] - line[0]), "along": [0.0, 1.0, 0.0]}
            continue
        moves = []
        for pt in e["points"]:
            p = _site_point(pt, lm)
            want = _surface_distance(_site_point(pt, base_lm), own0)
            # outermost place on the outward line at that distance: far out it is farther, step in, then halve
            lo, hi = -0.15, 0.15
            ts = np.linspace(hi, lo, 601)
            inside = next((k for k, t in enumerate(ts) if _surface_distance(p + t * o, own1) <= want), None)
            if inside is None or inside == 0:
                continue                              # the line passes beside the fitted capsules
            a, b = ts[inside], ts[inside - 1]
            for _ in range(40):
                m = 0.5 * (a + b)
                a, b = (m, b) if _surface_distance(p + m * o, own1) <= want else (a, m)
            moves.append(0.5 * (a + b))
        out[name] = {"move": float(max(moves)) if moves else 0.0, "along": [float(x) for x in o]}
    return out


def outside_depth(pts: np.ndarray, caps: list) -> np.ndarray:
    """Per point, how far it lies outside the union of the capsules (<= 0: inside one)."""
    best = np.full(len(pts), np.inf)
    for _, _, pa, pb, rad in caps:
        dist = np.linalg.norm(pts - pa, axis=1) if pb is None else _seg_dist(pts, pa, pb)
        best = np.minimum(best, dist - rad)
    return best


def coverage(skin: dict, caps: list) -> dict:
    """body -> {points, outside (fraction of the points outside every capsule), p99_H, max_H}."""
    out = {}
    for body, pts in skin.items():
        if ":" in body or len(pts) == 0:
            continue
        d = outside_depth(pts, caps)
        out[body] = {"points": int(len(pts)), "outside": float((d > 0).mean()),
                     "p99_H": float(np.percentile(d, 99)), "max_H": float(d.max())}
    return out


def calibrated_table(base_geo: dict, fits: dict, cover: dict, measurement_sha: dict, name: str, version: int,
                     calibration: str, sites: dict | None = None) -> dict:
    """The calibrated model_geometry table: the base table with per-sex fitted radii (and trunk
    offsets) and a ``calibration`` block with the fit and the skin coverage per sex."""
    t = copy.deepcopy(base_geo)
    t["table"] = name
    t["version"] = version
    t["description"] = (
        f"Collision proxies fitted to the MPFB2 athletes' skin (calibration {calibration}; owner policy T4), opt-in: "
        "the model reads it only when the calibration switch selects it. Built by titere_motion.calibration.proxies "
        f"from the measurement files in 'calibration' and {base_geo['table']}@{base_geo['version']}, which it copies "
        "except the capsules: per sex, each capsule's radius and the offsets of its ends are those of the smallest capsule "
        "containing the skin it covers, carried into the canonical rest (limbs: the skin projecting onto the capsule's axis, "
        "ends moved together across the limb; skull: the smallest sphere on the midline; trunk: each base capsule replaced "
        f"by {BANDS} medio-lateral capsules stacked over its body's height). The hand, foot and toe capsules keep the base "
        "values (the hand grips props, the foot and toes rest on the sole); their skin coverage is reported. Joint ranges, "
        "contact patches and props are the base table's.")
    caps = layout(base_geo)
    t["proxies"]["capsules"] = caps
    sexes = sorted(fits)
    for body, specs in caps.items():
        for i, spec in enumerate(specs):
            spec.pop("band", None)
            rows = {s: fits[s][body][i] for s in sexes}
            if not any(r["refitted"] for r in rows.values()):
                continue
            spec["radius"] = {s: rh(rows[s]["radius"]) for s in sexes}
            if "d_a" in rows[sexes[0]]:
                spec["a"]["d"] = {s: [rh(x) for x in rows[s]["d_a"]] for s in sexes}
                if not spec.get("sphere"):
                    spec["b"]["d"] = {s: [rh(x) for x in rows[s]["d_b"]] for s in sexes}
    t["proxies"]["basis"] = "own"
    t["proxies"]["note"] = (t["proxies"]["note"] + " Calibrated: radius and d may be per sex ({male, female}); the "
                            "values are fitted to the measured MPFB2 skin (calibration block).")
    if sites:
        t["description"] = t["description"].replace(
            "contact patches and props are the base table's.",
            "contact patches and props are the base table's; every site of contact_sites is moved with its patch along "
            "its outward side (d per sex) to lie on the fitted capsules as it lay on the base ones (calibration.sites).")
        for key, e in t["contact_sites"]["sites"].items():
            for spec in [e["site"], *e["points"]]:
                spec["d"] = {s: [rh(x + sites[s][key]["move"] * a) for x, a in zip(spec["d"], sites[s][key]["along"])]
                             for s in sexes}
    t["calibration"] = {
        "name": calibration,
        "base_table": f"{base_geo['table']}@{base_geo['version']}",
        "measurements": measurement_sha,
        **({"sites": {s: {k: rh(v["move"]) for k, v in sites[s].items()} for s in sexes}} if sites else {}),
        "fit": {s: {body: [{k: (rh(v) if isinstance(v, float) else v) for k, v in r.items() if k not in ("d_a", "d_b")}
                           for r in rows] for body, rows in fits[s].items()} for s in sexes},
        "coverage": {s: {b: {k: (rh(v) if isinstance(v, float) else v) for k, v in c.items()} for b, c in cover[s].items()}
                     for s in sexes},
        "note": "fit: per capsule the base radius, the fitted radius (H) and how many skin points it was fitted to; "
                "coverage: per body, of the skin carried into the canonical rest, the fraction of points outside every "
                "capsule and the 99th percentile and largest depth outside (H; <= 0: covered)",
    }
    return t


# ---------------------------------------------------------------------------------------------
# collision allow-list review: capsules that contain the skin overlap where the skins touch

def segment_distance(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray) -> float:
    """Shortest distance between segments p1-q1 and p2-q2 (a point when q is None)."""
    if q1 is None:
        q1 = p1
    if q2 is None:
        q2 = p2
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    eps = 1e-15
    if a <= eps and e <= eps:
        return float(np.linalg.norm(r))
    if a <= eps:
        s, t = 0.0, float(np.clip(f / e, 0.0, 1.0))
    else:
        c = d1 @ r
        if e <= eps:
            t, s = 0.0, float(np.clip(-c / a, 0.0, 1.0))
        else:
            b = d1 @ d2
            den = a * e - b * b
            s = float(np.clip((b * f - c * e) / den, 0.0, 1.0)) if den > eps else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t, s = 0.0, float(np.clip(-c / a, 0.0, 1.0))
            elif t > 1.0:
                t, s = 1.0, float(np.clip((b - c) / a, 0.0, 1.0))
    return float(np.linalg.norm((p1 + s * d1) - (p2 + t * d2)))


SIDED = ("humerus", "ulna", "hand", "femur", "tibia", "calcaneus", "toes")


def whole_body(caps: list) -> list:
    """[(segment, a, b, radius)] of both sides from the left-side and central capsules."""
    mir = np.array([-1.0, 1.0, 1.0])
    out = []
    for body, _, pa, pb, rad in caps:
        if body in SIDED:
            out.append((f"{body}.L", pa, pb, rad))
            out.append((f"{body}.R", pa * mir, None if pb is None else pb * mir, rad))
        else:
            out.append((body, pa, pb, rad))
    return out


def rest_overlaps(caps: list) -> dict:
    """(body, body, same_side) -> the largest overlap (H) of their capsules in the canonical rest."""
    wb = whole_body(caps)
    out = {}
    for i in range(len(wb)):
        for j in range(i + 1, len(wb)):
            s1, a1, b1, r1 = wb[i]
            s2, a2, b2, r2 = wb[j]
            if s1 == s2:
                continue
            ov = r1 + r2 - segment_distance(a1, b1, a2, b2)
            if ov <= 0.0:
                continue
            (n1, _, x1), (n2, _, x2) = s1.partition("."), s2.partition(".")
            key = tuple(sorted((n1, n2))) + (bool(x1) and bool(x2) and x1 == x2,)
            out[key] = max(out.get(key, 0.0), ov)
    return out


def calibrated_allowlist(base: dict, overlaps: dict, threshold_m: float, name: str, version: int,
                         calibration: str) -> dict:
    """The base allow-list reviewed against the calibrated capsules: a pair whose capsules overlap
    at rest by more than the gate's threshold for either sex keeps its meaning relative to the
    rest pose: its allowance becomes the rest overlap (the larger sex's, in m at the profile's
    stature, rounded up to the centimetre) plus the base allowance (the gate's threshold for a
    pair the base table does not list). Pairs allowed any overlap stay so.
    ``overlaps``: sex -> (rest_overlaps in H, stature m)."""
    t = copy.deepcopy(base)
    t["table"] = name
    t["version"] = version
    t["description"] = (
        f"Collision allow-list reviewed against the calibrated collision proxies (calibration {calibration}), opt-in. "
        f"{base['table']}@{base['version']} copied, except the self pairs whose fitted capsules (which contain the skin) "
        "overlap in the standing rest pose: their allowance is the rest overlap of the larger sex plus the base allowance, "
        "so a segment driven deeper into its neighbour than at rest still fails by the same margin as before. "
        "Built by titere_motion.calibration.proxies; review: calibration.review.")
    rest = {}
    for sex, (ov, H) in overlaps.items():
        for key, v in ov.items():
            rest[key] = max(rest.get(key, 0.0), v * H)
    review = []
    selfs = t["self"]
    for (b1, b2, same), v in sorted(rest.items()):
        if v <= threshold_m:
            continue
        entry = next((e for e in selfs if sorted(e["pair"]) == [b1, b2] and bool(e.get("same_side")) == same), None)
        if entry is None and not same:
            entry = next((e for e in selfs if sorted(e["pair"]) == [b1, b2] and not e.get("same_side")), None)
        cm = math.ceil(v * 100.0 - 1e-9) / 100.0
        if entry is not None and entry["max_overlap_m"] is None:
            review.append({"pair": [b1, b2], "same_side": same, "rest_overlap_m": round(v, 4), "max_overlap_m": None,
                           "was": None})
            continue
        was = None if entry is None else entry["max_overlap_m"]
        new = round(cm + (threshold_m if was is None else was), 4)
        if entry is None:
            entry = {"pair": [b1, b2], "max_overlap_m": new, "basis": "own",
                     "reason": "calibrated proxies: the skins touch in the rest pose"}
            if same:
                entry["same_side"] = True
            selfs.append(entry)
        else:
            entry["max_overlap_m"] = new
            entry["reason"] = entry["reason"] + f"; calibrated proxies: {cm:.2f} m overlap at rest added"
        review.append({"pair": [b1, b2], "same_side": same, "rest_overlap_m": round(v, 4), "max_overlap_m": new,
                       "was": was})
    t["calibration"] = {"name": calibration, "base_table": f"{base['table']}@{base['version']}",
                        "threshold_m": threshold_m, "review": review,
                        "note": "review: every self pair whose calibrated capsules overlap at rest by more than the gate's "
                                "threshold (rest_overlap_m: the larger sex, at the profile's stature), its allowance before "
                                "(was; null: not listed) and after"}
    return t


def _per_sex(value, sex: str):
    return value[sex] if isinstance(value, dict) else value


def table_capsules(geo: dict, sex: str, lm: dict) -> list:
    """[(body, name, a, b or None, radius)] (H, left side and central) of a model_geometry table's
    capsules for one sex, on the landmarks over stature."""
    out = []
    for body, specs in geo["proxies"]["capsules"].items():
        for spec in specs:
            da = _per_sex(spec["a"].get("d", [0.0, 0.0, 0.0]), sex)
            db = None if spec.get("sphere") else _per_sex(spec["b"].get("d", [0.0, 0.0, 0.0]), sex)
            pa, pb = _ends(spec, lm, (da, db))
            out.append((body, spec["name"], pa, pb, float(_per_sex(spec["radius"], sex))))
    return out
