"""Measurements of an MPFB2 human in its rest pose: rig joints and skin landmarks.

Pure numpy, no Blender: ``tools/mpfb2_measure.py`` runs inside Blender, builds the human,
hands this module the rest-pose skin (vertices of the evaluated mesh, as rendered) and the
rig's bone heads and tails, and writes what ``measure`` returns as the measurement JSON. The
fitting (``calibration.fit``) reads only that JSON, so the tables can be rebuilt and checked
without Blender.

Frame: Blender world, metres, +Z up, the subject faces -Y, its left is +X (the canonical
skeleton's frame). Sided values are for the left side; the right side is measured too where
it is cheap, to check symmetry.

Everything is rounded to ROUND_M (0.01 mm) so the JSON is a deterministic text.
"""

from __future__ import annotations

import hashlib

import numpy as np

ROUND_M = 1e-5

# canonical joint -> MPFB2 default-rig bone whose head is that joint (per side)
SIDED_JOINTS = {
    "hjc": "upperleg01", "kjc": "lowerleg01", "ajc": "foot",
    "sjc": "upperarm01", "ejc": "lowerarm01", "wjc": "wrist", "met3": "finger3-1",
    "sc": "clavicle", "mtp1": "toe1-1", "mtp5": "toe5-1",
}
# the spine and neck chain, pelvis to skull (bone heads), and the head bone's tail
SPINE_BONES = ("spine05", "spine04", "spine03", "spine02", "spine01", "neck01", "neck02", "neck03", "head")

POSTERIOR_GRID = {"x_bin_m": 0.01, "x_max_m": 0.12, "z_bin_m": 0.005}
FOOTPRINT = {"band_m": 0.005, "slice_m": 0.005}
PALM = {"t_band": (0.45, 0.65), "half_width_m": 0.01, "region_t": (0.2, 0.9), "region_radius_m": 0.06}


def r(x):
    """Round a number or nested list to ROUND_M; -0.0 becomes 0.0."""
    if isinstance(x, (list, tuple, np.ndarray)):
        return [r(v) for v in x]
    v = round(float(x) / ROUND_M) * ROUND_M
    v = float(f"{v:.5f}")
    return 0.0 if v == 0 else v


def mesh_sha256(vertices: np.ndarray) -> str:
    """sha256 of the rounded vertex coordinates (int, 0.01 mm), little-endian int64."""
    q = np.rint(np.asarray(vertices, float) / ROUND_M).astype("<i8")
    return hashlib.sha256(q.tobytes()).hexdigest()


def posterior_grid(v: np.ndarray) -> dict:
    """The skin's posterior surface as a height map: for cells of |x| (lateral distance from the
    midline) and z, the largest y (the most posterior point) of the vertices in the cell, None
    where the cell is empty. Both sides fold onto |x|."""
    g = POSTERIOR_GRID
    nx = int(round(g["x_max_m"] / g["x_bin_m"]))
    z0 = float(np.floor(v[:, 2].min() / g["z_bin_m"]) * g["z_bin_m"])
    nz = int(np.ceil((v[:, 2].max() - z0) / g["z_bin_m"])) + 1
    ix = np.floor(np.abs(v[:, 0]) / g["x_bin_m"]).astype(int)
    iz = np.floor((v[:, 2] - z0) / g["z_bin_m"]).astype(int)
    keep = ix < nx
    grid = np.full((nz, nx), -np.inf)
    np.maximum.at(grid, (iz[keep], ix[keep]), v[keep, 1])
    rows = [[None if not np.isfinite(c) else r(c) for c in row] for row in grid]
    return {"lateral_bin_m": g["x_bin_m"], "z_bin_m": g["z_bin_m"], "z0_m": r(z0), "max_y": rows,
            "note": "max_y[i][j]: largest y of the skin with z in [z0_m + i z_bin_m, z0_m + (i + 1) z_bin_m) and |x| in [j lateral_bin_m, (j + 1) lateral_bin_m)"}


def foot(v: np.ndarray, ankle: np.ndarray, mtp1: np.ndarray, mtp5: np.ndarray) -> dict:
    """Left foot: long axis (principal axis of the skin below the ankle, toward the toes), heel
    (rearmost) and toe tip (foremost) along it, and the footprint: the skin within band_m of the
    lowest point, as lateral extents per slice along the axis (lateral = +X side of the axis)."""
    z_floor = v[:, 2].min()
    f = v[(v[:, 0] > 0.0) & (v[:, 2] < ankle[2])]
    c = f[:, :2].mean(axis=0)
    _, _, vt = np.linalg.svd(f[:, :2] - c, full_matrices=False)
    ax = vt[0] if vt[0][1] < 0 else -vt[0]          # toward the toes (-Y)
    lat = np.array([-ax[1], ax[0]])                   # lateral (+X for a foot along -Y)
    s = (f[:, :2] - c) @ ax
    heel, toe = f[int(np.argmin(s))], f[int(np.argmax(s))]
    length = float(s.max() - s.min())
    fp = f[f[:, 2] < z_floor + FOOTPRINT["band_m"]]
    fs = (fp[:, :2] - heel[:2]) @ ax
    fl = (fp[:, :2] - heel[:2]) @ lat
    step = FOOTPRINT["slice_m"]
    slices = []
    for k in range(int(np.ceil(length / step))):
        m = (fs >= k * step) & (fs < (k + 1) * step)
        if m.any():
            slices.append([r(k * step), r(fl[m].min()), r(fl[m].max())])

    def local(p):
        p = np.asarray(p, float)
        return [r((p[:2] - heel[:2]) @ ax), r((p[:2] - heel[:2]) @ lat), r(p[2] - z_floor)]

    return {"axis": r(ax), "heel": r(heel), "toe_tip": r(toe), "length_m": r(length),
            "floor_z_m": r(z_floor), "band_m": FOOTPRINT["band_m"],
            "footprint": {"slice_m": step, "rows": slices,
                          "note": "[from the heel along the axis, lateral min, lateral max] of the skin within band_m of the floor, per slice"},
            "local": {"ankle": local(ankle), "mtp1": local(mtp1), "mtp5": local(mtp5), "toe_tip": local(toe),
                      "note": "[from the heel along the axis, lateral of the heel, height above the lowest skin point] (m)"}}


def palm(v: np.ndarray, wrist: np.ndarray, mcp3: np.ndarray, fingertip3: np.ndarray) -> dict:
    """Left hand: the palm's normal (thinnest direction of the hand's skin between the wrist and
    the knuckles, signed toward the curl of the fingers) and how far the palmar skin lies from the
    wrist-to-third-knuckle axis, in a band of the hand length around the palm centre."""
    ax = mcp3 - wrist
    hl = float(np.linalg.norm(ax))
    u = ax / hl
    p = v - wrist
    t = p @ u / hl
    radial = p - np.outer(p @ u, u)
    region = (t > PALM["region_t"][0]) & (t < PALM["region_t"][1]) & \
        (np.linalg.norm(radial, axis=1) < PALM["region_radius_m"])
    q = radial[region]
    _, _, vt = np.linalg.svd(q - q.mean(axis=0), full_matrices=False)
    n = vt[1]
    tip = fingertip3 - wrist
    if (tip - (tip @ u) * u) @ n < 0:
        n = -n
    w = np.cross(n, u)
    lo, hi = PALM["t_band"]
    band = region & (t > lo) & (t < hi) & (np.abs(p @ w) < PALM["half_width_m"])
    pn = p[band] @ n
    return {"hand_length_m": r(hl), "normal": r(n), "t_band": list(PALM["t_band"]),
            "half_width_m": PALM["half_width_m"], "palmar_m": r(pn.max()), "dorsal_m": r(-pn.min()),
            "note": "palmar_m / dorsal_m: distance of the palmar / dorsal skin from the wrist-to-third-knuckle axis, along the palm normal, within half_width_m of the axis's plane, for t_band of the hand length"}


def measure(vertices: np.ndarray, bones: dict) -> dict:
    """The measurement block of the JSON from the rest-pose skin (N, 3) and the rig's bones
    {name: (head, tail)} (world, metres)."""
    v = np.asarray(vertices, float)
    b = {k: (np.asarray(h, float), np.asarray(t, float)) for k, (h, t) in bones.items()}
    joints = {}
    for canon, bone in sorted(SIDED_JOINTS.items()):
        for side in ("L", "R"):
            joints[f"{canon}.{side}"] = r(b[f"{bone}.{side}"][0])
    spine = [{"bone": n, "head": r(b[n][0])} for n in SPINE_BONES]
    spine.append({"bone": "head", "tail": r(b["head"][1])})
    return {
        "skin": {"vertices": int(len(v)), "sha256": mesh_sha256(v), "z_min_m": r(v[:, 2].min()),
                 "z_max_m": r(v[:, 2].max()), "lateral_max_m": r(v[:, 0].max()),
                 "lateral_min_m": r(v[:, 0].min())},
        "joints": joints,
        "spine": spine,
        "posterior": posterior_grid(v),
        "foot": foot(v, b["foot.L"][0], b["toe1-1.L"][0], b["toe5-1.L"][0]),
        "palm": palm(v, b["wrist.L"][0], b["finger3-1.L"][0], b["finger3-3.L"][1]),
    }


# ---------------------------------------------------------------------------------------------
# Measurement format 2: what format 1 has, plus the skin facts the anatomical joint centres are
# estimated from, cross-section radii per segment and the skin's radial envelope per body.
# Needs the skin's faces and the rig's skin weights as well (``measure_v2``).

# model body -> MPFB2 bones whose skin weight assigns a skin vertex to it (sided bones: left)
BODY_BONES = {
    "trunk": ("root", "spine05", "spine04", "spine03", "spine02", "spine01", "pelvis.L", "pelvis.R",
              "clavicle.L", "clavicle.R", "breast.L", "breast.R"),
    "neck": ("neck01", "neck02", "neck03"),
    "head": ("head", "jaw"),
    "humerus": ("shoulder01.L", "upperarm01.L", "upperarm02.L"),     # the deltoid cap moves with the arm
    "forearm": ("lowerarm01.L", "lowerarm02.L"),
    "hand": ("wrist.L",),            # plus every metacarpal and finger bone of the side
    "femur": ("upperleg01.L", "upperleg02.L"),
    "tibia": ("lowerleg01.L", "lowerleg02.L"),
    "foot": ("foot.L",),             # plus every toe bone of the side
}
# the segment axis of each sided body: (proximal, distal) bone heads of the rig
BODY_AXIS = {"humerus": ("upperarm01.L", "lowerarm01.L"), "forearm": ("lowerarm01.L", "wrist.L"),
             "hand": ("wrist.L", "finger3-1.L"), "femur": ("upperleg01.L", "lowerleg01.L"),
             "tibia": ("lowerleg01.L", "foot.L"), "foot": ("foot.L", "toe3-1.L")}
CENTRAL_BODIES = ("trunk", "neck", "head")
SECTORS = 16
SLICE_M = 0.01
# bony prominences looked for on the skin: joint -> (body, rig joint, band along the limb axis from
# the rig joint (m, negative: proximal), minimum prominence (m)). The ankle band stops above the
# foot, whose sections the floor cuts off.
PROMINENCES = {"knee": ("femur", "lowerleg01.L", (-0.08, 0.08), 0.002),
               "ankle": ("tibia", "foot.L", (-0.08, 0.0), 0.002),
               "elbow": ("humerus", "lowerarm01.L", (-0.06, 0.06), 0.002)}
DELTOID = {"region_radius_m": 0.07, "medial_m": 0.01, "below_m": 0.03, "distal_m": 0.04, "iterations": 3}
ACROMION = {"half_x_m": 0.0025, "half_y_m": 0.03, "below_m": 0.1}


def _edges(quads: np.ndarray) -> np.ndarray:
    e = np.sort(np.concatenate([quads[:, [0, 1]], quads[:, [1, 2]], quads[:, [2, 3]], quads[:, [3, 0]]]), axis=1)
    return np.unique(e, axis=0)


def section(v: np.ndarray, edges: np.ndarray, origin, normal) -> np.ndarray:
    """Points where the mesh's edges cross the plane through ``origin`` with ``normal``."""
    s = (v - np.asarray(origin, float)) @ np.asarray(normal, float)
    a, b = edges[:, 0], edges[:, 1]
    m = (s[a] < 0.0) != (s[b] < 0.0)
    a, b = a[m], b[m]
    t = s[a] / (s[a] - s[b])
    return v[a] + t[:, None] * (v[b] - v[a])


def limb_frame(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(lateral, posterior) unit vectors across a left-side segment axis ``u``: lateral is +X
    made perpendicular to the axis, posterior is lateral x axis (+Y for an axis pointing down)."""
    e1 = np.array([1.0, 0.0, 0.0]) - u[0] * u
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(e1, u)


def body_masks(weights: dict, n: int) -> dict:
    """model body -> boolean mask of the skin vertices whose largest summed weight is that body's
    (left side for the sided bodies; the trunk and head are whole)."""
    def wsum(names):
        a = np.zeros(n)
        for k in names:
            if k in weights:
                a += weights[k]
        return a

    groups = {b: list(names) for b, names in BODY_BONES.items()}
    groups["hand"] += [k for k in weights if k.endswith(".L") and k.startswith(("metacarpal", "finger"))]
    groups["foot"] += [k for k in weights if k.endswith(".L") and k.startswith("toe")]
    right = {f"{b}.R": [k[:-2] + ".R" for k in names] for b, names in groups.items() if b not in CENTRAL_BODIES}
    allg = {**groups, **right}
    names = list(allg)
    W = np.stack([wsum(allg[b]) for b in names])
    best = np.argmax(W, axis=0)
    has = W.max(axis=0) > 0.0
    return {b: (best == i) & has for i, b in enumerate(names) if not b.endswith(".R")}


def _sector_envelope(p2: np.ndarray) -> list:
    """Largest radius per angular sector (SECTORS of 360 deg, sector k centred on k * 360 / SECTORS
    deg from lateral toward posterior) of 2-D points; None for an empty sector."""
    ang = np.arctan2(p2[:, 1], p2[:, 0])
    k = np.floor((ang / (2 * np.pi) * SECTORS + 0.5)) % SECTORS
    rad = np.hypot(p2[:, 0], p2[:, 1])
    out = []
    for s in range(SECTORS):
        m = k == s
        out.append(r(rad[m].max()) if m.any() else None)
    return out


def envelope(v: np.ndarray, quads: np.ndarray, mask: np.ndarray, a: np.ndarray, b: np.ndarray,
             t_range=(-0.25, 1.25)) -> dict:
    """The skin of one body around the axis a -> b: plane sections every SLICE_M along the axis
    (faces whose four vertices belong to the body), per slice the radial distance of the section
    from the axis (median, 90th percentile, largest: the cross-section radii) and its largest
    radius per sector (the radial envelope a covering proxy must contain)."""
    u = b - a
    L = float(np.linalg.norm(u))
    u = u / L
    e1, e2 = limb_frame(u)
    fq = quads[mask[quads].all(axis=1)]
    if len(fq) == 0:
        raise ValueError("no skin faces for the body")
    E = _edges(fq)
    rows = []
    for s in np.arange(t_range[0] * L, t_range[1] * L, SLICE_M):
        P = section(v, E, a + s * u, u)
        if len(P) < 8:
            continue
        q = P - (a + s * u)
        p2 = np.stack([q @ e1, q @ e2], axis=1)
        rad = np.hypot(p2[:, 0], p2[:, 1])
        rows.append({"t": r(s / L), "n": int(len(P)), "median_m": r(np.median(rad)),
                     "p90_m": r(np.percentile(rad, 90)), "max_m": r(rad.max()),
                     "centroid_m": r(p2.mean(axis=0)), "sectors_m": _sector_envelope(p2)})
    return {"a": r(a), "b": r(b), "length_m": r(L), "rows": rows}


def width_profile(v: np.ndarray, quads: np.ndarray, mask: np.ndarray, a: np.ndarray, b: np.ndarray,
                  centre: np.ndarray, band: tuple, step: float = 0.005) -> list:
    """Medio-lateral width of the body's sections through planes normal to a -> b, every ``step``
    from band[0] to band[1] along the axis from ``centre``: [offset from centre, width, lateral
    mid, posterior mid]."""
    u = (b - a) / np.linalg.norm(b - a)
    e1, e2 = limb_frame(u)
    E = _edges(quads[mask[quads].all(axis=1)])
    out = []
    for s in np.arange(band[0], band[1] + 1e-9, step):
        o = centre + s * u
        P = section(v, E, o, u)
        if len(P) < 8:
            continue
        x, y = (P - o) @ e1, (P - o) @ e2
        out.append([r(s), r(x.max() - x.min()), r(0.5 * (x.max() + x.min())), r(0.5 * (y.max() + y.min()))])
    return out


def prominence(profile: list, min_prominence: float) -> dict:
    """A local maximum of the width profile standing out by at least ``min_prominence`` above the
    lowest width on both sides of it (a bony prominence: epicondyles, malleoli). Returns
    {"found": bool, "offset_m", "width_m", "prominence_m"} (the most prominent one)."""
    w = np.array([p[1] for p in profile])
    best = None
    for i in range(1, len(w) - 1):
        if w[i] >= w[i - 1] and w[i] >= w[i + 1]:
            prom = w[i] - max(w[:i].min(), w[i + 1:].min())
            if prom >= min_prominence and (best is None or prom > best[1]):
                best = (i, prom)
    if best is None:
        return {"found": False}
    i, prom = best
    return {"found": True, "offset_m": profile[i][0], "width_m": profile[i][1], "prominence_m": r(prom)}


def sphere_fit(P: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Least-squares sphere through points: (centre, radius, rms distance from the sphere)."""
    A = np.c_[2.0 * P, np.ones(len(P))]
    f = (P ** 2).sum(axis=1)
    c, *_ = np.linalg.lstsq(A, f, rcond=None)
    rad = float(np.sqrt(c[3] + c[:3] @ c[:3]))
    rms = float(np.sqrt(np.mean((np.linalg.norm(P - c[:3], axis=1) - rad) ** 2)))
    return c[:3], rad, rms


def deltoid_sphere(v: np.ndarray, seed: np.ndarray, elbow: np.ndarray) -> dict:
    """The glenohumeral centre as the centre of the deltoid's cap: the deltoid drapes over the
    humeral head, so the skin of the cap (within radius_m of the centre, lateral of
    centre - medial_m, above centre - below_m, and less than distal_m down the arm) is close to a
    sphere about the head. Starts at the rig's shoulder joint and re-centres the region on the
    fitted centre ``iterations`` times."""
    d = DELTOID
    c = np.asarray(seed, float)
    ua = (elbow - seed) / np.linalg.norm(elbow - seed)
    for _ in range(d["iterations"]):
        q = v - c
        m = (np.linalg.norm(q, axis=1) < d["region_radius_m"]) & (q[:, 0] > -d["medial_m"]) & \
            (q[:, 2] > -d["below_m"]) & (q @ ua < d["distal_m"])
        c, rad, rms = sphere_fit(v[m])
    return {"centre": r(c), "radius_m": r(rad), "rms_m": r(rms), "points": int(m.sum()), **{k: d[k] for k in d}}


def acromion(v: np.ndarray, x: float, y: float, z: float) -> dict:
    """The top of the shoulder above a point: the highest skin within half_x_m in x and half_y_m
    in y of it, and no more than below_m below it (the skin over the acromion)."""
    a = ACROMION
    m = (np.abs(v[:, 0] - x) < a["half_x_m"]) & (np.abs(v[:, 1] - y) < a["half_y_m"]) & (v[:, 2] > z - a["below_m"])
    k = int(np.argmax(np.where(m, v[:, 2], -np.inf)))
    return {"point": r(v[k]), **a}


def measure_v2(vertices: np.ndarray, quads: np.ndarray, weights: dict, bones: dict) -> dict:
    """Format 2 measurement: ``measure`` plus

    * ``anatomical``: the skin facts the anatomical joint centres are estimated from (left side):
      the deltoid cap's sphere (glenohumeral centre), the bony prominence search at the knee,
      ankle and elbow (width profiles), the third metacarpal of the rig (wrist rule), the lateral
      skin of the hip around the rig's hip joint height (soft tissue over the greater trochanter);
    * ``envelopes``: per body (left side, trunk, head) plane sections every SLICE_M along the rig
      axis with the cross-section radii (median, 90th percentile, largest) and the radial envelope.

    ``weights``: bone -> per-vertex skin weight (len(vertices)); ``bones``: {name: (head, tail)}."""
    v = np.asarray(vertices, float)
    Q = np.asarray(quads, int)
    out = measure(v, bones)
    b = {k: (np.asarray(h, float), np.asarray(t, float)) for k, (h, t) in bones.items()}
    masks = body_masks(weights, len(v))
    head = lambda n: b[n][0]  # noqa: E731
    anat = {"note": "skin facts for the anatomical joint centres (left side, metres, Blender frame); "
                    "titere_motion.calibration.fit turns them into joint centres"}
    gh = deltoid_sphere(v, head("upperarm01.L"), head("lowerarm01.L"))
    gh["acromion"] = acromion(v, *gh["centre"])
    anat["glenohumeral"] = gh
    prom = {}
    for joint, (body, bone, band, mn) in PROMINENCES.items():
        ax0, ax1 = BODY_AXIS[body]
        if joint == "elbow":                          # along the whole arm: shoulder -> wrist
            ax0, ax1 = "upperarm01.L", "wrist.L"
        if joint == "knee":                           # along the whole leg: hip -> ankle
            ax0, ax1 = "upperleg01.L", "foot.L"
        mask = masks[body] | masks[{"femur": "tibia", "tibia": "foot", "humerus": "forearm"}[body]]
        prof = width_profile(v, Q, mask, head(ax0), head(ax1), head(bone), band)
        prom[joint] = {"rig_bone": bone, "axis_from": r(head(ax0)), "axis_to": r(head(ax1)),
                       "band_m": list(band), "min_prominence_m": mn,
                       "profile": prof, "result": prominence(prof, mn),
                       "note": "[offset from the rig joint along the axis (m), medio-lateral width, lateral mid, posterior mid]"}
    anat["prominences"] = prom
    anat["metacarpal3"] = {"base": r(b["metacarpal3.L"][0]), "head": r(b["metacarpal3.L"][1]),
                           "mcp3": r(head("finger3-1.L")), "rig_wrist": r(head("wrist.L"))}
    hj = head("upperleg01.L")
    trunk_e = _edges(Q[(masks["trunk"] | masks["femur"])[Q].all(axis=1)])
    hip = []
    for dz in (-0.04, -0.02, 0.0, 0.02, 0.04):
        P = section(v, trunk_e, hj + np.array([0.0, 0.0, dz]), np.array([0.0, 0.0, 1.0]))
        hip.append([r(dz), r(P[:, 0].max())])
    anat["hip_lateral_skin"] = {"rig_hjc": r(hj), "rows": hip,
                                "note": "[height above the rig hip joint (m), largest x of the trunk and left thigh skin]"}
    out["anatomical"] = anat
    env = {}
    for body, (p0, p1) in BODY_AXIS.items():
        env[body] = envelope(v, Q, masks[body], head(p0), head(p1))
    midh = 0.5 * (head("upperleg01.L") + head("upperleg01.R"))
    env["trunk"] = envelope(v, Q, masks["trunk"], midh, head("neck01"), t_range=(-0.35, 1.1))
    env["neck"] = envelope(v, Q, masks["neck"], head("neck01"), head("head"), t_range=(-0.3, 1.3))
    env["head"] = envelope(v, Q, masks["head"], head("head"), b["head"][1], t_range=(-0.6, 1.1))
    out["envelopes"] = {"sectors": SECTORS, "slice_m": SLICE_M, "bodies": env,
                        "note": "per body: axis a -> b (rig, left side), rows every slice_m along it: t (fraction of the axis), "
                                "the section's radial distance from the axis (median, 90th percentile, largest), its centroid "
                                "and the largest radius per sector (sector k centred on k 360/sectors deg from lateral toward "
                                "posterior; lateral = +X made perpendicular to the axis, posterior = lateral x axis)"}
    return out
