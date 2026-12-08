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
