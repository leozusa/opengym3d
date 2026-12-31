"""Rebuild an MPFB2 human's rest skin and default rig from MPFB2's data files, without Blender.

MPFB2 (MakeHuman for Blender) builds a human from CC0 data: the base mesh (``3dobjs/base.obj``,
decimetres, Y up), the macro targets (``targets/macrodetails``: per-vertex offsets blended by
the macro values), the vertex groups (``mesh_metadata/basemesh_vertex_groups.json``) and the
rig definition (``rigs/standard/rig.<name>.json``: each bone end is the mean of a joint cube's
vertices, a vertex, or the mean of a few vertices). This module reads those files and computes
the same rest skin and bone ends with numpy, so the calibration can be measured and re-measured
anywhere the data files are, without running Blender:

* ``macro_weights``: the macro targets and their weights for a set of macro values (the
  MakeHuman macro scheme: each macro value interpolates between its two neighbouring targets,
  weights rounded to 4 decimals, products under 0.01 dropped);
* ``build``: base mesh x 0.1 in Blender's frame (x, -z, y), feet on the ground for the default
  macros (as MPFB2 places a new human), then the subject's macro targets;
* ``bones``: head and tail of every bone of a rig definition on that skin;
* ``body_faces`` and ``subdivide``: the body's quads without helper geometry, and one level of
  Catmull-Clark subdivision with the vertices on the limit surface (how the renderer shows the
  skin: a Subdivision Surface modifier, one level).

The result is checked against a Blender measurement of the same subject (rig joints to 0.05 mm,
``tests/test_calibration_mesh.py``). Nothing here is MPFB2 code; the data files are CC0.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

BODY_VERTICES = 13380            # vertices 0..13379 are the body; the rest are helpers and joint cubes
SCALE = 0.1                      # MPFB2's default scale: decimetres -> metres
CUTOFF = 0.01
DEFAULT_MACROS = {"gender": 0.5, "age": 0.5, "muscle": 0.5, "weight": 0.5, "proportions": 0.5,
                  "height": 0.5, "cupsize": 0.5, "firmness": 0.5,
                  "race": {"african": 0.33, "asian": 0.33, "caucasian": 0.33}}


def _to_blender(a: np.ndarray) -> np.ndarray:
    """MakeHuman (x, y up, z front) -> Blender (x, -z, y), as the OBJ importer and the target
    loader do."""
    return np.stack([a[:, 0], -a[:, 2], a[:, 1]], axis=1)


def load_obj(path: Path) -> tuple[np.ndarray, list[list[int]], dict]:
    """Vertices (Blender frame, file units), faces (0-based vertex indices) and OBJ groups."""
    verts, faces = [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            faces.append([int(t.split("/")[0]) - 1 for t in line.split()[1:]])
    return _to_blender(np.array(verts, float)), faces, {}


def load_target(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(vertex indices, offsets in the Blender frame, file units) of a .target(.gz) file."""
    raw = gzip.open(path, "rb").read().decode("utf-8") if str(path).endswith(".gz") else Path(path).read_text()
    idx, off = [], []
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s.startswith('"'):
            continue
        p = s.split()
        idx.append(int(p[0]))
        off.append([float(p[1]), float(p[2]), float(p[3])])
    return np.array(idx, int), _to_blender(np.array(off, float).reshape(-1, 3))


def _components(parts: list, value: float) -> list:
    out = []
    for part in parts:
        lo, hi = part["lowest"], part["highest"]
        if lo < value < hi:
            pos = (value - lo) / (hi - lo)
            if part["low"]:
                out.append((part["low"], round(1.0 - pos, 4)))
            if part["high"]:
                out.append((part["high"], round(pos, 4)))
    return out


def macro_weights(macro_cfg: dict, macros: dict) -> list[tuple[str, float]]:
    """[(target path relative to targets/, weight)] for the macro values ``macros``."""
    mt = macro_cfg["macrotargets"]
    c = {k: _components(mt[k]["parts"], macros[k])
         for k in ("gender", "age", "muscle", "weight", "proportions", "height", "cupsize", "firmness")}
    out = []
    for race, rv in macros["race"].items():
        if rv > 0.0001:
            for a in c["age"]:
                for g in c["gender"]:
                    w = rv * g[1] * a[1]
                    if w > CUTOFF:
                        out.append((f"macrodetails/{race}-{g[0]}-{a[0]}", w))
    for g in c["gender"]:
        for a in c["age"]:
            for m in c["muscle"]:
                for wt in c["weight"]:
                    w = g[1] * a[1] * m[1] * wt[1]
                    if w > CUTOFF:
                        out.append((f"macrodetails/universal-{g[0]}-{a[0]}-{m[0]}-{wt[0]}", w))
    for g in c["gender"]:
        for a in c["age"]:
            for m in c["muscle"]:
                for wt in c["weight"]:
                    for h in c["height"]:
                        w = g[1] * a[1] * m[1] * wt[1] * h[1]
                        if w > CUTOFF:
                            out.append((f"macrodetails/height/{g[0]}-{a[0]}-{m[0]}-{wt[0]}-{h[0]}", w))
    for g in c["gender"]:
        if g[0] != "female":
            continue
        for a in c["age"]:
            for m in c["muscle"]:
                for wt in c["weight"]:
                    for cu in c["cupsize"]:
                        for f in c["firmness"]:
                            w = a[1] * m[1] * wt[1] * cu[1] * f[1]
                            name = f"breast/{g[0]}-{a[0]}-{m[0]}-{wt[0]}-{cu[0]}-{f[0]}"
                            if w > CUTOFF and "averagecup-averagefirmness" not in name and "-baby-" not in name:
                                out.append((name, w))
    for g in c["gender"]:
        for a in c["age"]:
            for m in c["muscle"]:
                for wt in c["weight"]:
                    for p in c["proportions"]:
                        w = g[1] * a[1] * m[1] * wt[1] * p[1]
                        if w > CUTOFF:
                            out.append((f"macrodetails/proportions/{g[0]}-{a[0]}-{m[0]}-{wt[0]}-{p[0]}", w))
    return out


def _target_file(data: Path, name: str) -> Path:
    for ext in (".target.gz", ".target"):
        p = data / "targets" / (name + ext)
        if p.exists():
            return p
    raise FileNotFoundError(f"MPFB2 target {name!r} not found under {data / 'targets'}")


def apply_targets(base: np.ndarray, data: Path, stack: list) -> np.ndarray:
    v = base.copy()
    for name, w in stack:
        idx, off = load_target(_target_file(data, name))
        keep = idx < len(v)
        v[idx[keep]] += w * SCALE * off[keep]
    return v


def vertex_groups(data: Path) -> dict[str, np.ndarray]:
    raw = json.loads((data / "mesh_metadata" / "basemesh_vertex_groups.json").read_text())
    return {k: np.concatenate([np.arange(a, b + 1) for a, b in spans]) for k, spans in raw.items()}


def build(data, macros: dict) -> dict:
    """The rest skin of a human with ``macros`` (missing keys keep MPFB2's defaults).

    Returns {"vertices": (N, 3) m, all base-mesh vertices incl. helpers, Blender frame;
    "basis": the same before the subject's macro targets (the mesh's reference shape); "faces":
    quads; "groups": vertex groups; "stack": the macro targets and weights}."""
    data = Path(data)
    full = json.loads(json.dumps(DEFAULT_MACROS))
    for k, v in macros.items():
        if k in ("african", "asian", "caucasian"):
            full["race"][k] = v
        else:
            full[k] = v
    cfg = json.loads((data / "targets" / "macrodetails" / "macro.json").read_text())
    base, faces, _ = load_obj(data / "3dobjs" / "base.obj")
    base = base * SCALE
    default = apply_targets(base, data, macro_weights(cfg, DEFAULT_MACROS))
    lowest = float(default[:BODY_VERTICES, 2].min())
    if lowest < -0.0001:                       # MPFB2 puts a new (default) human's feet on the ground
        base = base + np.array([0.0, 0.0, abs(lowest)])
    stack = macro_weights(cfg, full)
    return {"vertices": apply_targets(base, data, stack), "basis": base, "faces": faces,
            "groups": vertex_groups(data), "stack": stack, "macros": full}


def bones(data, human: dict, rig: str = "default") -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{bone: (head, tail)} of a standard MPFB2 rig fitted to the human's rest skin."""
    data = Path(data)
    doc = json.loads((data / "rigs" / "standard" / f"rig.{rig}.json").read_text())
    defs = doc.get("bones", doc)
    v = human["vertices"]
    cubes = {k: v[ix].mean(axis=0) for k, ix in human["groups"].items() if "joint" in k}

    def end(info):
        s = info["strategy"]
        if s == "CUBE":
            p = cubes[info["cube_name"]]
        elif s == "VERTEX":
            p = v[info["vertex_index"]]
        elif s == "MEAN":
            p = v[info["vertex_indices"]].mean(axis=0)
        else:
            raise ValueError(f"bone end strategy {s!r} is not supported")
        if "offset" in info:
            p = p + np.asarray(info["offset"], float)
        return np.asarray(p, float)

    return {name: (end(b["head"]), end(b["tail"])) for name, b in defs.items()}


def rig_weights(data, rig: str = "default") -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{bone: (vertex indices, weights)} of a standard rig's skin weights (CC0 data)."""
    doc = json.loads((Path(data) / "rigs" / "standard" / f"weights.{rig}.json").read_text())
    return {k: (np.array([i for i, _ in v], int), np.array([w for _, w in v], float))
            for k, v in doc["weights"].items()}


HELPER_GROUPS = ("HelperGeometry", "JointCubes", "eye.L", "eye.R")


def body_faces(human: dict, weights: dict | None = None, drop=HELPER_GROUPS) -> np.ndarray:
    """The quads whose vertices are all skin: a vertex in any group of ``drop`` is removed with
    its faces, whatever its weight (the mesh groups, and the rig's weight groups ``eye.L`` and
    ``eye.R``: the eyeballs and the eyelid vertices weighted to them)."""
    bad = np.zeros(len(human["vertices"]), bool)
    groups = dict(human["groups"])
    for k, (ix, _) in (weights or {}).items():
        groups.setdefault(k, ix)
    for g in drop:
        if g in groups:
            bad[groups[g]] = True
    f = np.array([q for q in human["faces"] if len(q) == 4], int)
    return f[~bad[f].any(axis=1)]


def loose_count(human: dict, weights: dict | None = None, drop=HELPER_GROUPS) -> int:
    """Vertices of the subdivided skin as Blender counts them: deleting the helper vertices keeps
    the vertices and edges left without a face, and the subdivision gives each kept vertex, edge
    and face one vertex. The surface (``subdivide``) has only the vertices of faces."""
    bad = np.zeros(len(human["vertices"]), bool)
    groups = dict(human["groups"])
    for k, (ix, _) in (weights or {}).items():
        groups.setdefault(k, ix)
    for g in drop:
        if g in groups:
            bad[groups[g]] = True
    f = np.array([q for q in human["faces"] if len(q) == 4], int)
    e = np.unique(np.sort(np.stack([f, np.roll(f, -1, axis=1)], axis=2).reshape(-1, 2), axis=1), axis=0)
    return int((~bad).sum() + (~bad[e]).all(axis=1).sum() + (~bad[f]).all(axis=1).sum())


def subdivide(v: np.ndarray, quads: np.ndarray) -> tuple[np.ndarray, np.ndarray, "Refinement"]:
    """One level of Catmull-Clark on a quad mesh, then every vertex moved to its limit position.

    Returns (vertices, quads, refinement) of the subdivided mesh: the level-1 vertices are the
    old vertices used by ``quads`` (in index order), then one per edge, then one per face;
    ``refinement.carry`` maps a per-vertex attribute of the old mesh onto them (skin weights).
    Boundary edges and vertices follow the cubic B-spline boundary rules."""
    used = np.unique(quads)
    remap = -np.ones(len(v), int)
    remap[used] = np.arange(len(used))
    V = v[used]
    F = remap[quads]
    nV, nF = len(V), len(F)
    # edges
    e = np.sort(np.stack([F, np.roll(F, -1, axis=1)], axis=2).reshape(-1, 2), axis=1)
    E, inv, cnt = np.unique(e, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(nF, 4)
    nE = len(E)
    face_pt = V[F].mean(axis=1)
    # faces adjacent to each edge
    ef_sum = np.zeros((nE, 3))
    np.add.at(ef_sum, inv.ravel(), np.repeat(face_pt, 4, axis=0))
    boundary_e = cnt == 1
    edge_pt = np.where(boundary_e[:, None], 0.5 * (V[E[:, 0]] + V[E[:, 1]]),
                       (V[E[:, 0]] + V[E[:, 1]] + ef_sum) / 4.0)
    # vertex points
    val = np.zeros(nV, int)
    np.add.at(val, E.ravel(), 1)
    fsum = np.zeros((nV, 3))
    fcnt = np.zeros(nV, int)
    np.add.at(fsum, F.ravel(), np.repeat(face_pt, 4, axis=0))
    np.add.at(fcnt, F.ravel(), 1)
    msum = np.zeros((nV, 3))
    np.add.at(msum, E[:, 0], 0.5 * (V[E[:, 0]] + V[E[:, 1]]))
    np.add.at(msum, E[:, 1], 0.5 * (V[E[:, 0]] + V[E[:, 1]]))
    n = val.astype(float)[:, None]
    vert_pt = (fsum / np.maximum(fcnt, 1)[:, None] + 2.0 * msum / n + (n - 3.0) * V) / n
    bverts = np.zeros(nV, bool)
    bverts[E[boundary_e].ravel()] = True
    if bverts.any():
        bsum = np.zeros((nV, 3))
        np.add.at(bsum, E[boundary_e, 0], V[E[boundary_e, 1]])
        np.add.at(bsum, E[boundary_e, 1], V[E[boundary_e, 0]])
        vert_pt[bverts] = 0.75 * V[bverts] + 0.125 * bsum[bverts]
    # level-1 mesh: [vertex points | edge points | face points]
    P = np.concatenate([vert_pt, edge_pt, face_pt])
    oe, of = nV, nV + nE
    Q = []
    for k in range(4):
        a = F[:, k]
        e_next = inv[:, k]                  # edge (k, k+1)
        e_prev = inv[:, (k - 1) % 4]        # edge (k-1, k)
        Q.append(np.stack([a, oe + e_next, of + np.arange(nF), oe + e_prev], axis=1))
    Q = np.concatenate(Q)
    return limit_positions(P, Q), Q, Refinement(used, used[E], used[F])


class Refinement:
    """Which old vertices each level-1 vertex comes from: itself, an edge's two ends, a face's
    four corners (indices into the old mesh)."""

    def __init__(self, used: np.ndarray, edges: np.ndarray, faces: np.ndarray):
        self.used, self.edges, self.faces = used, edges, faces

    def carry(self, attr: np.ndarray) -> np.ndarray:
        """A per-vertex attribute of the old mesh (e.g. a skin weight) on the level-1 vertices:
        copied, or averaged over the edge's ends and the face's corners."""
        a = np.asarray(attr, float)
        return np.concatenate([a[self.used], a[self.edges].mean(axis=1), a[self.faces].mean(axis=1)])


def limit_positions(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Catmull-Clark limit position of every vertex of a quad mesh: interior vertices
    (n^2 v + 4 sum(edge neighbours) + sum(diagonal neighbours)) / (n (n + 5)); boundary
    vertices (v_prev + 4 v + v_next) / 6."""
    nP = len(P)
    e = np.sort(np.stack([Q, np.roll(Q, -1, axis=1)], axis=2).reshape(-1, 2), axis=1)
    E, cnt = np.unique(e, axis=0, return_counts=True)
    val = np.zeros(nP, int)
    np.add.at(val, E.ravel(), 1)
    esum = np.zeros((nP, 3))
    np.add.at(esum, E[:, 0], P[E[:, 1]])
    np.add.at(esum, E[:, 1], P[E[:, 0]])
    dsum = np.zeros((nP, 3))
    for k in range(4):
        np.add.at(dsum, Q[:, k], P[Q[:, (k + 2) % 4]])
    n = val.astype(float)[:, None]
    out = (n * n * P + 4.0 * esum + dsum) / (n * (n + 5.0))
    be = E[cnt == 1]
    if len(be):
        bv = np.zeros(nP, bool)
        bv[be.ravel()] = True
        bsum = np.zeros((nP, 3))
        np.add.at(bsum, be[:, 0], P[be[:, 1]])
        np.add.at(bsum, be[:, 1], P[be[:, 0]])
        out[bv] = (4.0 * P[bv] + bsum[bv]) / 6.0
    return out


# The athletic subjects the renderer draws: MPFB2 macro values (0..1); the other macros keep
# MPFB2's defaults (age 0.5, height 0.5, cupsize and firmness 0.5, the three race targets 0.33).
SUBJECTS = {
    "male": {"gender": 1.0, "muscle": 0.95, "weight": 0.43, "proportions": 0.88},
    "female": {"gender": 0.0, "muscle": 0.80, "weight": 0.41, "proportions": 0.82},
}
FORMAT_2 = "titere.mpfb2-measurement/2"


def mpfb_version(data) -> str | None:
    """MPFB2's version from the add-on manifest next to its data directory."""
    p = Path(data).parent / "blender_manifest.toml"
    if not p.exists():
        return None
    for line in p.read_text().splitlines():
        if line.startswith("version"):
            return line.split("=", 1)[1].strip().strip('"')
    return None


def skin(data, subject: str) -> dict:
    """The subject's rendered skin (one Catmull-Clark level on the limit surface, helpers removed),
    its quads, the rig's bones and the skin weights carried onto the skin's vertices."""
    h = build(data, SUBJECTS[subject])
    b = bones(data, h)
    w = rig_weights(data)
    v, q, ref = subdivide(h["vertices"], body_faces(h, w))
    n = len(h["vertices"])
    carried = {}
    for bone, (ix, wt) in sorted(w.items()):
        a = np.zeros(n)
        a[ix] = wt
        carried[bone] = ref.carry(a)
    return {"vertices": v, "quads": q, "bones": b, "weights": carried, "human": h, "blender_vertices": loose_count(h, w)}


def measurement_doc(data, subject: str) -> dict:
    """The format-2 measurement document of a subject, built from MPFB2's data files with numpy."""
    from titere_motion.calibration import landmarks
    s = skin(data, subject)
    meas = landmarks.measure_v2(s["vertices"], s["quads"], s["weights"], s["bones"])
    meas["skin"]["surface_vertices"] = meas["skin"]["vertices"]
    meas["skin"]["vertices"] = s["blender_vertices"]
    meas["skin"]["note"] = ("vertices: as Blender counts the subdivided skin (with the vertices and edges the helper "
                            "removal leaves without a face); surface_vertices: those of faces, which are measured; sha256: "
                            "of the surface vertices in this module's order (Blender's order differs)")
    return {
        "format": FORMAT_2,
        "subject": subject,
        "generator": {
            "builder": "titere_motion.calibration.mpfb2_mesh (numpy, from MPFB2's data files; no Blender)",
            "mpfb": mpfb_version(data),
            "steps": ["base mesh x 0.1 in Blender's frame", "feet on the ground for MPFB2's default macros",
                      "the subject's macro targets", "default rig fitted to the skin (joint cubes, vertices)",
                      "helper geometry, joint cubes and the vertices weighted to eye.L and eye.R removed",
                      "Catmull-Clark subdivision, 1 level, vertices on the limit surface", "rest pose"],
            "macros_set": SUBJECTS[subject],
            "macros": {k: v for k, v in s["human"]["macros"].items() if k != "race"} | s["human"]["macros"]["race"],
            "macro_targets": [[n, round(float(w), 6)] for n, w in s["human"]["stack"]],
            "licence": "MPFB2 assets (base mesh, targets, rig, weights) are CC0; this file is own measurement data",
        },
        "frame": "Blender world, metres: +Z up, the subject faces -Y, its left is +X",
        "measurement": meas,
    }


def doc_bytes(doc: dict) -> bytes:
    """Committed form of a measurement: sorted keys, one-space indent, ASCII, newline."""
    return (json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=True) + "\n").encode("ascii")
