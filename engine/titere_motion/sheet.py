"""Stick-figure contact sheet of a compiled motion: a deterministic PNG for builders and reviewers.

Eight frames (frame 0, every keypose reached, then the frames farthest from those already
chosen) in two rows: front (camera on -Y looking +Y, the subject's left on the right of the
image) and side (camera on -X looking +X, the subject's front on the right). Orthographic, one
scale for every panel, so distances read the same everywhere. Drawn from the model's own
collision proxies (capsules, the skull sphere) and props (bar, plates, dumbbells, pad, mat, an adjustable bench's seat and backrest), a
skeleton line through the joint centres, the active contact sites as green dots, the floor, a
cable or band as a line to its anchor (a ringed dot), a guided bar's rail, and
the path of every movable prop's centre over the whole rep.

Pure numpy rasterizer and a built-in 5x7 font, PNG written with zlib: the same motion gives the
same bytes. No plotting library. Plates are drawn see-through (30 %).
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import mujoco
import numpy as np

from titere_motion.gates import supports as supports_gate
from titere_motion.gates.context import Context
from titere_motion.model import machines, supports
from titere_motion.motion.format import CompiledMotion

N_FRAMES = 8
PANEL_W = 280
PANEL_H = 280
MIN_PANEL = 120
MAX_PANEL = 512
MARGIN = 14
HEADER_H = 34
LABEL_H = 22
ROW_LABEL_W = 70

WHITE = (255, 255, 255)
INK = (30, 30, 30)
FLOOR = (90, 90, 90)
GRID = (225, 225, 225)
LEFT = (110, 150, 215)        # subject's left side
RIGHT = (220, 120, 110)       # subject's right side
MID = (165, 165, 165)         # trunk, head
BONE = (40, 40, 40)
BAR = (60, 60, 60)
PLATE = (25, 25, 25)
PLATE_ALPHA = 0.3
DUMBBELL = (70, 70, 70)
PAD = (150, 110, 70)
STAND = (185, 160, 130)
CONTACT = (20, 160, 60)
TRACE = (235, 140, 20)
CABLE = (120, 60, 160)
BAND = (190, 60, 130)
RAIL = (150, 150, 170)
ROLLER = (70, 130, 120)       # what a machine pushes the body with, what holds its legs and the ball (model.supports)
BEAM = (150, 155, 165)

VIEWS = (
    # name, horizontal axis (world), depth axis toward the camera's far side (world)
    ("FRONT", np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
    ("SIDE", np.array([0.0, -1.0, 0.0]), np.array([1.0, 0.0, 0.0])),
)

# classic 5x7 font, one byte per column, bit 0 the top row
_FONT = {
    "0": (0x3E, 0x51, 0x49, 0x45, 0x3E), "1": (0x00, 0x42, 0x7F, 0x40, 0x00),
    "2": (0x42, 0x61, 0x51, 0x49, 0x46), "3": (0x21, 0x41, 0x45, 0x4B, 0x31),
    "4": (0x18, 0x14, 0x12, 0x7F, 0x10), "5": (0x27, 0x45, 0x45, 0x45, 0x39),
    "6": (0x3C, 0x4A, 0x49, 0x49, 0x30), "7": (0x01, 0x71, 0x09, 0x05, 0x03),
    "8": (0x36, 0x49, 0x49, 0x49, 0x36), "9": (0x06, 0x49, 0x49, 0x29, 0x1E),
    "A": (0x7E, 0x11, 0x11, 0x11, 0x7E), "B": (0x7F, 0x49, 0x49, 0x49, 0x36),
    "C": (0x3E, 0x41, 0x41, 0x41, 0x22), "D": (0x7F, 0x41, 0x41, 0x22, 0x1C),
    "E": (0x7F, 0x49, 0x49, 0x49, 0x41), "F": (0x7F, 0x09, 0x09, 0x09, 0x01),
    "G": (0x3E, 0x41, 0x49, 0x49, 0x7A), "H": (0x7F, 0x08, 0x08, 0x08, 0x7F),
    "I": (0x00, 0x41, 0x7F, 0x41, 0x00), "J": (0x20, 0x40, 0x41, 0x3F, 0x01),
    "K": (0x7F, 0x08, 0x14, 0x22, 0x41), "L": (0x7F, 0x40, 0x40, 0x40, 0x40),
    "M": (0x7F, 0x02, 0x0C, 0x02, 0x7F), "N": (0x7F, 0x04, 0x08, 0x10, 0x7F),
    "O": (0x3E, 0x41, 0x41, 0x41, 0x3E), "P": (0x7F, 0x09, 0x09, 0x09, 0x06),
    "Q": (0x3E, 0x41, 0x51, 0x21, 0x5E), "R": (0x7F, 0x09, 0x19, 0x29, 0x46),
    "S": (0x46, 0x49, 0x49, 0x49, 0x31), "T": (0x01, 0x01, 0x7F, 0x01, 0x01),
    "U": (0x3F, 0x40, 0x40, 0x40, 0x3F), "V": (0x1F, 0x20, 0x40, 0x20, 0x1F),
    "W": (0x3F, 0x40, 0x38, 0x40, 0x3F), "X": (0x63, 0x14, 0x08, 0x14, 0x63),
    "Y": (0x07, 0x08, 0x70, 0x08, 0x07), "Z": (0x61, 0x51, 0x49, 0x45, 0x43),
    " ": (0, 0, 0, 0, 0), ".": (0x00, 0x60, 0x60, 0x00, 0x00), ":": (0x00, 0x36, 0x36, 0x00, 0x00),
    "-": (0x08, 0x08, 0x08, 0x08, 0x08), "_": (0x40, 0x40, 0x40, 0x40, 0x40),
    "=": (0x14, 0x14, 0x14, 0x14, 0x14), "/": (0x20, 0x10, 0x08, 0x04, 0x02),
    "(": (0x00, 0x1C, 0x22, 0x41, 0x00), ")": (0x00, 0x41, 0x22, 0x1C, 0x00),
    "+": (0x08, 0x08, 0x3E, 0x08, 0x08), ",": (0x00, 0x50, 0x30, 0x00, 0x00),
    "%": (0x23, 0x13, 0x08, 0x64, 0x62), "@": (0x32, 0x49, 0x79, 0x41, 0x3E),
    "#": (0x14, 0x7F, 0x14, 0x7F, 0x14), "?": (0x02, 0x01, 0x51, 0x09, 0x06),
}


# ------------------------------------------------------------------ raster primitives


class Canvas:
    def __init__(self, w: int, h: int, bg=WHITE):
        self.w, self.h = int(w), int(h)
        self.px = np.empty((self.h, self.w, 3), np.uint8)
        self.px[:] = bg

    def _box(self, lo, hi):
        x0 = max(int(np.floor(lo[0])), 0)
        y0 = max(int(np.floor(lo[1])), 0)
        x1 = min(int(np.ceil(hi[0])) + 1, self.w)
        y1 = min(int(np.ceil(hi[1])) + 1, self.h)
        if x0 >= x1 or y0 >= y1:
            return None
        ys, xs = np.mgrid[y0:y1, x0:x1]
        return x0, y0, x1, y1, xs + 0.5, ys + 0.5

    def _paint(self, b, mask, color, alpha=1.0):
        x0, y0, x1, y1 = b[:4]
        if alpha >= 1.0:
            self.px[y0:y1, x0:x1][mask] = color
            return
        region = self.px[y0:y1, x0:x1]
        blend = np.rint((1.0 - alpha) * region[mask].astype(float) + alpha * np.asarray(color, float))
        region[mask] = blend.astype(np.uint8)

    def capsule(self, a, b, r, color, alpha=1.0):
        """A 2D capsule (segment a-b of radius r, pixels)."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        r = max(float(r), 0.5)
        box = self._box(np.minimum(a, b) - r, np.maximum(a, b) + r)
        if box is None:
            return
        px, py = box[4], box[5]
        d = b - a
        dd = float(d @ d)
        t = np.zeros_like(px) if dd < 1e-12 else np.clip(((px - a[0]) * d[0] + (py - a[1]) * d[1]) / dd, 0, 1)
        qx, qy = a[0] + t * d[0] - px, a[1] + t * d[1] - py
        self._paint(box, qx * qx + qy * qy <= r * r, color, alpha)

    def line(self, a, b, width, color):
        self.capsule(a, b, 0.5 * width, color)

    def disc(self, c, r, color):
        self.capsule(c, c, r, color)

    def polygon(self, pts, color, alpha=1.0):
        """A filled convex polygon (its convex hull); ``alpha`` < 1 blends it over what is drawn."""
        hull = _hull(np.asarray(pts, float))
        if len(hull) < 3:
            if len(hull):
                self.line(hull[0], hull[-1], 1.0, color)
            return
        box = self._box(hull.min(axis=0), hull.max(axis=0))
        if box is None:
            return
        px, py = box[4], box[5]
        inside = np.ones(px.shape, bool)
        for k in range(len(hull)):
            p, q = hull[k], hull[(k + 1) % len(hull)]
            inside &= (q[0] - p[0]) * (py - p[1]) - (q[1] - p[1]) * (px - p[0]) >= -1e-9
        self._paint(box, inside, color, alpha)

    def text(self, x, y, s, color=INK, scale=2):
        cx = int(x)
        for ch in str(s).upper():
            cols = _FONT.get(ch, _FONT["?"])
            for i, col in enumerate(cols):
                for j in range(7):
                    if col >> j & 1:
                        x0, y0 = cx + i * scale, int(y) + j * scale
                        if 0 <= x0 < self.w - scale + 1 and 0 <= y0 < self.h - scale + 1:
                            self.px[y0:y0 + scale, x0:x0 + scale] = color
            cx += 6 * scale

    def png(self) -> bytes:
        raw = b"".join(b"\x00" + self.px[r].tobytes() for r in range(self.h))

        def chunk(tag, data):
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

        ihdr = struct.pack(">IIBBBBB", self.w, self.h, 8, 2, 0, 0, 0)
        return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 9))
                + chunk(b"IEND", b""))


def _hull(p: np.ndarray) -> np.ndarray:
    """Convex hull (Andrew's monotone chain), counter-clockwise in a y-down image."""
    pts = sorted({(round(float(x), 6), round(float(y), 6)) for x, y in p})
    if len(pts) <= 2:
        return np.array(pts, float)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for q in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    for q in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    return np.array(lower[:-1] + upper[:-1], float)


# ------------------------------------------------------------------ scene


def select_frames(motion: CompiledMotion, k: int = N_FRAMES) -> list[int]:
    """Frame 0, the frame each keypose is reached (the last frame of every transition), then
    greedily the frame farthest from those chosen (ties: the earliest) until k frames."""
    n = motion.n
    chosen = {0}
    for ph in motion.phases:
        if ph.name != "hold":
            chosen.add(int(ph.frames[1]))
    chosen = sorted(chosen)[:k]
    while len(chosen) < min(k, n):
        best, best_d = None, -1
        for f in range(n):
            if f in chosen:
                continue
            d = min(abs(f - c) for c in chosen)
            if d > best_d:
                best, best_d = f, d
        chosen.append(best)
        chosen.sort()
    return chosen


def _keypose_at(motion: CompiledMotion, f: int) -> str:
    for kp, frames in sorted(motion.keypose_frames().items()):
        if f in frames:
            return kp
    return ""


def _geom_color(name: str):
    if name.startswith("prop."):
        part = name.split(".", 2)[2] if name.count(".") >= 2 else ""
        if part.startswith("plate"):
            return PLATE
        if part in ("roller", "knees", "feet", "shell") or part.startswith(("platform", "shoulders")):
            return ROLLER
        if part.startswith(("beam", "stub", "brace", "tie")):
            return BEAM
        if part in ("pad", "seat", "back", "top"):
            return PAD
        if part.startswith("handle") or part.startswith("head"):
            return DUMBBELL
        return BAR
    seg = name.split(":", 1)[0]
    if seg.endswith(".L"):
        return LEFT
    if seg.endswith(".R"):
        return RIGHT
    return MID


def _shapes(model, d) -> list:
    """World shapes of one frame: (depth key point, kind, data, colour, name)."""
    mj = model.mj
    out = []
    for g in range(mj.ngeom):
        name = mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if name == "floor":
            continue
        t = int(mj.geom_type[g])
        c = d.geom_xpos[g].copy()
        R = d.geom_xmat[g].reshape(3, 3)
        s = mj.geom_size[g]
        col = _geom_color(name)
        if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
            h = float(s[1]) * R[:, 2]
            out.append((c, "capsule", (c - h, c + h, float(s[0])), col, name))
        elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
            out.append((c, "capsule", (c, c, float(s[0])), col, name))
        elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:
            ang = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
            ring = np.cos(ang)[:, None] * R[:, 0] + np.sin(ang)[:, None] * R[:, 1]
            pts = np.concatenate([c + s[1] * R[:, 2] + s[0] * ring, c - s[1] * R[:, 2] + s[0] * ring])
            out.append((c, "hull", pts, col, name))
        elif t == mujoco.mjtGeom.mjGEOM_BOX:
            corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
            pts = c + (corners * s[:3]) @ R.T
            out.append((c, "hull", pts, col, name))
            if name.startswith("prop.") and col == PAD and not name.endswith((".back", ".top")):
                # a stand under the pad, drawn for orientation only (not part of the model)
                top = c - s[2] * R[:, 2]
                foot = np.array([top[0], top[1], 0.0])
                out.append((c + 1e-3 * R[:, 1], "stand", (top, foot), STAND, name + ".stand"))
    return out


def _line_shapes(ctx: Context, f: int) -> list:
    """The cables, bands and rope strands of frame f, their anchors, and a guided bar's rail."""
    out = []
    for name, p in sorted(ctx.model.props.items()):
        if "pull" in p.data and p.name in {c.prop for c in ctx.motion.active_contacts(f)}:
            s = ctx.held_pull(name, f)
            col = CABLE if p.kind == "cable" else BAND
            for part, a, b in s["lines"]:
                out.append((0.5 * (a + b), "line", (a, b), col, f"prop.{name}.{part}"))
            out += [(q.anchor, "anchor", (q.anchor, q.anchor), col, f"prop.{name}.zanchor") for q in s["pulls"]]
        if "tethers" in p.data:
            for prop, side, a, b in supports_gate.strap_lines(ctx, f):
                if prop == name:
                    out += [(0.5 * (a + b), "line", (a, b), CABLE, f"prop.{name}.strap.{side}"), (b, "anchor", (b, b), CABLE, f"prop.{name}.zanchor")]
        for part, a, b in supports.stands(p.data):
            a, b = a + ctx.xpos[f, p.body], b + ctx.xpos[f, p.body]
            out.append((0.5 * (a + b) + np.array([0.0, 10.0, 0.0]), "line", (a, b), RAIL, f"prop.{name}.post.{part}"))
        if "rail" in p.data:
            out += [(0.5 * (a + b) + np.array([0.0, 10.0, 0.0]), "line", (a, b), RAIL, f"prop.{name}.rail")
                    for a, b in machines.rail_ends(p.data, ctx.xpos[:, p.body])]
        if "axle" in p.data:
            a, b = machines.axle_ends(p.data)
            out.append((0.5 * (a + b) + np.array([0.0, 10.0, 0.0]), "line", (a, b), RAIL, f"prop.{name}.axle"))
        if "guide" in p.data:
            a, b = guide_ends(p.data["guide"], ctx.H)
            out.append((a + np.array([0.0, 10.0, 0.0]), "line", (a, b), RAIL, f"prop.{name}.rail"))
    return out


def guide_ends(guide, stature: float) -> tuple:
    """(foot, top) of the drawn length of a guided bar's rail, on the midline: from the floor to a little
    above the subject's head."""
    p, n = guide
    up = np.array([0.0, -n[2], n[1]])
    return np.asarray(p, float), np.asarray(p, float) + 1.25 * stature / up[2] * up


def _skeleton(model, d) -> list:
    """Joint-centre segments: (parent body origin, body origin) for every body of the subject."""
    mj = model.mj
    bodies = set(model.segments.values())
    segs = []
    for b in sorted(bodies):
        p = int(mj.body_parentid[b])
        if p in bodies:
            segs.append((d.xpos[p].copy(), d.xpos[b].copy()))
    for side in ("L", "R"):
        s = model.sites.get(f"palm_center.{side}")
        hand = model.segments.get(f"hand.{side}")
        if s is not None and hand is not None:
            segs.append((d.xpos[hand].copy(), d.site_xpos[s].copy()))
    return segs


def render(motion: CompiledMotion, frames: list[int] | None = None, ctx: Context | None = None,
           views: tuple[str, ...] | list[str] | None = None, panel: int | None = None) -> bytes:
    """PNG bytes of the contact sheet.

    ``views`` picks the rows ("front", "side"; default both, in that order) and ``panel`` the side of a
    square panel in pixels (default PANEL_W x PANEL_H), so a caller can ask for a few frames at a size
    that keeps the image within a given width.
    """
    ctx = Context(motion) if ctx is None else ctx
    model = ctx.model
    frames = select_frames(motion) if frames is None else list(frames)
    bad = [f for f in frames if not 0 <= f < motion.n]
    if bad:
        raise ValueError(f"frames outside the motion (0..{motion.n - 1}): {bad}")
    if views is None:
        views_sel = VIEWS
    else:
        names = [str(v).lower() for v in views]
        unknown = [v for v in names if v not in {n.lower() for n, _, _ in VIEWS}]
        if unknown or not names or len(set(names)) != len(names):
            raise ValueError(f"views must be a non-empty list of distinct names from front, side; got {list(views)}")
        views_sel = tuple(v for n in names for v in VIEWS if v[0].lower() == n)
    if panel is None:
        pw, ph = PANEL_W, PANEL_H
    else:
        if not MIN_PANEL <= panel <= MAX_PANEL:
            raise ValueError(f"panel must be between {MIN_PANEL} and {MAX_PANEL} px")
        pw = ph = int(panel)
    d = mujoco.MjData(model.mj)
    scenes = []
    for f in frames:
        model.forward(ctx.qpos[f], motion.prop_pose(f), d=d)
        contacts = []
        for c in motion.active_contacts(f):
            sid = model.sites.get(c.site)
            if sid is not None:
                contacts.append(d.site_xpos[sid].copy())
        scenes.append((_shapes(model, d) + _line_shapes(ctx, f), _skeleton(model, d), contacts))
    traces = {k: np.asarray(p, float) for k, (p, _) in sorted(motion.prop_poses.items())
              if model.props.get(k) is not None and model.props[k].movable}

    # one scale for every panel, each view centred on its own extent
    extents = []
    for _, hz, _ in views_sel:
        lo, hi = [np.inf, 0.0], [-np.inf, -np.inf]
        for shapes, _, _ in scenes:
            for _, kind, data, _, _ in shapes:
                if kind == "capsule":
                    pts, r = np.array([data[0], data[1]]), data[2]
                elif kind in ("stand", "line", "anchor"):
                    pts, r = np.array(data), 0.0
                else:
                    pts, r = np.asarray(data), 0.0
                u, z = pts @ hz, pts[:, 2]
                lo = [min(lo[0], float(u.min()) - r), min(lo[1], float(z.min()) - r)]
                hi = [max(hi[0], float(u.max()) + r), max(hi[1], float(z.max()) + r)]
        extents.append((np.array(lo), np.array(hi)))
    span = np.max([hi - lo for lo, hi in extents], axis=0)
    scale = min((pw - 2 * MARGIN) / max(span[0], 1e-6), (ph - LABEL_H - 2 * MARGIN) / max(span[1], 1e-6))

    W = ROW_LABEL_W + pw * len(frames)
    Hh = HEADER_H + ph * len(views_sel)
    cv = Canvas(W, Hh)
    title = (f"{motion.slug} {motion.profile}  {motion.n} frames @ {motion.fps:g} fps  "
             f"key {motion.motion_key[:12]}")
    cv.text(8, 10, title, INK, 2)

    for r, (vname, hz, depth) in enumerate(views_sel):
        lo, hi = extents[r]
        top_y = HEADER_H + r * ph
        cv.text(8, top_y + ph // 2 - 7, vname, INK, 2)
        for col, f in enumerate(frames):
            x0 = ROW_LABEL_W + col * pw
            cu = 0.5 * (lo[0] + hi[0])
            z_floor_px = top_y + ph - LABEL_H - MARGIN    # world z = lo[1] sits here
            cv.line((x0, top_y), (x0, top_y + ph), 1, GRID)

            def P(p, x0=x0, cu=cu, z_floor_px=z_floor_px, lo=lo, hz=hz):
                p = np.asarray(p, float)
                return np.array([x0 + pw / 2 + (p @ hz - cu) * scale, z_floor_px - (p[2] - lo[1]) * scale])

            gy = P(np.zeros(3))[1]
            cv.line((x0 + 4, gy), (x0 + pw - 4, gy), 2, FLOOR)
            shapes, skel, contacts = scenes[col]
            for _, kind, data, colr, _ in sorted(shapes, key=lambda s: (-float(s[0] @ depth), s[4])):
                if kind == "capsule":
                    cv.capsule(P(data[0]), P(data[1]), data[2] * scale, colr)
                elif kind == "line":
                    cv.line(P(data[0]), P(data[1]), 2.5, colr)
                elif kind == "anchor":
                    cv.disc(P(data[0]), 6.0, colr)
                    cv.disc(P(data[0]), 3.0, WHITE)
                elif kind == "stand":
                    cv.line(P(data[0]), P(data[1]), max(3.0, 0.04 * scale), colr)
                else:
                    # plates see-through, so a plate in front of the chest hides neither the bar's
                    # contact nor the arms
                    cv.polygon([P(q) for q in data], colr, PLATE_ALPHA if colr == PLATE else 1.0)
            for a, b in skel:
                cv.line(P(a), P(b), 2, BONE)
                cv.disc(P(b), 2.0, BONE)
            for path in traces.values():
                pts = [P(q) for q in path]
                for a, b in zip(pts[:-1], pts[1:]):
                    cv.line(a, b, 1.5, TRACE)
                cv.disc(pts[f], 3.0, TRACE)
            for c in contacts:
                cv.disc(P(c), 3.5, CONTACT)
            kp = _keypose_at(motion, f)
            label = f"F{f} {f / motion.fps:.2f}S" + (f" {kp}" if kp else "")
            cv.text(x0 + 6, top_y + ph - LABEL_H + 4, label, INK, 2 if len(label) <= 18 else 1)
        cv.line((0, top_y), (W, top_y), 1, GRID)
    return cv.png()


def write(motion: CompiledMotion, out, frames: list[int] | None = None, views=None, panel: int | None = None) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(render(motion, frames, views=views, panel=panel))
    return out
