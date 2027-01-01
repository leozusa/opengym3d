"""Solver rows of arms that rest on something (a mixin of solve.Solver; model.arm_supports).

On an arm pad or a bench a resting site is a support contact like any other (solve._contact_rows). On the lifter's
own body:

  P0  placed, the nearest point of the site lies on the surface of the segment's proxies, the others not inside
      it nor farther off than the table lets them, between the segment's joints and, for a forearm or a hand, on its upper
      side, for an upper arm on its inner face; locked, every point ('full') or the site ('position') keeps its place on that
      segment, wherever the segment goes
  P0  held props stay out of the pads (_pad_prop_rows): dumbbells curled at the end of a pad meet it first
  P4  the whole of a forearm drawn to the thigh it lies along, not only its nearest point
  P4  the spine's side bends and turns that no target names kept small
  P4  upper arms being laid down for a curl of one bar in both hands: the elbows' hinges across the body, so that
      the forearms swing in parallel planes and the hands keep their width all the way

An arm pad pushes the body up in front of its feet: the balance rows count what it carries of the arms
(physics.arm_rest) as an outside force on the body and leave its points out of the support polygon.
"""

from __future__ import annotations

import numpy as np

from titere_motion import skeleton
from titere_motion.gates.common import th
from titere_motion.model import arm_supports
from titere_motion.model import pads as pads_mod
from titere_motion.solver import geometry, settings

HINGE_SCALE = 5.0            # the elbow hinges' row against the others of its level: a quarter turned, the bar stops half way
ALONG_SCALE = 2.0            # a forearm's ends drawn to the thigh they lie along, against the others of that level
TWIST_DEG = 6.0              # side bend or turn of each part of the spine that a spec does not name, with an arm on the thigh
TWIST_SCALE = 3.0            # and its row against the others of its level
CLEARANCE_M = 0.002          # a placed point this far off the surface, inside the contact band


def _pad_edges(pad: dict, o, R) -> np.ndarray:
    """(n, 3) world points along the four edges of a pad's surface, a centimetre or so apart."""
    w, ln = 0.5 * pad["width_m"], 0.5 * pad["length_m"]
    s = np.linspace(-1.0, 1.0, 49)
    one = np.ones_like(s)
    loc = np.concatenate([np.stack(p, axis=1) for p in ((w * s, ln * one), (w * s, -ln * one), (w * one, ln * s), (-w * one, ln * s))])
    return o + loc @ np.asarray(R)[:, :2].T


class ArmRestRows:
    def active_rests(self) -> list:
        return [c for c in self.rests if c.key in self.act]

    def rest_points(self, b, c):
        """((B, k, 3) world points, (B, k) distance to the surface, (B, k, 3) normals, (B, k, 3) places on the
        segment they rest on)."""
        seg = arm_supports.surface_segment(c.on)
        body = self.model.segments[seg]
        pts = np.stack([b.points(bd, lc) for bd, lc in arm_supports.body_points(self.model, c.site)[0]], axis=1)
        dist, nrm = arm_supports.surface_distance(pts, b.geom_xpos, b.geom_xmat, arm_supports.capsules(self.model, seg))
        return pts, dist, nrm, np.einsum("bij,bki->bkj", b.xmat[:, body].reshape(-1, 3, 3), pts - b.xpos[:, body][:, None])

    def _rest_anchor(self, b, c):
        """(B, k, 3) what a lock keeps in place on the segment: every point, or the site."""
        if c.lock == "full":
            return self.rest_points(b, c)[3]
        body = self.model.segments[arm_supports.surface_segment(c.on)]
        rel = b.site_xpos[:, self.model.sites[c.site]] - b.xpos[:, body]
        return np.einsum("bij,bi->bj", b.xmat[:, body].reshape(-1, 3, 3), rel)[:, None]

    def _rest_rows(self, b) -> list:
        out = self._elbow_rows(b) + self._twist_rows(b)
        for c in self.active_rests():
            key = f"contact:{c.site}@{c.on}"
            _, dist, nrm, loc = self.rest_points(b, c)
            if c.lock != "none" and not self.is_placing(c):
                out.append(self._eq("P0", b, (self._rest_anchor(b, c) - self.anchors[c.site][None]).reshape(b.size, -1), key))
                continue
            within = arm_supports.body_points(self.model, c.site)[1]
            k = self._pick(f"rest:{c.key}", lambda: [int(np.argmin(dist[0]))])
            out.append(self._eq("P0", b, dist[:, k] - CLEARANCE_M, key))
            out.append(self._le("P0", b, -dist, key + ":above"))
            if within is not None:
                out.append(self._le("P0", b, dist - within + CLEARANCE_M, key + ":along"))
                out.append(self._eq("P4", b, ALONG_SCALE * (dist - CLEARANCE_M), "style:rest_along"))
            long = arm_supports.surface_length(self.model, c.on)
            out.append(self._le("P0", b, np.concatenate([loc[:, k, 2], -loc[:, k, 2] - long], axis=1), key + ":on_pad"))
            up = arm_supports.upright_min(c.site)
            if up is not None:
                out.append(self._le("P0", b, 0.1 * (up + 0.02 - nrm[:, k if within is None else slice(None), 2]), key + ":upper_side"))
            inner = arm_supports.inward_min(c.site)
            if inner is not None:
                into = arm_supports.inward(self.model, b.xpos, arm_supports.surface_segment(c.on))
                out.append(self._le("P0", b, 0.1 * (inner + 0.02 - np.einsum("bkj,bj->bk", nrm[:, k], into)), key + ":inner_side"))
        return out

    def pad_rests(self) -> list:
        """Active supports that are pads under a resting arm."""
        return [c for c in self.active_supports() if arm_supports.rests(c, self.p.contacts)]

    def pad_forces(self, b) -> list:
        """[(point (1, 3), force (1, 3))] of the pads under the arms at the pose, held still."""
        if not self.pad_rests():
            return []
        key = (b.qpos[0].tobytes(), self.act)
        if getattr(self, "_pad_key", None) != key:
            self.torque.pad_forces = []
            self.torque.active(b.qpos[0])
            self._pad_key, self._pad_forces = key, [(p[None], f[None]) for p, f in self.torque.pad_forces]
        return self._pad_forces

    def _elbow_rows(self, b) -> list:
        arms = [c for c in self.active_rests() + self.pad_rests() if c.site.startswith("upper_arm") and self.is_placing(c)]
        if not self.bar or len(arms) < 2:
            return []
        hinge = [b.xmat[:, self.model.segments[f"ulna.{c.site[-1]}"]].reshape(-1, 3, 3)[:, 1:, 0] for c in arms]
        return [self._eq("P4", b, HINGE_SCALE * settings.ANGLE_SCALE_M_PER_RAD * np.concatenate(hinge, axis=1), "style:elbow_hinge")]

    def _twist_rows(self, b) -> list:
        """The spine's side bends and turns no target names, within TWIST_DEG while an arm is being laid on the
        lifter's own thigh: a trunk too upright to reach it folded to that side instead, with every gate green."""
        if self.p.symmetric or not any(self.is_placing(c) for c in self.active_rests()):
            return []
        named = {n for targets in self.p.keyposes.values() for n in targets}
        v = np.stack([b.joints[n] for n in skeleton.SPINE_TURNS[:4] if n not in named] or [np.zeros(b.size)], axis=1)
        return [self._le("P4", b, TWIST_SCALE * settings.ANGLE_SCALE_M_PER_RAD * np.radians(
            np.concatenate([v - TWIST_DEG, -v - TWIST_DEG], axis=1)), "style:rest_twist")]

    def pad_prop_depths(self, parts) -> list:
        """[(held part's name, pad's prop, (B,) overlap)] of the held solids with the pads of the static props."""
        out = []
        for name, u, v, r, kind, _, shape in parts:
            if kind == "line":
                continue
            solid = shape == "cylinder"
            if solid:
                pts, r0 = geometry.cylinder_surface(u, v, r), 0.0
            else:
                pts, r0 = u[:, None] + (v - u)[:, None] * np.linspace(0.0, 1.0, 17)[None, :, None], r
            for pn, _, pad, o, R in self.pad_boxes:
                depth = r0 - pads_mod.box_sdf(pts, o, R, pad).min(axis=1)
                if solid:                   # and the pad's edges, which pass between the points of the solid
                    edge = np.repeat(_pad_edges(pad, o, R)[None], len(u), axis=0)
                    depth = np.maximum(depth, -geometry.cylinder_sdf(edge, u, v, r).min(axis=1))
                out.append((name, pn, depth))
        return out

    def _pad_prop_rows(self, b, parts) -> list:
        if not (self.rests or self.pad_rests()):
            return []                       # nobody's arms rest: the solver leaves props and pads to the gate, as before
        depth = self.pad_prop_depths(parts)
        near = self._pick("pad_prop", lambda: [k for k, x in enumerate(depth) if x[2][0] > -0.1])
        if not near:
            return []
        return [self._le("P0", b, np.stack([depth[k][2] for k in near], axis=1) + 2.0 * settings.PENETRATION_MARGIN_M, "collision:prop_pair")]

    def rest_bearing(self, d) -> list:
        """physics.arm_rest points of the rests at the pose in ``d`` (gates.arm_rest.bearing)."""
        lo, hi = self.torque.band
        out = []
        for c in self.active_rests():
            seg = arm_supports.surface_segment(c.on)
            pts = arm_supports.body_points(self.model, c.site)[0]
            w = np.array([self.model.world(d, bd, lc) for bd, lc in pts])
            dist, nrm = arm_supports.surface_distance(w, d.geom_xpos, d.geom_xmat, arm_supports.capsules(self.model, seg))
            out += [(c.site, bd, w[k], nrm[k], self.model.segments[seg]) for k, (bd, _) in enumerate(pts) if lo <= dist[k] <= hi]
        return out

    def fix_rest_anchors(self, b, kp) -> bool:
        new = [c for c in self.active_rests() if c.lock != "none" and c.site not in self.anchors]
        for c in new:
            self.anchors[c.site] = self._rest_anchor(b, c)[0].copy()
            self.anchored_at[c.site] = kp
        return bool(new)

    def audit_rests(self, b, i: int, add) -> None:
        lo, hi, slip = (th("contact", k) for k in ("support_height_min_m", "support_height_max_m", "slip_max_m"))
        for name, pn, depth in self.pad_prop_depths(self.held_parts(b)) if self.rests or self.pad_rests() else ():
            if depth[0] > th("collision", "prop_pair_overlap_max_m"):
                add(f"collision:{name}|prop.{pn}", "P0", "m", i, float(depth[0]))
        for c in self.active_rests():
            key = f"contact:{c.site}@{c.on}"
            _, dist, nrm, loc = self.rest_points(b, c)
            h = dist[0]
            k = [int(np.argmin(h))]
            within = arm_supports.body_points(self.model, c.site)[1]
            far = h.min() if within is None else max(float(h.min()), float(h.max()) - within + hi)
            over = float(np.maximum(loc[0, k, 2], -loc[0, k, 2] - arm_supports.surface_length(self.model, c.on)).max())
            if over > th("contact", "support_pad_edge_tolerance_m"):
                add(key + ":on_pad", "P0", "m", i, over - th("contact", "support_pad_edge_tolerance_m"))
            up = arm_supports.upright_min(c.site)
            least = float(nrm[0, k if within is None else slice(None), 2].min())
            if up is not None and least < up - 0.01:
                add(key + ":upper_side", "P0", "deg", i, float(np.degrees(np.arccos(least) - np.arccos(up))))
            inner = arm_supports.inward_min(c.site)
            if inner is not None:
                got = float((nrm[0, k] @ arm_supports.inward(self.model, b.xpos[0], arm_supports.surface_segment(c.on))).min())
                if got < inner - 0.01:
                    add(key + ":inner_side", "P0", "deg", i, float(np.degrees(np.arccos(got) - np.arccos(inner))))
            off = max(lo - float(h.min()), float(far) - hi)
            if off > 0:
                add(key, "P0", "m", i, off)
            if c.lock != "none":
                dev = float(np.linalg.norm(self._rest_anchor(b, c)[0] - self.anchors[c.site], axis=1).max())
                if dev > slip:
                    add(key, "P0", "m", i, dev - slip)
