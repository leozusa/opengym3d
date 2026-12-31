"""Solver rows of arms that rest on something (a mixin of solve.Solver; model.arm_supports).

On an arm pad or a bench a resting site is a support contact like any other (solve._contact_rows). On the lifter's
own body:

  P0  placed, the nearest point of the site lies on the surface of the segment's proxies, the others not inside
      it nor farther off than the table lets them, between the segment's joints and, for a forearm or a hand, on its upper
      side; locked, every point ('full') or the site ('position') keeps its place on that
      segment, wherever the segment goes
"""

from __future__ import annotations

import numpy as np

from titere_motion.gates.common import th
from titere_motion.model import arm_supports

CLEARANCE_M = 0.002          # a placed point this far off the surface, inside the contact band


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
        out = []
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
                out.append(self._le("P0", b, dist - within, key + ":along"))
            long = arm_supports.surface_length(self.model, c.on)
            out.append(self._le("P0", b, np.concatenate([loc[:, k, 2], -loc[:, k, 2] - long], axis=1), key + ":on_pad"))
            up = arm_supports.upright_min(c.site)
            if up is not None:
                out.append(self._le("P0", b, 0.1 * (up + 0.02 - nrm[:, k, 2]), key + ":upper_side"))
        return out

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
        for c in self.active_rests():
            key = f"contact:{c.site}@{c.on}"
            _, dist, nrm, loc = self.rest_points(b, c)
            h = dist[0]
            k = [int(np.argmin(h))]
            within = arm_supports.body_points(self.model, c.site)[1]
            far = h.min() if within is None else max(float(h.min()), float(h.max()) - within)
            over = float(np.maximum(loc[0, k, 2], -loc[0, k, 2] - arm_supports.surface_length(self.model, c.on)).max())
            if over > th("contact", "support_pad_edge_tolerance_m"):
                add(key + ":on_pad", "P0", "m", i, over - th("contact", "support_pad_edge_tolerance_m"))
            up = arm_supports.upright_min(c.site)
            if up is not None and nrm[0, k, 2].min() < up - 0.01:
                add(key + ":upper_side", "P0", "deg", i, float(np.degrees(np.arccos(nrm[0, k, 2].min()) - np.arccos(up))))
            off = max(lo - float(h.min()), float(far) - hi)
            if off > 0:
                add(key, "P0", "m", i, off)
            if c.lock != "none":
                dev = float(np.linalg.norm(self._rest_anchor(b, c)[0] - self.anchors[c.site], axis=1).max())
                if dev > slip:
                    add(key, "P0", "m", i, dev - slip)
