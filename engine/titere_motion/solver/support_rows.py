"""Solver rows of the supports of model.supports (a mixin of solve.Solver).

A roller is set by the first keypose it is used in: until then the legs go where the targets and the seed put
them, with no row for it; then ``set_rollers`` lays it against the two sites and fixes it, and from there its
contacts are rows like any other, with its round surface for the pad's plane.

  P0  the locked site where it was, no patch point into the roller, no other part of the body into it
  P2  the centre of mass inside the places the supports can hold the body still at (physics.supports.region), by the
      balance margin and buffer, on a keypose next to a contact that ends over the ones that stay too
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import nnls

from titere_motion.gates import collision as collision_gate
from titere_motion.gates import supports as supports_gate
from titere_motion.gates.common import th
from titere_motion.model import arm_supports, equipment, supports
from titere_motion.physics import contacts
from titere_motion.physics import supports as physics
from titere_motion.solver import geometry, settings

WAYS = 8                           # directions in which the solver looks for the edge of the region
GRID_M = 0.0025                    # on a keypose, whose every iteration asks for it, the region of the points rounded to this


class SupportRows:
    def init_supports(self) -> None:
        self.special = any(cfg["kind"] in supports.KINDS for cfg in self.p.props.values())
        self._region_memo = (None, {})
        self.centres: dict = {}                 # contact.on -> world centre of a round support, once it is set
        for c in self.p.contacts:
            s = self.shape(c)
            if s is not None and s["placed"]:
                self.centres[c.on] = self.p.static_poses[c.prop][0] + s["centre"]

    # ------------------------------------------------------------ round surfaces

    def shape(self, c):
        """The round shape a contact is on, or None."""
        if c.prop is None or c.prop not in self.model.props or c.on.count(".") < 2:
            return None
        return supports.shape_of(self.model.props[c.prop].data, c.on.split(".", 2)[2])

    def unset(self, c) -> bool:
        """A contact on a roller that no keypose has set yet."""
        return self.special and self.shape(c) is not None and c.on not in self.centres

    def rounded(self, c):
        """(shape, world centre) of the round support a contact is on, or None."""
        s = self.shape(c) if self.special else None
        return None if s is None else (s, self.centres.get(c.on, self.p.static_poses[c.prop][0]))

    def set_rollers(self, b) -> bool:
        """Lay every roller this pose uses for the first time against its limbs."""
        todo: dict = {}
        for c in self.active_supports():
            if self.unset(c):
                todo.setdefault(c.on, []).append(c)
        for on, cs in todo.items():
            pts, ways = [], []
            for c in cs:
                body, out = self.model.outward(c.site)
                pts.append(b.site_xpos[0, self.model.sites[c.site]])
                ways.append(b.xmat[0, body].reshape(3, 3) @ out)
            self.centres[on] = supports.set_against(self.shape(cs[0]), pts, ways)
        return bool(todo)

    def placed_config(self, name: str, cfg: dict) -> dict:
        """A prop's config with the places its rollers were set to (in the prop's frame)."""
        out = dict(cfg)
        for on, c in sorted(self.centres.items()):
            _, prop, part = on.split(".", 2)
            if prop == name and not self.model.props[name].data["shapes"][part]["placed"]:
                at = c - self.p.static_poses[name][0]
                out.update({f"{part}.y_m": round(float(at[1]), 6), f"{part}.z_m": round(float(at[2]), 6)})
        return out

    def roller_depths(self, P1, P2) -> list:
        """[(contact.on, (B, g) overlap, (g,) allowed)] of every body proxy with each roller that is set, as the capsule
        that holds it."""
        out = []
        for on, c in sorted(self.centres.items()):
            _, prop, part = on.split(".", 2)
            s = self.model.props[prop].data["shapes"][part]
            half = np.array([s["half_m"], 0.0, 0.0])
            d = s["radius_m"] + self.geom_r[None] - geometry.seg_dist_any((c - half)[None, None], (c + half)[None, None], P1, P2)
            mine = [x for x in self.active_supports() if x.prop == prop]
            allow = np.array([self._roller_room(prop, mine, seg) for _, seg in self.geoms])
            out.append((on, d, allow))
        return out

    def _roller_room(self, prop: str, mine: list, seg: str) -> float:
        got = collision_gate.contact_allowance(self.model, self.model.props[prop].kind, mine, seg)
        return th("collision", "prop_overlap_max_m") if got is None else got

    def _roller_rows(self, b, P1, P2, margin) -> list:
        out = []
        for i, (_, depth, allow) in enumerate(self.roller_depths(P1, P2)):
            near = self._pick(f"roller:{i}", lambda: (depth[0] > -0.08) & np.isfinite(allow))
            if near.any():
                out.append(self._le("P0", b, depth[:, near] - allow[near][None] + margin, "collision:roller"))
        return out

    # ------------------------------------------------------------ balance

    def support_set(self, at, act=None) -> list:
        """[physics.supports.Point] of the contacts ``act`` (default: the pose's own) at a pose; ``at(body, local)`` gives a
        world point. A contact the pose has not reached yet counts with its whole patch, a roller that is not set
        yet with the way its limb faces."""
        act = self.act if act is None else act
        mu, out = self.torque.mu, []
        lo, hi = self.torque.band
        for c in self.supports:
            if c.key not in act or arm_supports.rests(c, self.p.contacts):
                continue
            pts = np.stack([at(body, local) for body, local in self.model.patch(c.site)])
            bodies = [body for body, _ in self.model.patch(c.site)]
            on = self.rounded(c)
            if self.unset(c):
                body, way = self.model.outward(c.site)
                n = -(at(body, way) - at(body, np.zeros(3))) * np.array([0.0, 1.0, 1.0])
                normal, touch = n / np.linalg.norm(n), np.ones(len(pts), bool)
            else:
                h = self.support_heights(c, pts)
                sid = self.model.sites[c.site]
                site = at(int(self.model.mj.site_bodyid[sid]), self.model.mj.site_pos[sid])
                normal = self.torque.patches[c.key][1] if on is None else supports.normal(*on, site)
                touch = (h >= lo) & (h <= hi)
                touch = touch if touch.any() else np.ones(len(pts), bool)
            down = on is not None and on[0]["holds"]
            cost = contacts.REST_COST if on is not None else contacts.support_cost(c)
            out += [physics.Point(body, p, normal, cost, mu, supports_gate.hold_name(_On(c)) if down else "")
                    for body, p, t in zip(bodies, pts, touch) if t]
        for c in self.holds:
            if c.key in act:
                data, sid = self.model.props[c.prop].data, self.model.sites[c.site]
                body = int(self.model.mj.site_bodyid[sid])
                out += [physics.Point(body, w, n, 1.0, mu) for w, n in equipment.grip_contacts(
                    at(body, self.model.mj.site_pos[sid]), self.hold_line(c)[1], data["radius_m"], data["grip_half_m"])]
        return out

    def region(self, b, act=None, grid: float = 1e-4) -> np.ndarray:
        """Corners (counter-clockwise) of the places the centre of mass may stand over, held still by the contacts ``act``,
        at the first pose of a batch; empty when there are none. ``grid`` (m): the points are rounded to it, so poses that
        hardly differ share one."""
        pts = self.support_set(lambda body, local: b.points(body, local)[0], act)
        pts = [p._replace(at=np.round(p.at / grid) * grid, normal=np.round(p.normal, 2 if grid == GRID_M else 5)) for p in pts]
        W = self.held_mass() * equipment.G
        guide, rails = self.guide(), []
        if guide is not None:
            rails = [(self.grip_frame(b)[0][0], guide[1], equipment.threshold("guide_reaction_max_fraction") * W)]
        poly = physics.region(pts, W, supports_gate.force_cap(self.model), [(p[0], f[0]) for p, f in self.outside_forces(b)],
                              rails, WAYS)
        return geometry.hull(poly) if len(poly) else poly

    def _frame_region(self, b, act) -> tuple:
        """(region, where the contacts that move stood for it, the share of the weight on each) of a pose being solved.
        On a transition frame it is the one of the frame's first iteration, which starts where the frame before it
        suggests: looked for again at each, an edge that moves by a millimetre from one iteration to the next, shook
        the body."""
        if self._mode_kp is not None:
            return self.region(b, act, GRID_M), *self._carried_by(b, act)
        if self._region_memo[0] is not self._mode_prior:
            self._region_memo = (self._mode_prior, {})
        kept = self._region_memo[1]
        if act not in kept:
            kept[act] = self.region(b, act), *self._carried_by(b, act)
        return kept[act]

    def _region_rows(self, b) -> list:
        out = []
        com = self.system_com(b)[:, :2]
        full = th("balance", "com_margin_m") + settings.BALANCE_BUFFER_M
        for act in [self.act, *self.next_supports]:
            poly, stood, share = self._pick(f"region:{sorted(act)}", lambda act=act: self._frame_region(b, act))
            if len(poly) < 3:
                continue
            e = np.roll(poly, -1, axis=0) - poly
            n = np.stack([-e[:, 1], e[:, 0]], axis=1) / np.linalg.norm(e, axis=1, keepdims=True)
            margin = min(full, max(0.5 * self._width(poly) - settings.NARROW_ROOM_M, th("balance", "com_margin_m") + 0.002))
            at = com - np.einsum("i,bij->bj", share, self._loose(b, act) - stood)
            out.append(self._le("P2", b, margin - np.sum((at[:, None] - poly[None]) * n[None], axis=2), "balance:com_over_support"))
        if self._mode_com is not None:
            out.append(self._eq("objective", b, com - self._mode_com[None, :2], "balance:com_path", settings.COM_PATH_WEIGHT))
        return out + self._midfoot_rows(b, com)

    def _ends(self, act) -> list:
        """[(contact, moves)] of the contacts ``act``: the ones not placed yet move."""
        return [(c, c.anchor not in self.anchors and c.lock != "none") for c in self.supports if c.key in act] \
            + [(c, False) for c in self.holds if c.key in act]

    def _loose(self, b, act) -> np.ndarray:
        """(B, n, 2) places over the floor of the contacts that move."""
        xs = [b.site_xpos[:, self.model.sites[c.site], :2] for c, moves in self._ends(act) if moves]
        return np.stack(xs, axis=1) if xs else np.zeros((b.size, 0, 2))

    def _carried_by(self, b, act) -> tuple:
        """(places, shares) of the contacts that move at the first pose of a batch. The region goes with them as far
        as they carry the weight: taken as fixed, the feet of a body leaning past them followed it across the floor."""
        ends = self._ends(act)
        at = np.stack([b.site_xpos[0, self.model.sites[c.site], :2] for c, _ in ends]) if ends else np.zeros((0, 2))
        if not ends:
            return at, np.zeros(0)
        com = self.system_com(b)[0, :2]
        A = np.vstack([at.T - com[:, None], np.ones(len(at)), 0.03 * np.eye(len(at))])
        w = nnls(A, np.concatenate([np.zeros(2), [1.0], np.zeros(len(at))]))[0]
        loose = np.array([moves for _, moves in ends])
        return at[loose], (w / max(w.sum(), 1e-9))[loose]

    @staticmethod
    def _width(poly) -> float:
        """Least width of a convex polygon (m)."""
        e = np.roll(poly, -1, axis=0) - poly
        n = np.stack([-e[:, 1], e[:, 0]], axis=1) / np.linalg.norm(e, axis=1, keepdims=True)
        d = (poly @ n.T)
        return float((d.max(axis=0) - d.min(axis=0)).min())

    def held_still(self, b) -> float:
        """How far (m) inside the region the centre of mass is, as the balance gate judges it."""
        from titere_motion.gates.balance import signed_distance
        poly = self.region(b)
        return signed_distance(self.system_com(b)[0, :2], poly) if len(poly) else -1.0

    # ------------------------------------------------------------ audit

    def audit_supports(self, i: int, add, P1, P2) -> None:
        for on, depth, allow in self.roller_depths(P1, P2):
            for k in np.flatnonzero(depth[0] - allow > 0):
                add(f"collision:{on}|{self.geoms[k][1]}", "P0", "m", i, float(depth[0, k] - allow[k]))


class _On:
    """The two names of a solver contact supports_gate.hold_name reads."""

    def __init__(self, c):
        self.on, self.site = c.on, c.site
