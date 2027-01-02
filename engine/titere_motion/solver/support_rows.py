"""Solver rows of the supports of model.supports (a mixin of solve.Solver).

A roller is set by the first keypose it is used in: until then the legs go where the targets and the seed put
them, with no row for it; then ``set_rollers`` lays it against the two sites and fixes it, and from there its
contacts are rows like any other, with its round surface for the pad's plane.

  P0  the locked site where it was, no patch point into the roller, no other part of the body into it
  P0  the end of a strap at its length from where it is tied, a hand's grip across it, the strap off the body; without
      a length in the spec the first keypose leaves the hand free and sets it
  P2  the centre of mass inside the places the supports can hold the body still at (physics.supports.region), by the
      balance margin and buffer, on a keypose next to a contact that ends over the ones that stay too
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import nnls

from titere_motion.gates import collision as collision_gate
from titere_motion.gates import supports as supports_gate
from titere_motion.gates.common import th
from titere_motion.model import arm_supports, equipment, machines, plate, supports
from titere_motion.motion import compose
from titere_motion.physics import contacts
from titere_motion.physics import supports as physics
from titere_motion.solver import geometry, settings

WAYS = 8                           # directions in which the solver looks for the edge of the region
ACROSS_ROOM_DEG = 5.0              # a strap's handle this far inside what the gate lets it turn in the palm
ANG = settings.ANGLE_SCALE_M_PER_RAD
BALL_SIDE = 0.2                    # a contact on a ball is at least this much of its radius over its middle
GRID_M = 0.0025                    # on a keypose, whose every iteration asks for it, the region of the points rounded to this


# CLOSER (Problem.closer): a second way to solve a motion on these supports, for one the first leaves red
# (compile.compile_resolved). The region the centre of mass may stand over is exact on the sides near it, where WAYS directions
# lose a corner and with it up to 3 cm of room; and the point a limb touches a ball or a roller with changes only to one that has come down
# to it, where the lowest of the next guess hops 0.6 mm from one frame to the next and back. Both are right always. They wait
# for a red motion because a green one would move with them, by up to 6 cm in three of the public examples, under
# the same motion key: to be the only way from the next version that changes existing motions.
#
# The same way holds back from a spec with none of NEWER what was brought with them and would act on it too (takes_newer): the
# arm one keypose gives a flexion alone, the hands that do not turn on a load both hold, a hanging body stopped short of
# its keypose. Such a spec is solved as it always was, and with them only if it comes out red.
NEWER = (*supports.KINDS, *machines.KINDS, plate.KIND)
TOUCH_M = 2.0e-4                   # two points this near in height touch both


class SupportRows:
    def init_supports(self) -> None:
        self.special = supports.used(self.model, self.p.contacts, self.stands)
        self.tethers = [c for c in self.p.contacts if c.prop is not None and "tethers" in self.model.props[c.prop].data]
        self.lengths: dict = {}                 # contact site -> length (m) of the strap it holds, once it is set
        for c in self.tethers:
            if self.model.props[c.prop].data["lengths"][c.site[-1]] is not None:
                self.lengths[c.site] = self.model.props[c.prop].data["lengths"][c.site[-1]]
        self.newer = any(p.kind in NEWER for p in self.model.props.values())
        self._region_memo = (None, {})
        self._touch_memo = (None, {})
        self.closer_differs = False             # whether the closer way would have gone another way anywhere
        self.centres: dict = {}                 # contact.on -> world centre of a round support, once it is set
        for c in self.p.contacts:
            s = self.shape(c)
            if s is not None and s["placed"]:
                self.centres[c.on] = self.p.static_poses[c.prop][0] + s["centre"]

    def takes_newer(self) -> bool:
        """Asked where a step that came with NEWER would act: whether it does on this spec, this time."""
        self.closer_differs |= not self.newer
        return self.newer or self.p.closer

    def stands(self, prop: str) -> np.ndarray:
        """The turn (3, 3) of a prop in the world."""
        return compose.quat2mat(self.p.static_poses[prop][1]) if prop in self.p.static_poses else np.eye(3)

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

    def _touching(self, c, patch, heights) -> int:
        """Which point of a contact that only touches is the one on its surface: the lowest, and on a round one, solved
        closer, the lowest of those that touched on the frame before."""
        low = int(np.argmin(heights))
        if self._mode_prev is None or self.rounded(c) is None:
            return low
        if self._touch_memo[0] is not self._mode_prev:
            self._touch_memo = (self._mode_prev, {})
        kept = self._touch_memo[1]
        if c.key not in kept:
            b = self.kin.batch(self._mode_prev, perturb=False)
            pts = np.stack([b.points(body, local)[0] for body, local in patch] + [b.site_xpos[0, self.model.sites[c.site]]])
            h = self.support_heights(c, pts)
            kept[c.key] = np.flatnonzero(h <= h.min() + TOUCH_M) if h.min() < th("contact", "support_height_max_m") else None
        on = kept[c.key]
        if on is None:
            return low                       # not on it yet
        stays = int(on[np.argmin(heights[on])])
        self.closer_differs |= stays != low
        return stays if self.p.closer else low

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
        loose = [c for c in self.active_tethers() if c.site not in self.lengths]
        ways = [float(np.linalg.norm(b.site_xpos[0, self.model.sites[c.site]] - self.tied(c))) for c in loose]
        for c, w in zip(loose, ways):
            self.lengths[c.site] = float(np.mean(ways)) if self.p.symmetric else w
        return bool(todo) or bool(loose)

    def _even_rows(self, b) -> list:
        """P0: a roller that no keypose has set yet will lie straight across both legs, so they wait for it side by side. Left
        1 cm uneven by a spec that is not the same on both sides, one shin ended inside it and the other off it, and the
        body swung round to make them fit."""
        if self.p.symmetric:
            return []                        # the symmetry rows have them so
        todo: dict = {}
        for c in self.active_supports():
            if self.unset(c):
                todo.setdefault(c.on, []).append(b.site_xpos[:, self.model.sites[c.site]])
        return [self._eq("P0", b, (v[0] - v[1])[:, 1:], "contact:" + on.split(".")[-1] + f"@{on}:even") for on, v in sorted(todo.items()) if len(v) == 2]

    def _middle_rows(self, b) -> list:
        """P4: with the legs under a roller, a trunk that slides on what it lies on stays on the middle of it. The
        symmetry rows hold it there when both sides move alike; a motion that turns had nothing to, and lay 7 cm off
        its bench and was pulled 2 cm farther in one frame when the upper back came off it."""
        if not self.special or self.p.symmetric:
            return []
        props = {c.prop for c in self.active_supports() if (s := self.shape(c)) is not None and s["kind"] == "cylinder"}
        if not props:
            return []
        mid = float(np.mean([self.p.static_poses[n][0][0] for n in props]))
        xs = [b.site_xpos[:, self.model.sites[c.site], 0] - mid for c in self.active_supports()
              if c.lock == "none" and c.site[-2:] not in (".L", ".R")]
        return [self._eq("P4", b, np.stack(xs, axis=1), "style:middle")] if xs else []

    def _ball_side(self, b, c, site, key) -> list:
        """P0: what lies on a ball is on its upper half: the underside is as near to it."""
        on = self.rounded(c)
        if on is None or on[0]["kind"] != "sphere":
            return []
        return [self._le("P0", b, (on[1][2] + BALL_SIDE * on[0]["radius_m"] - site[:, 2])[:, None], key + ":above")]

    # ------------------------------------------------------------ straps

    def active_tethers(self) -> list:
        return [c for c in self.tethers if c.key in self.act]

    def tied(self, c) -> np.ndarray:
        """Where the strap a contact holds is tied (world)."""
        return self.p.static_poses[c.prop][0] + self.model.props[c.prop].data["tethers"][c.site[-1]]

    def _tether_rows(self, b) -> list:
        """P0: the strap taut at its length, a hand's grip across it."""
        out = []
        for c in self.active_tethers():
            v = self.tied(c) - b.site_xpos[:, self.model.sites[c.site]]
            n = np.linalg.norm(v, axis=1)
            key = f"contact:{c.site}@{c.on}"
            if c.site in self.lengths:
                out.append(self._eq("P0", b, (n - self.lengths[c.site])[:, None], key))
            if c.site.startswith("palm_center."):
                g = b.site_xmat[:, self.model.sites[c.site.replace("palm_center", "grip_axis")]][:, [2, 5, 8]]
                most = np.sin(np.radians(supports.threshold("strap_across_max_deg") - ACROSS_ROOM_DEG))
                s = np.sum(g * v, axis=1) / n
                out.append(self._le("P0", b, ANG * np.stack([s - most, -s - most], axis=1), key + ":across"))
        return out

    def strap_depths(self, b, P1, P2) -> list:
        """[(contact, (B, g) overlap)] of every body proxy but the limb that holds it with each strap."""
        out = []
        for c in self.active_tethers():
            own = self.model.site_segment(c.site)
            r = self.model.props[c.prop].data["line_radius_m"]
            d = r + self.geom_r[None] - geometry.seg_dist_any(b.site_xpos[:, self.model.sites[c.site]][:, None],
                                                              np.broadcast_to(self.tied(c), (b.size, 1, 3)), P1, P2)
            out.append((c, np.where([supports_gate.strap_exempt(s, own) for _, s in self.geoms], -1.0, d)))
        return out

    def placed_config(self, name: str, cfg: dict) -> dict:
        """A prop's config with the places its rollers were set to (in the prop's frame)."""
        out = dict(cfg)
        for on, c in sorted(self.centres.items()):
            _, prop, part = on.split(".", 2)
            if prop == name and not self.model.props[name].data["shapes"][part]["placed"]:
                at = c - self.p.static_poses[name][0]
                out.update({f"{part}.y_m": round(float(at[1]), 6), f"{part}.z_m": round(float(at[2]), 6)})
        out.update({f"{c.site[-1]}.length_m": round(self.lengths[c.site], 6) for c in self.tethers
                    if c.prop == name and c.site in self.lengths and "length_m" not in cfg})
        return out

    def roller_depths(self, P1, P2) -> list:
        """[(contact.on, (B, g) overlap, (g,) allowed)] of every body proxy with each roller that is set, as the capsule
        that holds it."""
        out = []
        for on, c in sorted({**self.ball_centres(), **self.centres}.items()):
            _, prop, part = on.split(".", 2)
            s = self.model.props[prop].data["shapes"][part]
            half = np.array([s["half_m"], 0.0, 0.0])
            d = s.get("solid_m", s["radius_m"]) + self.geom_r[None] - geometry.seg_dist_any((c - half)[None, None], (c + half)[None, None], P1, P2)
            mine = [x for x in self.active_supports() if x.prop == prop]
            allow = np.array([self._roller_room(prop, mine, seg) for _, seg in self.geoms])
            out.append((on, d, allow))
        return out

    def ball_centres(self) -> dict:
        """contact.on -> world centre of every ball, used on this pose or not."""
        return {f"prop.{n}.shell": self.p.static_poses[n][0] for n, cfg in self.p.props.items() if cfg["kind"] == "ball"}

    def balls(self, act=None) -> dict:
        """name -> physics.supports.Ball of the balls the contacts ``act`` are on."""
        act = self.act if act is None else act
        used = {c.prop for c in self.supports if c.key in act}
        return {n: supports_gate.ball_of(self.model.props[n].data, self.p.static_poses[n][0]) for n, cfg in sorted(self.p.props.items())
                if cfg["kind"] == "ball" and n in used}

    def _roller_room(self, prop: str, mine: list, seg: str) -> float:
        got = collision_gate.contact_allowance(self.model, self.model.props[prop].kind, mine, seg)
        return th("collision", "prop_overlap_max_m") if got is None else got

    def _roller_rows(self, b, P1, P2, margin) -> list:
        out = []
        for i, (_, depth, allow) in enumerate(self.roller_depths(P1, P2)):
            near = self._pick(f"roller:{i}", lambda: (depth[0] > -0.08) & np.isfinite(allow))
            if near.any():
                out.append(self._le("P0", b, depth[:, near] - allow[near][None] + margin, "collision:roller"))
        lim = th("collision", "prop_overlap_max_m") - margin
        for i, (_, depth) in enumerate(self.strap_depths(b, P1, P2)):
            near = self._pick(f"strap:{i}", lambda depth=depth: depth[0] > -0.1)
            if near.any():
                out.append(self._le("P0", b, depth[:, near] - lim, "collision:strap"))
        return out

    # ------------------------------------------------------------ balance

    def support_set(self, at, act=None) -> list:
        """[physics.supports.Point] of the contacts ``act`` (default: the pose's own) at a pose; ``at(body, local)`` gives a
        world point. A contact the pose has not reached yet counts with its whole patch, one already placed on a
        round surface with the point nearest to it, a roller that is not set yet with the way its limb faces."""
        act = self.act if act is None else act
        machine, out = bool(self.machines), []
        lo, hi = self.torque.band
        for c in self.supports:
            if c.key not in act or arm_supports.rests(c, self.p.contacts):
                continue
            mu = supports_gate.friction(self.model, c, self.torque.mu, machine, self.stands)
            on = self.rounded(c)
            patch = supports.touching(self.model, c.site, on is not None)
            pts, bodies = np.stack([at(body, local) for body, local in patch]), [body for body, _ in patch]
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
                if not touch.any():
                    touch[slice(None) if on is None or self.is_placing(c) else int(np.argmin(np.abs(h)))] = True
            if on is not None and on[0]["kind"] == "sphere":
                out += [physics.Point(body, p, supports.normal(*on, p), contacts.support_cost(c), mu, "", c.prop)
                        for body, p, t in zip(bodies, pts, touch) if t]
                continue
            down = on is not None and on[0]["holds"]
            cost = contacts.REST_COST if on is not None else contacts.support_cost(c)
            out += [physics.Point(body, p, normal, cost, mu, supports_gate.hold_name(_On(c)) if down else "")
                    for body, p, t in zip(bodies, pts, touch) if t]
        for c in self.tethers:
            if c.key in act:
                sid = self.model.sites[c.site]
                body = int(self.model.mj.site_bodyid[sid])
                w = at(body, self.model.mj.site_pos[sid])
                way = self.tied(c) - w
                out.append(physics.Point(body, w, way / np.linalg.norm(way), 1.0, 0.0))
        for c in self.holds if not machine else ():          # a machine's handles are hands of their own
            mu = self.torque.mu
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
        given = (pts, W, supports_gate.force_cap(self.model), [(p[0], f[0]) for p, f in self.outside_forces(b, machines=False)],
                 rails, WAYS, self.balls(act), self.torque.mu, *self._machine_part(b))
        poly = physics.region(*given)
        if self.p.closer or not self.closer_differs:
            exact = physics.region(*given, near=self.system_com(b)[0, :2],
                                   room=th("balance", "com_margin_m") + settings.BALANCE_BUFFER_M)
            self.closer_differs |= len(exact) > len(poly)
            poly = exact if self.p.closer else poly
        return geometry.hull(poly) if len(poly) else poly

    def _machine_part(self, b) -> tuple:
        """(loads, hands on fixed handles, their cap) of the machines beside these supports, held still, as physics.region
        takes them."""
        if not self.machines:
            return ()
        sites = self.model.sites
        hands = [(c.site, int(self.model.mj.site_bodyid[sites[c.site]]), b.site_xpos[0, sites[c.site]].copy()) for c in self.active_holds()]
        return [self._load(b, mc) for mc in self.machines.values()], hands, supports_gate.hand_cap(self.model)

    def _frame_region(self, b, act) -> tuple:
        """(region, where the contacts that move stood for it, the share of the weight on each) of a pose being solved.
        On a transition frame it is the one of the frame's first iteration, which starts where the frame before it
        suggests: looked for again at each, an edge that moves by a millimetre from one iteration to the next, as a
        swinging strap's does, shook the body."""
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
        """[(contact, moves)] of the contacts ``act``: the ones not placed yet and the ends of straps move."""
        return [(c, c.anchor not in self.anchors and c.lock != "none") for c in self.supports if c.key in act] \
            + [(c, True) for c in self.tethers if c.key in act] + [(c, False) for c in self.holds if c.key in act] \
            + [(c, False) for c in self.pad_contacts() + self.handle_contacts()]

    def _loose(self, b, act) -> np.ndarray:
        """(B, n, 2) places over the floor of the contacts that move."""
        xs = [b.site_xpos[:, self.model.sites[c.site], :2] for c, moves in self._ends(act) if moves]
        return np.stack(xs, axis=1) if xs else np.zeros((b.size, 0, 2))

    def _carried_by(self, b, act) -> tuple:
        """(places, shares) of the contacts that move at the first pose of a batch. The region goes with them as far
        as they carry the weight: taken as fixed, the feet of a body leaning past them followed it across the floor,
        and taken to go half way with a foot in a strap that carries a fifth, the foot swung aside to hold the body up."""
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

    def audit_supports(self, b, i: int, add, P1, P2) -> None:
        for c, depth in self.strap_depths(b, P1, P2):
            key = f"contact:{c.site}@{c.on}"
            v = self.tied(c) - b.site_xpos[0, self.model.sites[c.site]]
            off = abs(float(np.linalg.norm(v)) - self.lengths[c.site])
            if off > th("contact", "slip_max_m"):
                add(key, "P0", "m", i, off - th("contact", "slip_max_m"))
            if c.site.startswith("palm_center."):
                g = b.site_xmat[0, self.model.sites[c.site.replace("palm_center", "grip_axis")]][[2, 5, 8]]
                turn = float(np.degrees(np.arcsin(min(1.0, abs(float(g @ v)) / np.linalg.norm(v)))))
                if turn > supports.threshold("strap_across_max_deg"):
                    add(key + ":across", "P0", "deg", i, turn - supports.threshold("strap_across_max_deg"))
            k = int(np.argmax(depth[0]))
            if depth[0, k] > th("collision", "prop_overlap_max_m"):
                add(f"collision:prop.{c.prop}.strap.{c.site[-1]}|{self.geoms[k][1]}", "P0", "m", i,
                    float(depth[0, k] - th("collision", "prop_overlap_max_m")))
        for on, depth, allow in self.roller_depths(P1, P2):
            for k in np.flatnonzero(depth[0] - allow > 0):
                add(f"collision:{on}|{self.geoms[k][1]}", "P0", "m", i, float(depth[0, k] - allow[k]))


class _On:
    """The two names of a solver contact supports_gate.hold_name reads."""

    def __init__(self, c):
        self.on, self.site = c.on, c.site
