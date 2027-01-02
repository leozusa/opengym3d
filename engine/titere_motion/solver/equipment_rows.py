"""Solver rows of the equipment in titere_motion.model.equipment (a mixin of solve.Solver).

Held props with a frame of their own (a kettlebell, an angled bar, what a cable or a band pulls):

  P0  each hand's grip axis along its own grip line on the prop (angled grips, the horns of a goblet
      hold); a rope or a band held in the hand bends over it and sets none, but the hands on a rope
      stay within its strands' reach; no part of the prop below the floor, and neither its solids nor
      its line (the cable, the band, a rope's strands) into a body proxy; the palms under a dumbbell
      held by its end facing its head

A static bar in the hands (a pull-up bar, dip bars):

  P0  the palm centre on the bar at the declared grip width where the first keypose places it and
      fixed there; the grip axis along the bar; the hand's roll about the bar within what the
      contact gate lets it slip; no body proxy but the hands into the bar
  P2  hanging from one bar, the centre of mass under it: a bar passes no moment about its own axis,
      so on a keypose it hangs plumb (HANG_KEYPOSE_M) and on a transition frame within the balance
      gate's tolerance, following its look-ahead path (run.zmp_shifts) as a standing body does

A guided bar (Smith machine):

  P0  the bar's centre on its rail; in a spec that is not symmetric the whole bar: level, along the
      machine and where the machine has it from side to side

A barbell in a spec that is not symmetric (uneven legs leave the hands free to turn it):

  P3  level and across the body's way, within BAR_ROOM_DEG; its turn is left alone when a target names a
      rotation of the trunk
  P0  on the back, its middle on the middle of the back where the first keypose places it

Balance with outside forces: the P2 rows, the centre-of-mass path and the audit use the static
centre of pressure (equipment.balance_point) wherever a cable or a band anchored off the body pulls
it, with moments about the height its supports answer at (support_level: a seat, a bench); with a
guided bar the rail holds the body fore and aft, up to guide_reaction_max_fraction of the weight on them.
"""

from __future__ import annotations

import numpy as np

from titere_motion import grip, tables
from titere_motion.gates import collision as collision_gate
from titere_motion.gates.common import th
from titere_motion.model import arm_supports, equipment, plate
from titere_motion.physics import contacts
from titere_motion.solver import geometry, settings

SIDES = ("L", "R")
BAR_ROOM_DEG = 0.25          # how far off level and square the solver lets an uneven stance leave a barbell
ANG = settings.ANGLE_SCALE_M_PER_RAD
# a body hanging still from one bar: its centre of mass this near the vertical plane of the bar (m)
HANG_KEYPOSE_M = 0.001
# on a transition frame, the centre of mass of a body on dip bars stays inside its hands' support by the
# balance gate's margin plus this: that support is only the width of a hand deep, and the feet's buffer
# (settings.BALANCE_BUFFER_M) left 5 mm for the lean the motion needs
HANDS_BUFFER_M = 0.002
# fraction of the contact gate's slip the hand's roll about a static bar may use
ROLL_SHARE = 0.8
# how far a palm under a dumbbell's head turns on it from pointing straight across the two hands: inside the contact
# gate's grip_axis_angle_max_deg. Held straight, two hands close together put both wrists on their ulnar limit
PALM_TURN_DEG = 28.0
# how much of a rope's strand length the hands may be apart, each side of its clip
ROPE_SPREAD = 0.7
TRUNK_TURNS = ("lumbar_axial_rot", "thoracic_axial_rot")


def turned_on_purpose(keyposes: dict) -> bool:
    """Whether some keypose's targets ask for a rotation of the trunk (a barbell turns with it). A value of zero or
    a range around it asks for a trunk that stays square."""
    return any(n in TRUNK_TURNS and (t.v or (t.lo or 0.0) > 0.0 or (t.hi or 0.0) < 0.0)
               for targets in keyposes.values() for n, t in targets.items())


def two_handed(data: dict) -> bool:
    return data.get("hands") == "LR"


class EquipmentRows:
    # ------------------------------------------------------------ held props

    def prop_frame(self, b, name: str):
        """(origin (B, 3), R (B, 3, 3)) of a held prop whose data name its own frame."""
        data = self.model.props[name].data
        sides = data["hands"]
        palms = {s: b.site_xpos[:, self.model.sites[f"palm_center.{s}"]] for s in sides}
        axes = {s: b.site_xmat[:, self.model.sites[f"grip_axis.{s}"]][:, [2, 5, 8]] for s in sides}
        up = {s: b.xmat[:, self.model.segments[f"hand.{s}"]][:, [2, 5, 8]] for s in sides}
        return equipment.held_pose(data, palms, axes, up, self.pull_anchor(b, name) if "anchor" in data else None)

    def pulls(self, b, name: str) -> list:
        """equipment.pulls of a held cable or band."""
        return equipment.pulls(self.model.props[name].data, *self.prop_frame(b, name), self._palms(b),
                               lambda n: b.site_xpos[:, self.model.sites[n]])

    def pull_anchor(self, b, name: str):
        a = equipment.anchor_point(self.model.props[name].data, lambda n: b.site_xpos[:, self.model.sites[n]])
        return np.broadcast_to(a, (b.size, 3))

    def _palms(self, b) -> dict:
        return {s: b.site_xpos[:, self.model.sites[f"palm_center.{s}"]] for s in SIDES}

    def held_general(self) -> list:
        """Names of the props held on this pose whose data name their own frame."""
        held = {c.prop for c in self.active_grips()}
        return [n for n in sorted(held) if "hands" in self.model.props[n].data]

    def prop_mass_centre(self, b, name: str, origin):
        """(B, 3) centre of mass of a held prop with its origin at ``origin``."""
        data = self.model.props[name].data
        return origin if "com" not in data else equipment.com(data, *self.prop_frame(b, name))

    def general_parts(self, b, name: str) -> list:
        """held_parts entries of a prop with its own frame: its capsules and balls, a dumbbell's heads and a disc (an angled barbell's
        plates are left to the collision gate, as a straight one's), then its lines."""
        p = self.model.props[name]
        c, R = self.prop_frame(b, name)
        side = None if two_handed(p.data) else p.data["hands"]
        out = []
        for part, kind, geom, size in p.data["geoms"]:
            if kind == "sphere":
                w = equipment.local(p.data, c, R, geom)
                out.append((f"prop.{name}.{part}", w, w, size, p.kind, side, "capsule"))
            elif kind == "capsule":
                out.append((f"prop.{name}.{part}", equipment.local(p.data, c, R, geom[0]),
                            equipment.local(p.data, c, R, geom[1]), size, p.kind, side, "capsule"))
            elif kind == "cylinder" and p.kind in ("dumbbell", plate.KIND):
                out.append((f"prop.{name}.{part}", equipment.local(p.data, c, R, geom[0]),
                            equipment.local(p.data, c, R, geom[1]), size, p.kind, side, "cylinder"))
        if "pull" in p.data:
            for part, u, v in equipment.line_segments(p.data, self._palms(b), self.pulls(b, name)):
                out.append((f"prop.{name}.{part}", u, v, p.data["line_radius_m"], "line", side, "capsule"))
        return out

    def wrist_windows(self, side: str) -> dict:
        """One wrist's windows of a loaded grip (measure -> {min, max}): neutral, except under a dumbbell's
        head, and none for what the keyposes move the load with (params.moving_joint)."""
        out = self._grip_wrist()
        return {m: out[m] for m in ("wrist_flex", "wrist_ulnar_dev") if f"{m}.{side}" not in self.p.wrist_moves}

    def _grip_wrist(self) -> dict:
        if any("palms_face" in self.model.props[n].data for n in self.held_general()):
            return equipment.table()["dumbbell_hold"]["end_wrist"]
        return tables.load("couplings")["couplings"]["neutral_wrist_under_load"]

    def palms_off(self, b, name: str):
        """(B, 2) degrees (left, right) each palm under a prop's head is turned from facing it; None for a hold
        without a bound on it."""
        if "palms_face" not in self.model.props[name].data:
            return None
        z = self.prop_frame(b, name)[1][:, :, 2]
        n = [equipment.palm_normal(s, b.site_xmat[:, self.model.sites[f"grip_axis.{s}"]][:, [2, 5, 8]],
                                   b.xmat[:, self.model.segments[f"hand.{s}"]][:, [2, 5, 8]]) for s in SIDES]
        return np.degrees(np.arccos(np.clip([np.sum(v * z, axis=1) for v in n], -1.0, 1.0))).T

    def line_limits(self, name: str, lim_row) -> None:
        """A line may touch the hands that hold it and the feet that stand on it (allowed overlap inf)."""
        data = self.model.props[name.split(".")[1]].data
        for k, (_, seg) in enumerate(self.geoms):
            if collision_gate.line_exempt(data, seg):
                lim_row[k] = np.inf

    def outside_forces(self, b, machines: bool = True) -> list:
        """[(point (B, 3), force (B, 3))] of the cables and bands anchored off the body on this pose, of the
        pads that carry its arms and, unless ``machines`` is False, of the levers it moves."""
        out = self.pad_forces(b)[:]
        for n in self.held_general():
            data = self.model.props[n].data
            if "pull" in data and not equipment.on_feet(data):
                out += [(q.attach, q.force) for q in self.pulls(b, n)]
        return out + self.machine_forces(b) if machines else out

    @property
    def pulled(self) -> bool:
        """Some cable or band anchored off the body pulls it, or a pad carries its arms."""
        return bool(self.pad_rests()) or any("pull" in p.data and not equipment.on_feet(p.data) for p in self.model.props.values())

    def floor_share(self, b) -> float:
        """Share of the weight of the body and what it holds that the floor carries at the pose (a cable from
        above carries the rest; one from below adds to it)."""
        held = {c.prop for c in self.active_grips()}
        weight = equipment.G * (self.kin.total_mass + sum(self.model.props[n].mass_kg for n in held))
        return 1.0 - sum(float(f[0, 2]) for _, f in self.outside_forces(b)) / weight

    def balance_com(self, b) -> np.ndarray:
        """system_com with its x, y moved to the static centre of pressure where outside forces pull."""
        com = self.system_com(b)
        forces = self.outside_forces(b) if not self.special else []      # in the region itself (support_rows)
        if not forces:
            return com
        mass = self.held_mass()
        height, couple = self.support_level(b, com, mass, forces)
        if height or couple.any():
            # the couple was found at the pose; what the pull's change over the batch adds acts at ``height``
            return np.concatenate([equipment.balance_point(com, mass, forces, height, couple), com[:, 2:3]], axis=1)
        return np.concatenate([equipment.balance_point(com, mass, forces), com[:, 2:3]], axis=1)

    def held_mass(self) -> float:
        """Mass (kg) of the body and the props its hands hold on this pose."""
        return self.kin.total_mass + sum(self.model.props[n].mass_kg
                                           for n in {c.prop for c in self.active_grips() + self.active_bearing()})

    def support_level(self, b, com, mass: float, forces: list):
        """contacts.support_level of the first pose of the batch, as the balance gate's: (0, 0) on the floor alone.
        A contact the pose has not reached yet counts with its whole patch."""
        act = [c for c in self.active_supports() if not arm_supports.rests(c, self.p.contacts)]
        if all(c.on == "floor" for c in act):
            return 0.0, np.zeros(2)
        points = []
        lo, hi = self.torque.band
        for c in act:
            patch, normal = self.torque.patches[c.key]
            pts = np.stack([b.points(body, local)[0] for body, local in patch])
            on = np.array([lo <= float(h) <= hi for h in self.support_heights(c, pts)])
            points += [(0, w, normal, contacts.support_cost(c)) for w in (pts[on] if on.any() else pts)]
        return contacts.support_level(points, self.torque.mu, com[0], mass * equipment.G, [(p[0], f[0]) for p, f in forces])

    def guide(self):
        """The rail (point, normal) of the guided bar held on this pose, or None."""
        return self.model.props[self.bar].data.get("guide") if self.bar_held() else None

    def guided(self, b, com, reach):
        """Balance point (B, 2) with the rail holding the body fore and aft toward ``reach`` (2,)."""
        if self.guide() is None:
            return com
        height, _ = self.support_level(b, self.system_com(b), self.held_mass(), self.outside_forces(b))
        most = equipment.threshold("guide_reaction_max_fraction") * (self.grip_frame(b)[0][:, 2] - height)
        out = com.copy()
        out[:, 1] += np.clip(reach[1] - com[:, 1], -most, most)
        return out

    def _held_rows(self, b) -> list:
        out = []
        for n in self.held_general():
            data = self.model.props[n].data
            c, R = self.prop_frame(b, n)
            if two_handed(data) and not data.get("flexible"):
                for s in SIDES:
                    g = b.site_xmat[:, self.model.sites[f"grip_axis.{s}"]][:, [2, 5, 8]]
                    a = np.einsum("bij,j->bi", R, equipment.grip_line(data, s)[1])
                    turn = PALM_TURN_DEG if "palms_face" in data else \
                        settings.RESTING_ARMS_SLANT_DEG if self.slants() else None
                    if turn is not None:                 # flat under a head, or with the arms at rest, a hand may turn on it
                        out.append(self._le("P0", b, ANG * (np.linalg.norm(np.cross(g, a), axis=1)[:, None]
                                                            - np.sin(np.radians(turn))), f"contact:palm_center.{s}@prop.{n}:axis"))
                        continue
                    out.append(self._eq("P0", b, ANG * np.cross(g, a), f"contact:palm_center.{s}@prop.{n}:axis"))
            for s, r in self.grip_rolls(b, n).items():
                most = ROLL_SHARE * th("contact", "slip_max_m") / self.grip_radius(n)
                out.append(self._le("P0", b, ANG * np.stack([r - most, -r - most], axis=1), f"contact:palm_center.{s}@prop.{n}:roll"))
            off = self.palms_off(b, n)
            if off is not None:
                out.append(self._le("P0", b, ANG * np.radians(off - data["palms_face"] + settings.LIMIT_MARGIN_DEG),
                                    f"contact:grip@prop.{n}:facing"))
            if "strand_m" in data:
                w = 0.5 * np.linalg.norm(self._palms(b)["L"] - self._palms(b)["R"], axis=1)
                out.append(self._le("P0", b, (w - ROPE_SPREAD * data["strand_m"])[:, None], f"contact:grip@prop.{n}:reach"))
            low = self.lowest(b, n, c, R)
            if low is not None:
                allow = th("collision", "prop_overlap_max_m") - settings.PENETRATION_MARGIN_M
                out.append(self._le("P0", b, -low[:, None] - allow, f"collision:prop.{n}|floor"))
        guide = self.guide()
        if guide is not None:
            p0, nrm = guide
            out.append(self._eq("P0", b, ((self.grip_frame(b)[0] - p0) @ nrm)[:, None], f"contact:guide@prop.{self.bar}"))
        return out + self._bar_rows(b)

    def grip_radius(self, name: str) -> float:
        data = self.model.props[name].data
        return data.get("grip_radius_m") or next(size for part, _, _, size in data["geoms"] if part == data["grip_part"])

    def grip_rolls(self, b, name: str) -> dict:
        """side -> (B,) angle (rad) each hand has rolled about its grip line on a rigid load both hold (``roll`` grip), from
        where the first keypose closed it, as the contact gate measures it. Nothing else holds it: the load lies between the
        two hands whichever way each is turned, so a disc held by its rim spun round between them."""
        data = self.model.props[name].data
        if data.get("roll") != "grip" or not two_handed(data) or data.get("flexible"):
            return {}
        out = {}
        for s, d in self._hands_in(b, name).items():
            d0 = self.anchors.get(f"palm_center.{s}@prop.{name}:roll")
            if d0 is not None:
                a = np.asarray(equipment.grip_line(data, s)[1], float)
                flat = d0 - (d0 @ a) * a
                out[s] = np.arctan2(d @ np.cross(a, flat), d @ flat)
        return out

    def grip_rolls_held(self) -> bool:
        """Both hands are closed on one rigid load whose turn in them a keypose has fixed."""
        return any(f"palm_center.L@prop.{n}:roll" in self.anchors for n in self.held_general())

    def _hands_in(self, b, name: str) -> dict:
        """side -> (B, 3) the direction of each hand square to its grip axis, in the frame of the load it holds."""
        _, R = self.prop_frame(b, name)
        return {s: np.einsum("bij,bi->bj", R, b.site_xmat[:, self.model.sites[f"grip_axis.{s}"]][:, [0, 3, 6]]) for s in SIDES}

    def _bar_rows(self, b) -> list:
        """Level and square: what the symmetry rows give a barbell in a symmetric spec."""
        if self.p.symmetric or not self.bar or self.model.props[self.bar].kind != "barbell" or \
                not {c.site for c in self.active_grips() if c.prop == self.bar} >= {"palm_center.L", "palm_center.R"}:
            return []
        c, a, _ = self.grip_frame(b)
        guide = self.guide()
        if guide is not None:
            key = f"contact:guide@prop.{self.bar}"
            return [self._eq("P0", b, ANG * np.stack([a[:, 2], a @ guide[1]], axis=1), key + ":level"),
                    self._eq("P0", b, (c[:, 0] - guide[0][0])[:, None], key + ":side")]
        off = a[:, 1:] if not turned_on_purpose(self.p.keyposes) else a[:, 2:]
        room = np.sin(np.radians(BAR_ROOM_DEG))
        return [self._le("P3", b, ANG * np.concatenate([off - room, -off - room], axis=1), "bar:level")]

    def lowest(self, b, name: str, c, R):
        """(B,) height of the lowest point of a held prop's solids; None without any."""
        hs = []
        for _, kind, geom, size in self.model.props[name].data["geoms"]:
            for p in (geom,) if kind == "sphere" else geom:
                hs.append(equipment.local(None, c, R, p)[:, 2] - size)
        return np.min(np.stack(hs), axis=0) if hs else None

    # ------------------------------------------------------------ a static bar in the hands

    def active_holds(self) -> list:
        return [c for c in self.holds if c.key in self.act]

    def hold_line(self, c):
        """(point, unit axis, half length) in the world of the static bar a palm grips."""
        o, ax, half = self.model.props[c.prop].data["holds"][c.site.split(".")[1]]
        return self.p.static_poses[c.prop][0] + o, ax, half

    def hold_points(self, b) -> list:
        """(2, 3) world points where each closed palm bears on its static bar, at the pose."""
        return [np.stack([b.points(body, lc)[0] for body, lc in self.model.grip_patch(c.site)]) for c in self.active_holds()]

    def hangs(self) -> bool:
        """The hands on one static bar are the only support on this pose."""
        h = self.active_holds()
        return bool(h) and not self.active_supports() and not self.active_tethers() and \
            not any(c.key in self.act for c in self.machine_contacts) and \
            all(self.model.props[c.prop].data["layout"] == "single" for c in h)

    def hold_roll(self, b, c):
        """(B,) angle (rad) of the hand about the static bar, from its anchored direction (0 while placing)."""
        s = c.site.split(".")[1]
        d = b.site_xmat[:, self.model.sites[f"grip_axis.{s}"]][:, [0, 3, 6]]
        ax = self.hold_line(c)[1]
        d0 = self.anchors.get(f"{c.site}:roll")
        if d0 is None:
            return np.zeros(b.size)
        return np.arctan2(np.cross(np.broadcast_to(d0, d.shape), d) @ ax, d @ d0)

    def hold_roll_max(self, c) -> float:
        """How far (rad) a hand locked on a static bar may roll about it."""
        return ROLL_SHARE * th("contact", "slip_max_m") / self.model.props[c.prop].data["radius_m"]

    def _hold_rows(self, b) -> list:
        out = []
        hw = self.p.grip_half_width_m
        for c in self.active_holds():
            s = c.site.split(".")[1]
            key = f"contact:{c.site}@{c.on}"
            o, ax, half = self.hold_line(c)
            pc = b.site_xpos[:, self.model.sites[c.site]]
            if self.is_placing(c):
                rel = pc - o
                t = rel @ ax
                out.append(self._eq("P0", b, rel - t[:, None] * ax, key))
                single = self.model.props[c.prop].data["layout"] == "single"
                if single and hw is not None:
                    out.append(self._eq("P0", b, (t - (hw if s == "L" else -hw))[:, None], key + ":x"))
                elif not single and not self.machines:      # a machine's side handles are held where they are reached
                    out.append(self._eq("P0", b, t[:, None], key + ":y"))
                out.append(self._le("P0", b, np.stack([t - half + 0.05, -t - half + 0.05], axis=1), key + ":on_bar"))
            else:
                out.append(self._eq("P0", b, pc - self.anchors[c.site], key))
            g = b.site_xmat[:, self.model.sites[f"grip_axis.{s}"]][:, [2, 5, 8]]
            out.append(self._eq("P0", b, ANG * np.cross(g, ax), key + ":axis"))
            if c.lock == "full" and not self.is_placing(c):
                most = self.hold_roll_max(c)
                r = self.hold_roll(b, c)
                out.append(self._le("P0", b, ANG * np.stack([r - most, -r - most], axis=1), key + ":roll"))
        return out

    def palm_facing(self, b, c):
        """(B,) how far the palm of a body hanging from one bar faces the way its grip type says: forward for
        a pronated grip, back for a supinated one (the cosine; None when the grip type does not say)."""
        way = {"pronated": -1.0, "supinated": 1.0}.get(grip.types(self.p.params)[c.site.split(".")[1]])
        if way is None or self.p.posture != "hanging" or self.model.props[c.prop].data["layout"] != "single":
            return None
        s = c.site.split(".")[1]
        n = b.xmat[:, self.model.segments[f"hand.{s}"]].reshape(-1, 3, 3)[:, :, 0] * (-1.0 if s == "L" else 1.0)
        return way * n[:, 1]

    def static_bars(self) -> list:
        """[(prop, end a, end b, radius)] in the world of every static bar."""
        out = []
        for n, (pos, _) in sorted(self.p.static_poses.items()):
            p = self.model.props[n]
            if "holds" in p.data:
                out += [(n, pos + np.asarray(g[0], float), pos + np.asarray(g[1], float), r) for _, _, g, r in p.data["geoms"]]
        return out

    def static_bar_depths(self, P1, P2):
        """[(prop, (B, g) overlap)] of every body proxy but the hands with each static bar."""
        hands = np.array([seg.startswith("hand.") for _, seg in self.geoms])
        out = []
        for n, u, v, r in self.static_bars():
            d = r + self.geom_r[None] - geometry.seg_dist_any(u[None, None], v[None, None], P1, P2)
            out.append((n, np.where(hands[None], -1.0, d)))
        return out

    def _static_bar_rows(self, b, P1, P2, margin) -> list:
        out = []
        allow = th("collision", "prop_overlap_max_m") - margin
        for i, (n, depth) in enumerate(self.static_bar_depths(P1, P2)):
            near = self._pick(f"static_bar:{i}", lambda: depth[0] > -0.15)
            if near.any():
                out.append(self._le("P0", b, depth[:, near] - allow, "collision:static_bar"))
        return out

    def bar_offset(self, b, com):
        """(B, 2): how far a hanging body's centre of mass is from the bar, across it and beyond the
        hands along it (0 between them), horizontally."""
        c = self.active_holds()[0]
        o, ax, _ = self.hold_line(c)
        pts = np.concatenate(self.hold_points(b))
        t = (com - o[:2]) @ ax[:2]
        ts = (pts[:, :2] - o[:2]) @ ax[:2]
        across = (com - o[:2]) @ np.array([-ax[1], ax[0]])
        return np.stack([across, np.maximum(np.maximum(t - ts.max(), ts.min() - t), 0.0)], axis=1)

    def hang_tolerance(self) -> float:
        """How far (m) a hanging body's centre of mass may lean from under its bar on a transition frame."""
        return equipment.threshold("hang_tolerance_H") * self.H - settings.BALANCE_BUFFER_M

    def _hang_rows(self, b, com, keypose: bool) -> list:
        tol = HANG_KEYPOSE_M if keypose else self.hang_tolerance()
        off = self.bar_offset(b, com)
        return [self._le("P2", b, np.stack([off[:, 0] - tol, -off[:, 0] - tol, off[:, 1] - tol], axis=1),
                         "balance:com_under_bar")]

    def close_hands(self, q) -> None:
        """Fix how each hand lies round a rigid load both hold, at the pose the first keypose has ended on: the gate measures
        from its frames, and measured from a pose a few iterations earlier the roll allowed each way added up to more."""
        b = self.kin.batch(q, perturb=False)
        full = {(c.prop, c.site) for c in self.active_grips() if c.lock == "full"}
        for n in self.held_general():
            data = self.model.props[n].data
            if data.get("roll") == "grip" and two_handed(data) and not data.get("flexible") and self.takes_newer():
                self.anchors.update({f"palm_center.{s}@prop.{n}:roll": d[0].copy() for s, d in self._hands_in(b, n).items()
                                     if (n, f"palm_center.{s}") in full})

    def fix_equipment_anchors(self, b, kp) -> bool:
        new = False
        for c in self.active_holds():
            if c.site not in self.anchors:
                s = c.site.split(".")[1]
                self.anchors[c.site] = b.site_xpos[0, self.model.sites[c.site]].copy()
                self.anchors[f"{c.site}:roll"] = b.site_xmat[0, self.model.sites[f"grip_axis.{s}"]][[0, 3, 6]].copy()
                self.anchored_at[c.site] = kp
                new = True
        return new

    # ------------------------------------------------------------ audit

    def audit_equipment(self, b, i: int, add, placing, P1, P2) -> None:
        """What the rows above could not meet on frame i, with the gates' thresholds (run.audit)."""
        slip, amax = th("contact", "slip_max_m"), th("contact", "grip_axis_angle_max_deg")
        overlap = th("collision", "prop_overlap_max_m")
        for n in self.held_general():
            data = self.model.props[n].data
            c, R = self.prop_frame(b, n)
            if two_handed(data) and not data.get("flexible"):
                for s in SIDES:
                    g = b.site_xmat[0, self.model.sites[f"grip_axis.{s}"]][[2, 5, 8]]
                    a = R[0] @ equipment.grip_line(data, s)[1]
                    ang = float(np.degrees(np.arccos(min(1.0, abs(float(g @ a))))))
                    if ang > amax:
                        add(f"contact:palm_center.{s}@prop.{n}", "P0", "deg", i, ang - amax)
            for s, r in self.grip_rolls(b, n).items():
                moved = abs(float(r[0])) * self.grip_radius(n)
                if moved > slip:
                    add(f"contact:palm_center.{s}@prop.{n}:roll", "P0", "m", i, moved - slip)
            off = self.palms_off(b, n)
            if off is not None and off.max() > data["palms_face"] + 0.5:
                add(f"contact:grip@prop.{n}:facing", "P0", "deg", i, float(off.max()) - data["palms_face"])
            if "strand_m" in data:
                w = 0.5 * float(np.linalg.norm(self._palms(b)["L"][0] - self._palms(b)["R"][0]))
                if w > data["strand_m"]:
                    add(f"contact:grip@prop.{n}:reach", "P0", "m", i, w - data["strand_m"])
            low = self.lowest(b, n, c, R)
            if low is not None and -low[0] > overlap:
                add(f"collision:prop.{n}|floor", "P0", "m", i, float(-low[0] - overlap))
        guide = self.guide()
        if guide is not None:
            off = abs(float((self.grip_frame(b)[0][0] - guide[0]) @ guide[1]))
            if off > slip:
                add(f"contact:guide@prop.{self.bar}", "P0", "m", i, off - slip)
            for name, off in zip(("level", "side"), equipment.off_the_rail(
                    self.model.props[self.bar].data, *(x[0] for x in self.grip_frame(b)[:2]))):
                if off > slip:
                    add(f"contact:guide@prop.{self.bar}:{name}", "P0", "m", i, off - slip)
        for c in self.active_holds():
            s = c.site.split(".")[1]
            key = f"contact:{c.site}@{c.on}"
            o, ax, half = self.hold_line(c)
            pc = b.site_xpos[0, self.model.sites[c.site]]
            t = float((pc - o) @ ax)
            off = float(np.linalg.norm(pc - o - t * ax))
            if off > th("contact", "grip_axis_distance_max_m"):
                add(key, "P0", "m", i, off - th("contact", "grip_axis_distance_max_m"))
            if abs(t) > half:
                add(key + ":on_bar", "P0", "m", i, abs(t) - half)
            r = float(self.hold_roll(b, c)[0]) if c.lock == "full" else 0.0
            moved = float(np.hypot(np.linalg.norm(pc - self.anchors[c.site]), r * self.model.props[c.prop].data["radius_m"]))
            if moved > slip:
                add(key + ":roll", "P0", "m", i, moved - slip)
            ang = float(np.degrees(np.arccos(min(1.0, abs(float(b.site_xmat[0, self.model.sites[f"grip_axis.{s}"]][[2, 5, 8]] @ ax))))))
            if ang > amax:
                add(key + ":axis", "P0", "deg", i, ang - amax)
            facing = self.palm_facing(b, c)
            if facing is not None and facing[0] < 0.0:
                add(key + ":facing", "P0", "deg", i, float(np.degrees(np.arccos(max(-1.0, facing[0])))) - 90.0)
            hw = self.p.grip_half_width_m
            if placing(c.site, i) and hw is not None and self.model.props[c.prop].data["layout"] == "single" and \
                    abs(abs(t) - hw) > slip:
                add(key + ":placement", "P0", "m", i, abs(abs(t) - hw) - slip)
        for n, depth in self.static_bar_depths(P1, P2):
            k = int(np.argmax(depth[0]))
            if depth[0, k] > overlap:
                add(f"collision:prop.{n}|{self.geoms[k][1]}", "P0", "m", i, float(depth[0, k] - overlap))
        if self.hangs():
            off = float(np.abs(self.bar_offset(b, self.balance_com(b)[:, :2])[0]).max())
            tol = equipment.threshold("hang_tolerance_H") * self.H
            if off > tol:
                add("balance:com_under_bar", "P2", "m", i, off - tol)
