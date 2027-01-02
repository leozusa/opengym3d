"""Solver rows of the machines in titere_motion.model.machines (a mixin of solve.Solver).

The moving part adds no variable to the solve. Its coordinate follows from the pose, as a held bar's place
follows from the palms: a lever points from its axis to the mean of what touches its end (a palm on the
handle, the centre of a roller laid on the skin), a carriage is where the contacts locked on it have
taken it along the rail. What is left of each contact is then the machine's constraint:

  P0  handle      the palm on it: at the arm's length from the axis, at its place along the axis, level with
                  the other hand's; the handle across the palm within handle_room_deg
      roller      on the skin of the limb, the arm's length from the axis within roller_slide_max_m (it may
                  travel a little along the limb), level with the other limb's; the limb within roller_axial_max_m of
                  its place along the roller, and not turned toward its end (roller_turn_max_deg)
      joint       the joint a lever is set to within joint_axis_max_m of its axis
      pad         lock full: every patch point at its place on the carriage, which is free along the rail
                  only; position: the site; none: touching
      collision   no body proxy into the moving part, but what the allow-list lets its contacts press (no beam)

THE FIRST KEYPOSE SETS THE MACHINE, as it places the other contacts: until its solve has ended, a lever's
axis is at its joint and its arm as long as it needs to be (each where the spec does not say), a pad is
in the plane its contacts share; then they are numbers (fix_machines) for the rest of the rep. Solved on
them, a limb may still settle elsewhere: the machine is set to it again until it stays (reset_machines). One
that never does has no place for its lifter: MachineUnset, and no motion.

The load reaches the joint torques through physics.machines (machine_loads, held still). On the feet
(a posture that balances its centre of mass) the balance rows take the force a lever needs at the hands
as an outside force; a body held by a seat or a back pad is not balanced over a polygon on the floor
(machine_carries): the balance gate holds it still instead (gates.machines).
"""

from __future__ import annotations

import numpy as np

from titere_motion.gates import collision as collision_gate
from titere_motion.gates import machines as machines_gate
from titere_motion.gates.common import th
from titere_motion.model import machines, supports, pads as pads_mod
from titere_motion.physics import machines as physics
from titere_motion.solver import geometry, settings

SIDES = ("L", "R")
ANG = settings.ANGLE_SCALE_M_PER_RAD
RESET_M = 0.002                  # a machine is set again while that moves its parts more than this
RESETS = 4
TURN_MARGIN_DEG = 2.0
AXIS_MARGIN_M = 0.005            # inside what the contact gate allows the joint and the roller
# a stack's pull within this cosine of the way the handle moves, or the spec names a way it cannot go
DRIVE_MIN = 0.2


class MachineUnset(ValueError):
    """A machine still moves with its user after RESETS settings: nowhere fits both."""

    def __init__(self, name: str, moved_m: float):
        self.prop, self.moved_m = name, moved_m
        super().__init__(f"props.{name}: set {RESETS} times to where the first keypose settles, the machine still moves "
                         f"{1000 * moved_m:.0f} mm each time: the lifter and the machine find no place together. Say where "
                         "its axis (or its rail) is, or hold the body with a firmer contact")


class Machine:
    """The moving part of one prop during a solve."""

    def __init__(self, name: str, data: dict, cfg: dict, contacts: list):
        self.name, self.data, self.cfg, self.contacts = name, data, cfg, contacts
        self.lever = data["kind"] == "lever"
        self.placed = False
        self.axis = self.arm = None                  # a lever's, once placed
        self.at: dict = {}                           # side -> place along the axis (m)
        self.handle = None                           # the handle's direction in the lever's frame
        self.drive = data["drive"]
        self.pads: dict = {}                         # a carriage's pad -> a point of its plane, at coordinate 0
        self.spots: dict = {}                        # contact key -> its points (k, 3), at coordinate 0
        self.resets = 0

    def numbers(self) -> np.ndarray:
        """What setting it decided (m)."""
        if self.lever:
            return np.concatenate([self.axis, [self.arm], [self.at[s] for s in sorted(self.at)]])
        return np.concatenate([np.ravel(x[k]) for x in (self.pads, self.spots) for k in sorted(x)])

    @staticmethod
    def side(c) -> str:
        return c.site[-1] if c.site[-2:] in (".L", ".R") else "C"

    def normal(self, c) -> np.ndarray:
        return np.asarray(self.data["pads"][c.on.split(".", 2)[2]]["R"])[:, 2]


class MachineRows:
    def init_machines(self) -> None:
        self.machines = {}
        for n in sorted(self.p.props):
            data = self.model.props[n].data
            if data["kind"] in machines.MOVING:
                self.machines[n] = Machine(n, data, self.p.props[n], [c for c in self.p.contacts if c.prop == n])
        self.machine_contacts = [c for mc in self.machines.values() for c in mc.contacts]

    def machine_carries(self) -> bool:
        """A seat, a back pad or a plate holds the body: it does not balance over its feet."""
        return bool(self.machines) and self.p.posture_entry().get("com_path") is False

    def pad_contacts(self) -> list:
        return [c for mc in self.machines.values() if not mc.lever for c in mc.contacts]

    def handle_contacts(self) -> list:
        return [c for mc in self.machines.values() if mc.lever and mc.data["end"] == "handle" for c in mc.contacts]

    def back_pitch(self) -> float:
        """Root pitch (deg) of a body sitting or standing against the pad behind its back; 0 without one."""
        back = ("upper_back", "mid_back", "lower_back", "sacrum")
        ns = [self.support_frame(c)[2][:, 2] for c in self.supports if c.site in back and c.on != "floor"]
        ns += [mc.normal(c) for mc in self.machines.values() if not mc.lever for c in mc.contacts if c.site in back]
        front = [self.support_frame(c)[2][:, 2] for c in self.supports if c.site in ("chest", "abdomen") and c.on != "floor"]
        if ns:
            return float(np.degrees(np.arctan2(-ns[0][1], ns[0][2]))) - 90.0
        return 90.0 - float(np.degrees(np.arctan2(front[0][1], front[0][2]))) if front else 0.0

    # ------------------------------------------------------------ levers

    def _end_centres(self, b, mc) -> dict:
        """side -> (centre of the lever's end (B, 3), skin or palm point (B, 3), outward normal (B, 3) or None)."""
        out = {}
        for c in mc.contacts:
            p = b.site_xpos[:, self.model.sites[c.site]]
            if mc.data["end"] == "handle":
                out[mc.side(c)] = (p, p, None)
                continue
            n = machines.in_plane(mc.data, self._outward(b, c))
            n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
            out[mc.side(c)] = (p + mc.data["end_radius_m"] * n, p, n)
        return out

    def _outward(self, b, c) -> np.ndarray:
        """(B, 3) the way the skin at a contact's site faces."""
        body, way = self.model.outward(c.site)
        return b.xmat[:, body].reshape(-1, 3, 3) @ way

    def _joint_centre(self, b, mc):
        """(B, 3) centre of the joint a lever is set to: its side's, or the middle of both."""
        seg = machines.JOINTS[mc.data["joint"]]
        sides = [s for s in mc.data["sides"] if s in SIDES] or list(SIDES)
        names = [seg] if seg in self.model.segments else [f"{seg}.{s}" for s in sides]
        return sum(b.xpos[:, self.model.segments[n]] for n in names) / len(names)

    def lever_state(self, b, mc):
        """(axis (B, 3), angle (B,), arm (B,) or None while free, {side: centre, point, normal})."""
        ends = self._end_centres(b, mc)
        mean = sum(e[0] for e in ends.values()) / len(ends)
        if mc.placed:
            axis = np.broadcast_to(mc.axis, mean.shape)
            arm = np.full(b.size, mc.arm)
        else:
            k = machines.PLANES[mc.data["turns"]][0]
            axis = self._joint_centre(b, mc).copy() if mc.data["joint"] else np.zeros(mean.shape)
            for a, i in (("x", 0), ("y", 1), ("z", 2)):
                if f"set_{a}_m" in mc.cfg:
                    axis[:, i] = mc.cfg[f"set_{a}_m"]
            axis = axis + ((mean - axis) @ k)[:, None] * k                # level with its end along the axis
            arm = np.full(b.size, mc.cfg["set_arm_m"]) if "set_arm_m" in mc.cfg else None
        return axis, machines.angle_of(mc.data, machines.in_plane(mc.data, mean - axis)), arm, ends

    def _lever_rows(self, b, mc) -> list:
        out = []
        axis, u, arm, ends = self.lever_state(b, mc)
        k = machines.PLANES[mc.data["turns"]][0]
        r = machines.arm_direction(mc.data, u)
        t = np.cross(k, r)
        handle = mc.data["end"] == "handle"
        for c in mc.contacts:
            key = f"contact:{c.site}@{c.on}"
            s = mc.side(c)
            v = ends[s][0] - axis
            if len(mc.contacts) > 1:
                out.append(self._eq("P0", b, np.sum(v * t, axis=1)[:, None], key))
            if arm is not None:
                off = np.sum(v * r, axis=1) - arm
                if handle:
                    out.append(self._eq("P0", b, off[:, None], key))
                else:
                    most = machines.threshold("roller_slide_max_m") - AXIS_MARGIN_M
                    out.append(self._le("P0", b, np.stack([off - most, -off - most], axis=1), key + ":slide"))
            if not handle:
                turn = np.sin(np.radians(machines.threshold("roller_turn_max_deg") - TURN_MARGIN_DEG))
                nk = self._outward(b, c) @ k
                out.append(self._le("P0", b, ANG * np.stack([nk - turn, -nk - turn], axis=1), key + ":turned"))
                if mc.placed:
                    z = (ends[s][1] - axis) @ k - mc.at[s]
                    most = machines.threshold("roller_axial_max_m") - AXIS_MARGIN_M
                    out.append(self._le("P0", b, np.stack([z - most, -z - most], axis=1), key + ":axial"))
                continue
            if mc.placed:
                out.append(self._eq("P0", b, (v @ k - mc.at[s])[:, None], key))
                h = np.einsum("bij,j->bi", machines.lever_rotation(mc.data, u), mc.handle)
            else:
                h = np.broadcast_to(machines.HANDLES[mc.cfg["handle"]], v.shape)
            g = b.site_xmat[:, self.model.sites[f"grip_axis.{s}"]][:, [2, 5, 8]]
            room = np.sin(np.radians(machines.threshold("handle_room_deg")))
            out.append(self._le("P0", b, ANG * (np.linalg.norm(np.cross(g, h), axis=1) - room)[:, None], key + ":axis"))
        if handle and len(mc.contacts) == 2 and not mc.placed and self.p.grip_half_width_m is not None:
            wide = (ends["L"][0] - ends["R"][0]) @ k
            out.append(self._eq("P0", b, (np.abs(wide) - 2.0 * self.p.grip_half_width_m)[:, None],
                                f"contact:grip@prop.{mc.name}:width"))
        if mc.data["joint"] and (mc.placed or "set_arm_m" in mc.cfg):
            off = np.linalg.norm(machines.in_plane(mc.data, self._joint_centre(b, mc) - axis) + 1e-9, axis=1)
            out.append(self._le("P0", b, (off - machines.threshold("joint_axis_max_m") + AXIS_MARGIN_M)[:, None],
                                f"contact:joint@prop.{mc.name}"))
        return out

    # ------------------------------------------------------------ carriages

    def _pad_points(self, b, c):
        return np.stack([b.points(body, local) for body, local in self.model.patch(c.site)], axis=1)      # (B, k, 3)

    def _spot(self, b, c):
        """(B, k, 3) what the lock of a contact on a pad fixes: its patch, or its site."""
        return self._pad_points(b, c) if c.lock == "full" else b.site_xpos[:, self.model.sites[c.site]][:, None]

    def carriage_state(self, b, mc) -> np.ndarray:
        """(B,) how far along its rail a carriage is."""
        if not mc.placed:
            return np.zeros(b.size)
        off = [(self._spot(b, c) - mc.spots[c.key]) @ mc.data["rail"] for c in mc.contacts if c.key in mc.spots]
        return np.concatenate(off, axis=1).mean(axis=1)

    def _pad_plane(self, b, mc, c) -> np.ndarray:
        """(B,) where the plane of a contact's pad is along its normal: through the rail's declared point, the
        plane its locked contacts share, or where the first keypose left it."""
        n = mc.normal(c)
        if mc.placed:
            return mc.pads[c.on] @ n + self.carriage_state(b, mc) * (mc.data["rail"] @ n)
        if "set_y_m" in mc.cfg and c.on == mc.contacts[0].on:
            return np.full(b.size, np.array([0.0, mc.cfg["set_y_m"], mc.cfg["set_z_m"]]) @ n)
        mates = [x for x in mc.contacts if x.on == c.on]
        mates = [x for x in mates if x.lock == "full"] or mates
        return np.concatenate([self._pad_points(b, x) @ n for x in mates], axis=1).mean(axis=1)

    def _carriage_rows(self, b, mc) -> list:
        out = []
        u = self.carriage_state(b, mc)
        d = mc.data["rail"]
        for c in mc.contacts:
            key = f"contact:{c.site}@{c.on}"
            pts, n = self._pad_points(b, c), mc.normal(c)
            h = pts @ n - self._pad_plane(b, mc, c)[:, None]
            pad = mc.data["pads"][c.on.split(".", 2)[2]]
            if "set_y_m" in mc.cfg and c.on == mc.contacts[0].on and not mc.placed:
                # a pad the spec puts somewhere: the body goes onto it, as wide of its plane as along it
                y = np.asarray(pad["R"])[:, 1]
                along = (pts - np.array([0.0, mc.cfg["set_y_m"], mc.cfg["set_z_m"]])) @ y
                most = 0.5 * pad["length_m"]
                out.append(self._le("P0", b, np.concatenate([along - most, -along - most], axis=1), key + ":on_pad"))
            if c.lock == "none":
                low = self._pick(f"lowest:{c.key}", lambda h=h: int(np.argmin(h[0])))
                out += [self._eq("P0", b, h[:, low:low + 1], key), self._le("P0", b, -h, key + ":above")]
            elif mc.placed:
                want = mc.spots[c.key][None] + u[:, None, None] * d
                out.append(self._eq("P0", b, (self._spot(b, c) - want).reshape(b.size, -1), key))
            else:
                spot = self._spot(b, c)
                out.append(self._eq("P0", b, h if c.lock == "full" else spot @ n - self._pad_plane(b, mc, c)[:, None], key))
                pl = self.p.placement.get(c.anchor, {})
                if "x" in pl:
                    out.append(self._eq("P0", b, (b.site_xpos[:, self.model.sites[c.site], 0] - pl["x"])[:, None], key + ":x"))
                way = self._direction(c.site, pts) if c.lock == "full" else None
                if way is not None:
                    # the toes up the pad, whichever way it faces
                    toes = -np.asarray(pad["R"])[:, 1]
                    band = np.sin(np.radians(settings.ORIENT_TOLERANCE_DEG))
                    out.append(self._le("P0", b, np.stack([way[:, 0] - band, -way[:, 0] - band, -(way @ toes)], axis=1),
                                        key + ":orient"))
                    if "yaw" in pl:
                        out.append(self._eq("P0", b, ANG * (way[:, 0:1] - np.sin(np.radians(pl["yaw"]))), key + ":yaw"))
                mate = next((x for x in mc.contacts if c.site.endswith(".L") and x.site == c.site[:-1] + "R" and x.on == c.on), None)
                if mate is not None and self.p.symmetric:
                    # level with the other foot (or shoulder) along the pad
                    off = (b.site_xpos[:, self.model.sites[c.site]] - b.site_xpos[:, self.model.sites[mate.site]]) @ np.asarray(pad["R"])[:, 1]
                    out.append(self._eq("P0", b, off[:, None], key))
        return out

    def slid(self, q: np.ndarray, targets: dict) -> np.ndarray | None:
        """A start for the next keypose of a leg press or a hack squat: the pose ``q`` (its knees already at their
        new targets) with the hips and the ankles turned, the carriage slid and the body moved in the sagittal
        plane so that every contact is where its floor, its pad or its carriage has it, by least squares. From
        the pose before alone, the feet on their plate with the knees bent under straight hips, the fit
        never found the way back onto the pads. None without a carriage that is set."""
        from scipy.optimize import least_squares

        from titere_motion.motion import compose

        cars = [mc for mc in self.machines.values() if not mc.lever and mc.placed]
        fixed = [c for c in self.active_supports() if c.anchor in self.anchors]
        if not cars:
            return None
        sides = [s for s in SIDES if any(c.site in (f"sole.{s}", f"forefoot.{s}") for c in self.pad_contacts() + fixed)]
        named = {n for t in targets for n in ([t] if t[-2:] in (".L", ".R") else [f"{t}.{s}" for s in SIDES])}
        cols = [self.model.qadr[f"{d}.{s}"] for d in ("hip_flex", "ankle_dorsi") for s in sides if f"{d}.{s}" not in named
                or not targets.get(d, targets.get(f"{d}.{s}")).hard]
        lim = np.radians([self.model.range_deg[n] for c in cols for n in self.model.dof_names if self.model.qadr[n] == c]).reshape(-1, 2)

        def pose(x):
            out = q.copy()
            out[1:3] += x[:2]
            out[3:7] = compose.quat_mul(compose.axis_angle_quat((1.0, 0.0, 0.0), float(np.degrees(x[2]))), q[3:7])
            out[cols] = x[3 + len(cars):]
            return out

        def off(x):
            b = self.kin.batch(pose(x), perturb=False)
            out = [(self._spot(b, c)[0] - np.reshape(self.anchors[c.anchor], (-1, 3))).ravel() for c in fixed]
            for mc, u in zip(cars, x[3:]):
                out += [(self._spot(b, c)[0] - mc.spots[c.key] - u * mc.data["rail"]).ravel() for c in mc.contacts if c.key in mc.spots]
            return np.concatenate([*out, 1e-3 * x[3 + len(cars):]])

        x0 = np.concatenate([np.zeros(3 + len(cars)), np.clip(q[cols], lim[:, 0] + 0.02, lim[:, 1] - 0.02)])
        wide = np.full(3 + len(cars), 1.5)
        best = least_squares(off, x0, bounds=(np.concatenate([-wide, lim[:, 0]]), np.concatenate([wide, lim[:, 1]])), max_nfev=200)
        return pose(np.round(best.x, 9))

    def nearest_arms(self, q: np.ndarray, before: np.ndarray) -> bool:
        """Write the shoulders of ``q`` the way nearest the keypose before, in place; True when one changed. A
        plane of elevation p, an elevation e and a rotation a are the same arm as p + 180, -e, a - 180. With the
        arm hanging (the end of a row) the solve may end on either, and the blend between two keyposes that
        write it differently swings the arm round."""
        changed = False
        for c in self.handle_contacts() + self.active_holds():
            cols = [self.model.qadr[f"{d}.{c.site[-1]}"] for d in ("gh_plane_of_elevation", "gh_elevation", "gh_axial_rot")]
            lim = np.radians([self.model.range_deg[f"{d}.{c.site[-1]}"] for d in ("gh_plane_of_elevation", "gh_elevation", "gh_axial_rot")])
            p, e, a = q[cols]
            turn = np.pi if p < before[cols[0]] else -np.pi
            other = np.array([p + turn, -e, a - turn])
            if np.all(other >= lim[:, 0]) and np.all(other <= lim[:, 1]) and \
                    np.abs(other - before[cols]).sum() < np.abs(q[cols] - before[cols]).sum():
                q[cols], changed = other, True
        return changed

    # ------------------------------------------------------------ rows, collisions

    def _machine_rows(self, b) -> list:
        out = []
        for mc in self.machines.values():
            out += (self._lever_rows if mc.lever else self._carriage_rows)(b, mc)
        return out

    def machine_frame(self, b, mc):
        """(origin (B, 3), rotation (B, 3, 3)) of a placed part's prop frame."""
        if mc.lever:
            axis, u, _, _ = self.lever_state(b, mc)
            return axis, machines.lever_rotation(mc.data, u)
        return self._origin(mc) + self.carriage_state(b, mc)[:, None] * mc.data["rail"], np.broadcast_to(np.eye(3), (b.size, 3, 3))

    def _origin(self, mc) -> np.ndarray:
        return mc.pads[mc.contacts[0].on]

    def machine_depths(self, b, P1, P2) -> list:
        """[(prop, part, (B, g) how deep each body proxy is in a part)] of the placed machines."""
        out = []
        for mc in self.machines.values():
            if not mc.placed:
                continue
            o, R = self.machine_frame(b, mc)
            if mc.lever:
                for part, _, (x0, x1), r in mc.solid["geoms"]:
                    u, v = (o + np.einsum("bij,j->bi", R, np.asarray(x, float)) for x in (x0, x1))
                    d = geometry.seg_dist_any(u[:, None], v[:, None], P1, P2)
                    out.append((mc.name, part, r + self.geom_r[None] - d))
                continue
            t = np.linspace(0.0, 1.0, 17)
            S = P1[:, :, None] + (P2 - P1)[:, :, None] * t[None, None, :, None] - (o - self._origin(mc))[:, None, None]
            for part, pad in sorted(mc.solid["solids"].items()):
                out.append((mc.name, part, self.geom_r[None] - pads_mod.box_sdf(
                    S, self._origin(mc) + np.asarray(pad["origin"]), np.asarray(pad["R"]), pad).min(axis=2)))
        return out

    def machine_allowance(self, name: str, part: str) -> np.ndarray:
        """(g,) how deep each body proxy may be in a part of this machine (gates.collision)."""
        def compute():
            mc = self.machines[name]
            out = np.full(len(self.geoms), float(th("collision", "prop_overlap_max_m")))
            for k, (_, seg) in enumerate(self.geoms):
                deep = collision_gate.contact_allowance(self.model, mc.data["kind"], mc.contacts, seg)
                if seg.startswith("hand") and part.startswith("handle") and deep is not None:
                    out[k] = np.inf                        # the grip's own rows put it there, as deep as the gate allows
                elif deep is not None:
                    out[k] = max(out[k], min(deep, machines_gate.part_limit(mc.data["kind"], part, mc.solid, seg, True)))
            return out
        return self._cached(f"machine:{name}.{part}", compute)

    def _machine_collision_rows(self, b, P1, P2, margin) -> list:
        out = []
        for name, part, depth in self.machine_depths(b, P1, P2):
            allow = self.machine_allowance(name, part)
            near = self._pick(f"machine:{name}.{part}", lambda: np.isfinite(allow) & (depth[0] > allow - 0.1))
            if near.any():
                out.append(self._le("P0", b, depth[:, near] - (allow[near] - margin)[None], "collision:machine"))
        return out

    # ------------------------------------------------------------ setting the machine

    def fix_machines(self, b, kp) -> bool:
        """Set every machine to the pose of the keypose just solved."""
        new = False
        for mc in self.machines.values():
            if mc.placed:
                continue
            (self._set_lever if mc.lever else self._set_carriage)(b, mc)
            mc.placed, new = True, True
            mc.solid = machines.geometry(mc.name, self.machine_config(mc))
        return new

    def reset_machines(self, q) -> bool:
        """Set the machines again to the pose the first keypose has settled on; True while that moves them."""
        b, moved = self.kin.batch(q, perturb=False), False
        for mc in self.machines.values():
            was = mc.numbers()
            mc.placed, mc.pads, mc.spots, mc.drive = False, {}, {}, mc.data["drive"]
            (self._set_lever if mc.lever else self._set_carriage)(b, mc)
            mc.placed = True
            mc.solid = machines.geometry(mc.name, self.machine_config(mc))
            by = float(np.abs(mc.numbers() - was).max())
            if by > RESET_M and mc.resets >= RESETS:
                raise MachineUnset(mc.name, by)
            mc.resets += 1
            moved = moved or by > RESET_M
        return moved

    def _set_lever(self, b, mc) -> None:
        from titere_motion.solver.problem import ProblemError

        axis, u, arm, ends = self.lever_state(b, mc)
        k = machines.PLANES[mc.data["turns"]][0]
        mc.axis = axis[0].copy()
        r = machines.arm_direction(mc.data, u)[0]
        reach = {s: float((e[0][0] - mc.axis) @ r) for s, e in ends.items()}
        mc.arm = float(arm[0]) if arm is not None else float(np.mean(list(reach.values())))
        mc.at = {s: float((e[0][0] - mc.axis) @ k) for s, e in ends.items()}
        t = np.cross(k, r)
        if mc.data["end"] == "handle":
            mc.handle = machines.lever_rotation(mc.data, u)[0].T @ machines.HANDLES[mc.cfg["handle"]]
            if "drives" in mc.cfg:
                way = machines.WAYS[mc.cfg["drives"]] * (np.array([-1.0, 1.0, 1.0]) if mc.data["sides"] == "R" else 1.0)
                if abs(float(way @ t)) < DRIVE_MIN:
                    raise ProblemError(f"props.{mc.name}.drives: {mc.cfg['drives']} is along the arm at the start, where the "
                                       "handle cannot go; name the way the stack pulls it")
                mc.drive = 1.0 if way @ t > 0 else -1.0
        elif mc.data["load_kg"]:
            into = -sum(e[2][0] for e in ends.values())
            mc.drive = 1.0 if into @ t > 0 else -1.0

    def _set_carriage(self, b, mc) -> None:
        for c in mc.contacts:
            if c.lock != "none":
                mc.spots[c.key] = self._spot(b, c)[0].copy()
            if c.on in mc.pads:
                continue
            # the middle of a pad: level with its locked contacts along it, on the midline
            n, pad = mc.normal(c), mc.data["pads"][c.on.split(".", 2)[2]]
            y = np.asarray(pad["R"])[:, 1]
            mates = [x for x in mc.contacts if x.on == c.on]
            pts = np.concatenate([self._pad_points(b, x)[0] for x in mates])
            plane = float(self._pad_plane(b, mc, c)[0])
            along = 0.5 * float((pts @ y).min() + (pts @ y).max())
            if "set_y_m" in mc.cfg and c.on == mc.contacts[0].on:
                mc.pads[c.on] = np.array([0.0, mc.cfg["set_y_m"], mc.cfg["set_z_m"]])
            else:
                mc.pads[c.on] = plane * n + along * y

    def machine_config(self, mc) -> dict:
        """The prop config of a machine set to its user: what the gates build it from."""
        cfg = {k: v for k, v in mc.cfg.items() if not k.startswith("set_")}
        if mc.lever:
            cfg.update({f"axis_{a}_m": float(v) for a, v in zip("xyz", mc.axis)}, arm_m=mc.arm, drive_sign=float(mc.drive),
                       **{f"at.{s}": v for s, v in mc.at.items()})
            if mc.handle is not None:
                cfg.update({f"handle_{a}": float(v) for a, v in zip("xyz", mc.handle)})
            return cfg
        o = self._origin(mc)
        cfg.update(rail_y_m=float(o[1]), rail_z_m=float(o[2]), drive_sign=float(mc.drive))
        for on, p in mc.pads.items():
            pad = on.split(".", 2)[2]
            cfg.update({f"pad.{pad}.y_m": float(p[1] - o[1]), f"pad.{pad}.z_m": float(p[2] - o[2])})
        return cfg

    def machine_track(self, frames: list) -> dict:
        """name -> (config, positions (n, 3), quaternions (n, 4)) of every machine over a solved rep."""
        from titere_motion.motion import compose
        out = {}
        for n, mc in self.machines.items():
            o, R = zip(*((x[0] for x in self.machine_frame(self.kin.batch(q, perturb=False), mc)) for q in frames))
            out[n] = (self.machine_config(mc), np.array(o), np.array([compose.mat2quat(r) for r in R]))
        return out

    # ------------------------------------------------------------ loads

    def machine_loads(self, q) -> list:
        """physics.machines.Load of every machine at pose ``q`` held still."""
        if not self.machines:
            return []
        b = self.kin.batch(q, perturb=False)
        return [self._load(b, mc) for mc in self.machines.values()]

    def _load(self, b, mc):
        mu = th("dynamics", "friction_mu")
        if not mc.lever:
            lo, hi = th("contact", "support_height_min_m"), th("contact", "support_height_max_m")
            out = []
            for c in mc.contacts:
                n = mc.normal(c)
                plane = float(self._pad_plane(b, mc, c)[0])
                out += [physics.Push(c.site, body, w, n, supports.pad_friction(self.model, c, mu, self.stands), mc.data["rail"]) for (body, _), w in
                        zip(self.model.patch(c.site), self._pad_points(b, c)[0]) if lo <= float(w @ n) - plane <= hi]
            return physics.Load(mc.name, out, machines.load_force(mc.data, float(self.carriage_state(b, mc)[0]), 1.0, mc.drive), 1.0)
        axis, u, arm, ends = self.lever_state(b, mc)
        r = machines.arm_direction(mc.data, u)[0]
        L = float(arm[0]) if arm is not None else float(np.mean([(e[0][0] - axis[0]) @ r for e in ends.values()]))
        L = max(L, 0.02)
        drive = mc.drive
        if mc.data["load_kg"] and not mc.placed:
            # not set yet: the way it will push
            t = np.cross(machines.PLANES[mc.data["turns"]][0], r)
            way = -sum(e[2][0] for e in ends.values()) if mc.data["end"] == "roller" else \
                machines.WAYS[mc.cfg["drives"]] * np.array([-1.0 if mc.data["sides"] == "R" else 1.0, 1.0, 1.0])
            drive = 1.0 if way @ t > 0 else -1.0
        out = []
        for c in mc.contacts:
            centre, p, n = (None if x is None else x[0] for x in ends[mc.side(c)])
            body = int(self.model.mj.site_bodyid[self.model.sites[c.site]])
            out.append(physics.Push(c.site, body, p, None if n is None else -n, 0.0, machines.motion_direction(mc.data, axis[0], p)))
        return physics.Load(mc.name, out, machines.load_force(mc.data, float(u[0]), L, drive), L)

    def machine_forces(self, b) -> list:
        """[(point (B, 3), force (B, 3))] of the least forces on the body that hold the machines still: each
        along the way its point moves, for the balance over the feet."""
        out = []
        for mc in self.machines.values() if not self.machine_carries() else ():
            if not mc.lever:
                continue                                       # a carriage's pads are supports of their own
            axis, u, arm, ends = self.lever_state(b, mc)
            need = self._load(b, mc).need
            if mc.data["plates_kg"]:
                need = np.array([machines.load_force(mc.data, float(x), mc.arm or 0.3, mc.drive) for x in u])[:, None]
            ways = [machines.motion_direction(mc.data, axis, e[1]) for e in ends.values()]
            total = sum(np.sum(w * w, axis=1, keepdims=True) for w in ways)
            out += [(e[1], need * w / total) for e, w in zip(ends.values(), ways)]
        return out

    # ------------------------------------------------------------ audit

    def audit_machines(self, b, i: int, add, P1, P2) -> None:
        """What the rows above could not meet on frame i, with the gates' thresholds (run.audit)."""
        slip, reach = th("contact", "slip_max_m"), th("contact", "grip_axis_distance_max_m")
        for mc in self.machines.values():
            if not mc.lever:
                u = float(self.carriage_state(b, mc)[0])
                for c in mc.contacts:
                    key = f"contact:{c.site}@{c.on}"
                    h = self._pad_points(b, c)[0] @ mc.normal(c) - float(self._pad_plane(b, mc, c)[0])
                    if c.lock != "none":
                        off = float(np.linalg.norm(self._spot(b, c)[0] - mc.spots[c.key] - u * mc.data["rail"], axis=1).max())
                        if off > slip:
                            add(key, "P0", "m", i, off - slip)
                    off = max(th("contact", "support_height_min_m") - h.min(), h.min() - th("contact", "support_height_max_m"))
                    if off > 0:
                        add(key, "P0", "m", i, float(off))
                continue
            axis, u, _, ends = self.lever_state(b, mc)
            r = machines.arm_direction(mc.data, u)[0]
            t = np.cross(machines.PLANES[mc.data["turns"]][0], r)
            R = machines.lever_rotation(mc.data, u)[0]
            for c in mc.contacts:
                key, s = f"contact:{c.site}@{c.on}", mc.side(c)
                v = ends[s][0][0] - axis[0]
                out, level = float(v @ r) - mc.arm, abs(float(v @ t))
                if mc.data["end"] == "handle":
                    off = float(np.linalg.norm([out, level, float(v @ R[:, 2]) - mc.at[s]]))
                    if off > reach:
                        add(key, "P0", "m", i, off - reach)
                    g = b.site_xmat[0, self.model.sites[f"grip_axis.{s}"]][[2, 5, 8]]
                    a = float(np.degrees(np.arccos(min(1.0, abs(float(g @ R @ mc.handle))))))
                    if a > th("contact", "grip_axis_angle_max_deg"):
                        add(key + ":axis", "P0", "deg", i, a - th("contact", "grip_axis_angle_max_deg"))
                    continue
                if level > reach:
                    add(key, "P0", "m", i, level - reach)
                z = abs(float((ends[s][1][0] - axis[0]) @ R[:, 2]) - mc.at[s]) - machines.threshold("roller_axial_max_m")
                if z > 0:
                    add(key + ":axial", "P0", "m", i, z)
                a = float(np.degrees(np.arcsin(min(1.0, abs(float(self._outward(b, c)[0] @ R[:, 2]))))))
                if a > machines.threshold("roller_turn_max_deg"):
                    add(key + ":turned", "P0", "deg", i, a - machines.threshold("roller_turn_max_deg"))
                if abs(out) > machines.threshold("roller_slide_max_m"):
                    add(key + ":slide", "P0", "m", i, abs(out) - machines.threshold("roller_slide_max_m"))
            if mc.data["joint"]:
                off = float(np.linalg.norm(machines.in_plane(mc.data, self._joint_centre(b, mc) - axis)[0]))
                if off > machines.threshold("joint_axis_max_m"):
                    add(f"contact:joint@prop.{mc.name}", "P0", "m", i, off - machines.threshold("joint_axis_max_m"))
        for name, part, depth in self.machine_depths(b, P1, P2):
            over = depth[0] - self.machine_allowance(name, part)
            k = int(np.argmax(over))
            if over[k] > 0:
                add(f"collision:prop.{name}|{self.geoms[k][1]}", "P0", "m", i, float(over[k]))
