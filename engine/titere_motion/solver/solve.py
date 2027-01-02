"""Priority differential IK on the canonical MuJoCo model (design sections 5.2 and 5.3).

Levels, highest first (a lower level is solved in the null space of every higher one, so it
can never undo them; hqp.solve):

  P0   contacts and non-penetration: locked support patches (every point of a 'full' lock
       on its anchor: position and orientation, so no heel or palm lifts; the site of a
       'position' lock on its anchor; the first keypose places them flat, at the params'
       offsets, fingers or toes forward within 30 deg), grips (the bar through both palm
       centres at the declared grip width, each hand's grip axis along it; a dumbbell on its
       palm), held props never into a body proxy (the barbell not into a thigh or shank at
       all: a hard inequality with a 2 mm margin) nor into each other (two dumbbells, with the
       same margin), proxies of segments without a contact no
       deeper into the floor or the mat, and proxy pairs no deeper into each other, than the
       collision gate allows (less a 2 mm margin), plates not into the floor; a foot, hand or
       knee without a contact clear of the floor and the pads
  P1   joint end stops and every anatomical limit of the ROM gate (palm-support condition
       included); on a transition frame, joint speed and joint acceleration of every hinge and
       of the root (pelvis position and orientation) under the geometry gate's caps between
       frames (each at 90 % of its cap; the root's per axis, so its norm stays inside too)
  P2   centre of mass of body and held props inside the support polygon by the balance
       gate's margin (plus a buffer), within the spec's tol_H of the midfoot (less a buffer) when
       the spec asks for it (an octagon inscribed in that circle), and, on a keypose, joint torque within
       capacity: the quasi-static active torque of every DOF and direction the capacity table
       judges (solver.torque: gravity, the held props' weight, support forces in friction
       pyramids, end stops; the dynamics gate's computation with the pose held still) at or
       under 95 % of the gate's fail line (mean + 2 SD)
  P3   first bilateral symmetry of symmetric specs and the alignment the posture declares
       (P3a), then the hard keypose targets (bounds; values without a weight below 1), each
       met within half the targets gate's tolerance, the bar path and, on a transition frame
       between two keyposes that bound the shoulder-blade set, every scapulothoracic DOF within
       its two keyposes' values (skeleton.SCAPULA_SET_MEASURES): an unreachable target
       can neither break the symmetry nor bend the posture
  P4   style: technique windows of the keypose, couplings (wrist under a flat palm or a
       loaded grip, pronation by grip type, scapulohumeral rhythm), and every hinge out of
       the outer 10 % of its range unless a higher rule needs it there (the wrist under a
       flat palm, the forearm rotation above it and the ankle and toes under a planted foot are
       left to their contact)
  objective  one weighted least-squares objective below every level: the weighted keypose
       targets (w < 1, each row scaled by sqrt(w)) and a weak posture prior (the posture seed
       for the first keypose, the previous keypose for the next ones, the two keyposes blended
       by the eased progress on a transition frame). A weighted target is a P3 target of the
       spec (design 5.2) that its weight declares negotiable: it is traded against keeping
       every joint near its prior, so an unreachable preference cannot drive the free joints to
       their anatomical limits. An unmet one is reported as a weighted P3 item that does not
       block (targets gate: WARN), never hidden. Whether it should sit in P3 and block is an
       open question for the owner.

KEYPOSE: each keypose is solved once, in order of first appearance, from a posture seed
(then from the previous keypose). The first one places the contacts (params give their
lateral and fore-aft positions, the solver the rest) and fixes their anchors for the rep.
PER-FRAME: each frame of a transition is re-solved warm-started from the previous frame,
with the keypose targets interpolated in target space by the phase's ease (the measured
values of the two solved keyposes; hard where either keypose has the target hard), P0-P3 as
on a keypose plus the joint and root trajectory rows, no torque rows and no P4 (the keyposes
carry the style) and the prior blended between the two keyposes, a fixed number of
iterations, no random seed.

Torque rows are keypose rows only. Bound on a transition frame (where the load passes its
largest lever arm between two keyposes that are within capacity), with only the frame's speed
and acceleration caps above them, they made the frame chatter: each frame swung the trunk as far
as the acceleration cap allowed to unload the joint, and the next swung it back (a 40 kg curl:
lumbar and thoracic flexion reversing about 20 deg within two frames, the pelvis at up to
59 m/s^2 with the feet locked). Between keyposes the torque is judged, not chased: the audit
lists a frame beyond the fail line (P2, blocking) and the dynamics gate adds the inertial part. Hold frames and the last frame of
each transition are the solved keypose itself, so a transition starts and ends exactly on
its keyposes.

Each iteration linearizes every row by finite differences on a batch of poses (kin.py) and
solves the levels in order (hqp.py: inequality-constrained least squares per level, exact
inequalities, the slack a level is left with frozen for the levels below).

Joint torque enters as a quasi-static keypose row (no velocities or accelerations: the solver
sees one pose at a time), so it bounds the static part only; the inertial part (up to 27 N m at
the shoulders in example_pushup's concentric phase) and contact-force equilibrium are not solver
rows. The dynamics gate judges both on the result with the full inverse dynamics, and a
failure there is reported, never hidden.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from mujoco import mju_quat2Mat as mujoco_quat2mat

from titere_motion import grip
from titere_motion import measures as measures_mod
from titere_motion import skeleton, tables
from titere_motion.model import arm_supports, bar_places, equipment, rolling, supports
from titere_motion.model import pads as pads_mod
from titere_motion.gates import collision as collision_gate
from titere_motion.gates import free_limbs
from titere_motion.gates import machines as machines_gate
from titere_motion.gates.common import th
from titere_motion.solver import bar_head_path, bar_seeds, geometry, hqp, settings
from titere_motion.solver.equipment_rows import HANDS_BUFFER_M, EquipmentRows, two_handed
from titere_motion.solver.kin import Kinematics
from titere_motion.solver.arm_rest_rows import ArmRestRows
from titere_motion.solver.machine_rows import MachineRows
from titere_motion.solver.support_rows import SupportRows
from titere_motion.solver.problem import ARM_MEASURES, STATIC_PAD_KINDS, Problem
from titere_motion.solver.torque import QuasiStatic

LEVEL = {name: i for i, name in enumerate(settings.LEVELS)}
DEG = np.pi / 180.0
SIDES = ("L", "R")
ANG = settings.ANGLE_SCALE_M_PER_RAD
# the lower bounds (deg) anatomical_limits version 3 opened: far above them a row keeps the old value, so a
# motion they never held is solved to the same numbers
LOW_BEFORE = {"shoulder_plane": -45.0, "knee_valgus": -20.0}
SURFACE_KINDS = ("floor",) + STATIC_PAD_KINDS


@dataclasses.dataclass
class Rows:
    level: str
    kind: str                  # eq | le
    J: np.ndarray              # (k, nv)
    r: np.ndarray              # (k,) residual at the pose: eq wants 0, le wants <= 0
    name: str
    w: float = 1.0


@dataclasses.dataclass
class Solution:
    frames: list               # qpos per frame
    keyposes: dict             # kp -> qpos
    anchors: dict
    measured: dict             # kp -> {target name: value in target units}
    items: list                # solver INFEASIBLE items
    diagnostics: dict


class Solver(ArmRestRows, EquipmentRows, MachineRows, SupportRows):
    def __init__(self, problem: Problem):
        self.p = problem
        self.model = problem.model
        self.kin = Kinematics(self.model)
        self.nv = self.kin.nv
        m = self.model.mj
        self.H = self.model.profile.stature_m
        # opt-in measures (skeleton.OPT_IN_MEASURES) the keypose targets name; measured and bounded
        self.extra_measures = skeleton.targeted_opt_in(problem.keyposes)
        self.anchors: dict = {}
        self._sel: dict = {}
        self._per_act: dict = {}
        self.init_supports()
        # proxies
        self.geoms = [(g, seg) for g, seg in self.model.body_geoms]
        self.geom_ids = np.array([g for g, _ in self.geoms], int)
        self.geom_half = np.array([m.geom_size[g][1] if m.geom_type[g] == 3 else 0.0 for g in self.geom_ids])
        self.geom_r = np.array([m.geom_size[g][0] for g in self.geom_ids])
        self.self_pairs = []
        for a in range(len(self.geoms)):
            for b in range(a + 1, len(self.geoms)):
                s1, s2 = self.geoms[a][1], self.geoms[b][1]
                if s1 == s2:
                    continue
                allowed, mx = collision_gate.self_allowance(s1, s2, problem.contacts)
                lim = th("collision", "self_overlap_max_m") if not allowed else mx
                if lim is not None:
                    self.self_pairs.append((a, b, float(lim)))
        self.self_pairs_arr = np.array([(a, b) for a, b, _ in self.self_pairs], int).reshape(-1, 2)
        self.self_lim = np.array([lim for _, _, lim in self.self_pairs])
        # contacts: supports (floor or a static pad), grips (palms on a barbell or a dumbbell) and
        # load-bearing contacts on a movable prop without a grip (the bar on the upper back)
        # (and palms gripping a static bar that carries the body, equipment_rows)
        self.holds = [c for c in problem.contacts if c.prop is not None and "holds" in self.model.props[c.prop].data]
        # (and arms or hands resting on the body itself, arm_rest_rows; and those on the moving part of a machine,
        # machine_rows)
        self.rests = [c for c in problem.contacts if arm_supports.on_body(c.on)]
        self.init_machines()
        rest = [c for c in problem.contacts if c not in self.machine_contacts]
        self.supports = [c for c in rest if self._is_support(c) and c not in self.holds and c not in self.tethers]
        self.grips = [c for c in rest if c.prop is not None and not self._is_support(c) and c.site.startswith("palm_center.")]
        self.bearing = [c for c in rest if c.prop is not None and not self._is_support(c) and not c.site.startswith("palm_center.")]
        # the prop held between both palms, and those held in one palm
        self.bar = next((pn for pn, cfg in problem.props.items() if cfg["kind"] == "barbell"
                         or two_handed(self.model.props[pn].data)), None)
        # what the bar is placed by: the palms, the crooks of the elbows or the place that bears it
        self.bar_holder = bar_places.holder(self.model, bar_places.bar_sites(problem.contacts, self.bar), self.bar) \
            if self.bar else None
        self.dumbbells = sorted(pn for pn, cfg in problem.props.items() if pn != self.bar and (
            cfg["kind"] == "dumbbell" or self.model.props[pn].data.get("hands") in SIDES))
        # every pad of a bench-like static prop (a flat bench's pad, an adjustable bench's seat and
        # backrest, a box, solid down to the floor): (prop, part, pad, world origin, world axes); a mat is a floor for the proxies
        self.pad_boxes = []
        for pn in sorted(problem.static_poses):
            pi = self.model.props[pn]
            if pi.kind not in STATIC_PAD_KINDS or pi.kind == "mat":
                continue
            pos, quat = problem.static_poses[pn]
            R = np.zeros(9)
            mujoco_quat2mat(R, np.asarray(quat, float))
            for part, pad in sorted(pi.data["pads"].items()):
                o, Rw = pads_mod.frame(pad, pos, R.reshape(3, 3))
                self.pad_boxes.append((pn, part, pad, o, Rw))
        self.surface_kinds = {c.on if c.on == "floor" else self.model.props[c.prop].kind for c in self.supports}
        self.anchored_at: dict = {}            # contact site -> keypose whose solve fixed its anchor
        self.act = frozenset(c.key for c in problem.contacts)     # contacts active on the pose being solved
        self.next_supports: list = []
        self.hinge_dof = np.array([self.model.dadr[n] for n in self.model.dof_names], int)
        self.hinge_q = np.array([self.model.qadr[n] for n in self.model.dof_names], int)
        rng = np.array([self.model.range_deg[n] for n in self.model.dof_names], float)
        self.end_lo, self.end_hi = rng[:, 0], rng[:, 1]
        # arms that swing from in front of the body to behind it: their elevation goes on below its end stop
        from titere_motion.solver import poses
        self.sagittal = poses.sagittal_arms(problem)
        behind = tables.load("model_geometry").get("sagittal_extension")
        for k, n in enumerate(self.model.dof_names):
            if behind and n[-1] in self.sagittal and n[:-2] == behind["dof"]:
                self.end_lo[k] = float(behind["min"])
        # hinges shaped by a support contact (the wrist under a flat palm, the ankle and toes
        # under a planted foot or toe): the contact and its coupling window place them, not the
        # comfort band
        shaped = set()
        for c in self.supports + self.pad_contacts():
            side = c.site.split(".")[-1]
            if c.site.startswith("palm_center."):
                shaped |= {f"wrist_flex.{side}", f"forearm_pro.{side}"}
            elif c.site.split(".")[0] in ("sole", "heel", "mt1_head", "mt5_head", "toe_tip",
                                             "forefoot", "instep", "foot_side", "heel_back"):
                shaped |= {f"ankle_dorsi.{side}", f"subtalar_inv.{side}", f"mtp_ext.{side}"}
        if problem.wrist_moves or self.bar and any(arm_supports.rests(c, problem.contacts) for c in problem.contacts):
            # the wrist moves the load, or the arms rest: with both hands on one bar the forearms turn with it
            shaped |= {f"{d}.{s}" for d in ("wrist_flex", "wrist_dev", "forearm_pro") for s in SIDES}
        loop = set()
        if self.bearing and (self.bar_holder.palms or self.bearing[0].site.startswith("elbow_crook.")):
            # a bar resting on the body and held in both hands closes a loop through the arms:
            # the bar's place on the back shapes the shoulders, elbows and wrists, not the comfort band
            loop = {f"{d}.{s}" for s in SIDES for d in (
                "scap_abduction", "scap_elevation", "scap_upward_rot", "scap_winging", "gh_plane_of_elevation",
                "gh_elevation", "gh_axial_rot", "elbow_flex", "forearm_pro", "wrist_flex", "wrist_dev")}
            shaped |= loop
        self.scap_names = [f"{d}.{s}" for s in SIDES for d in skeleton.SCAPULA_DOFS]
        self.loop_dofs = np.array(sorted(self.model.dadr[n] for n in loop), int)
        self.loop_q = np.array([self.model.qadr[n] for n in sorted(loop, key=lambda n: self.model.dadr[n])], int)
        self.contact_shaped = {k for k, n in enumerate(self.model.dof_names) if n in shaped}
        self.arm_pairs = [(self.model.dadr[n], self.model.dadr[n[:-2] + ".R"], self.model.qadr[n], self.model.qadr[n[:-2] + ".R"])
                          for n in self.model.dof_names if n.endswith(".L") and n.startswith(ARM_MEASURES)]
        self.pairs_lr = [(self.model.dadr[n], self.model.dadr[n[:-2] + ".R"], self.model.qadr[n],
                          self.model.qadr[n[:-2] + ".R"]) for n in self.model.dof_names if n.endswith(".L")
                         and not (problem.arms_differ and n[:-2] in grip.ARM_DOFS)]
        self.torque = QuasiStatic(self)
        self.damping_weights = np.ones(self.nv)
        for n in self.model.dof_names:
            for key, w in settings.DAMPING_WEIGHTS.items():
                if n.startswith(key):
                    self.damping_weights[self.model.dadr[n]] = w

    # ------------------------------------------------------------ active contacts

    def set_active(self, act, next_supports=()) -> None:
        """The contacts active on the pose about to be solved (keys site@on), and the sets that carry
        the body on the transitions next to it (Problem.transition_supports)."""
        self.act = frozenset(act)
        self.next_supports = list(next_supports)

    def active_supports(self) -> list:
        return [c for c in self.supports if c.key in self.act]

    def active_grips(self) -> list:
        return [c for c in self.grips if c.key in self.act]

    def active_bearing(self) -> list:
        return [c for c in self.bearing if c.key in self.act]

    def bar_held(self) -> bool:
        """The barbell is carried by the body on this pose (a grip or a load-bearing contact)."""
        return bool(self.bar) and any(c.prop == self.bar for c in self.active_grips() + self.active_bearing())

    def _cached(self, name, compute):
        key = (name, self.act, tuple(self.next_supports))
        if key not in self._per_act:
            self._per_act[key] = compute()
        return self._per_act[key]

    @property
    def palm_on_support(self) -> dict:
        return self._cached("palm_on_support", lambda: {
            s: any(c.site == f"palm_center.{s}" for c in self.active_supports()) for s in SIDES})

    @property
    def allowed(self) -> dict:
        return self._cached("allowed", lambda: {k: self._allowed_segments(k)
                                                for k in SURFACE_KINDS})

    @property
    def allowed_depth(self) -> dict:
        """kind -> {segment: how deep it may enter (m)} for allowed segments whose allow-list entry
        has a max_overlap_m (the others enter freely while their contact is scheduled)."""
        return self._cached("allowed_depth", lambda: {k: self._allowed_segments(k, depth=True)
                                                      for k in SURFACE_KINDS})

    @property
    def limits(self) -> list:
        return self._cached("limits", self._limit_table)

    # ------------------------------------------------------------ setup helpers

    def _is_support(self, c) -> bool:
        return c.on == "floor" or not arm_supports.on_body(c.on) and not self.model.props[c.prop].movable

    def _allowed_segments(self, kind: str, depth: bool = False):
        """The segments an active support on a surface of this kind lets in (gates.collision.
        contact_allowance), or with ``depth`` how deep, for those with a limit."""
        on = [c for c in self.active_supports()
              if ("floor" if c.on == "floor" else self.model.props[c.prop].kind) == kind]
        deep = {seg: collision_gate.contact_allowance(self.model, kind, on, seg) for seg in self.model.segments}
        if depth:
            # a full lock places its own segment, and with it how deep it lies: a row for that depth can
            # only steer the way there (the collision gate judges it)
            placed = {self.model.site_segment(c.site) for c in on if c.lock == "full"}
            return {seg: d for seg, d in deep.items() if d is not None and np.isfinite(d) and seg not in placed}
        return {seg for seg, d in deep.items() if d is not None}

    @property
    def foot_limits(self) -> list:
        """The knee over its foot, (measure name, lo, hi), for each foot that stands: kept apart from
        ``limits`` so a pose nowhere near it is solved as before the limit existed."""
        def rows():
            lim = tables.limit("knee_over_foot")
            on = {c.site for c in self.active_supports()}
            return [(f"knee_over_foot.{s}", float(lim["min"]), float(lim["max"])) for s in SIDES
                    if on & {f"sole.{s}", f"forefoot.{s}"}]
        return self._cached("foot_limits", rows)

    def limit_low(self, nm: str, lo: float, meas: dict):
        """The lower bound of a measure on these poses: ``lo``, or where the limit opens with the pose
        (tables.lower_bound: the plane of elevation of a low arm)."""
        lim = tables.limit(nm[:-2]) if nm[-2:] in (".L", ".R") else None
        if not lim or "opens" not in lim:
            return lo
        return tables.lower_bound(nm[:-2], lim, meas[f"{lim['opens']['below']}{nm[-2:]}"])

    def _limit_table(self) -> list:
        """(measure name, lo, hi, palm side or None) of every degree measure the ROM gate bounds."""
        out = []
        for base, spec in skeleton.MEASURES.items():
            if base == "knee_over_foot":            # foot_limits
                continue
            if spec["unit"] != "deg" or (base in skeleton.OPT_IN_MEASURES and base not in self.extra_measures):
                continue
            names = [base] if base in skeleton.UNSIDED_MEASURES \
                else [f"{base}.{s}" for s in SIDES]
            for nm in names:
                side = nm.split(".")[1] if "." in nm else None
                # a palm about to lift, or just down, keeps the wrist inside the limit of a free hand
                # already: the wider one under body weight ends with the contact
                stays = all(any(c.site == f"palm_center.{side}" and c.key in act for c in self.supports)
                            for act in self.next_supports)
                cond = "palm_support" if base in ("wrist_flex", "wrist_ext") and side and self.palm_on_support[side] \
                    and stays else None
                lim = tables.limit(base, cond)
                if lim is None:
                    lim = tables.own_range(base)
                if lim is None:
                    hit = tables.orientation_range(base, self.p.posture)
                    if hit is None:
                        continue
                    lim = hit[1]
                if base == "body_incl" and bar_seeds.own_start(self):
                    # a line's angle to the horizontal cannot pass 90 deg, but the solver's margin inside that
                    # bound can bind: it kept an upright body 0.25 deg off the vertical, and with it the balance.
                    # Only for the specs that start from bar_seeds: the others keep the curves they have
                    continue
                rng = spec.get("range")
                if rng is not None and lim["min"] <= rng[0] and lim["max"] >= rng[1]:
                    # a sanity range spanning everything the measure can take cannot bind: no row
                    continue
                if base == "body_incl" and (lim["min"], lim["max"]) == (-90, 90) and self.p.posture_entry().get("start"):
                    # the same for a line's inclination, within +-90 by definition. The margin inside it
                    # kept the shoulders from passing over the ankles: a squat stopped there, then jumped.
                    # (The older postures keep the row: their compiled motions stay as they are)
                    continue
                out.append((nm, float(lim["min"]), float(lim["max"])))
        return out

    def surface_z(self, c) -> float:
        """Height of the prop a support contact is on (its origin: a pad's top, an adjustable
        bench's seat top), 0 on the floor: the support surface the measures use."""
        if c.on == "floor" or self.rounded(c) is not None and self.model.props[c.prop].kind == "ball":
            return 0.0
        return float(self.p.static_poses[c.prop][0][2])

    def support_frame(self, c):
        """(pad, world origin, world axes) of the static pad a support contact is on; None on the
        floor."""
        if c.on == "floor":
            return None
        on = self.rounded(c)
        if on is not None:                   # a round support: its top, level
            top = on[1] + (np.array([0.0, 0.0, on[0]["radius_m"]]) if on[0]["kind"] == "sphere" else 0.0)
            return {"origin": (0.0, 0.0, 0.0), "R": np.eye(3), "width_m": np.inf, "length_m": np.inf}, top, np.eye(3)
        key = ("frame", c.on)
        if key not in self._per_act:
            pi = self.model.props[c.prop]
            _, pad = pads_mod.pad_of(pi.data, c.on.split(".", 2)[2] if c.on.count(".") >= 2 else None)
            pos, quat = self.p.static_poses[c.prop]
            R = np.zeros(9)
            mujoco_quat2mat(R, np.asarray(quat, float))
            o, Rw = pads_mod.frame(pad, pos, R.reshape(3, 3))
            self._per_act[key] = (pad, o, Rw)
        return self._per_act[key]

    def support_heights(self, c, pts) -> np.ndarray:
        """Height (m) of world points (..., 3) above a support contact's surface, along its normal."""
        on = self.rounded(c)
        if on is not None:
            return supports.height(*on, pts)
        f = self.support_frame(c)
        if f is None:
            return pts[..., 2]
        pad, o, R = f
        if pads_mod.is_identity(pad) and np.array_equal(R, np.eye(3)):
            return pts[..., 2] - self.surface_z(c)
        return (pts - o) @ R[:, 2]

    def roll_points(self, b, c, act):
        """((B, 2, 3) points, (B,) whether, (B,) bend) where the round of the back beside a support contact's patch
        touches its surface (model.rolling), with the contacts ``act`` active; None for one that has none."""
        entry = rolling.entry_of(c.site, c.on, {(x.site, x.on) for x in self.supports if x.key in act})
        if entry is None:
            return None
        f = self.support_frame(c)
        return rolling.points(self.model, entry, b.points, lambda p: self.support_heights(c, p),
                              np.array([0.0, 0.0, 1.0]) if f is None else f[2][:, 2])

    def pad_excess(self, c, pts) -> np.ndarray:
        """(..., 2k) how far world points (..., k, 3) lie outside the rectangle of the pad a
        support contact is on, across and along it (<= 0 on the pad)."""
        on = self.rounded(c)
        if on is not None:
            return supports.overhang(*on, pts)
        pad, o, R = self.support_frame(c)
        if pads_mod.is_identity(pad) and np.array_equal(R, np.eye(3)):
            cx, cy = o[:2]
            return np.concatenate([np.abs(pts[..., 0] - cx) - 0.5 * pad["width_m"],
                                   np.abs(pts[..., 1] - cy) - 0.5 * pad["length_m"]], axis=-1)
        loc = (pts - o) @ R
        return np.concatenate([np.abs(loc[..., 0]) - 0.5 * pad["width_m"],
                               np.abs(loc[..., 1]) - 0.5 * pad["length_m"]], axis=-1)

    # ------------------------------------------------------------ batch quantities

    def grip_frame(self, b):
        """Bar centre (B, 3), axis (B, 3) through both palm centres (left minus right) and their distance (B,);
        through what holds the bar when the palms do not (model.bar_places.Holder)."""
        if self.bar_holder is None or self.bar_holder.palms:
            pl = b.site_xpos[:, self.model.sites["palm_center.L"]]
            pr = b.site_xpos[:, self.model.sites["palm_center.R"]]
        else:
            pl, pr = (b.points(body, local) for body, local in self.bar_holder.points)
        ax = pl - pr
        n = np.linalg.norm(ax, axis=1, keepdims=True)
        return 0.5 * (pl + pr), ax / n, n[:, 0]

    def system_com(self, b) -> np.ndarray:
        com = self.kin.com(b)
        tot = self.kin.total_mass
        acc = com * tot
        if self.bar_held():
            mass = self.model.props[self.bar].mass_kg
            acc = acc + mass * self.prop_mass_centre(b, self.bar, self.grip_frame(b)[0])
            tot += mass
        for dn in self.dumbbells:
            side = next((c.site.split(".")[1] for c in self.active_grips() if c.prop == dn), None)
            if side:
                mass = self.model.props[dn].mass_kg
                acc = acc + mass * self.prop_mass_centre(b, dn, b.site_xpos[:, self.model.sites[f"palm_center.{side}"]])
                tot += mass
        return acc / tot

    def prop_value(self, b, name: str) -> np.ndarray:
        m = skeleton.PROP_TARGET.match(name)
        prop, axis = m.group(1), m.group(2)
        if prop == self.bar:
            c, a, _ = self.grip_frame(b)
            if axis == "tilt":
                return np.degrees(np.arcsin(np.clip(np.abs(a[:, 2]), 0.0, 1.0)))
            return c[:, "xyz".index(axis)]
        if prop in self.dumbbells and axis != "tilt":
            side = self.dumbbell_side(prop)
            if side is not None:
                return b.site_xpos[:, self.model.sites[f"palm_center.{side}"], "xyz".index(axis)]
        if prop in self.p.static_poses:
            pos = self.p.static_poses[prop][0]
            return np.full(b.size, 0.0 if axis == "tilt" else float(pos["xyz".index(axis)]))
        raise ValueError(f"target {name}: prop {prop} is not placed by the solver")

    def dumbbell_side(self, prop: str) -> str | None:
        """The side whose palm holds this dumbbell on the pose being solved (None: not held)."""
        return next((c.site.split(".")[1] for c in self.active_grips() if c.prop == prop), None)

    def target_values(self, b, meas: dict, name: str) -> list:
        """[(row name, (B,) value in target units)] for a target (both sides when unsided)."""
        if name.startswith("prop."):
            return [(name, self.prop_value(b, name))]
        base = skeleton.measure_of(name)
        if base in meas or name in meas:
            v = meas[name]
            if skeleton.MEASURES[base]["unit"] == "H":
                v = v * self.H
            return [(name, v)]
        out = []
        for s in SIDES:
            v = meas[f"{name}.{s}"]
            if skeleton.MEASURES[base]["unit"] == "H":
                v = v * self.H
            out.append((f"{name}.{s}", v))
        return out

    def held_parts(self, b) -> list:
        """[(name, end a (B, 3), end b (B, 3), radius, prop kind, gripping side or None, shape)] of
        the parts of every held movable prop: a capsule, or a cylinder (a dumbbell head: its axis
        from a to b and its radius; see held_distances). Barbell plates lie beyond the hands and
        are left to the collision gate."""
        out = []
        general = self.held_general()
        for n in general:
            out += self.general_parts(b, n)
        if self.bar_held() and self.bar not in general:
            c, a, _ = self.grip_frame(b)
            for part, kind, geom, size in self.model.props[self.bar].data["geoms"]:
                if kind != "capsule":
                    continue
                (x0, _, _), (x1, _, _) = geom
                out.append((f"prop.{self.bar}.{part}", c + x0 * a, c + x1 * a, size, "barbell", None, "capsule"))
        for dn in self.dumbbells:
            side = next((c.site.split(".")[1] for c in self.active_grips() if c.prop == dn), None)
            if side is None or dn in general:
                continue
            c = b.site_xpos[:, self.model.sites[f"palm_center.{side}"]]
            a = b.site_xmat[:, self.model.sites[f"grip_axis.{side}"]][:, [2, 5, 8]]
            for part, kind, geom, size in self.model.props[dn].data["geoms"]:
                x0, x1 = geom[0][0], geom[1][0]
                out.append((f"prop.{dn}.{part}", c + x0 * a, c + x1 * a, size, "dumbbell", side, kind))
        return out

    def held_distances(self, parts, P1, P2) -> np.ndarray:
        """(B, k, g) signed distance (m, negative: overlap) of each held part to each body proxy,
        capsule to capsule: a cylinder (a dumbbell head) as the capsule on its whole axis with its
        radius, which contains it (a conservative distance, kept so a dumbbell passing the thighs
        keeps its room), except against the gripping side's forearm, where it is the solid
        cylinder's: the least of the cylinder's signed distance field at 33 points along the
        forearm proxy's axis, less its radius (convex along a segment, so the sampled least is
        within a fraction of a millimetre). The capsule reaches the head's radius beyond each flat
        face, back over the hand onto that forearm: heads of a radius about the handle's
        half-length held the wrist on its row on every frame, and the frames chattered, where the
        collision gate measured several centimetres of clearance."""
        pa = np.stack([p[1] for p in parts], axis=1)          # (B, k, 3)
        pb = np.stack([p[2] for p in parts], axis=1)
        pr = np.array([p[3] for p in parts])
        d = geometry.seg_dist(pa[:, :, None], pb[:, :, None], P1[:, None], P2[:, None]) \
            - pr[None, :, None] - self.geom_r[None, None]           # (B, k, g)
        own = [k for k, p in enumerate(parts) if "hands" in self.model.props[p[0].split(".")[1]].data]
        if own:
            d[:, own] = geometry.seg_dist_any(pa[:, own, None], pb[:, own, None], P1[:, None], P2[:, None]) \
                - pr[None, own, None] - self.geom_r[None, None]
            S = None
            for k in own:                    # a dumbbell held in both hands: its heads as the cylinders they are
                if parts[k][6] == "cylinder":
                    S = P1[:, :, None] + (P2 - P1)[:, :, None] * np.linspace(0.0, 1.0, 33)[:, None] if S is None else S
                    d[:, k] = geometry.cylinder_sdf(S, pa[:, k], pb[:, k], pr[k]).min(axis=2) - self.geom_r[None]
        t = np.linspace(0.0, 1.0, 33)
        for k, p in enumerate(parts):
            if p[6] != "cylinder" or p[5] is None:
                continue
            fore = [j for j, (_, seg) in enumerate(self.geoms) if seg in (f"ulna.{p[5]}", f"radius.{p[5]}")]
            if not fore:
                continue
            S = P1[:, fore, None] + (P2 - P1)[:, fore, None] * t[None, None, :, None]   # (B, f, 33, 3)
            a, b_, r = pa[:, k], pb[:, k], pr[k]
            axis = b_ - a
            h = 0.5 * np.linalg.norm(axis, axis=1)                                     # (B,)
            u = axis / (2.0 * h[:, None])
            q = S - (0.5 * (a + b_))[:, None, None]
            x = np.einsum("bgtj,bj->bgt", q, u)
            radial = np.linalg.norm(q - x[..., None] * u[:, None, None], axis=-1)
            dd = np.stack([radial - r, np.abs(x) - h[:, None, None]], axis=-1)
            sdf = np.minimum(dd.max(axis=-1), 0.0) + np.linalg.norm(np.maximum(dd, 0.0), axis=-1)
            d[:, k, fore] = sdf.min(axis=2) - self.geom_r[fore][None]
        return d

    def prop_pairs(self, parts) -> list:
        """[(i, j)] of the held parts on two different props (one dumbbell's head against the
        other's): solids that may never pass through each other."""
        prop = [p[0].split(".")[1] for p in parts]
        return [(i, j) for i in range(len(parts)) for j in range(i + 1, len(parts))
                if prop[i] != prop[j] and "line" not in (parts[i][4], parts[j][4])]

    def prop_pair_distances(self, parts, pairs) -> np.ndarray:
        """(B, len(pairs)) signed distance (m, negative: overlap) of each pair of held parts on two
        different props, solid to solid (geometry.part_distance: the heads as the cylinders they are)."""
        return np.stack([geometry.part_distance((parts[i][1], parts[i][2], parts[i][3], parts[i][6]),
                                                (parts[j][1], parts[j][2], parts[j][3], parts[j][6]))
                         for i, j in pairs], axis=1)

    def prop_limits(self, parts) -> np.ndarray:
        """(parts, body proxies) allowed overlap: 0 for a barbell part against a thigh, a shank or the
        head, inf for the hand gripping it, the collision gate's prop overlap otherwise."""
        lim = np.full((len(parts), len(self.geoms)), th("collision", "prop_overlap_max_m"))
        # the segment a load-bearing contact rests the bar on (the thorax under the upper back)
        borne = {self.model.site_segment(c.site) for c in self.active_bearing()}
        # on the upper back the patch alone says how the bar lies; on the places of bar_places the trunk's proxy
        # may not go deeper than the gate allows either
        own = [c for c in self.active_bearing() if c.site != bar_places.UPPER_BACK]
        for i, (name, _, _, _, kind, side, _) in enumerate(parts):
            if kind == "line":
                self.line_limits(name, lim[i])
                continue
            for k, (_, seg) in enumerate(self.geoms):
                base, sside = (seg.split(".") + [None])[:2]
                policy = collision_gate.barbell_policy(seg) if kind == "barbell" else None
                if policy is not None:
                    lim[i, k] = th("collision", policy)
                elif base == "hand" and (side is None or sside == side):
                    lim[i, k] = np.inf
                elif kind == "barbell" and seg in borne:
                    most = collision_gate.contact_allowance(self.model, "barbell", own, seg) if own else np.inf
                    lim[i, k] = np.inf if most is None else most
                elif kind == "dumbbell":
                    never = collision_gate.dumbbell_limit(self.model.props[name.split(".")[1]].data, seg)
                    lim[i, k] = lim[i, k] if never is None else never
        return lim

    def measures(self, b) -> dict:
        surf = np.zeros(b.size)
        for c in self.active_supports():
            surf = np.maximum(surf, self.surface_z(c))
        # the shoulder plane is bounded from half the elevation at which the ROM gate starts
        # judging it, so an arm rising through that elevation is already inside its range
        return measures_mod.compute(self.model, b.xpos, b.xmat, b.joints, surf,
                                    plane_min_elevation_deg=0.5 * th("rom", "shoulder_plane_min_elevation_deg"),
                                    extra=self.extra_measures)

    # ------------------------------------------------------------ rows

    def _pick(self, key, compute):
        """A row selection fixed for one solve round (SLSQP needs constant constraint sizes)."""
        if key not in self._sel:
            self._sel[key] = compute()
        return self._sel[key]

    def rows(self, q, mode: dict) -> list:
        self._mode_com, self._mode_kp = mode.get("com"), mode.get("kp")
        self._handover = mode.get("handover")
        self._mode_prior = mode.get("prior")
        self._mode_prev = mode.get("prev") if mode.get("kp") is None else None
        b = self.kin.batch(q)
        meas = self.measures(b)
        out = []
        out += self._contact_rows(b)
        out += self._penetration_rows(b)
        out += self._free_limb_rows(b, mode)
        out += self._limit_rows(q, b, meas, mode)
        out += self._balance_rows(b)
        if mode.get("kp") is not None and not mode.get("fit"):
            out += self._torque_rows(b)          # keypose rows only (module docstring)
        out += self._target_rows(b, meas, mode)
        out += self._style_rows(q, b, meas, mode)
        return out

    def _eq(self, level, b, r, name, w=1.0):
        r0, J = b.jac(r)
        return Rows(level, "eq", J, r0, name, w)

    def _le(self, level, b, r, name, w=1.0):
        r0, J = b.jac(r)
        return Rows(level, "le", J, r0, name, w)

    def is_placing(self, c) -> bool:
        """A contact is placed (params' offsets, flat, direction) until its anchor is fixed."""
        return c.anchor not in self.anchors

    def _contact_rows(self, b) -> list:
        out = []
        for c in self.active_supports():
            if self.unset(c):
                continue                     # a roller goes where the legs are, once they are there
            key = f"contact:{c.site}@{c.on}"
            patch = self.model.patch(c.site)
            pts = np.stack([b.points(body, local) for body, local in patch], axis=1)     # (B, k, 3)
            hgt = self.support_heights(c, pts)                                           # (B, k)
            site = b.site_xpos[:, self.model.sites[c.site]]
            if c.lock == "none":
                # touching only: no point below the surface, the lowest one on it (no anchor)
                if self.rounded(c) is not None:
                    hgt = np.concatenate([hgt, self.support_heights(c, site[:, None])], axis=1)
                low = self._pick(f"lowest:{c.site}", lambda: self._touching(c, patch, hgt[0]))
                out.append(self._eq("P0", b, hgt[:, low:low + 1], key))
            elif self.is_placing(c):
                if c.lock == "full":
                    out.append(self._eq("P0", b, hgt, key))
                    d = self._direction(c.site, pts)
                    if d is not None:
                        # fingers (or toes) forward, -Y, within the orientation tolerance
                        band = np.sin(np.radians(settings.ORIENT_TOLERANCE_DEG))
                        out.append(self._le("P0", b, np.stack([d[:, 0] - band, -d[:, 0] - band, d[:, 1]], axis=1),
                                            key + ":orient"))
                else:
                    out.append(self._eq("P0", b, self.support_heights(c, site[:, None])[:, 0:1], key))
                pl = self.p.placement.get(c.anchor, {})
                for k, ax in (("x", 0), ("y", 1)):
                    if k in pl:
                        out.append(self._eq("P0", b, site[:, ax:ax + 1] - pl[k], key + f":{k}"))
                if "yaw" in pl and c.lock == "full":
                    # the patch's long direction turned out by the declared angle (toe_out)
                    d = self._direction(c.site, pts)
                    out.append(self._eq("P0", b, ANG * (d[:, 0:1] - np.sin(np.radians(pl["yaw"]))), key + ":yaw"))
            else:
                a = self.anchors[c.anchor]
                if c.lock == "full":
                    out.append(self._eq("P0", b, (pts - a[None]).reshape(b.size, -1), key))
                else:
                    out.append(self._eq("P0", b, site - a[None], key))
            if c.lock != "full":
                out.append(self._le("P0", b, -hgt, key + ":above"))
                out += self._ball_side(b, c, site, key)
                if c.lock == "position" and self.p.posture_entry().get("start"):
                    # the side of the body the site is on faces the surface (the contact gate's facing)
                    out.append(self._le("P0", b, ANG * (np.cos(np.radians(
                        th("contact", "support_facing_max_deg") - settings.FACING_MARGIN_DEG))
                        - self.facing(b, c))[:, None], key + ":facing"))
            if c.prop is not None:
                out.append(self._le("P0", b, self.pad_excess(c, pts), key + ":on_pad"))
        grips = self.active_grips()
        if self.bar and any(c.prop == self.bar for c in grips):
            key = f"contact:grip@prop.{self.bar}"
            c, a, n = self.grip_frame(b)
            if self.p.grip_half_width_m is not None:
                out.append(self._eq("P0", b, (n - 2.0 * self.p.grip_half_width_m)[:, None], key + ":width"))
            for s in SIDES if "hands" not in self.model.props[self.bar].data else ():
                g = b.site_xmat[:, self.model.sites[f"grip_axis.{s}"]][:, [2, 5, 8]]
                name = f"contact:palm_center.{s}@prop.{self.bar}.shaft:axis"
                if self.p.grip_oblique_deg:
                    # the bar may lie obliquely across the palm, up to the declared angle
                    most = np.sin(np.radians(self.p.grip_oblique_deg - settings.LIMIT_MARGIN_DEG))
                    out.append(self._le("P0", b, ANG * (np.linalg.norm(np.cross(g, a), axis=1) - most)[:, None], name))
                    continue
                if self.slants():
                    off = np.linalg.norm(np.cross(g, a), axis=1)[:, None]
                    out.append(self._le("P0", b, ANG * (off - np.sin(np.radians(settings.RESTING_ARMS_SLANT_DEG))), name))
                    continue
                out.append(self._eq("P0", b, ANG * np.cross(g, a), name))
            if self.centred_bar and f"grip@prop.{self.bar}" not in self.anchors:
                out.append(self._eq("P0", b, c[:, 0:1], key + ":centre"))
        out += self._bearing_rows(b)
        out += self._held_rows(b)
        out += self._hold_rows(b)
        out += self._tether_rows(b) + self._even_rows(b)
        out += self._machine_rows(b)
        out += self._rest_rows(b)
        return out

    def slants(self) -> bool:
        """Whether what both hands hold may slant across the palms (settings.RESTING_ARMS_SLANT_DEG)."""
        return bool(self.p.wrist_moves or self.rests or self.pad_rests())

    @property
    def centred_bar(self) -> bool:
        """Whether the first keypose puts what both hands hold on the world's midline: in a symmetric spec, whose
        symmetry keeps it there. Uneven feet decide where the body stands, and the bar is where the body is: held
        to the midline there, a lifter over one foot leaned 10 deg sideways to reach it, and once its
        anchor was fixed the row was gone and the bar slid some millimetres back (the bar is centred on the
        back instead: _bearing_rows). The two strands of a band hold each hand by itself: no middle to place."""
        return self.p.symmetric and not self.model.props[self.bar].data.get("strands")

    def bar_frame(self, b):
        """Barbell centre (B, 3) and rotation (B, 3, 3), columns the bar's x (axis, left minus
        right palm), y, z (its roll, from the hands' mean long axis): the frame
        compose.bar_between_palms gives the bar, in which the gates judge slip on the bar."""
        c, x, _ = self.grip_frame(b)
        bodies = [self.model.segments[f"hand.{s}"] for s in SIDES] if self.bar_holder is None else self.bar_holder.roll
        ref = sum(b.xmat[:, body].reshape(-1, 3, 3)[:, :, 2] for body in bodies)
        z = ref - np.sum(ref * x, axis=1, keepdims=True) * x
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        y = np.cross(z, x)
        return c, np.stack([x, y, z], axis=2)

    def _bearing_points(self, b, c):
        """(B, k, 3) world patch points of a load-bearing contact, their distance (B, k) to the
        shaft's surface, and their coordinates (B, k, 3) in the bar frame."""
        pts = np.stack([b.points(body, local) for body, local in self.model.patch(c.site, bearing=True)], axis=1)
        cen, R = self.bar_frame(b)
        rel = pts - cen[:, None]
        x = R[:, :, 0]
        along = np.sum(rel * x[:, None], axis=2)
        radial = rel - along[..., None] * x[:, None]
        r = self.model.props[self.bar].data["geoms"][0][3]            # the shaft
        dist = np.linalg.norm(radial, axis=2) - r
        loc = np.einsum("bji,bkj->bki", R, rel)
        return pts, dist, loc

    def _bearing_rows(self, b) -> list:
        """P0 for a load-bearing contact on the barbell (bar on the upper back): placed, the two
        patch points nearest the bar's side of the patch (its upper edge) touch the shaft (a few
        mm above it, inside the contact band) and no patch point enters it; anchored, every patch
        point keeps its place in the bar's frame (lock full: the bar neither rolls nor slides)."""
        out = []
        for c in self.active_bearing():
            key = f"contact:{c.site}@{c.on}"
            pts, dist, loc = self._bearing_points(b, c)
            if self.is_placing(c):
                top = self._pick(f"bearing:{c.site}", lambda: self._upper_edge(c))
                out.append(self._eq("P0", b, dist[:, top] - settings.BEARING_CLEARANCE_M, key))
                out.append(self._le("P0", b, -dist, key + ":above"))
                if not self.p.symmetric and c.site[-2:] not in (".L", ".R"):
                    # the middle of the bar on the middle of the back
                    out.append(self._eq("P0", b, loc[:, :, 0].mean(axis=1)[:, None], key + ":centred"))
                # the bar rests on top of the shelf: the line from the patch's upper edge to the
                # bar's axis within BEARING_TILT_DEG of the place's normal, the segment's long axis on the
                # upper back (a bar placed behind the shoulders would hang from the hands by friction instead)
                up = self.bearing_up(b, c)
                cen = self.grip_frame(b)[0]
                off = cen - pts[:, top].mean(axis=1)
                lift = np.sum(off * up, axis=1)
                r = self.model.props[self.bar].data["geoms"][0][3] + settings.BEARING_CLEARANCE_M
                if c.site != bar_places.UPPER_BACK:
                    # the angle itself, across the bar: a height alone let a bar too far from its place pass as on it
                    ax = self.grip_frame(b)[1]
                    off, up = (v - np.sum(v * ax, axis=1, keepdims=True) * ax for v in (off, up))
                    lift, r = np.sum(off * up, axis=1), np.linalg.norm(off, axis=1) * np.linalg.norm(up, axis=1)
                tilt = self.bearing_tilt(c) - settings.BEARING_TILT_MARGIN_DEG
                out.append(self._le("P0", b, (np.cos(np.radians(tilt)) * r - lift)[:, None], key + ":on_top"))
            else:
                out.append(self._eq("P0", b, (loc - self.anchors[c.site][None]).reshape(b.size, -1), key))
        return out

    @staticmethod
    def bearing_tilt(c) -> float:
        """How far (deg) from a bar place's normal the bar may sit when it is placed."""
        return settings.BEARING_TILT_DEG if c.site == bar_places.UPPER_BACK else bar_places.rest()["tilt_max_deg"]

    def bearing_up(self, b, c) -> np.ndarray:
        """(B, 3) world direction from the skin of a bar place to the axis of a bar resting on it."""
        seg = self.model.patch(c.site, bearing=True)[0][0]
        R = b.xmat[:, seg].reshape(-1, 3, 3)
        return R[:, :, 2] if c.site == bar_places.UPPER_BACK else R @ self.model.bar_normal(c.site)

    def _upper_edge(self, c) -> np.ndarray:
        """Indices of the patch points on the patch's upper edge (highest in the segment frame)."""
        z = np.array([local[2] for _, local in self.model.patch(c.site, bearing=True)])
        return np.flatnonzero(z >= z.max() - 1e-9)

    def facing(self, b, c) -> np.ndarray:
        """(B,) cosine of the angle between a support contact's outward side and its surface: 1 flat on it."""
        body, out = self.model.outward(c.site)
        on = self.rounded(c)
        if on is not None:
            n = supports.normal(*on, b.site_xpos[:, self.model.sites[c.site]])
            return -np.sum((b.xmat[:, body].reshape(-1, 3, 3) @ out) * n, axis=1)
        f = self.support_frame(c)
        n = np.array([0.0, 0.0, 1.0]) if f is None else f[2][:, 2]
        return -(b.xmat[:, body].reshape(-1, 3, 3) @ out) @ n

    def _direction(self, site, pts):
        """Unit long direction of a patch (toward the fingers or the toes), (B, 3)."""
        if site.startswith("palm_center."):
            d = 0.5 * (pts[:, 0] + pts[:, 2]) - 0.5 * (pts[:, 1] + pts[:, 3])
        elif site.startswith("forefoot."):
            d = 0.5 * (pts[:, 2] + pts[:, 3]) - 0.5 * (pts[:, 0] + pts[:, 1])
        elif site.startswith("forearm."):
            d = 0.5 * (pts[:, 2] + pts[:, 3]) - 0.5 * (pts[:, 0] + pts[:, 1])
        elif site.startswith("sole."):
            d = 0.5 * (pts[:, 2] + pts[:, 3]) - 0.5 * (pts[:, 0] + pts[:, 1])
        else:
            return None
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def _penetration_rows(self, b) -> list:
        out = []
        P1, P2 = geometry.capsule_ends(b.geom_xpos[:, self.geom_ids], b.geom_xmat[:, self.geom_ids], self.geom_half)
        margin = settings.PENETRATION_MARGIN_M
        # held props never into a body proxy: the barbell not into a thigh or shank at all, any
        # held part no deeper than the collision gate allows elsewhere (the gripping hand excepted)
        parts = self.held_parts(b)
        if parts:
            d = self.held_distances(parts, P1, P2)                    # (B, k, g)
            lim = self._pick("prop_limits", lambda: self.prop_limits(parts))
            near = self._pick("prop_body", lambda: (d[0] < 0.15) & np.isfinite(lim))
            if near.any():
                out.append(self._le("P0", b, (-d[:, near]) - (lim[near] - margin)[None], "collision:props"))
            # two held props never into each other (the dumbbells converging over the head)
            pairs = self.prop_pairs(parts)
            if pairs:
                dd = self.prop_pair_distances(parts, pairs)              # (B, pairs)
                near = self._pick("prop_pair", lambda: dd[0] < 0.15)
                if near.any():
                    allow = th("collision", "prop_pair_overlap_max_m") - margin
                    out.append(self._le("P0", b, -dd[:, near] - allow, "collision:prop_pair"))
            out += self._pad_prop_rows(b, parts)
        if self.bar_held():
            c = self.grip_frame(b)[0]
            pr = self.model.props[self.bar].data.get("plate_radius_m")
            if pr:
                out.append(self._le("P0", b, (pr - c[:, 2])[:, None], f"collision:prop.{self.bar}|floor"))
        # proxies above the floor and the mat unless their segment has a contact there
        low = np.minimum(P1[..., 2], P2[..., 2]) - self.geom_r[None]
        surf = np.zeros(len(self.geoms))
        mat = next((pn for pn in self.p.static_poses if self.model.props[pn].kind == "mat"), None)
        allowed = set(self.allowed["floor"])
        if mat:
            pos = self.p.static_poses[mat][0]
            dat = self.model.props[mat].data
            mid = 0.5 * (P1[0] + P2[0])
            over = (np.abs(mid[:, 0] - pos[0]) <= 0.5 * dat["pad_width_m"]) & \
                   (np.abs(mid[:, 1] - pos[1]) <= 0.5 * dat["pad_length_m"])
            surf = np.where(over, pos[2], 0.0)
            allowed |= self.allowed["mat"]
        sel = self._pick("floor", lambda: [k for k, (_, seg) in enumerate(self.geoms)
                                           if seg not in allowed and low[0, k] - surf[k] < 0.08])
        if sel:
            sel = np.array(sel, int)
            allow = th("collision", "prop_overlap_max_m") - margin
            out.append(self._le("P0", b, surf[sel][None] - low[:, sel] - allow, "collision:floor"))
        capped = {**(self.allowed_depth["mat"] if mat else {}), **self.allowed_depth["floor"]}
        sel = self._pick("floor:capped", lambda: [k for k, (_, seg) in enumerate(self.geoms)
                                                  if seg in capped and low[0, k] - surf[k] < 0.08])
        if sel:
            # a segment let in only so far (the foot on its top, a knee, a forearm)
            deep = np.array([capped[self.geoms[k][1]] for k in sel])
            sel = np.array(sel, int)
            out.append(self._le("P0", b, surf[sel][None] - low[:, sel] - (deep - margin)[None], "collision:floor"))
        out += self._bench_rows(b, P1, P2, margin)
        out += self._static_bar_rows(b, P1, P2, margin)
        out += self._roller_rows(b, P1, P2, margin)
        out += self._machine_collision_rows(b, P1, P2, margin)
        # self overlap within the allow-list
        if len(self.self_pairs_arr):
            ia, ib = self.self_pairs_arr[:, 0], self.self_pairs_arr[:, 1]
            d0 = geometry.seg_dist(P1[0, ia], P2[0, ia], P1[0, ib], P2[0, ib]) - self.geom_r[ia] - self.geom_r[ib]
            near = self._pick("self", lambda: -d0 > self.self_lim - margin - settings.SELF_ACTIVATION_M)
            if near.any():
                ia, ib, lim = ia[near], ib[near], self.self_lim[near]
                d = geometry.seg_dist(P1[:, ia], P2[:, ia], P1[:, ib], P2[:, ib]) - self.geom_r[ia] - self.geom_r[ib]
                out.append(self._le("P0", b, -d - (lim - margin)[None], "collision:self"))
        return out

    def static_pads(self) -> list:
        """[(pad, world origin, world axes)] of every static prop, a mat's surface included."""
        if "static_pads" not in self._per_act:
            out = []
            for pn in sorted(self.p.static_poses):
                pos, quat = self.p.static_poses[pn]
                R = np.zeros(9)
                mujoco_quat2mat(R, np.asarray(quat, float))
                out += [(pad, *pads_mod.frame(pad, pos, R.reshape(3, 3)))
                        for _, pad in sorted(self.model.props[pn].data.get("pads", {}).items())]
            self._per_act["static_pads"] = out
        return self._per_act["static_pads"]

    def _free_limb_rows(self, b, mode) -> list:
        """P0 of a posture with a start: a foot, hand or knee without an active contact keeps its patches
        clear of the floor and the pads (gates.free_limbs) by poses.clearance: a limb left to its joint
        targets hung its toes in the floor, and one stepping slid along it."""
        if not self.p.posture_entry().get("start"):
            return []
        from titere_motion.solver import poses
        need = mode["clear"] if "clear" in mode else poses.clearance(self.p, mode["kp"]) if mode.get("kp") else {}
        out = []
        for (limb, side), room in sorted(need.items()):
            pts = np.stack([b.points(bd, lc) for bd, lc in free_limbs.patch(self.model, limb, side)], axis=1)
            under = self._pick(f"under:{limb}.{side}",
                               lambda pts=pts: [free_limbs.surface_under(self.static_pads(), x) for x in pts[0]])
            o, n = np.stack([u[0] for u in under]), np.stack([u[1] for u in under])
            h = np.sum((pts - o[None]) * n[None], axis=2)
            near = self._pick(f"near:{limb}.{side}", lambda h=h, room=room: h[0] < room + settings.FREE_ACTIVATION_M)
            if near.any():
                out.append(self._le("P0", b, room - h[:, near], f"clear:{limb}.{side}"))
        return out

    def pad_depths(self, P1, P2, box) -> np.ndarray:
        """(B, g) how deep each body proxy reaches into one pad of a bench-like prop (an entry of
        pad_boxes: a flat bench's pad, an adjustable bench's seat or backrest): the capsule's radius
        minus the signed distance of its axis to the pad's box (the pad's rectangle with its
        thickness below the surface; nothing is modelled under it), the penetration the collision
        gate measures; <= 0 when clear. The axis's distance is the least of the box's signed
        distance field at 33 points along it (convex along a segment, so the sampled least is within
        a fraction of a millimetre)."""
        pn, part, pad, o, R = box
        t = np.linspace(0.0, 1.0, 33)
        S = P1[:, :, None] + (P2 - P1)[:, :, None] * t[None, None, :, None]          # (B, g, 33, 3)
        if pads_mod.is_identity(pad) and np.array_equal(R, np.eye(3)):
            # a pad on its prop's unrotated frame (a flat bench, a seat): axis-aligned
            th_ = pad["thickness_m"]
            centre = np.array([o[0], o[1], o[2] - 0.5 * th_])
            half = np.array([0.5 * pad["width_m"], 0.5 * pad["length_m"], 0.5 * th_])
            qd = np.abs(S - centre) - half
            sdf = np.linalg.norm(np.maximum(qd, 0.0), axis=-1) + np.minimum(qd.max(axis=-1), 0.0)
            return self.geom_r[None, :] - sdf.min(axis=2)
        return self.geom_r[None, :] - pads_mod.box_sdf(S, o, R, pad).min(axis=2)

    def pad_allowance(self, kind: str) -> np.ndarray:
        """(g,) how deep each body proxy may enter a pad of a bench-like prop of this kind on the
        pose being solved: the collision gate's overlap, or the allow-list's max_overlap_m for a
        segment it allows with one, inf for a segment it allows freely (no row)."""
        allowed, depth = self.allowed[kind], self.allowed_depth[kind]
        out = np.full(len(self.geoms), float(th("collision", "prop_overlap_max_m")))
        for k, (_, seg) in enumerate(self.geoms):
            if seg in allowed:
                out[k] = depth.get(seg, np.inf)
                if self.machines:
                    out[k] = max(min(out[k], machines_gate.part_limit(kind, "", {}, seg, True)), th("collision", "prop_overlap_max_m"))
        return out

    def _bench_rows(self, b, P1, P2, margin) -> list:
        """P0: proxies of segments without a contact on a bench-like prop no deeper into its pads
        than the collision gate allows (the head beside a back on the pad, the thighs leaving its
        end), and segments the allow-list lets in with a max_overlap_m (the thighs on a seat) no
        deeper than that."""
        out = []
        for box in self.pad_boxes:
            pn, part = box[0], box[1]
            allow = self.pad_allowance(self.model.props[pn].kind)
            depth = self.pad_depths(P1, P2, box)
            sel = self._pick(f"bench:{pn}.{part}", lambda: [k for k in range(len(self.geoms))
                                                            if np.isfinite(allow[k]) and depth[0, k] > -0.08])
            if not sel:
                continue
            sel = np.array(sel, int)
            out.append(self._le("P0", b, np.maximum(depth[:, sel], -1.0) - (allow[sel] - margin)[None],
                                "collision:bench"))
        return out

    def _limit_rows(self, q, b, meas, mode) -> list:
        out = []
        mg = settings.LIMIT_MARGIN_DEG
        nv = self.nv
        # end stops of the model's hinges
        qh = np.degrees(q[self.hinge_q])
        G = np.zeros((2 * len(self.hinge_dof), nv))
        r = np.zeros(2 * len(self.hinge_dof))
        for k, dof in enumerate(self.hinge_dof):
            G[2 * k, dof], r[2 * k] = 1.0, (qh[k] - (self.end_hi[k] - mg)) * DEG
            G[2 * k + 1, dof], r[2 * k + 1] = -1.0, ((self.end_lo[k] + mg) - qh[k]) * DEG
        out.append(Rows("P1", "le", G * ANG, r * ANG, "rom:end_stops"))
        # anatomical limits of every bounded degree measure
        vals = []
        names = self._pick("limits", lambda: [(nm, lo, hi) for nm, lo, hi in self.limits
                                              if not np.isnan(meas[nm]).any()] + [
            (nm, lo, hi) for nm, lo, hi in self.foot_limits if not np.isnan(meas[nm]).any() and not
            lo + settings.KNEE_ACTIVATION_DEG < meas[nm][0] < hi - settings.KNEE_ACTIVATION_DEG])
        for nm, lo, hi in names:
            v = np.nan_to_num(meas[nm], nan=0.5 * (lo + hi))     # undefined (arm down): not judged
            shut = LOW_BEFORE.get(nm[:-2])
            if shut is not None and v[0] > shut + settings.OPEN_ACTIVATION_DEG:
                lo = shut        # out of one step's reach: the row, which cannot bind, stays as it was
            else:
                lo = self.limit_low(nm, lo, meas)
            vals += [v - (hi - mg), (lo + mg) - v]
        if vals:
            out.append(self._le("P1", b, ANG * DEG * np.stack(vals, axis=1), "rom:limits"))
        # joint speed between frames
        prev = mode.get("prev")
        if prev is not None:
            step = th("geometry", "joint_speed_max_deg_s") / self.p.timing.fps * 0.9
            dprev = np.degrees(q[self.hinge_q] - prev[self.hinge_q])
            G = np.zeros((2 * len(self.hinge_dof), nv))
            r = np.zeros(2 * len(self.hinge_dof))
            for k, dof in enumerate(self.hinge_dof):
                G[2 * k, dof], r[2 * k] = 1.0, (dprev[k] - step) * DEG
                G[2 * k + 1, dof], r[2 * k + 1] = -1.0, (-step - dprev[k]) * DEG
            out.append(Rows("P1", "le", G * ANG, r * ANG, "trajectory:joint_speed"))
            # joint acceleration: the second difference with the two frames before
            prev2 = mode.get("prev2")
            if prev2 is not None:
                step2 = th("geometry", "joint_acceleration_max_deg_s2") / self.p.timing.fps ** 2 * 0.9
                dd = np.degrees(q[self.hinge_q] - 2.0 * prev[self.hinge_q] + prev2[self.hinge_q])
                G = np.zeros((2 * len(self.hinge_dof), nv))
                r = np.zeros(2 * len(self.hinge_dof))
                for k, dof in enumerate(self.hinge_dof):
                    G[2 * k, dof], r[2 * k] = 1.0, (dd[k] - step2) * DEG
                    G[2 * k + 1, dof], r[2 * k + 1] = -1.0, (-step2 - dd[k]) * DEG
                out.append(Rows("P1", "le", G * ANG, r * ANG, "trajectory:joint_acceleration"))
            out += self._root_rows(b, prev, prev2)
        return out

    def prop_centres(self, b) -> dict:
        """name -> (B, 3) centre of every movable prop held on this pose: the barbell between the
        palms, a dumbbell at its palm centre."""
        out = {}
        if self.bar_held():
            out[self.bar] = self.grip_frame(b)[0]
        for dn in self.dumbbells:
            side = next((c.site.split(".")[1] for c in self.active_grips() if c.prop == dn), None)
            if side is not None:
                out[dn] = b.site_xpos[:, self.model.sites[f"palm_center.{side}"]]
        return out

    def _root_rows(self, b, prev, prev2) -> list:
        """P1 on a transition frame: the root's speed and acceleration, linear and angular, under
        90 % of the geometry gate's caps, per world axis (each axis within cap / sqrt(3), so the
        norm the gate judges is within the cap too)."""
        fps = self.p.timing.fps
        k = 0.9 / np.sqrt(3.0)
        out = []
        pos = b.qpos[:, 0:3]
        d = pos - prev[None, 0:3]
        step = k * th("geometry", "root_speed_max_m_s") / fps
        out.append(self._le("P1", b, np.concatenate([d - step, -d - step], axis=1), "trajectory:root_speed"))
        turn = geometry.turns(prev[3:7], b.qpos[:, 3:7])                      # (B, 3) rad
        step = k * np.radians(th("geometry", "root_turn_max_deg_s")) / fps
        out.append(self._le("P1", b, ANG * np.concatenate([turn - step, -turn - step], axis=1),
                            "trajectory:root_turn"))
        if prev2 is not None:
            dd = pos - 2.0 * prev[None, 0:3] + prev2[None, 0:3]
            step2 = k * th("geometry", "root_acceleration_max_m_s2") / fps ** 2
            out.append(self._le("P1", b, np.concatenate([dd - step2, -dd - step2], axis=1),
                                "trajectory:root_acceleration"))
            dw = turn - geometry.turns(prev2[3:7], prev[None, 3:7])
            step2 = k * np.radians(th("geometry", "root_angular_acceleration_max_deg_s2")) / fps ** 2
            out.append(self._le("P1", b, ANG * np.concatenate([dw - step2, -dw - step2], axis=1),
                                "trajectory:root_angular_acceleration"))
        return out

    def _support_rows(self, b, com, margin, held) -> list:
        """P2 of a posture with a start: the centre of mass inside the support polygon of the pose's
        contacts (hands on a fixed bar too) and, on a keypose next to a step, of the contacts that stay (next_supports). The
        polygon of a contact not anchored yet moves with it: taken as fixed, the feet of a body leaning
        past them followed it across the floor. On a transition frame the centre of mass also follows
        its path (as in _balance_rows). ``held``: the balance point, a guided bar's rail holding it (guided)."""
        from titere_motion.solver import poses
        out = []
        over = getattr(self, "_handover", None)           # contacts that stay, while another still carries
        for act in [self.act, *self.next_supports, *([over[0]] if over else [])]:
            pts = []
            for c in self.supports:
                if c.key not in act:
                    continue
                if c.anchor in self.anchors and c.lock == "full":
                    pts.append(np.repeat(self.anchors[c.anchor][None, :, :2], b.size, axis=0))
                    continue
                p = np.stack([b.points(bd, lc) for bd, lc in self.model.patch(c.site)], axis=1)
                if not self.is_placing(c):
                    # as the balance gate: a patch point lifted off its surface (a foot rolled on its
                    # edge, a shoulder peeling off the floor) bears nothing
                    down = self._pick(f"down:{c.key}", lambda p=p, c=c: np.flatnonzero(
                        self.support_heights(c, p[0]) <= th("contact", "support_height_max_m")))
                    p = p[:, down]
                pts.append(p[..., :2])
                roll = self.roll_points(b, c, act)
                if roll is not None and self._pick(f"roll:{c.key}:{sorted(act)}", lambda r=roll: bool(r[1][0])):
                    pts.append(roll[0][..., :2])
                    # and the back stays as round as it takes to roll there
                    most = rolling.table()[c.site]["min_bend_deg"] + settings.LIMIT_MARGIN_DEG
                    out.append(self._le("P2", b, ANG * np.radians(most - roll[2])[:, None], "balance:com_over_support"))
            for c in self.holds:
                if c.key in act:
                    # hands on a fixed bar carry the body with the feet, as the balance gate counts them
                    pts.append(np.stack([b.points(bd, lc) for bd, lc in self.model.grip_patch(c.site)], axis=1)[..., :2])
            pts = np.concatenate(pts, axis=1) if pts else np.zeros((b.size, 0, 2))
            key = f"hull:{sorted(act)}"

            def corners(p=pts[0]):
                h = geometry.hull(p) if len(p) >= 3 else np.zeros((0, 2))
                return [int(np.argmin(np.linalg.norm(p - v, axis=1))) for v in h] if len(h) >= 3 else []

            idx = self._pick(key, corners)
            if not idx:
                continue
            v = pts[:, idx]                                                        # (B, k, 2)
            e = np.roll(v, -1, axis=1) - v
            n = np.stack([-e[..., 1], e[..., 0]], axis=2) / np.linalg.norm(e, axis=2, keepdims=True)
            need = poses.support_margin(v[0], margin, act != self.act and not over) - \
                np.sum((held[:, None] - v) * n, axis=2)
            if over and act == over[0]:
                need = need - over[1]
            if act == self.act or self._pick(f"step:{sorted(act)}",
                                             lambda need=need: bool(need[0].max() > -settings.STEP_ACTIVATION_M)):
                out.append(self._le("P2", b, need, "balance:com_over_support"))
            if self._mode_com is None and act == self.act and poses.narrow(v[0], margin):
                # a keypose on one foot (or on the balls of the feet): over its middle if nothing else
                # decides, so the transitions out of it have room to lean either way
                out.append(self._eq("objective", b, com - v.mean(axis=1), "balance:middle", settings.MIDDLE_WEIGHT))
        if self._mode_com is not None:
            out.append(self._eq("objective", b, com - self._mode_com[None, :2], "balance:com_path",
                                settings.COM_PATH_WEIGHT))
        return out

    def support_points(self, b) -> np.ndarray:
        if self.p.posture_entry().get("start"):
            # what the balance gate counts: every patch point that touches its surface
            hi = th("contact", "support_height_max_m")
            pts = [np.stack([b.points(body, local)[0] for body, local in self.model.patch(c.site)])
                   for c in self.active_supports()]
            pts = [p[self.support_heights(c, p) <= hi] for c, p in zip(self.active_supports(), pts)]
            pts += [r[0][0] for r in (self.roll_points(b, c, self.act) for c in self.active_supports())
                    if r is not None and r[1][0]]
            pts += self.hold_points(b)
            return np.concatenate(pts) if pts else np.zeros((0, 3))
        pts = []
        for c in self.active_supports():
            if arm_supports.rests(c, self.p.contacts):
                continue                     # an arm pad: an outside force (arm_rest_rows)
            if c.anchor in self.anchors:
                a = self.anchors[c.anchor]
                pts.append(a.reshape(-1, 3))
            else:
                pts.append(np.stack([b.points(body, local)[0] for body, local in self.model.patch(c.site)]))
        pts += self.hold_points(b)
        return np.concatenate(pts) if pts else np.zeros((0, 3))

    def _balance_rows(self, b) -> list:
        if self.special:
            return self._region_rows(b)
        out = []
        if self.machine_carries():
            return out
        poly = self._pick("hull", lambda: geometry.hull(self.support_points(b)[:, :2])
                          if len(self.support_points(b)) >= 3 else np.zeros((0, 2)))
        hang = self.hangs()
        if len(poly) < 3 and not hang:
            return out
        com = self.balance_com(b)[:, :2]
        if hang:
            out += self._hang_rows(b, com, self._mode_kp is not None)
            if self._mode_com is not None:
                out.append(self._eq("objective", b, com - self._mode_com[None, :2], "balance:com_path",
                                    settings.COM_PATH_WEIGHT))
            return out
        margin = th("balance", "com_margin_m") + (HANDS_BUFFER_M if self._mode_kp is None and self.active_holds()
                                                  and not self.active_supports() else settings.BALANCE_BUFFER_M)
        held = self.guided(b, com, self.support_points(b)[:, :2].mean(axis=0))
        if self.p.posture_entry().get("start"):
            return out + self._support_rows(b, com, margin, held) + self._midfoot_rows(b, com)
        rows = []
        k = len(poly)
        for i in range(k):
            p, q2 = poly[i], poly[(i + 1) % k]
            e = q2 - p
            n = np.array([-e[1], e[0]]) / np.linalg.norm(e)
            rows.append(margin - (held - p) @ n)
        out.append(self._le("P2", b, np.stack(rows, axis=1), "balance:com_over_support"))
        path = getattr(self, "_mode_com", None)
        if path is not None:
            # a transition frame: the centre of mass follows the eased blend of its keyposes'
            # centres of mass within a band, so it never drifts to the edge of the support in mid
            # phase and has to be pushed back by whatever joint is cheapest in one frame
            d = com - path[None, :2]
            out.append(self._eq("objective", b, d, "balance:com_path", settings.COM_PATH_WEIGHT))
        return out + self._midfoot_rows(b, com)

    def _midfoot_rows(self, b, com) -> list:
        """P2: the spec's balance {com_over: midfoot, tol_H}, on both soles."""
        bal = self.p.balance or {}
        if bal.get("com_over") == "midfoot" and "tol_H" in bal and \
                {"sole.L", "sole.R"} <= {c.site for c in self.active_supports()}:
            mids = [b.site_xpos[0, self.model.sites[f"midfoot.{s}"]] for s in SIDES]
            mid = 0.5 * (mids[0] + mids[1])[:2]
            tol = float(bal["tol_H"]) * self.H
            d = self.guided(b, com, mid) - mid[None]
            # inside the circle of radius tol (what the audit and the balance gate judge): the
            # regular octagon inscribed in it
            ang = np.arange(8) * np.pi / 4.0
            nrm = np.stack([np.cos(ang), np.sin(ang)], axis=1)               # (8, 2)
            return [self._le("P2", b, d @ nrm.T - (tol * np.cos(np.pi / 8.0) - settings.MIDFOOT_BUFFER_M), "balance:com_over_midfoot")]
        return []

    def _torque_rows(self, b) -> list:
        """P2: every judged joint torque near or above its bound gets a row; its Jacobian by
        finite differences over the batch (the support forces re-shared on every pose)."""
        q0 = b.qpos[0]
        v0 = self.torque.values(self.torque.active(q0))
        bound = settings.TORQUE_BOUND_FRACTION * self.torque.fail_lines(q0)
        sel = self._pick("torque", lambda: np.flatnonzero(v0 > settings.TORQUE_ACTIVATION * bound))
        if not len(sel):
            return []
        V = np.empty((b.size, len(sel)))
        V[0] = v0[sel]
        for i in range(1, b.size):
            V[i] = self.torque.values(self.torque.active(b.qpos[i]))[sel]
        return [self._le("P2", b, settings.TORQUE_SCALE_M_PER_NM * (V - bound[sel][None]), "torque")]

    def _target_rows(self, b, meas, mode) -> list:
        out = []
        for name, t, val, hard in mode["targets"]:
            for row, v in self.target_values(b, meas, name):
                if np.isnan(v).any():
                    # undefined at the pose or its finite-difference neighbours (a plane of
                    # elevation with the arm down): not pursued, as the gates do not judge it
                    continue
                k = ANG * DEG if t.unit == "deg" else 1.0
                key = f"target:{mode.get('kp', 'frame')}.{row}"
                if not hard:
                    if val is not None:
                        out.append(self._eq("objective", b, (k * (v - val))[:, None], key, float(t.w)))
                    # a bound next to a weighted value is hard all the same (P3)
                    band = 0.5 * self.target_tolerance(name, t)
                    rows = []
                    if t.lo is not None and mode.get("bounds", True):
                        rows.append(t.lo - band - v)
                    if t.hi is not None and mode.get("bounds", True):
                        rows.append(v - t.hi - band)
                    if rows:
                        out.append(self._le("P3", b, k * np.stack(rows, axis=1), key))
                    continue
                # a hard target is met within half the targets gate's tolerance: the solver
                # never chases the last fraction of a degree by bending every free joint
                band = 0.5 * self.target_tolerance(name, t)
                rows = []
                if val is not None:
                    rows += [v - val - band, val - v - band]
                if t.lo is not None and mode.get("bounds", True):
                    rows.append(t.lo - band - v)
                if t.hi is not None and mode.get("bounds", True):
                    rows.append(v - t.hi - band)
                if rows:
                    out.append(self._le("P3", b, k * np.stack(rows, axis=1), key))
                if val is not None and mode.get("kp") is None:
                    # on a transition frame the path's value is also the objective inside its band:
                    # left free within the band, consecutive frames wandered across it (a bar z band of
                    # +-2.5 mm is a 9 m/s^2 jitter at 30 fps)
                    out.append(self._eq("objective", b, (k * (v - val))[:, None], key + ":centre",
                                        settings.FRAME_PATH_WEIGHT))
        if self.p.symmetric:
            G = np.zeros((len(self.pairs_lr), self.nv))
            r = np.zeros(len(self.pairs_lr))
            q = b.qpos[0]
            for k, (dl, dr, ql, qr) in enumerate(self.pairs_lr):
                G[k, dl], G[k, dr], r[k] = 1.0, -1.0, q[ql] - q[qr]
            out.append(Rows("P3a", "eq", G * ANG, r * ANG, "symmetry"))
            central = [n for n in self.model.dof_names if "lat_bend" in n or "axial_rot" in n and "." not in n]
            G = np.zeros((len(central), self.nv))
            r = np.zeros(len(central))
            for k, n in enumerate(central):
                G[k, self.model.dadr[n]], r[k] = 1.0, q[self.model.qadr[n]]
            out.append(Rows("P3a", "eq", G * ANG, r * ANG, "symmetry:spine"))
            pel = b.xmat[:, self.model.segments["pelvis"]][:, [0, 3, 6]]       # medio-lateral axis
            out.append(self._eq("P3a", b, ANG * pel[:, 1:3], "symmetry:pelvis"))
            out.append(self._eq("P3a", b, b.xpos[:, self.model.segments["pelvis"], 0:1], "symmetry:midline"))
        elif self.p.mirrored_arms:
            # uneven feet, even hands: one nearly straight arm longer than the other under a level bar left
            # the levels no room, and the trunk twisted to give an arm its reach
            G = np.zeros((len(self.arm_pairs), self.nv))
            r = np.zeros(len(self.arm_pairs))
            for k, (dl, dr, ql, qr) in enumerate(self.arm_pairs):
                G[k, dl], G[k, dr], r[k] = 1.0, -1.0, b.qpos[0][ql] - b.qpos[0][qr]
            out.append(Rows("P3a", "eq", G * ANG, r * ANG, "symmetry:arms"))
        if mode.get("kp") is None and len(self.loop_dofs) and mode.get("prior") is not None:
            # on a transition frame the arms of a closed loop (a bar on the back held in both
            # hands) keep the blend of their keyposes: the loop moves with the trunk as one piece.
            # Free, they were the cheapest way to shift the centre of mass a few millimetres when
            # the balance row started binding mid-descent, and swung to their end stops
            q = b.qpos[0]
            G = np.zeros((len(self.loop_dofs), self.nv))
            G[np.arange(len(self.loop_dofs)), self.loop_dofs] = 1.0
            r = q[self.loop_q] - mode["prior"][self.loop_q]
            out.append(Rows("P3a", "eq", G * ANG, r * ANG, "loop:arms"))
        if mode.get("kp") is None and mode.get("scap_set") is not None:
            # on a transition frame between two keyposes that set the shoulder blades (a bound on
            # scap_retract or scap_elev in both), every scapulothoracic DOF stays within its two
            # keyposes' values, half the targets gate's angle tolerance outside, like a hard target.
            # Free, the blades were the arms' cheapest redundancy: a bench press swung them to about 15 deg
            # of winging and to the retraction end stop mid-descent and back at the keyposes
            lo, hi = mode["scap_set"]
            q = b.qpos[0]
            band = np.radians(0.5 * th("targets", "angle_tolerance_deg"))
            G, r = [], []
            for nm in self.scap_names:
                qa, da = self.model.qadr[nm], self.model.dadr[nm]
                row = np.zeros(self.nv)
                row[da] = 1.0
                G += [row, -row]
                r += [q[qa] - hi[qa] - band, lo[qa] - band - q[qa]]
            out.append(Rows("P3", "le", np.array(G) * ANG, np.array(r) * ANG, "scapula:set"))
        bands = self.p.posture_bands(mode.get("named", mode["targets"]))
        if bands:
            q = b.qpos[0]
            G, r = [], []
            for dof, bd in sorted(bands.items()):
                for nm in ([f"{dof}.{s}" for s in SIDES] if f"{dof}.L" in self.model.dadr else [dof]):
                    v = np.degrees(q[self.model.qadr[nm]])
                    row = np.zeros(self.nv)
                    row[self.model.dadr[nm]] = 1.0
                    G += [row, -row]
                    r += [(v - bd["max"]) * DEG, (bd["min"] - v) * DEG]
            out.append(Rows("P3a", "le", np.array(G) * ANG, np.array(r) * ANG, f"posture:{self.p.posture}"))
        for name, pts, want in self._swing_points(b, mode):
            # a limb in the air between two places: its end follows the swing (run.swing_paths)
            out.append(self._eq("objective", b, (pts - want).reshape(b.size, -1), f"swing:{name}",
                                settings.SWING_WEIGHT))
        bp = self.p.bar_path or {}
        if self.bar_held() and bp.get("kind") == "vertical" and bp.get("over") == "midfoot" and \
                {"sole.L", "sole.R"} <= {c.site for c in self.active_supports()}:
            mids = 0.5 * (b.site_xpos[:, self.model.sites["midfoot.L"]] + b.site_xpos[:, self.model.sites["midfoot.R"]])
            c = self.grip_frame(b)[0]
            out.append(self._eq("P3", b, (c[:, 1] - mids[:, 1] + self.bar_ahead())[:, None], f"prop.{self.bar}.path"))
        if self.bar_held() and bar_head_path.side_of(self, mode.get("kp")):
            out.append(self._le("P3", b, bar_head_path.offsets(self, b, mode["kp"]), f"prop.{self.bar}.path"))
        if self.bar_held() and bp.get("kind") == "j_curve" and mode.get("kp") in ("top", "bottom"):
            out.append(self._eq("P3", b, self.j_curve_offsets(b, mode["kp"]), f"prop.{self.bar}.path"))
        dp = self.p.dumbbell_path or {}
        if dp and mode.get("kp") in (dp["rack"], dp["lockout"]):
            for dn in sorted(dp["sides"].values()):
                off = self.dumbbell_path_offsets(b, mode["kp"], dn)
                if off is not None and off.shape[1]:
                    out.append(self._eq("P3", b, off, f"prop.{dn}.path"))
        return out

    def _swing_points(self, b, mode) -> list:
        return [(site, b.site_xpos[:, self.model.sites[site]], np.asarray(want))
                for site, want in sorted((mode.get("swing") or {}).items())]

    def bar_ahead(self) -> float:
        """How far (m) ahead of the midfoot the spec's vertical bar path runs."""
        return (self.p.bar_path or {}).get("forward_of_midfoot_m", 0.0)

    def dumbbell_path_offsets(self, b, kp: str, prop: str):
        """(B, k) how far a dumbbell is from the end of its press path on keypose kp (m), one column
        per field the path declares for that keypose (measures.DUMBBELL_PATH_FIELDS), measured from
        the glenohumeral centre of the side holding it (measures.dumbbell_offsets); None when the
        dumbbell is not held."""
        dp = self.p.dumbbell_path or {}
        side = self.dumbbell_side(prop)
        if side is None:
            return None
        c = b.site_xpos[:, self.model.sites[f"palm_center.{side}"]]
        at = measures_mod.dumbbell_offsets(self.model, b.xpos, c, side)
        which = "rack" if kp == dp["rack"] else "lockout"
        cols = [at[measure] - dp[f"{field}_m"]
                for field, (end, _, measure) in measures_mod.DUMBBELL_PATH_FIELDS.items()
                if end == which and f"{field}_m" in dp]
        return np.stack(cols, axis=1) if cols else np.zeros((b.size, 0))

    def j_curve_offsets(self, b, kp: str) -> np.ndarray:
        """(B, k) how far the bar is from the end of its bench J on keypose kp (m): on 'bottom', its
        gap to the chest proxy's surface (resting on it) and either its centre's place along the
        body (``bottom_toward_feet_of_shoulder``: that far toward the feet of the midpoint of the
        shoulder joints) or, without it, its height along the thorax above the xiphoid's level; on
        'top', its centre's place along the body's long axis (horizontal) from the midpoint of the
        shoulder joints: over them, or ``top_toward_feet_of_shoulder`` toward the feet."""
        bp = self.p.bar_path or {}
        c = self.grip_frame(b)[0]
        at = measures_mod.bench_bar(self.model, b.xpos, b.xmat, c, self.model.props[self.bar].data["geoms"][0][3])
        if kp == "bottom":
            if "bottom_toward_feet_of_shoulder_m" in bp:
                return np.stack([at["along"] + bp["bottom_toward_feet_of_shoulder_m"], at["gap"]], axis=1)
            return np.stack([at["level"], at["gap"]], axis=1)
        if "top_toward_feet_of_shoulder_m" in bp:
            return (at["along"] + bp["top_toward_feet_of_shoulder_m"])[:, None]
        return at["along"][:, None]

    def _style_rows(self, q, b, meas, mode) -> list:
        out = []
        kp = mode.get("kp")
        if kp is None or mode.get("polish"):
            # a transition frame: the keyposes at its ends already carry the style (windows,
            # couplings, comfort); between them the frame follows the interpolated targets and
            # the blended prior, so that each keypose is exactly where its transition starts
            return out + [self._prior_row(q, mode)]
        if kp is not None:
            rows = []
            wins = self._pick(f"windows:{kp}", lambda: [
                (nm, w) for m, w in self._windows(kp).items()
                for nm in ([f"{m}.{s}" for s in SIDES] if f"{m}.L" in meas else [m]) if not np.isnan(meas[nm]).any()])
            for nm, w in wins:
                v = np.nan_to_num(meas[nm], nan=0.5 * (w["min"] + w["max"]))
                rows += [v - w["max"], w["min"] - v]
            if rows:
                out.append(self._le("P4", b, ANG * DEG * np.stack(rows, axis=1), f"technique:{kp}"))
        out += self._posture_style(b, meas, mode) + self._middle_rows(b)
        rows = []
        cpl = tables.load("couplings")["couplings"]
        for s in SIDES:
            if self.palm_on_support[s]:
                wnd = cpl["wrist_extension_palm_support"]["wrist_ext"]
                v = meas[f"wrist_ext.{s}"]
                rows += [v - wnd["max"], wnd["min"] - v]
            elif any(c.site == f"palm_center.{s}" for c in self.active_grips() + self.active_holds() + self.active_tethers()
                     + self.handle_contacts()):
                nw = self.wrist_windows(s)
                for m in nw:
                    v = meas[f"{m}.{s}"]
                    rows += [v - nw[m]["max"], nw[m]["min"] - v]
                gt = grip.types(self.p.params)[s]
                grips = cpl["pronation_by_grip"]["grips"]
                # the grip type's pronation window describes a bar held in front of the body; a
                # bar resting on the upper back puts the shoulders in external rotation, where the
                # same overhand grip is a near-neutral forearm: the bar's place shapes it instead
                # a static bar has windows of its own (equipment fixed_bar)
                hold = any(c.site == f"palm_center.{s}" for c in self.active_holds())
                if hold:
                    grips = equipment.table()["fixed_bar"]["forearm_pro_by_grip"]
                if gt in grips and not self.active_bearing():
                    g = grips[gt]
                    v = meas[f"forearm_pro.{s}"]
                    rows += [v - g["max"], g["min"] - v]
            sh = cpl["scapulohumeral_rhythm"]
            if self._pick(f"rhythm.{s}", lambda s=s: bool(meas[f"shoulder_abd.{s}"][0] > sh["applies_above_deg"]) and
                          not (s in self.sagittal and b.joints[f"gh_elevation.{s}"][0] < 0.0)):
                ge, su = b.joints[f"gh_elevation.{s}"], b.joints[f"scap_upward_rot.{s}"]
                rows += [ge - sh["band"][1] * su, sh["band"][0] * su - ge]
        if rows:
            out.append(self._le("P4", b, ANG * DEG * np.stack(rows, axis=1), "couplings"))
        qh = np.degrees(q[self.hinge_q])
        span = self.end_hi - self.end_lo
        lo = self.end_lo + settings.COMFORT_FRACTION * span
        hi = self.end_hi - settings.COMFORT_FRACTION * span
        G = np.zeros((2 * len(self.hinge_dof), self.nv))
        r = np.zeros(2 * len(self.hinge_dof))
        for k, dof in enumerate(self.hinge_dof):
            if k in self.contact_shaped:
                continue
            G[2 * k, dof], r[2 * k] = 1.0, (qh[k] - hi[k]) * DEG
            G[2 * k + 1, dof], r[2 * k + 1] = -1.0, (lo[k] - qh[k]) * DEG
        out.append(Rows("P4", "le", G * ANG, r * ANG, "comfort"))
        out.append(self._prior_row(q, mode))
        return out

    def flexed_only(self, mode) -> tuple:
        """The sides whose arm the keypose being solved, or the two a frame goes between, give a flexion alone."""
        span = mode.get("span")
        a, c = (span.source, span.keypose) if span is not None else [str(mode.get("kp")).split(":")[0]] * 2
        whole = self._cached("flexed", lambda: skeleton.flexed_only({n for t in self.p.keyposes.values() for n in t}))
        here = self._cached(f"flexed:{a}:{c}", lambda: skeleton.flexed_between(self.p.keyposes, a, c))
        return here if here == whole or self.takes_newer() else whole

    def arms_out(self, b, mode) -> dict:
        """side -> (batch,) sine of the angle the upper arm goes out of the sagittal plane of the trunk, for the arms
        the spec gives a flexion alone here: that angle does not see them going out to the side."""
        out = {}
        for s in self.flexed_only(mode):
            arm = b.xpos[:, self.model.segments[f"ulna.{s}"]] - b.xpos[:, self.model.segments[f"humerus.{s}"]]
            across = b.xmat[:, self.model.segments["thorax"]][:, [0, 3, 6]]
            out[s] = np.sum(arm * across, axis=1) / np.linalg.norm(arm, axis=1)
        return out

    def _posture_style(self, b, meas, mode) -> list:
        """P4: what the posture looks like when the spec does not say otherwise (postures ``style``:
        a range per measure, dropped for a measure the keypose names) and, for a posture that faces
        one way (``square``), the pelvis level and facing forward in a spec that is not symmetric."""
        e = self.p.posture_entry()
        out = []
        named = {skeleton.measure_of(t[0]) for t in mode["targets"]}
        rows = []
        for m, w in sorted(e.get("style", {}).items()):
            for nm in [f"{m}.{s}" for s in SIDES] if f"{m}.L" in meas else [m]:
                if m not in named and not np.isnan(meas[nm]).any():
                    rows += [meas[nm] - w["max"], w["min"] - meas[nm]]
        if rows:
            out.append(self._le("P4", b, ANG * DEG * np.stack(rows, axis=1), "style:posture"))
        for s, out_ in self.arms_out(b, mode).items():
            most = np.sin(np.radians(settings.ARM_OUT_DEG))
            if self._pick(f"arm_out.{s}", lambda o=out_: bool(abs(o[0]) > 0.95 * most)):
                out.append(self._le("P4", b, ANG * np.stack([out_ - most, -out_ - most], axis=1), "style:arm_out"))
        off = []
        for s in SIDES if e.get("knee_over_foot_H") else ():
            if any(c.site in (f"sole.{s}", f"forefoot.{s}") for c in self.active_supports()) and "knee_valgus" not in named:
                # the knee bends over the foot it stands on: its distance sideways from the vertical plane
                # of the foot's long axis. The frontal-plane angle says nothing of a deep knee (undefined
                # there), and a transition out of one with the knees apart stopped at that angle's limit
                foot = b.site_xpos[:, self.model.sites[f"mt1_head.{s}"]] + b.site_xpos[:, self.model.sites[f"mt5_head.{s}"]] \
                    - 2.0 * b.site_xpos[:, self.model.sites[f"heel.{s}"]]
                n = np.stack([-foot[:, 1], foot[:, 0]], axis=1)
                n /= np.linalg.norm(n, axis=1, keepdims=True)
                knee = b.xpos[:, self.model.segments[f"tibia.{s}"]] - b.xpos[:, self.model.segments[f"talus.{s}"]]
                off.append(np.sum(knee[:, :2] * n, axis=1))
        if off:
            off = np.stack(off, axis=1)
            band = e["knee_over_foot_H"] * self.H
            out.append(self._le("P4", b, np.concatenate([off - band, -off - band], axis=1), "style:knee_over_foot"))
        if e.get("square") and not self.p.symmetric:
            ml = b.xmat[:, self.model.segments["pelvis"]][:, [3, 6]]             # its medio-lateral axis
            band = np.sin(np.radians(e["square"]))
            out.append(self._le("P4", b, ANG * np.concatenate([ml - band, -ml - band], axis=1), "style:square"))
        return out

    def _prior_row(self, q, mode) -> Rows:
        prior = mode["prior"]
        w = np.sqrt(mode.get("prior_weight", settings.PRIOR_WEIGHT))
        G = np.zeros((len(self.hinge_dof), self.nv))
        r = np.zeros(len(self.hinge_dof))
        for k, dof in enumerate(self.hinge_dof):
            G[k, dof] = 1.0
            r[k] = q[self.hinge_q[k]] - prior[self.hinge_q[k]]
        if mode.get("swing_dofs"):
            # the limb in the air bends as its swing needs; the body it hangs from keeps the blend. As
            # stiff as the rest, a leg swung nearly straight and the pelvis hiked to clear the floor
            loose = np.array([settings.SWING_LOOSE if n in mode["swing_dofs"] else 1.0 for n in self.model.dof_names])
            G, r = G * loose[:, None], r * loose
        if mode.get("fit"):
            stiff = np.array([next((w for k, w in settings.FIT_STIFF.items() if n.startswith(k)), 1.0)
                              for n in self.model.dof_names])
            # an arm that holds and bears nothing, and that no target names, is no counterweight
            named = {(skeleton.measure_of(t[0]) or "").split("_")[0] for t in mode["targets"]}
            busy = {c.site[-1] for c in self.active_supports() + self.active_grips() + self.active_tethers() + self.handle_contacts()
                    if c.site.startswith(("palm_center.", "forearm.", "elbow."))}
            if not named & {"shoulder", "elbow", "forearm"}:
                stiff *= np.array([settings.FREE_ARM_STIFF if n.startswith(settings.ARM_DOFS) and n[-1] not in busy
                                   else 1.0 for n in self.model.dof_names])
            G, r = G * stiff[:, None], r * stiff
        if mode.get("kp") is not None and self.p.posture_entry().get("start"):
            # a body no placement holds in the plane stays where it was put down
            G = np.vstack([G, np.eye(2, self.nv) / ANG])
            r = np.concatenate([r, (q[0:2] - prior[0:2]) / ANG])
        elif self.p.posture_entry().get("start"):
            # a transition frame: the pelvis turns as the blend of its keyposes does. Left to the hinges
            # alone, a body on one foot tipped its trunk 25 deg sideways to lift the other foot
            k = settings.FRAME_TURN_WEIGHT
            a, T = self.root_turn(q, prior)
            G = np.vstack([G, k * T])
            r = np.concatenate([r, k * a])
        return Rows("objective", "eq", G * ANG * w, r * ANG * w, "prior")

    def root_turn(self, q, prior):
        """(rotation vector (3,) from the prior's root orientation to the pose's, world axes, and its
        Jacobian (3, nv)): the free joint's turning velocities are in the body's own axes."""
        R = np.zeros(9)
        mujoco_quat2mat(R, q[3:7])
        T = np.zeros((3, self.nv))
        T[:, 3:6] = R.reshape(3, 3)
        return geometry.turns(prior[None, 3:7], q[None, 3:7])[0], T

    def _windows(self, kp) -> dict:
        out = {}
        for fam in self.p.families:
            for m, w in tables.load("technique_windows")["windows"].get(fam, {}).get(kp, {}).items():
                out.setdefault(m, w)
        return out

    # ------------------------------------------------------------ iterations

    # ------------------------------------------------------------ iterations

    def step(self, q, mode) -> np.ndarray:
        rows = self.rows(q, mode)
        gains = settings.FRAME_GAINS if mode.get("prev") is not None or mode.get("polish") else settings.GAINS
        # on a machine the style's step is short as well: with the seat, the back, the hands and the limbs all held, what
        # style is left to ask for lies along nearly singular directions, and one step of it straightened both knees
        short = ("P4", "objective") if self.machines else ("objective",)
        levels = [hqp.Level.empty(self.nv, settings.LOW_LEVEL_STEP if lv in short else np.inf)
                  for lv in settings.LEVELS]
        acc = {lv: {"A": [], "b": [], "G": [], "h": []} for lv in settings.LEVELS}
        for r in rows:
            sw = np.sqrt(r.w)
            if r.kind == "eq":
                acc[r.level]["A"].append(sw * r.J)
                acc[r.level]["b"].append(-gains[LEVEL[r.level]] * sw * r.r)
            else:
                acc[r.level]["G"].append(r.J)
                acc[r.level]["h"].append(-r.r)
        for i, lv in enumerate(settings.LEVELS):
            a = acc[lv]
            if a["A"]:
                levels[i].A, levels[i].b = np.vstack(a["A"]), np.concatenate(a["b"])
            if a["G"]:
                levels[i].G, levels[i].h = np.vstack(a["G"]), np.concatenate(a["h"])
        dq = hqp.solve(levels, self.nv, weights=self.damping_weights)
        n = np.linalg.norm(dq)
        if n > settings.MAX_STEP:
            dq *= settings.MAX_STEP / n
        return self.kin.integrate(q, dq)

    def solve_pose(self, q, mode, iters: int) -> np.ndarray:
        """A fixed number of iterations from q (no random start, no early stop)."""
        for _ in range(iters):
            self._sel = {}
            q = self.step(q, mode)
        return q

    def target_tolerance(self, name: str, t) -> float:
        """The targets gate's tolerance of a target, in the solver's units (deg or m)."""
        if t.unit == "deg":
            return th("targets", "angle_tolerance_deg")
        if name.startswith("prop."):
            return th("targets", "prop_tolerance_m")
        return th("targets", "length_tolerance_H") * self.H

    def fix_anchors(self, q, kp=None) -> bool:
        """Fix the anchor of every active contact placed on this pose (support patches and sites,
        a load-bearing patch in the bar's frame, the bar's centre between the grips). True when
        any anchor was fixed."""
        b = self.kin.batch(q, perturb=False)
        new = self.set_rollers(b)
        for c in self.active_supports():
            if c.anchor in self.anchors or c.lock == "none":
                continue
            if c.lock == "full":
                self.anchors[c.anchor] = np.stack([b.points(body, local)[0] for body, local in self.model.patch(c.site)])
            else:
                self.anchors[c.anchor] = b.site_xpos[0, self.model.sites[c.site]].copy()
            self.anchored_at[c.anchor] = kp
            new = True
        for c in self.active_bearing():
            if c.site not in self.anchors:
                self.anchors[c.site] = self._bearing_points(b, c)[2][0].copy()
                self.anchored_at[c.site] = kp
                new = True
        if self.bar and any(c.prop == self.bar for c in self.active_grips()) and f"grip@prop.{self.bar}" not in self.anchors:
            self.anchors[f"grip@prop.{self.bar}"] = self.grip_frame(b)[0][0].copy()
            self.anchored_at[f"grip@prop.{self.bar}"] = kp
            new = True
        new = self.fix_machines(b, kp) or new
        new = self.fix_rest_anchors(b, kp) or new
        return self.fix_equipment_anchors(b, kp) or new
