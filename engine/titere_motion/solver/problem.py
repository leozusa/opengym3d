"""A resolved spec turned into what the solver needs for one profile: the model's props, the
contacts and where the first keypose places them, the targets of every keypose in solver
units, the timing.

Units: degree measures stay in degrees here (the tasks use radians), measures in H become
metres, prop targets are in metres (x, y, z) or degrees (tilt). Placement params:

    stance_width            hip_width   distance between the feet's centres (soles or forefeet)
    toe_out                 deg         each foot turned out from forward by this angle (feet
                                        parallel without it, within 30 deg of forward)
    hand_half_width         shoulder_half  palm centre (or forearm) to the midline, on a support
    hands_forward_of_origin H           palm centres (or forearms) ahead (-Y) of the world origin
    foot_half_width         H           foot (whatever part of it is the contact) to the midline
    grip.half_width         shoulder_half  palm centre to the bar centre along the bar
    sacrum_from_pad_end     H or m      on a bench: the sacrum this far from the pad's foot end
    mid_back_from_pad_end   H or m      the back across a bench's edge (a hip thrust): its place, the same way
                                        (default settings.BENCH_SACRUM_FROM_END_M)

    moving_joint            wrist       the wrist moves the load (a wrist curl): what the keyposes say of it
                                        replaces the neutral wrist of a loaded grip

A param that places no contact, because each of them says its own place or the limb has none, is not
used (below); one that would leave a foot or a hand out is refused.

A contact may place itself with ``at`` (world axes; it wins over the params above for that contact):

    at.forward    H, m, hip_width, shoulder_half   ahead (-Y) of the world origin
    at.lateral    same units   from the midline toward the site's own side (a central site: left)
    at.turn_out   deg          a sole, palm or forearm turned out from forward, toward its own side

One site may have several contacts as long as no keypose activates two of them: a foot that leaves the
floor and lands somewhere else, or on a box, is two contacts of its sole, each with its keyposes and its
own ``at``. On a transition between them the limb is in the air and swings from one place to the other
(run.swing_paths); ``params.step_height`` (H or m) is how high the swing arches over the straight line.

Props the solver places: static props (an exercise mat, a flat or an adjustable bench, a box) stand
centred on the world origin, their long axis along Y (a bench's pad top at its declared pad_height, a
box's top at its height), unless they say where: ``forward`` and ``lateral`` (m, of their centre: ahead
of the origin, toward the subject's left) and ``turn`` (deg about the vertical, counter-clockwise from
above); a body lying on a
bench has its head toward +Y and its feet toward -Y, the sacrum near the foot end of the pad.
A barbell sits between the palms; a dumbbell in its palm.

Contacts may be active in every phase (``phase: all``) or only in the keyposes they list
(``phase: [kp, ...]``): see ``ContactSpec.active_in`` and ``Problem.active_frames``.

A param the solver does not use is listed in ``unused_params`` and becomes a blocking P3
solver item ``param:<name>`` (run.param_items): never silent, never qa_green, unless the spec
marks it purely descriptive (``descriptive: true`` on the quantity, or on an object param or
one of its fields): then it is listed in ``descriptive_params`` (the QA report shows it) and does
not block; a param marked descriptive that the solver does apply is refused. Used: the
placement params above, ``rep_duration``, ``posture``, ``grip.half_width`` and ``grip.type``
(with a palm on a held prop: the pronation-by-grip coupling), ``bar_position``, ``elbows`` and
``arm_start`` (where the bar rests and how the arms meet it: solver.bar_props), ``bar_path`` of a kind the solver keeps (its other
fields are listed one by one, ``bar_path.<field>``): vertical over the midfoot (a P3 row on
every frame; ``forward_of_midfoot``, H or m, moves that line ahead of it: a load in front of the body
balances with the bar a few centimetres ahead), or on a bench the J from over the shoulders (keypose 'top') to the lower sternum
(keypose 'bottom'), P3 rows on those keyposes, with its optional fields
``top_toward_feet_of_shoulder`` and ``bottom_toward_feet_of_shoulder`` (H or m: the bar's
centre that far toward the feet of the midpoint of the shoulder joints, along the body) and
``horizontal_exponent`` (ratio: on the frames between the ends the bar's progress along the
body is its progress in height to this power, a slight arc; 1 or absent, a straight line).
``path`` of a dumbbell press, standing or seated (a dumbbell in each palm, keyposes 'rack' and 'lockout';
its other fields are listed one by one, ``path.<field>``): each dumbbell's centre placed from the
glenohumeral centre of its own side, in world axes (forward is -Y, lateral away from the
midline, up +Z), P3 rows on those keyposes: ``rack_lateral_of_shoulder``, ``rack_forward``
and ``rack_above_shoulder`` (H or m) on 'rack'; ``lockout_half_width`` (shoulder_half, H or m:
from the midline, the midpoint of the shoulder joints) and ``lockout_forward`` (H or m) on
'lockout', its height left to the locked-out arm. On the frames between them the height follows
the eased progress h and the horizontal place ``horizontal_exponent`` (ratio: lateral and
fore-aft progress h to this power, a straight line in the horizontal plane) or
``lateral_exponent`` (ratio: lateral progress h to this power, fore-aft progress h); with
neither, the fore-aft progress is h and the lateral place is left to the arms
(measures.dumbbell_path_progress).
"""

from __future__ import annotations

import dataclasses

import numpy as np

from titere_motion import grip as grip_mod
from titere_motion import semantic, skeleton, tables
from titere_motion.measures import DUMBBELL_PATH_FIELDS
from titere_motion.errors import MotionError
from titere_motion.model import arm_supports, bar_places, build_model, equipment, machines, supports
from titere_motion.model.anthropometry import anthropometry, profile as make_profile
from titere_motion.model.mjcf import site_table
from titere_motion.quantities import for_profile
from titere_motion.solver import bar_props, dynamic_spec, equipment_props, machine_props, support_props
from titere_motion.solver import timing as timing_mod



class ProblemError(MotionError, ValueError):
    """The spec uses something the solver cannot compile (yet): an error message, not a
    traceback (the command line reports every MotionError)."""


# Contact orientations the solver imposes, by contact kind: (orient key, values, how).
#   support palm   fingers: forward  P0, the first keypose places the flat palm with the
#                                    fingers forward within 30 deg (solve.py)
#   support sole   toes: forward     P0, same for the toes
#   barbell grip   knuckles: bar_axis P0, each hand's grip axis (the knuckle line) along the bar
#   any grip       palm: forward|down the way the palm faces is the grip type's pronation
#                                    window (couplings@1 pronation_by_grip, P4): accepted only
#                                    with params.grip.type declared
# Anything else would be dropped silently, so the spec is refused.
# Body sites that may bear a barbell without a grip (bar on the upper back): a full lock on the
# bar, which the palms also hold (the solver places the bar between the palms).
# Which places there are, and which need the palms: solver.bar_props, model.bar_places.
BEARING_SITES = bar_places.names()

# measures that are the negation of the DOF a posture band holds
BAND_OF_MEASURE = {"hip_ext": "hip_flex", "hip_abd": "hip_add"}

ORIENT_SUPPORTED = {
    "support_palm": {"fingers": {"forward"}},
    "support_sole": {"toes": {"forward"}},
    "support_forearm": {"hand": {"forward"}},
    "barbell_grip": {"knuckles": {"bar_axis"}, "palm": {"forward", "down"}},
    "dumbbell_grip": {"palm": {"forward", "down"}},
    "kettlebell_grip": {"palm": {"forward", "down"}},
    "cable_grip": {"palm": {"forward", "down"}},
    "band_grip": {"palm": {"forward", "down"}},
    "fixed_bar_grip": {"knuckles": {"bar_axis"}, "palm": {"forward", "down"}},
}


# measures of the wrist a keypose may move the load with -> the coupling (neutral_wrist_under_load) each replaces
WRIST_DOF_OF = {"wrist_flex": "wrist_flex", "wrist_ext": "wrist_flex", "wrist_ulnar_dev": "wrist_ulnar_dev"}


def keypose_targets(doc: dict, scale: dict) -> dict:
    """kp -> {name: Target} in solver units."""
    return {kp: {name: _target(doc, name, t, scale) for name, t in sorted(pose["targets"].items())}
            for kp, pose in doc.get("keyposes", {}).items()}


def wrist_moves(params: dict, keyposes: dict) -> frozenset:
    """The wrist measures, with their side, ``params.moving_joint`` hands over to the keyposes; empty without the
    param. A target without a side moves both wrists, one with it only its own: the other hand keeps the neutral
    wrist of its grip. Refused when nothing would come of it: another joint, or no wrist target that changes from
    one keypose to another."""
    joint = params.get("moving_joint")
    if joint is None or is_descriptive(joint):
        return frozenset()
    if joint != "wrist":
        raise ProblemError(f"params.moving_joint: only wrist needs saying (the other joints follow their targets), got {joint!r}")
    said: dict = {}
    for kp, targets in keyposes.items():
        for name, t in targets.items():
            m = skeleton.measure_of(name)
            if m in WRIST_DOF_OF:
                if t.v is not None and not t.hard:
                    raise ProblemError(f"params.moving_joint: wrist, so {name} is what the exercise does; in keypose {kp!r} give it "
                                       "without a weight (a weighted value may be traded away and the wrist left still)")
                sign = -1.0 if m == "wrist_ext" else 1.0
                for side in (name[-1],) if name[len(m):] else ("L", "R"):
                    said.setdefault(f"{WRIST_DOF_OF[m]}.{side}", {}).setdefault(kp, []).append(
                        tuple(None if v is None else sign * v for v in (t.v, t.lo, t.hi)))
    out = frozenset(m for m, by in said.items() if len({tuple(v) for v in by.values()}) > 1 or len(by) < len(keyposes))
    if not out:
        raise ProblemError("params.moving_joint: wrist, but no keypose moves it; give wrist_flex, wrist_ext or wrist_ulnar_dev "
                           "a different target in each keypose")
    return out


@dataclasses.dataclass
class Target:
    name: str                # measure (with .L/.R) or prop.<p>.<axis>
    unit: str                # deg | m
    v: float | None = None
    w: float | None = None
    lo: float | None = None
    hi: float | None = None

    @property
    def hard(self) -> bool:
        """A bound, or a value without a weight below 1."""
        return self.v is None or self.w is None or self.w >= 1.0

    def as_dict(self) -> dict:
        out = {"unit": self.unit}
        for k, v in (("v", self.v), ("w", self.w), ("min", self.lo), ("max", self.hi)):
            if v is not None:
                out[k] = v
        return out


@dataclasses.dataclass
class ContactSpec:
    site: str
    on: str
    lock: str
    orient: dict
    keyposes: frozenset | None = None     # None: every phase; else the keyposes it is active in
    index: int = 1                        # 1 for the site's first contact, 2 for its second...

    @property
    def anchor(self) -> str:
        """The name its anchor and placement are kept under: the site, or site#k for its k-th contact."""
        return self.site if self.index == 1 else f"{self.site}#{self.index}"

    @property
    def prop(self) -> str | None:
        return self.on.split(".")[1] if self.on.startswith("prop.") else None

    @property
    def key(self) -> str:
        return f"{self.site}@{self.on}" + ("" if self.index == 1 else f"#{self.index}")

    def active_in(self, kp: str) -> bool:
        return self.keyposes is None or kp in self.keyposes


@dataclasses.dataclass
class Problem:
    slug: str
    profile: str
    model: object
    timing: object
    families: list
    posture: str | None
    symmetric: bool
    props: dict                       # model prop configs
    static_poses: dict                # prop -> (pos, quat) for static props
    contacts: list                    # ContactSpec
    placement: dict                   # site -> {"x": m, "y": m}
    grip_half_width_m: float | None
    keyposes: dict                    # kp -> {name: Target}
    bar_path: dict | None
    balance: dict | None
    residuals: dict
    unused_params: list
    descriptive_params: list = dataclasses.field(default_factory=list)
    params: dict = dataclasses.field(default_factory=dict)
    closer: bool = False              # the second way to solve, for a motion the first leaves red (support_rows.CLOSER)
    motion_key: str = ""
    dumbbell_path: dict | None = None     # see the module docstring (``path``) and dumbbell_path()
    # keyposes marked "interpolate" (edit points added in the studio): solved from the time blend of
    # their neighbours in the phase sequence, their own targets as hard rows on top
    interpolate: frozenset = frozenset()
    step_height_m: float | None = None     # params.step_height: the arch of a swing (None: the default)
    # first frame of a transition -> {contact key: frames it carries the body into or before it} (weight_transfer)
    carry: dict = dataclasses.field(default_factory=dict)
    dynamics: dynamic_spec.Dynamics | None = None     # params.dynamics: moved by forces (solver.trajectory)

    @property
    def mirrored_arms(self) -> bool:
        """In a spec that is not symmetric (uneven feet), both hands on one barbell from start to end and nothing
        asked of one arm alone: the arms are mirror images of each other, and the bar lies along the shoulders."""
        held = {c.site: c for c in self.contacts if c.site.startswith("palm_center.")}
        on = {c.prop for c in held.values()}
        if self.symmetric or len(held) != 2 or len(on) != 1 or None in on or self.props[min(on)]["kind"] != "barbell" or \
                any(c.keyposes is not None for c in held.values()):
            return False
        for targets in self.keyposes.values():
            for name, t in targets.items():
                if name[-2:] in (".L", ".R") and name.startswith(ARM_MEASURES):
                    o = targets.get(name[:-1] + ("R" if name[-1] == "L" else "L"))
                    if o is None or (o.v, o.lo, o.hi) != (t.v, t.lo, t.hi):
                        return False
        return True
    # how far (deg) from square across the palms the bar may lie (params.grip.oblique); 0: exactly square
    grip_oblique_deg: float = 0.0
    wrist_moves: frozenset = frozenset()   # params.moving_joint: the wrist measures the keyposes move, with their side (wrist_flex.L)

    @property
    def arms_differ(self) -> bool:
        """The hands hold with a different grip type each (a mixed grip): the arms are not mirror images."""
        return grip_mod.differ(self.params)

    def contact_active(self, c: ContactSpec, i: int) -> bool:
        """Whether a contact is active on frame i. A contact listed for some keyposes is active
        on the hold frames of those keyposes, on the last frame of a transition into one of them
        (that frame is the keypose), and on every frame of a transition between two of them; it
        is released on the first frame of a transition out of them, unless it still carries the body
        there (``carry``: so many frames more, and as many before the keypose that puts it down)."""
        if self.dynamics is not None and self.dynamics.in_flight(i) and (c.prop is None or not self.model.props[c.prop].movable):
            return False
        if self.dynamics is not None and i == 0 and self.timing.spans[0].name == "to":
            i = self.timing.n - 1                # the rep's last keypose, a rep earlier
        if c.keyposes is None:
            return True
        for sp in self.timing.spans:
            if sp.start <= i <= sp.end:
                if sp.name == "hold" or i == sp.end:
                    return sp.keypose in c.keyposes
                more = self.carry.get(sp.start, {}).get(c.key, 0)
                return (sp.keypose in c.keyposes and sp.source in c.keyposes) or \
                    (sp.source in c.keyposes and i < sp.start + more) or \
                    (sp.keypose in c.keyposes and i >= sp.end - more)
        raise IndexError(i)

    def posture_entry(self) -> dict:
        """What the postures table says about params.posture ({} for one it does not list)."""
        return tables.load("postures")["postures"].get(self.posture) or {}

    def posture_bands(self, targets) -> dict:
        """The posture's bands a pose keeps: all of them, or, in a posture whose targets win, without
        those of the DOFs a hard target or a bound names, and widened to a weighted target's value where
        it lies outside: a preference the solver may miss does not lift what the posture keeps.
        ``targets``: {name: Target}, or the solver's rows (name, Target, ...)."""
        e = self.posture_entry()
        bands = e.get("bands", {})
        if not e.get("targets_win"):
            return bands
        out = {dof: bd for dof, bd in bands.items()}
        for name, t in targets.items() if isinstance(targets, dict) else ((x[0], x[1]) for x in targets):
            m = skeleton.measure_of(name)
            dof = BAND_OF_MEASURE.get(m, m)
            if dof not in out:
                continue
            if t.hard or t.lo is not None or t.hi is not None:
                del out[dof]
                continue
            v = -t.v if m in BAND_OF_MEASURE else t.v
            out[dof] = {**out[dof], "min": min(out[dof]["min"], v), "max": max(out[dof]["max"], v)}
        return out

    def transition_supports(self, kp: str) -> list:
        """The sets of contacts (keys) that carry the body on the transitions into and out of a
        keypose, where they are fewer than the keypose's own: the feet that stay when one steps."""
        own = frozenset(c.key for c in self.contacts if c.active_in(kp))
        out = []
        for sp in self.timing.spans:
            if sp.name == "to" and kp in (sp.source, sp.keypose):
                act = frozenset(c.key for c in self.contacts if c.active_in(sp.source) and c.active_in(sp.keypose))
                if act < own and act not in out:
                    out.append(act)
        return out

    def active_frames(self, c: ContactSpec) -> list:
        """Inclusive frame ranges [(start, end), ...] on which the contact is active."""
        out, start = [], None
        for i in range(self.timing.n):
            if self.contact_active(c, i):
                start = i if start is None else start
            elif start is not None:
                out.append((start, i - 1))
                start = None
        if start is not None:
            out.append((start, self.timing.n - 1))
        return out


def _q(x, unit_scale: dict, what: str) -> float:
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return float(x)
    if not (isinstance(x, dict) and "v" in x and "unit" in x):
        raise ProblemError(f"{what}: expected a quantity {{v, unit}}, got {x!r}")
    if x["unit"] not in unit_scale:
        raise ProblemError(f"{what}: unit {x['unit']!r} not usable here")
    return float(x["v"]) * unit_scale[x["unit"]]


def length_scale(anth) -> dict:
    """Metres per unit of length of a subject's anthropometry."""
    lm = anth.landmarks
    ischia = site_table(anth)["ischia"][1]
    # the last two are no units a spec can name: they set a preacher bench to the lifter (arm_supports.bench_config)
    return {"H": anth.H, "m": 1.0, "hip_width": 2.0 * abs(float(lm["hjc"][0])), "shoulder_half": abs(float(lm["sjc"][0])),
            "shoulder_over_seat": float(lm["sjc"][2] - ischia[2]), "shoulder_over_floor": float(lm["sjc"][2])}


def _known_fields(name: str, p: dict, fields: tuple) -> None:
    """A static prop's field the model does not build would be dropped in silence: refused."""
    extra = sorted(k for k in p if k not in fields + STATIC_PLACE_FIELDS + ("kind",))
    if extra:
        raise ProblemError(f"props.{name}: field(s) {', '.join(extra)} of a {p['kind']} are not applied by the solver "
                           f"(it takes {', '.join(fields + STATIC_PLACE_FIELDS)})")


def model_props(doc: dict, scale: dict | None = None) -> dict:
    """Model prop configs from the spec's props. ``scale``: metres per unit of the profile (H,
    shoulder_half, ...), for the equipment placed by the body's size (equipment_props)."""
    out = {}
    scale = scale or {"m": 1.0}
    for name, p in sorted((doc.get("props") or {}).items()):
        kind = p["kind"]
        if kind in ("barbell", "dumbbell"):
            cfg = {"kind": kind}
            if "mass" in p:
                cfg["mass_kg"] = _q(p["mass"], {"kg": 1.0}, f"props.{name}.mass")
            for k in MOVABLE_PROP_FIELDS[kind]:
                if k in p:
                    cfg[f"{k}_m"] = _q(p[k], {"m": 1.0}, f"props.{name}.{k}")
            own = equipment_props.BAR_FIELDS if kind == "barbell" else ("hold",)
            if kind == "barbell":
                cfg.update(equipment_props.bar_config(doc, name, p, _q, scale, ProblemError))
            else:
                cfg.update(equipment_props.dumbbell_config(doc, name, p, ProblemError))
            extra = sorted(k for k in p if k not in ("kind", "mass") + MOVABLE_PROP_FIELDS[kind] + own)
            if extra:
                # a prop field the model does not build would be dropped silently: refused
                raise ProblemError(f"props.{name}: field(s) {', '.join(extra)} of a {kind} are not applied by the "
                                   f"model (it takes mass{''.join(', ' + k for k in MOVABLE_PROP_FIELDS[kind] + own)})")
            out[name] = cfg
        elif kind == "mat":
            _known_fields(name, p, MAT_FIELDS)
            out[name] = {"kind": "mat", **{f"{k}_m": _q(p[k], {"m": 1.0}, f"props.{name}.{k}")
                                          for k in MAT_FIELDS if k in p}}
        elif kind == "bench":
            _known_fields(name, p, BENCH_FIELDS)
            out[name] = {"kind": "bench", **{f"{k}_m": _q(p[k], {"m": 1.0}, f"props.{name}.{k}")
                                            for k in BENCH_FIELDS if k in p}}
        elif kind == "box":
            _known_fields(name, p, BOX_FIELDS)
            out[name] = {"kind": kind, **{f"{k}_m": _q(p[k], {"m": 1.0}, f"props.{name}.{k}")
                                          for k in BOX_FIELDS if k in p}}
        elif kind == "adjustable_bench":
            cfg = {"kind": kind, **{f"{k}_m": _q(p[k], {"m": 1.0}, f"props.{name}.{k}")
                                    for k in ADJUSTABLE_BENCH_FIELDS if k in p}}
            if "back_angle" in p:
                cfg["back_angle_deg"] = _q(p["back_angle"], {"deg": 1.0}, f"props.{name}.back_angle")
            extra = sorted(k for k in p if k not in ADJUSTABLE_BENCH_FIELDS + STATIC_PLACE_FIELDS
                           + ("kind", "back_angle"))
            if extra:
                raise ProblemError(f"props.{name}: field(s) {', '.join(extra)} of an adjustable bench are not "
                                   f"applied by the solver (it takes {', '.join(ADJUSTABLE_BENCH_FIELDS)}, back_angle)")
            out[name] = cfg
        elif kind == arm_supports.KIND:
            out[name] = arm_supports.bench_config(doc, name, p, _q, scale, ProblemError)
        elif kind in equipment_props.FIELDS:
            out[name] = equipment_props.config(doc, name, p, _q, scale, ProblemError)
        elif kind in supports.KINDS:
            out[name] = support_props.config(doc, name, p, _q, scale, ProblemError)
        elif kind in machine_props.FIELDS:
            out[name] = machine_props.config(doc, name, p, _q, scale, ProblemError)
        else:
            raise ProblemError(f"props.{name}: kind {kind!r} is not supported by the solver yet")
    return out


# the dimensions (m) of a movable prop a spec may set besides its mass (model_geometry props: a
# barbell's plate radius; a dumbbell's head radius and the width of each head along the handle)
MOVABLE_PROP_FIELDS = {"barbell": ("plate_radius",), "dumbbell": ("head_radius", "head_width")}
# an adjustable bench's dimensions (m) a spec may set (model_geometry props.adjustable_bench), with
# back_angle (deg from the horizontal)
ADJUSTABLE_BENCH_FIELDS = ("seat_height", "seat_length", "seat_width", "back_length", "back_width")
# how far ahead of the midfoot (or behind it) a vertical bar path may run: past it the bar is over the toes
BAR_AHEAD_MAX_H = 0.06
BOX_FIELDS = ("height", "width", "length")
BENCH_FIELDS = ("pad_height", "pad_length", "pad_width")
MAT_FIELDS = ("thickness", "length", "width")
STATIC_PAD_KINDS = ("mat", "bench", "adjustable_bench", "box", "preacher_bench", "decline_bench", "pad")
# where a static prop stands (module docstring)
STATIC_PLACE_FIELDS = ("forward", "lateral", "turn")


# what the arms' and shoulder blades' measures and DOFs start with
ARM_MEASURES = ("shoulder", "scap", "elbow", "forearm", "wrist", "gh_")


def static_pose(name: str, spec: dict, height_m: float):
    """World pose (pos, quat) of a static prop: its centre and its turn about the vertical, the
    origin and no turn unless the spec's prop says otherwise; its top at ``height_m``."""
    at = {k: _q(spec[k], {"m": 1.0}, f"props.{name}.{k}") for k in ("forward", "lateral") if k in spec}
    half = 0.5 * np.radians(_q(spec["turn"], {"deg": 1.0}, f"props.{name}.turn")) if "turn" in spec else 0.0
    return (np.array([at.get("lateral", 0.0), -at["forward"] if "forward" in at else 0.0, height_m]),
            np.array([np.cos(half), 0.0, 0.0, np.sin(half)]))


def _together(a: ContactSpec, b: ContactSpec) -> bool:
    return a.keyposes is None or b.keyposes is None or bool(a.keyposes & b.keyposes)


def check_posture(doc: dict) -> None:
    """Refuse a posture the engine does not know (its bands and its start would be dropped in silence),
    one without the contacts that define it (postures table, ``defining_contacts``), and a muscle ``validate`` would
    refuse: what one of the two accepts the other does too."""
    for msg in semantic.posture_problems(doc) + semantic.muscle_problems(doc):
        raise ProblemError(msg)


def _prop(on: str) -> str | None:
    return on.split(".")[1] if on.startswith("prop.") else None


def _sites(c) -> list:
    return list(c["site"]) if isinstance(c["site"], list) else [c["site"]]


def build(resolved, profile: str) -> Problem:
    """Problem of a resolve.Resolved for a profile."""
    doc = for_profile(resolved.doc, profile)        # per-profile quantities (loads) for this profile
    params = doc.get("params", {})
    anth = anthropometry(make_profile(profile))
    H = anth.H
    scale = length_scale(anth)
    props = model_props(doc, scale)
    try:
        model = build_model(profile, props)
    except ValueError as err:
        raise ProblemError(str(err)) from err

    rep_s = _q(params["rep_duration"], {"s": 1.0}, "params.rep_duration")
    if not rep_s > 0:
        raise ProblemError(f"params.rep_duration: a rep must last a positive time, got {rep_s!r} s")
    wrong = dynamic_spec.problems(doc)
    if wrong:
        raise ProblemError("; ".join(wrong))
    try:
        phases = dynamic_spec.timed(doc, rep_s, scale)
    except ValueError as err:
        raise ProblemError(str(err)) from err
    wrong = dynamic_spec.in_air(phases, rep_s, timing_mod.FPS)
    if wrong:
        raise ProblemError("; ".join(wrong))
    tm = timing_mod.layout(phases, rep_s)             # TempoInfeasible: a phase shorter than one frame

    static = {}
    for name, cfg in props.items():
        p = model.props[name]
        if cfg["kind"] in STATIC_PAD_KINDS:
            # a static pad centred on the world origin, long axis along Y, top at its height (an
            # adjustable bench: its seat's top, the backrest rising behind it toward +Y)
            static[name] = static_pose(name, doc["props"][name], p.data["pad_height_m"])
        elif cfg["kind"] in supports.KINDS:
            # where its rollers are is the first keypose's to say (solver.support_rows)
            ahead = _q(doc["props"][name].get("forward", 0.0), {"m": 1.0}, f"props.{name}.forward")
            aside = _q(doc["props"][name].get("lateral", 0.0), {"m": 1.0}, f"props.{name}.lateral")
            static[name] = (np.array([aside, -ahead if ahead else 0.0, p.data["base_m"]]), np.array([1.0, 0.0, 0.0, 0.0]))
        elif cfg["kind"] == "fixed_bar":
            # its bars centred on the world origin, at its height
            ahead = _q(doc["props"][name].get("forward", 0.0), {"m": 1.0}, f"props.{name}.forward")
            static[name] = (np.array([0.0, -ahead if ahead else 0.0, p.data["height_m"]]), np.array([1.0, 0.0, 0.0, 0.0]))
    if sum(1 for cfg in props.values() if cfg["kind"] == "mat") > 1:
        raise ProblemError("props: one mat per spec is supported by the solver yet")

    check_posture(doc)
    wrong = bar_props.problems(doc) + machine_props.posture_problems(doc) + support_props.lean_problems(doc)
    if wrong:
        raise ProblemError("; ".join(wrong))
    held = {sp.keypose for sp in tm.spans}
    contacts, own_at = [], []
    for c in doc.get("contacts", []):
        phase = c.get("phase", "all")
        prop = c["on"].split(".")[1] if c["on"].startswith("prop.") else None
        if prop is not None and prop not in props:
            raise ProblemError(f"contact {', '.join(_sites(c))} on {c['on']}: prop {prop!r} is not declared in props")
        if phase != "all" and not set([phase] if isinstance(phase, str) else phase) & held:
            raise ProblemError(f"contact {', '.join(_sites(c))} on {c['on']}: active only in {phase!r}, which no phase "
                               "holds or reaches: it would never touch")
        kps = None if phase == "all" else frozenset([phase] if isinstance(phase, str) else phase)
        for s in _sites(c):
            s = bar_props.low_bar(params, s, props.get(_prop(c["on"]), {}).get("kind") == "barbell")
            contacts.append(ContactSpec(s, c["on"], c.get("lock", "full"), dict(c.get("orient", {})), kps))
            if "at" in c:
                own_at.append((contacts[-1], c["at"]))
    seen = {}
    for c in contacts:
        for o in seen.get(c.site, []):
            if _together(c, o):
                raise ProblemError(f"contact {c.site}: two contacts on one site ({o.on}, {c.on}) active in the same "
                                   "keypose; a site touches one place at a time")
        seen.setdefault(c.site, []).append(c)
        c.index = len(seen[c.site])
        prop = c.prop
        if prop is not None and model.props[prop].kind in machines.MOVING:
            continue                                 # machine_props.config has judged it
        if arm_supports.on_body(c.on) and arm_supports.contact_problem(c.site, c.on):
            raise ProblemError(f"contact {c.site}: {arm_supports.contact_problem(c.site, c.on)}")
        if prop is not None and model.props[prop].movable:
            kind = model.props[prop].kind
            grip = c.site.startswith("palm_center.") and kind in ("barbell", "dumbbell") + equipment.HELD_KINDS
            bearing = (not c.site.startswith("palm_center.")) and kind == "barbell" and c.site in BEARING_SITES
            if not (grip or bearing):
                raise ProblemError(f"contact {c.site} on {c.on}: a movable prop is held by palms (barbell, dumbbell, "
                                   "kettlebell, cable, band) "
                                   f"or borne by {', '.join(BEARING_SITES)} (barbell); not by this site")
            if bearing and c.lock != "full":
                raise ProblemError(f"contact {c.site} on {c.on}: a load-bearing contact on a barbell must be "
                                   "locked 'full' (the bar may not roll or slide on the body)")
            if kind in equipment.PULLED_KINDS and c.keyposes is not None:
                raise ProblemError(f"contact {c.site} on {c.on}: a {kind} is held through the whole rep (phase all): "
                                   "released, its pull would carry it away")
        if prop is not None and model.props[prop].kind == "fixed_bar":
            if not c.site.startswith("palm_center.") or c.lock == "none":
                raise ProblemError(f"contact {c.site} on {c.on}: a fixed bar is gripped by the palms, locked 'full' or "
                                   "'position' (free to roll in the hand)")
            if grip_mod.differ(params):
                raise ProblemError("params.grip.type: a mixed grip on a fixed bar is not supported by the solver yet: the path "
                                   "of a body carried by its hands (equipment_seeds.CarryPath) is fitted for two mirrored arms")
        elif prop is not None and not model.props[prop].movable:
            part = c.on.split(".", 2)[2] if c.on.count(".") >= 2 else None
            pads = {**(model.props[prop].data.get("pads") or {}), **(model.props[prop].data.get("shapes") or {}),
                    **dict.fromkeys(model.props[prop].data.get("parts", ()))}
            if part is not None and part not in pads:
                raise ProblemError(f"contact {c.site} on {c.on}: {prop} has no support pad {part!r} "
                                   f"(pads: {', '.join(sorted(pads))})")
        if c.lock not in ("full", "position", "none"):
            raise ProblemError(f"contact {c.site} on {c.on}: unknown lock {c.lock!r}")
        _check_orient(c, model, params)

    placement: dict = {}
    used = {"rep_duration", "posture", "bar_path"}

    def place(site, **kw):
        placement.setdefault(site, {}).update(kw)

    sites = {c.site for c in contacts}
    own_place = {c.anchor: at for c, at in own_at}

    def on_support(c) -> bool:
        return c.prop is None or bool(model.props[c.prop].data.get("pads")) or model.props[c.prop].kind == "ball"

    def placed(param: str, bases: tuple, segments: tuple, axis: str) -> bool:
        """Whether a placement param places some contact (then it is used). A foot or hand on a support
        by a site the param does not place, and that does not place itself, is an error: half the spec's
        stance would be silently left to the solver. Hands on a held prop or a fixed bar are where that
        prop and params.grip put them."""
        limb = [c for c in contacts if model.site_segment(c.site).split(".")[0] in segments and on_support(c)]
        left = [c for c in limb if c.site.split(".")[0] not in bases and axis not in own_place.get(c.anchor, {})]
        mine = [c for c in limb if c.site.split(".")[0] in bases and axis not in own_place.get(c.anchor, {})]
        if mine and left:
            raise ProblemError(f"params.{param} places {', '.join(bases)}; contact {left[0].site} needs its own at.{axis}")
        if mine:
            used.add(param)
        return bool(mine)

    # lying or sitting, the feet's fore-aft place comes from the body's length (the seed), not the origin
    lying = params.get("posture") in ("supine", "supine_bench", "seated", "supine_free", "floor_seated",
                                      "side_lying", "prone", "rear_support", "machine_seated", "machine_standing")
    if "stance_width" in params and placed("stance_width", STANCE_SITES, FOOT_SEGMENTS, "lateral"):
        half = 0.5 * _q(params["stance_width"], scale, "params.stance_width")
        for s, sg in (("L", 1.0), ("R", -1.0)):
            # standing, the feet are at the world origin fore and aft; lying, the body's length
            # places them (the seed centres the body on its pad)
            place(f"sole.{s}", x=sg * half, **({} if lying else {"y": 0.0}))
            # a forefoot under a heel that lifts is where its sole puts it
            if not any(a.site == f"sole.{s}" and b.site == f"forefoot.{s}" and _together(a, b)
                       for a in contacts for b in contacts):
                place(f"forefoot.{s}", x=sg * half)
    if "toe_out" in params and placed("toe_out", STANCE_SITES, FOOT_SEGMENTS, "turn_out"):
        # each foot turned out by this angle from forward (-Y), toward its own side
        yaw = _q(params["toe_out"], {"deg": 1.0}, "params.toe_out")
        for s, sg in (("L", 1.0), ("R", -1.0)):
            for site in (f"sole.{s}", f"forefoot.{s}"):
                if site in sites:
                    place(site, yaw=sg * yaw)
    if "hand_half_width" in params and placed("hand_half_width", HAND_SITES, HAND_SEGMENTS, "lateral"):
        half = _q(params["hand_half_width"], scale, "params.hand_half_width")
        for s, sg in (("L", 1.0), ("R", -1.0)):
            for site in (f"{b}.{s}" for b in HAND_SITES):
                if site in sites:
                    place(site, x=sg * half)
    if "hands_forward_of_origin" in params and placed("hands_forward_of_origin", HAND_SITES, HAND_SEGMENTS, "forward"):
        y = -_q(params["hands_forward_of_origin"], scale, "params.hands_forward_of_origin")
        for s in ("L", "R"):
            for site in (f"{b}.{s}" for b in HAND_SITES):
                if site in sites:
                    place(site, y=y)
    if "foot_half_width" in params and placed("foot_half_width", FOOT_SITES, FOOT_SEGMENTS, "lateral"):
        half = _q(params["foot_half_width"], scale, "params.foot_half_width")
        for s, sg in (("L", 1.0), ("R", -1.0)):
            for site in (f"{b}.{s}" for b in FOOT_SITES):
                if site in sites:
                    place(site, x=sg * half)
    grip_hw = None
    extra = []
    grip = params.get("grip")
    wrong = grip_mod.problems(params)
    if wrong:
        raise ProblemError("; ".join(wrong))
    if isinstance(grip, dict):
        # half_width places the hands on a bar; type shapes the forearm of every palm on a held prop
        # (the pronation-by-grip coupling, P4); any other field is reported on its own
        held = any(c.site.startswith("palm_center.") and c.prop is not None
                   and (model.props[c.prop].movable or model.props[c.prop].kind in ("fixed_bar", "straps"))
                   for c in contacts)
        fields = set()
        if "half_width" in grip:
            grip_hw = _q(grip["half_width"], scale, "params.grip.half_width")
            palms = {c.site: c.prop for c in contacts if c.site.startswith("palm_center.")}
            if palms.get("palm_center.L") is not None and palms["palm_center.L"] == palms.get("palm_center.R"):
                fields.add("half_width")                 # one prop in both hands: it says how far apart they are
        if "type" in grip and held:
            fields.add("type")
        if "oblique" in grip and held:
            fields.add("oblique")                    # bar_props.problems refuses it on anything but a straight bar
        if "style" in grip and any(c.site.startswith("palm_center.") for c in contacts):
            fields.add("style")                      # drawn, not solved (titere_motion.grip)
        if fields:
            used.add("grip")
            extra += [f"grip.{k}" for k in sorted(grip) if k not in fields]
    used |= bar_props.used(params, contacts, props)          # bar_position, elbows, arm_start
    for n, cfg in props.items():
        # hands whose place the prop itself sets (a goblet hold, two hands on one handle)
        own = model.props[n].data.get("grip_half_width_m") if cfg["kind"] in ("kettlebell", "dumbbell", "plate") else None
        if own is not None:
            if grip_hw is not None:
                raise ProblemError(f"params.grip.half_width: the {cfg.get('hold', 'hang')} hold of {n} sets where the "
                                   "hands are; drop it")
            grip_hw = own
    benches = [n for n, cfg in props.items() if cfg["kind"] in ("bench", "decline_bench")]
    bench = next((c.prop for c in contacts if c.site == "sacrum" and c.prop in benches), next(iter(benches), None))
    for c in contacts:
        if c.prop in static and c.site in ("sacrum", "upper_back", "mid_back", "ischia") and \
                params.get("posture") in (None, "supine", "supine_bench", "seated"):
            # these seeds lie or sit along the world's midline
            spec = doc["props"][c.prop]
            for k in ("lateral", "turn"):
                if k in spec and spec[k]["v"]:
                    raise ProblemError(f"props.{c.prop}.{k}: a body in posture {params.get('posture') or 'supine_bench'} "
                                       "lies along the midline; its bench moves only forward")
    from titere_motion.solver import settings
    if bench is not None and "sacrum" in sites and (props[bench]["kind"] == "bench" or any(
            c.site == "sacrum" and c.lock != "none" for c in contacts)):
        d = settings.BENCH_SACRUM_FROM_END_M
        if "sacrum_from_pad_end" in params:
            d = _q(params["sacrum_from_pad_end"], scale, "params.sacrum_from_pad_end")
            used.add("sacrum_from_pad_end")
        # near the pad's foot end, wherever the bench stands
        pos, quat = static[bench]
        along = -0.5 * model.props[bench].data["pad_length_m"] + d
        if "angle_deg" in model.props[bench].data:          # the pad leans: how far along the floor
            along *= np.cos(np.radians(model.props[bench].data["angle_deg"]))
        turn = 2.0 * np.arctan2(quat[3], quat[0])
        place("sacrum", x=float(pos[0]) - np.sin(turn) * along if turn or pos[0] else 0.0,
              y=float(pos[1]) + np.cos(turn) * along if turn else float(pos[1]) + along)
    if bench is not None and "mid_back" in sites:
        # the back across the pad's edge (a hip thrust): how far in from the edge the hips hang off
        d = settings.BENCH_BACK_FROM_END_M
        if "mid_back_from_pad_end" in params:
            d = _q(params["mid_back_from_pad_end"], scale, "params.mid_back_from_pad_end")
            used.add("mid_back_from_pad_end")
        pos, _ = static[bench]
        place("mid_back", x=float(pos[0]), y=float(pos[1]) - 0.5 * model.props[bench].data["pad_length_m"] + d)
    seat = next((n for n, cfg in props.items() if cfg["kind"] in ("adjustable_bench", arm_supports.KIND)), None)
    if seat is None and any(arm_supports.rests(c, contacts) for c in contacts):
        seat = next((c.prop for c in contacts if c.site == "ischia"), None)     # one arm on the thigh pulls the body sideways
    if seat is not None:
        # sitting on the seat: the sitting bones on the seat's midline (the seed sets the rest)
        for c in contacts:
            if c.site == "ischia" and c.prop == seat and not static[seat][1][3]:
                place("ischia", x=float(static[seat][0][0]))
    bp = params.get("bar_path")
    if isinstance(bp, dict) and bp.get("kind") == "vertical" and bp.get("over") == "midfoot":
        # only a vertical path over the midfoot is a solver row (P3) and a gate; extra fields of
        # it are reported as not used
        extra += [f"bar_path.{k}" for k in sorted(bp) if k not in ("kind", "over", "forward_of_midfoot")]
        ahead = _q(bp["forward_of_midfoot"], {"H": H, "m": 1.0}, "params.bar_path.forward_of_midfoot") \
            if "forward_of_midfoot" in bp else 0.0
        if abs(ahead) > BAR_AHEAD_MAX_H * H:
            raise ProblemError(f"params.bar_path.forward_of_midfoot: at most {BAR_AHEAD_MAX_H} H either way, got {ahead:g} m")
        bp = {"kind": "vertical", "over": "midfoot", **({"forward_of_midfoot_m": ahead} if ahead else {})}
    elif isinstance(bp, dict) and bp.get("kind") == "j_curve" and bp.get("bottom") == "lower_sternum" and \
            bp.get("top") == "over_shoulder" and bench is not None and \
            any(cfg["kind"] == "barbell" for cfg in props.values()) and {"top", "bottom"} <= set(doc.get("keyposes", {})):
        # a bench press's J: on the keypose 'bottom' the bar rests on the chest level with the
        # xiphoid, on 'top' it is over the shoulder joints (P3 keypose rows and audit); the J between
        # them comes from the keyposes' interpolation. Optional fields: where along the body each end
        # lies, toward the feet of the shoulder joints (the bottom still on the chest), and the
        # arc between them (the horizontal progress is the vertical progress to this power). Other
        # fields are reported as not used
        j = {"kind": "j_curve", "bottom": "lower_sternum", "top": "over_shoulder"}
        for end in ("top", "bottom"):
            k = f"{end}_toward_feet_of_shoulder"
            if k in bp:
                j[f"{k}_m"] = _q(bp[k], {"H": H, "m": 1.0}, f"params.bar_path.{k}")
        if "horizontal_exponent" in bp:
            e = _q(bp["horizontal_exponent"], {"ratio": 1.0}, "params.bar_path.horizontal_exponent")
            if not e > 0:
                raise ProblemError(f"params.bar_path.horizontal_exponent: must be positive, got {e!r}")
            j["horizontal_exponent"] = e
        extra += [f"bar_path.{k}" for k in sorted(bp) if k not in (
            "kind", "bottom", "top", "top_toward_feet_of_shoulder", "bottom_toward_feet_of_shoulder",
            "horizontal_exponent")]
        bp = j
    elif isinstance(bp, dict) and bp.get("kind") == "around_head" and bar_props.held_free(contacts, props):
        # pressed around the head: between keyposes the bar goes round it (solver.bar_head_path)
        extra += [f"bar_path.{k}" for k in sorted(bp) if k not in ("kind", "behind", "in_front")]
        on = {k: bp[k] for k in ("behind", "in_front") if k in bp}
        for k, kp in on.items():
            if kp not in tm.keypose_order() or list(on.values()).count(kp) > 1:
                raise ProblemError(f"params.bar_path.{k}: a keypose the phases reach, on one side only, got {kp!r}")
        bp = {"kind": "around_head", **on}
    elif bp is not None:
        used.discard("bar_path")        # any other path: reported as not used, never silently dropped
        bp = None
    if params.get("posture") == "stance":
        # standing, a foot no param or ``at`` places fore and aft is at the world origin (its sole; the
        # ball of a foot that also stands on its sole is where the sole puts it)
        on_floor = {c.site for c in contacts if c.on == "floor"}
        for c in contacts:
            base, _, side = c.site.partition(".")
            if c.on == "floor" and (base == "sole" or base == "forefoot" and f"sole.{side}" not in on_floor):
                place(c.site, y=0.0)
    # each contact's own place (``at``) over the params'
    for c in contacts:
        if c.index > 1 and c.site in placement:
            placement[c.anchor] = dict(placement[c.site])
    for c, at in own_at:
        if at and not on_support(c):
            raise ProblemError(f"contact {c.site} on {c.on}: at places a contact on the floor or a support pad; a "
                               f"{model.props[c.prop].kind} and params.grip say where the hands on it are")
        placement[c.anchor] = {**placement.get(c.anchor, {}), **contact_place(c, at, scale)}
    dp, dp_extra = dumbbell_path(params.get("path"), doc, contacts, props, scale)
    if dp is not None:
        used.add("path")
        extra += dp_extra
    extra = [k for k in extra if not k.endswith(".descriptive")]
    unused = sorted([k for k in params if k not in used and k not in ("step_height", "dynamics")] + extra)
    descriptive = descriptive_params(params)
    applied = sorted(d for d in descriptive if d not in unused and d.split(".")[0] not in unused)
    if applied:
        raise ProblemError(f"params {', '.join(applied)}: marked descriptive, but the solver applies "
                           f"{'it' if len(applied) == 1 else 'them'}; drop the mark")
    unused = [k for k in unused if k not in descriptive]

    keyposes = keypose_targets(doc, scale)

    moves = wrist_moves(params, keyposes)
    if moves:
        unused = [k for k in unused if k != "moving_joint"]

    if doc.get("residuals"):
        raise ProblemError("residuals (overlay last-resort offsets) are not applied by the solver yet; "
                           "the spec cannot be compiled without losing them")
    bal = doc.get("balance")
    if bal and bal.get("com_over") == "midfoot":
        # the solver keeps it as a P2 row and the balance gate judges it: never dropped silently
        if "tol_H" not in bal:
            raise ProblemError("balance: com_over 'midfoot' needs tol_H, the distance the solver and the "
                               "balance gate allow")
        if not {"sole.L", "sole.R"} <= {c.site for c in contacts if c.on == "floor"}:
            raise ProblemError("balance: com_over 'midfoot' needs both soles on the floor (sole.L, sole.R)")
    families = list(resolved.families)
    sym = _symmetric(contacts, keyposes, placement)
    oblique = _q(grip["oblique"], {"deg": 1.0}, "params.grip.oblique") if isinstance(grip, dict) and \
        "oblique" in grip and "grip.oblique" not in descriptive else 0.0
    out = Problem(slug=doc["slug"], profile=profile, model=model, timing=tm, families=families,
                  posture=params.get("posture"), symmetric=sym, props=props, static_poses=static,
                  contacts=contacts, placement=placement, grip_half_width_m=grip_hw, keyposes=keyposes,
                  bar_path=bp, balance=doc.get("balance"),
                  residuals=dict(doc.get("residuals", {})), unused_params=unused,
                  descriptive_params=sorted(descriptive), params=dict(params),
                  motion_key=resolved.motion_key(profile), dumbbell_path=dp,
                  grip_oblique_deg=oblique, interpolate=frozenset(kp for kp, pose in doc.get("keyposes", {}).items()
                                        if pose.get("interpolate")), wrist_moves=moves,
                  dynamics=dynamic_spec.build(doc, tm, scale))
    palms = [c.prop for c in contacts if c.site.startswith("palm_center.") and c.prop and model.props[c.prop].movable]
    if out.arms_differ and (sym or len(palms) != len(set(palms))):
        from titere_motion.solver import mixed_grip
        if not mixed_grip.applies(out):
            raise ProblemError("params.grip.type: a different grip in each hand is solved for both hands on one barbell, "
                               "held through the whole rep with nothing asked of one arm alone: the two arms move as "
                               "mirror images and then one is turned")
    if "step_height" in params:
        from titere_motion.solver import poses
        if poses.swings(out):
            out.step_height_m = _q(params["step_height"], {"H": H, "m": 1.0}, "params.step_height")
        elif "step_height" not in descriptive:
            out.unused_params = sorted(out.unused_params + ["step_height"])
    return out


def contact_place(c: ContactSpec, at: dict, scale: dict) -> dict:
    """A contact's ``at`` (module docstring) as the solver's placement: x and y (m, world), yaw (deg)."""
    side = -1.0 if c.site.endswith(".R") else 1.0
    out = {}
    if "lateral" in at:
        out["x"] = side * _q(at["lateral"], scale, f"contact {c.site}: at.lateral")
    if "forward" in at:
        out["y"] = -_q(at["forward"], scale, f"contact {c.site}: at.forward")
    if "turn_out" in at:
        if c.site.split(".")[0] not in DIRECTED_SITES or c.lock != "full":
            raise ProblemError(f"contact {c.site}: at.turn_out needs a flat {', '.join(DIRECTED_SITES)} (lock full)")
        turn = _q(at["turn_out"], {"deg": 1.0}, f"contact {c.site}: at.turn_out")
        if abs(turn) > semantic.TURN_OUT_MAX_DEG:
            raise ProblemError(f"contact {c.site}: at.turn_out {turn:g} deg is outside [-{semantic.TURN_OUT_MAX_DEG:g}, "
                               f"{semantic.TURN_OUT_MAX_DEG:g}] deg")
        out["yaw"] = side * turn
    return out


# the contacts each placement param places, by site, and the segments of the limb it is about
STANCE_SITES = ("sole", "forefoot")
FOOT_SITES = ("sole", "forefoot", "toe_tip", "heel", "instep", "heel_back", "foot_side")
HAND_SITES = ("palm_center", "forearm", "elbow")
FOOT_SEGMENTS, HAND_SEGMENTS = ("calcaneus", "toes"), ("hand", "ulna")
# sites whose patch has a long direction the solver keeps forward (Solver._direction)
DIRECTED_SITES = ("sole", "forefoot", "palm_center", "forearm")


def dumbbell_path(path, doc: dict, contacts: list, props: dict, scale: dict):
    """(path in metres or None, its fields the solver does not apply). A dumbbell press's
    ``path`` (module docstring): only with a dumbbell held in each palm (palm_center.L and .R on
    two dumbbells), the standing or seated posture and keyposes 'rack' and 'lockout'; anything else is not
    applied (the whole param is then reported as not used)."""
    if not isinstance(path, dict) or ("v" in path and "unit" in path) or is_descriptive(path):
        return None, []
    held = {c.site.split(".")[1]: c.prop for c in contacts
            if c.site in ("palm_center.L", "palm_center.R") and c.prop is not None
            and props.get(c.prop, {}).get("kind") == "dumbbell"}
    params = doc.get("params", {})
    if set(held) != {"L", "R"} or held["L"] == held["R"] or params.get("posture") not in ("standing", "seated") or \
            not {"rack", "lockout"} <= set(doc.get("keyposes", {})):
        return None, []
    out = {"kind": "dumbbell_press", "rack": "rack", "lockout": "lockout", "sides": dict(sorted(held.items()))}
    extra = []
    for k, v in sorted(path.items()):
        if k == "descriptive":
            continue
        if is_descriptive(v):
            extra.append(f"path.{k}")          # not applied; build() lists it as descriptive
        elif k in DUMBBELL_PATH_FIELDS:
            units = DUMBBELL_PATH_FIELDS[k][1]
            out[f"{k}_m"] = _q(v, {u: scale[u] for u in units}, f"params.path.{k}")
        elif k in ("lateral_exponent", "horizontal_exponent"):
            e = _q(v, {"ratio": 1.0}, f"params.path.{k}")
            if not e > 0:
                raise ProblemError(f"params.path.{k}: must be positive, got {e!r}")
            out[k] = e
        else:
            extra.append(f"path.{k}")
    if "lateral_exponent" in out and "horizontal_exponent" in out:
        raise ProblemError("params.path: lateral_exponent and horizontal_exponent both shape the lateral place; "
                           "declare one")
    if "lockout_half_width_m" in out and not out["lockout_half_width_m"] > 0:
        raise ProblemError("params.path.lockout_half_width: must be positive")
    return out, extra


def is_descriptive(value) -> bool:
    """A param marked purely descriptive: a quantity or an object carrying ``descriptive: true``."""
    return isinstance(value, dict) and value.get("descriptive") is True


def descriptive_params(params: dict) -> set:
    """Names of the params marked descriptive, as the unused list names them: a top-level param
    (``name``) or a field of an object param (``name.field``)."""
    out = set()
    for k, v in params.items():
        if is_descriptive(v):
            out.add(k)
        elif isinstance(v, dict) and not ("v" in v and "unit" in v):
            out |= {f"{k}.{f}" for f, fv in v.items() if is_descriptive(fv)}
    return out


def _check_orient(c, model, params) -> None:
    if not c.orient:
        return
    prop = c.prop
    movable = prop is not None and model.props[prop].movable
    if movable:
        kind = f"{model.props[prop].kind}_grip"
    elif prop is not None and model.props[prop].kind == "fixed_bar":
        kind = "fixed_bar_grip"
    elif c.site.startswith("palm_center."):
        kind = "support_palm"
    elif c.site.startswith(("sole.", "forefoot.")):
        kind = "support_sole"
    elif c.site.startswith("forearm."):
        kind = "support_forearm"
    else:
        kind = None
    allowed = ORIENT_SUPPORTED.get(kind, {})
    for k, v in sorted(c.orient.items()):
        if v not in allowed.get(k, set()):
            ok = ", ".join(f"{a}: {'|'.join(sorted(b))}" for a, b in sorted(allowed.items())) or "none"
            raise ProblemError(f"contact {c.site} on {c.on}: orient {k}: {v} is not imposed by the solver "
                               f"(supported here: {ok}); the spec cannot be compiled without losing it")
        if k == "palm" and not (isinstance(params.get("grip"), dict) and params["grip"].get("type")):
            raise ProblemError(f"contact {c.site} on {c.on}: orient palm: {v} is realized through the grip "
                               "type's pronation window; declare params.grip.type")


def _symmetric(contacts, keyposes, placement=None) -> bool:
    """Left and right do the same: the same contacts in the same keyposes at mirrored places, the
    same targets, and no target that bends or turns the spine to one side."""
    sites = {c.site for c in contacts}
    active = {}
    for c in contacts:
        base, _, side = c.site.partition(".")
        if side:
            pl = (placement or {}).get(c.anchor, {})
            place = tuple(None if k not in pl else round(sg * pl[k], 9)
                          for k, sg in (("x", 1.0 if side == "L" else -1.0), ("y", 1.0),
                                        ("yaw", 1.0 if side == "L" else -1.0)))
            part = c.on.split(".")[-1]
            if arm_supports.on_body(c.on):                 # an arm on the lifter's own thigh: the near one or the far one
                part = "near" if part == side else "far"
            active.setdefault(side, set()).add((base, part, c.lock, c.keyposes, place))
        elif (placement or {}).get(c.anchor, {}).get("x"):
            return False
    if active.get("L", set()) != active.get("R", set()):
        return False
    for s in sites:
        if s.endswith(".L") and s[:-2] + ".R" not in sites or s.endswith(".R") and s[:-2] + ".L" not in sites:
            return False
    for targets in keyposes.values():
        for name, t in targets.items():
            if name in skeleton.SPINE_TURNS and (t.v or (t.lo or 0.0) > 0.0 or (t.hi or 0.0) < 0.0):
                return False
            if name.endswith((".L", ".R")):
                other = name[:-2] + (".R" if name.endswith(".L") else ".L")
                o = targets.get(other)
                if o is None or (o.v, o.lo, o.hi) != (t.v, t.lo, t.hi):
                    return False
    return True


def _target(doc, name: str, t, scale) -> Target:
    pm = skeleton.PROP_TARGET.match(name)
    if isinstance(t, str):
        found = None
        if pm:
            found = (doc.get("props", {}).get(pm.group(1)) or {}).get(t)
        if found is None:
            found = doc.get("params", {}).get(t)
        if found is None:
            raise ProblemError(f"target {name}: reference {t!r} is not defined")
        t = found
        if isinstance(t, dict) and "unit" in t:
            # the referenced quantity in the target's own unit (deg; H for a skeleton length;
            # m for a prop position)
            if pm:
                native = {"deg": 1.0} if pm.group(2) == "tilt" else {"m": 1.0, "H": scale["H"]}
            elif skeleton.MEASURES[skeleton.measure_of(name)]["unit"] == "deg":
                native = {"deg": 1.0}
            else:
                native = {"H": 1.0, "m": 1.0 / scale["H"]}
            t = {"v": _q(t, native, f"target {name}")}
    if pm:
        unit = "deg" if pm.group(2) == "tilt" else "m"
        k = 1.0
    else:
        base = skeleton.measure_of(name)
        unit = "deg" if skeleton.MEASURES[base]["unit"] == "deg" else "m"
        k = 1.0 if unit == "deg" else scale["H"]
    if isinstance(t, (int, float)) and not isinstance(t, bool):
        return Target(name, unit, v=float(t) * k)
    return Target(name, unit, v=None if "v" not in t else float(t["v"]) * k, w=t.get("w"),
                  lo=None if "min" not in t else float(t["min"]) * k,
                  hi=None if "max" not in t else float(t["max"]) * k)
