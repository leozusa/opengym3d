"""A resolved spec turned into what the solver needs for one profile: the model's props, the
contacts and where the first keypose places them, the targets of every keypose in solver
units, the timing.

Units: degree measures stay in degrees here (the tasks use radians), measures in H become
metres, prop targets are in metres (x, y, z) or degrees (tilt). Placement params:

    stance_width            hip_width   distance between the sole centres
    toe_out                 deg         each foot turned out from forward by this angle (feet
                                        parallel without it, within 30 deg of forward)
    hand_half_width         shoulder_half  palm centre to the midline, palms on a support
    hands_forward_of_origin H           palm centres ahead (-Y) of the world origin
    foot_half_width         H           toe tip (or sole centre) to the midline
    grip.half_width         shoulder_half  palm centre to the bar centre along the bar
    sacrum_from_pad_end     H or m      on a bench: the sacrum this far from the pad's foot end
                                        (default settings.BENCH_SACRUM_FROM_END_M)

    moving_joint            wrist       the wrist moves the load (a wrist curl): what the keyposes say of it
                                        replaces the neutral wrist of a loaded grip

Props the solver places: an exercise mat and a flat bench are static pads centred on the world
origin, their long axis along Y (a bench's pad top at its declared pad_height); a body lying on a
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
(with a palm on a held prop: the pronation-by-grip coupling), ``bar_position: high_bar`` (with a
bar on the upper back: its bearing patch), ``bar_path`` of a kind the solver keeps (its other
fields are listed one by one, ``bar_path.<field>``): vertical over the midfoot (a P3 row on
every frame), or on a bench the J from over the shoulders (keypose 'top') to the lower sternum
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
from titere_motion import skeleton
from titere_motion.measures import DUMBBELL_PATH_FIELDS
from titere_motion.errors import MotionError
from titere_motion.model import arm_supports, build_model, equipment
from titere_motion.model.anthropometry import anthropometry, profile as make_profile
from titere_motion.model.mjcf import site_table
from titere_motion.quantities import for_profile
from titere_motion.solver import equipment_props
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
BEARING_SITES = ("upper_back",)

ORIENT_SUPPORTED = {
    "support_palm": {"fingers": {"forward"}},
    "support_sole": {"toes": {"forward"}},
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
    """The wrist's measures ``params.moving_joint`` hands over to the keyposes; empty without the param. Refused
    when nothing would come of it: another joint, or no wrist target that changes from one keypose to another."""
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
                said.setdefault((WRIST_DOF_OF[m], name[len(m):]), {})[kp] = tuple(None if v is None else sign * v for v in (t.v, t.lo, t.hi))
    out = frozenset(m for (m, _), by in said.items() if len(set(by.values())) > 1 or 0 < len(by) < len(keyposes))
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

    @property
    def prop(self) -> str | None:
        return self.on.split(".")[1] if self.on.startswith("prop.") else None

    @property
    def key(self) -> str:
        return f"{self.site}@{self.on}"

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
    motion_key: str = ""
    dumbbell_path: dict | None = None     # see the module docstring (``path``) and dumbbell_path()
    # keyposes marked "interpolate" (edit points added in the studio): solved from the time blend of
    # their neighbours in the phase sequence, their own targets as hard rows on top
    interpolate: frozenset = frozenset()
    wrist_moves: frozenset = frozenset()   # params.moving_joint: the wrist DOFs the keyposes move (WRIST_DOF_OF)

    @property
    def arms_differ(self) -> bool:
        """The hands hold with a different grip type each (a mixed grip): the arms are not mirror images."""
        return grip_mod.differ(self.params)

    def contact_active(self, c: ContactSpec, i: int) -> bool:
        """Whether a contact is active on frame i. A contact listed for some keyposes is active
        on the hold frames of those keyposes, on the last frame of a transition into one of them
        (that frame is the keypose), and on every frame of a transition between two of them; it
        is released on the first frame of a transition out of them."""
        if c.keyposes is None:
            return True
        for sp in self.timing.spans:
            if sp.start <= i <= sp.end:
                if sp.name == "hold" or i == sp.end:
                    return sp.keypose in c.keyposes
                return sp.keypose in c.keyposes and sp.source in c.keyposes
        raise IndexError(i)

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
            out[name] = {"kind": "mat", **{f"{k}_m": _q(p[k], {"m": 1.0}, f"props.{name}.{k}")
                                          for k in ("thickness", "length", "width") if k in p}}
        elif kind == "bench":
            out[name] = {"kind": "bench", **{f"{k}_m": _q(p[k], {"m": 1.0}, f"props.{name}.{k}")
                                            for k in ("pad_height", "pad_length", "pad_width") if k in p}}
        elif kind == "adjustable_bench":
            cfg = {"kind": kind, **{f"{k}_m": _q(p[k], {"m": 1.0}, f"props.{name}.{k}")
                                    for k in ADJUSTABLE_BENCH_FIELDS if k in p}}
            if "back_angle" in p:
                cfg["back_angle_deg"] = _q(p["back_angle"], {"deg": 1.0}, f"props.{name}.back_angle")
            extra = sorted(k for k in p if k not in ADJUSTABLE_BENCH_FIELDS + ("kind", "back_angle"))
            if extra:
                raise ProblemError(f"props.{name}: field(s) {', '.join(extra)} of an adjustable bench are not "
                                   f"applied by the solver (it takes {', '.join(ADJUSTABLE_BENCH_FIELDS)}, back_angle)")
            out[name] = cfg
        elif kind == arm_supports.KIND:
            out[name] = arm_supports.bench_config(doc, name, p, _q, scale, ProblemError)
        elif kind in equipment_props.FIELDS:
            out[name] = equipment_props.config(doc, name, p, _q, scale, ProblemError)
        else:
            raise ProblemError(f"props.{name}: kind {kind!r} is not supported by the solver yet")
    return out


# the dimensions (m) of a movable prop a spec may set besides its mass (model_geometry props: a
# barbell's plate radius; a dumbbell's head radius and the width of each head along the handle)
MOVABLE_PROP_FIELDS = {"barbell": ("plate_radius",), "dumbbell": ("head_radius", "head_width")}
# an adjustable bench's dimensions (m) a spec may set (model_geometry props.adjustable_bench), with
# back_angle (deg from the horizontal)
ADJUSTABLE_BENCH_FIELDS = ("seat_height", "seat_length", "seat_width", "back_length", "back_width")
STATIC_PAD_KINDS = ("mat", "bench", "adjustable_bench", "preacher_bench")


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
    tm = timing_mod.layout(doc["phases"], rep_s)      # TempoInfeasible: a phase shorter than one frame

    static = {}
    for name, cfg in props.items():
        p = model.props[name]
        if cfg["kind"] in STATIC_PAD_KINDS:
            # a static pad centred on the world origin, long axis along Y, top at its height (an
            # adjustable bench: its seat's top, the backrest rising behind it toward +Y)
            static[name] = (np.array([0.0, 0.0, p.data["pad_height_m"]]), np.array([1.0, 0.0, 0.0, 0.0]))
        elif cfg["kind"] == "fixed_bar":
            # its bars centred on the world origin, at its height
            static[name] = (np.array([0.0, 0.0, p.data["height_m"]]), np.array([1.0, 0.0, 0.0, 0.0]))
    if sum(1 for cfg in props.values() if cfg["kind"] in STATIC_PAD_KINDS) > 1:
        raise ProblemError("props: one static support prop (mat, bench or adjustable bench) per spec is supported "
                           "by the solver yet")

    contacts = []
    for c in doc.get("contacts", []):
        phase = c.get("phase", "all")
        kps = None if phase == "all" else frozenset([phase] if isinstance(phase, str) else phase)
        for s in _sites(c):
            contacts.append(ContactSpec(s, c["on"], c.get("lock", "full"), dict(c.get("orient", {})), kps))
    seen = {}
    for c in contacts:
        if c.site in seen:
            raise ProblemError(f"contact {c.site}: two contacts on one site ({seen[c.site]}, {c.on}) are not "
                               "supported by the solver yet")
        seen[c.site] = c.on
        prop = c.prop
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
            if bearing and not any(o.prop == prop and o.site.startswith("palm_center.") for o in contacts):
                raise ProblemError(f"contact {c.site} on {c.on}: the solver places a barbell between the palms; "
                                   "a bar borne without a grip is not supported yet")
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
            pads = model.props[prop].data.get("pads") or {}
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
    # lying or sitting, the feet's fore-aft place comes from the body's length (the seed), not the origin
    lying = params.get("posture") in ("supine", "supine_bench", "seated")
    if "stance_width" in params and {"sole.L", "sole.R"} & sites:
        half = 0.5 * _q(params["stance_width"], scale, "params.stance_width")
        for s, sg in (("L", 1.0), ("R", -1.0)):
            # standing, the feet are at the world origin fore and aft; lying, the body's length
            # places them (the seed centres the body on its pad)
            place(f"sole.{s}", x=sg * half, **({} if lying else {"y": 0.0}))
        used.add("stance_width")
    if "toe_out" in params and {"sole.L", "sole.R"} & sites:
        # each foot turned out by this angle from forward (-Y), toward its own side
        yaw = _q(params["toe_out"], {"deg": 1.0}, "params.toe_out")
        for s, sg in (("L", 1.0), ("R", -1.0)):
            if f"sole.{s}" in sites:
                place(f"sole.{s}", yaw=sg * yaw)
        used.add("toe_out")
    if "hand_half_width" in params:
        half = _q(params["hand_half_width"], scale, "params.hand_half_width")
        for s, sg in (("L", 1.0), ("R", -1.0)):
            if f"palm_center.{s}" in sites:
                place(f"palm_center.{s}", x=sg * half)
        used.add("hand_half_width")
    if "hands_forward_of_origin" in params:
        y = -_q(params["hands_forward_of_origin"], scale, "params.hands_forward_of_origin")
        for s in ("L", "R"):
            if f"palm_center.{s}" in sites:
                place(f"palm_center.{s}", y=y)
        used.add("hands_forward_of_origin")
    if "foot_half_width" in params:
        half = _q(params["foot_half_width"], scale, "params.foot_half_width")
        for s, sg in (("L", 1.0), ("R", -1.0)):
            for site in (f"toe_tip.{s}", f"sole.{s}"):
                if site in sites:
                    place(site, x=sg * half)
        used.add("foot_half_width")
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
                   and (model.props[c.prop].movable or model.props[c.prop].kind == "fixed_bar")
                   for c in contacts)
        fields = set()
        if "half_width" in grip:
            grip_hw = _q(grip["half_width"], scale, "params.grip.half_width")
            palms = {c.site: c.prop for c in contacts if c.site.startswith("palm_center.")}
            if palms.get("palm_center.L") is not None and palms["palm_center.L"] == palms.get("palm_center.R"):
                fields.add("half_width")                 # one prop in both hands: it says how far apart they are
        if "type" in grip and held:
            fields.add("type")
        if "style" in grip and any(c.site.startswith("palm_center.") for c in contacts):
            fields.add("style")                      # drawn, not solved (titere_motion.grip)
        if fields:
            used.add("grip")
            extra += [f"grip.{k}" for k in sorted(grip) if k not in fields]
    if params.get("bar_position") == "high_bar" and any(c.site in BEARING_SITES for c in contacts):
        # the bearing patch of a bar on the upper back (model_geometry upper_back_bar) is the high-bar
        # place on the upper trapezius; a low bar has no patch yet
        used.add("bar_position")
    for n, cfg in props.items():
        # hands whose place the prop itself sets (a goblet hold, two hands on one handle)
        own = model.props[n].data.get("grip_half_width_m") if cfg["kind"] in ("kettlebell", "dumbbell") else None
        if own is not None:
            if grip_hw is not None:
                raise ProblemError(f"params.grip.half_width: the {cfg.get('hold', 'hang')} hold of {n} sets where the "
                                   "hands are; drop it")
            grip_hw = own
    bench = next((n for n, cfg in props.items() if cfg["kind"] == "bench"), None)
    if bench is not None and "sacrum" in sites:
        from titere_motion.solver import settings
        d = settings.BENCH_SACRUM_FROM_END_M
        if "sacrum_from_pad_end" in params:
            d = _q(params["sacrum_from_pad_end"], scale, "params.sacrum_from_pad_end")
            used.add("sacrum_from_pad_end")
        place("sacrum", x=0.0, y=-0.5 * model.props[bench].data["pad_length_m"] + d)
    seat = next((n for n, cfg in props.items() if cfg["kind"] in ("adjustable_bench", arm_supports.KIND)), None)
    if seat is None and any(arm_supports.rests(c) for c in contacts):
        seat = next((c.prop for c in contacts if c.site == "ischia"), None)     # one arm on the thigh pulls the body sideways
    if seat is not None:
        # sitting on the seat: the sitting bones on the seat's midline (the seed sets the rest)
        for c in contacts:
            if c.site == "ischia" and c.prop == seat:
                place("ischia", x=0.0)
    bp = params.get("bar_path")
    if isinstance(bp, dict) and bp.get("kind") == "vertical" and bp.get("over") == "midfoot":
        # only a vertical path over the midfoot is a solver row (P3) and a gate; extra fields of
        # it are reported as not used
        extra += [f"bar_path.{k}" for k in sorted(bp) if k not in ("kind", "over")]
        bp = {"kind": "vertical", "over": "midfoot"}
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
    elif bp is not None:
        used.discard("bar_path")        # any other path: reported as not used, never silently dropped
        bp = None
    dp, dp_extra = dumbbell_path(params.get("path"), doc, contacts, props, scale)
    if dp is not None:
        used.add("path")
        extra += dp_extra
    extra = [k for k in extra if not k.endswith(".descriptive")]
    unused = sorted([k for k in params if k not in used] + extra)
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
    sym = _symmetric(contacts, keyposes)
    out = Problem(slug=doc["slug"], profile=profile, model=model, timing=tm, families=families,
                  posture=params.get("posture"), symmetric=sym, props=props, static_poses=static,
                  contacts=contacts, placement=placement, grip_half_width_m=grip_hw, keyposes=keyposes,
                  bar_path=bp, balance=doc.get("balance"),
                  residuals=dict(doc.get("residuals", {})), unused_params=unused,
                  descriptive_params=sorted(descriptive), params=dict(params),
                  motion_key=resolved.motion_key(profile), dumbbell_path=dp,
                  interpolate=frozenset(kp for kp, pose in doc.get("keyposes", {}).items()
                                        if pose.get("interpolate")), wrist_moves=moves)
    if out.arms_differ and sym:
        from titere_motion.solver import mixed_grip
        if not mixed_grip.applies(out):
            raise ProblemError("params.grip.type: a different grip in each hand is solved for both hands on one barbell, "
                               "held through the whole rep; here the two arms move as mirror images")
    return out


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
    elif c.site.startswith("sole."):
        kind = "support_sole"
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


def _symmetric(contacts, keyposes) -> bool:
    sites = {c.site for c in contacts}
    for s in sites:
        if s.endswith(".L") and s[:-2] + ".R" not in sites or s.endswith(".R") and s[:-2] + ".L" not in sites:
            return False
    for targets in keyposes.values():
        for name, t in targets.items():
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
