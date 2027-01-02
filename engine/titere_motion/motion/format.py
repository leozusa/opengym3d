"""Compiled motion: the solver's output and the gates' input (format titere.compiled/1).

One rep of one exercise for one profile, sampled at a fixed rate:

    {
      "format": "titere.compiled/1",
      "motion_key": "<sha256 of the resolved spec + compiler + profile + assets>",
      "slug": "example_deadlift", "profile": "male", "fps": 30, "n_frames": 90,
      "families": ["hinge.barbell_floor", "stance.standing"],   # template chain, nearest first
      "posture": "standing", "symmetric": true,
      "props": {"bar": {"kind": "barbell", "mass_kg": 60}},       # what the model is built with
      "bar_path": {"kind": "vertical", "over": "midfoot"},       # optional, from the spec
      "balance": {"com_over": "midfoot", "tol_H": 0.03},         # optional, the spec's balance block
      "root": {"pos": [[x, y, z], ...], "quat": [[w, x, y, z], ...]},   # pelvis (mid-hip) frame
      "joints": {"hip_flex.L": [deg, ...], ...},                # all 45 hinge DOFs, anatomical degrees
      "prop_poses": {"bar": {"pos": [[...]], "quat": [[...]]}}, # every prop, every frame
      "contacts": [{"site": "sole.L", "on": "floor", "lock": "full", "frames": [[0, 89]]}, ...],
      "wrist_moves": ["wrist_flex.L", "wrist_flex.R"],           # optional, see below
      "phases": [{"name": "hold", "keypose": "lockout", "frames": [0, 6]},
                 {"name": "to", "keypose": "floor", "frames": [7, 40]}, ...],
      "targets": {"floor": {"trunk_incl": {"unit": "deg", "v": 58, "w": 0.6}, ...}},  # optional
      "calibration": "mpfb2@1",                                  # optional, see below
      "declared": {"stance": "sumo"},                            # optional, see below
      "dynamics": {"flights": [[36, 46]], "advance_m": [0.9, 0]}  # optional, see below
    }

`on` is "floor" or "prop.<name>.<part>" (part: shaft, handle, pad). Contact and
phase frame ranges are inclusive. A frame belongs to a keypose when it lies in a
"hold" phase of that keypose, or is the last frame of a "to" phase. ``targets`` (optional,
written by the solver) are the spec's keypose targets in the measure's unit (deg or H for a
skeleton measure, m or deg for a prop), judged from the frames by the targets gate.
``wrist_moves`` (written only when there are any): the wrist measures that move the load (params.moving_joint), for which
the neutral wrist of a closed grip does not hold; whoever shows the hands' windows leaves them out (scene).
``balance`` (optional, the spec's own block) is judged by the balance gate: with com_over
"midfoot" the centre of mass stays within tol_H x stature of the midfoot (horizontally);
"base_of_support" adds nothing to the support-polygon check every motion gets.
``calibration`` (written only when the calibration switch was on at the compile) names the
calibration set whose skeleton the motion was solved on; absent means the default tables. The
gates refuse to judge a motion on a model built under another set (``CalibrationMismatch``).
``declared`` (written only when the spec has one): the words of params elbows, stance and bar_position
behind_body that the solver applied; the ROM gate checks that the frames do what they say (gates.declared).
``dynamics`` (written only for a spec with params.dynamics): the motion is moved by forces and judged by them
(gates.dynamic). ``flights`` are the frames in the air; ``advance_m`` how far forward and to the left the last frame is
from the first, which is the same pose: whoever plays the loop moves it on by that much.

save() writes canonical JSON (sorted keys, no whitespace, floats as Python
repr), so equal motions give equal bytes; load() validates the shape.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np

from titere_motion import grip
from titere_motion.model import arm_supports
from titere_motion.model.build import hinge_dofs

FORMAT = "titere.compiled/1"


class MotionFormatError(ValueError):
    pass


@dataclasses.dataclass
class Contact:
    site: str
    on: str
    lock: str = "full"
    frames: list = dataclasses.field(default_factory=list)   # [[start, end], ...] inclusive

    def active(self, i: int) -> bool:
        return any(a <= i <= b for a, b in self.frames)

    @property
    def prop(self) -> str | None:
        return self.on.split(".")[1] if self.on.startswith("prop.") else None

    @property
    def part(self) -> str | None:
        return self.on.split(".", 2)[2] if self.on.startswith("prop.") else None


@dataclasses.dataclass
class Phase:
    name: str               # hold | to
    keypose: str
    frames: tuple           # (start, end) inclusive


@dataclasses.dataclass
class CompiledMotion:
    fps: float
    root_pos: np.ndarray            # (n, 3)
    root_quat: np.ndarray           # (n, 4) w x y z
    joints: dict                    # dof -> (n,) degrees
    prop_poses: dict = dataclasses.field(default_factory=dict)   # name -> (pos (n,3), quat (n,4))
    props: dict = dataclasses.field(default_factory=dict)
    contacts: list = dataclasses.field(default_factory=list)
    phases: list = dataclasses.field(default_factory=list)
    motion_key: str = ""
    slug: str = ""
    profile: str = "male"
    families: list = dataclasses.field(default_factory=list)
    posture: str | None = "standing"
    symmetric: bool = False
    bar_path: dict | None = None
    balance: dict | None = None
    targets: dict = dataclasses.field(default_factory=dict)   # keypose -> {target: {unit, v, w, min, max}}
    wrist_moves: list = dataclasses.field(default_factory=list)   # optional: the wrist measures that move the load
    dumbbell_path: dict | None = None     # optional: a dumbbell press path, metres (solver.problem)
    calibration: str | None = None  # calibration set compiled under (``name@N``); None: the default tables
    grip: dict | None = None        # optional: {type: {L, R}} when the hands differ, {style: {L?, R?}} as drawn
    declared: dict | None = None    # optional: {word of params: value} the motion must show (gates.declared)
    dynamics: dict | None = None    # optional: moved by forces (params.dynamics): {flights: [[a, b], ...], advance_m?}


    @property
    def arms_differ(self) -> bool:
        """The hands hold with a different grip type each: symmetric but for the arms (titere_motion.grip)."""
        t = (self.grip or {}).get("type")
        return bool(t) and t["L"] != t["R"]

    @property
    def n(self) -> int:
        return int(self.root_pos.shape[0])

    def keypose_frames(self) -> dict:
        """keypose -> sorted frames where the pose is held or reached."""
        out: dict = {}
        for ph in self.phases:
            a, b = ph.frames
            fr = range(a, b + 1) if ph.name == "hold" else [b]
            out.setdefault(ph.keypose, set()).update(fr)
        return {k: sorted(v) for k, v in out.items()}

    def frame_joints(self, i: int) -> dict:
        return {k: float(v[i]) for k, v in self.joints.items()}

    def prop_pose(self, i: int) -> dict:
        return {k: (p[i], q[i]) for k, (p, q) in self.prop_poses.items()}

    def active_contacts(self, i: int) -> list:
        return [c for c in self.contacts if c.active(i)]

    # ------------------------------------------------------------ io

    def to_dict(self) -> dict:
        return {
            "format": FORMAT,
            "motion_key": self.motion_key,
            "slug": self.slug,
            "profile": self.profile,
            "fps": self.fps,
            "n_frames": self.n,
            "families": list(self.families),
            "posture": self.posture,
            "symmetric": bool(self.symmetric),
            "props": self.props,
            "bar_path": self.bar_path,
            **({"balance": self.balance} if self.balance else {}),
            "root": {"pos": _rows(self.root_pos), "quat": _rows(self.root_quat)},
            "joints": {k: [float(x) for x in self.joints[k]] for k in sorted(self.joints)},
            "prop_poses": {k: {"pos": _rows(p), "quat": _rows(q)} for k, (p, q) in sorted(self.prop_poses.items())},
            "contacts": [{"site": c.site, "on": c.on, "lock": c.lock, "frames": [list(f) for f in c.frames]}
                         for c in self.contacts],
            "phases": [{"name": p.name, "keypose": p.keypose, "frames": list(p.frames)} for p in self.phases],
            **({"wrist_moves": list(self.wrist_moves)} if self.wrist_moves else {}),
            **({"targets": self.targets} if self.targets else {}),
            **({"dumbbell_path": self.dumbbell_path} if self.dumbbell_path else {}),
            **({"calibration": self.calibration} if self.calibration is not None else {}),
            **({"grip": self.grip} if self.grip else {}),
            **({"declared": dict(self.declared)} if self.declared else {}),
            **({"dynamics": dict(self.dynamics)} if self.dynamics else {}),
        }

    @classmethod
    def from_dict(cls, doc: dict) -> "CompiledMotion":
        if doc.get("format") != FORMAT:
            raise MotionFormatError(f"format must be {FORMAT!r}, got {doc.get('format')!r}")
        n = doc.get("n_frames")
        fps = doc.get("fps")
        if not isinstance(fps, (int, float)) or fps <= 0:
            raise MotionFormatError("fps must be a positive number")
        rp = _array(doc["root"]["pos"], (n, 3), "root.pos")
        rq = _array(doc["root"]["quat"], (n, 4), "root.quat")
        if not np.allclose(np.linalg.norm(rq, axis=1), 1.0, atol=1e-6):
            raise MotionFormatError("root.quat rows must be unit quaternions")
        want = set(hinge_dofs())
        got = set(doc["joints"])
        if got != want:
            raise MotionFormatError(f"joints must be exactly the 45 hinge DOFs; missing {sorted(want - got)}, "
                                    f"unknown {sorted(got - want)}")
        joints = {k: _array(v, (n,), f"joints.{k}") for k, v in doc["joints"].items()}
        props = doc.get("props") or {}
        pp = {}
        for k, v in (doc.get("prop_poses") or {}).items():
            if k not in props:
                raise MotionFormatError(f"prop_poses.{k} has no entry in props")
            pp[k] = (_array(v["pos"], (n, 3), f"prop_poses.{k}.pos"), _array(v["quat"], (n, 4), f"prop_poses.{k}.quat"))
        missing = set(props) - set(pp)
        if missing:
            raise MotionFormatError(f"props without poses: {sorted(missing)}")
        contacts = []
        for c in doc.get("contacts", []):
            for a, b in c["frames"]:
                if not (0 <= a <= b < n):
                    raise MotionFormatError(f"contact {c['site']} on {c['on']}: frame range {[a, b]} outside 0..{n - 1}")
            on = c["on"]
            if on != "floor" and arm_supports.on_body(on):
                why = arm_supports.contact_problem(c["site"], on)
                if why:
                    raise MotionFormatError(f"contact {c['site']}: {why}")
            elif on != "floor" and not (on.startswith("prop.") and on.split(".")[1] in props):
                raise MotionFormatError(f"contact {c['site']}: unknown surface {on!r}")
            contacts.append(Contact(c["site"], on, c.get("lock", "full"), [tuple(f) for f in c["frames"]]))
        phases = []
        for p in doc.get("phases", []):
            a, b = p["frames"]
            if p["name"] not in ("hold", "to") or not (0 <= a <= b < n):
                raise MotionFormatError(f"bad phase {p}")
            phases.append(Phase(p["name"], p["keypose"], (a, b)))
        return cls(fps=float(fps), root_pos=rp, root_quat=rq, joints=joints, prop_poses=pp, props=props,
                   contacts=contacts, wrist_moves=_wrist_moves(doc.get("wrist_moves")), phases=phases, motion_key=doc.get("motion_key", ""), slug=doc.get("slug", ""),
                   profile=doc.get("profile", "male"), families=list(doc.get("families", [])),
                   posture=doc.get("posture"), symmetric=bool(doc.get("symmetric", False)),
                   bar_path=doc.get("bar_path"), balance=_balance(doc.get("balance")),
                   targets=_targets(doc.get("targets") or {}, phases), dumbbell_path=_dumbbell_path(doc, props),
                   calibration=_calibration(doc.get("calibration")), grip=_grip(doc.get("grip")),
                   declared=_declared(doc.get("declared")), dynamics=_dynamics(doc.get("dynamics"), n))


def _dynamics(d, n: int):
    """params.dynamics as the motion carries it: the frames of each flight, both ends included, in order and with a
    frame on the floor on either side; the advance (forward, left) in m."""
    if d is None:
        return None
    if not isinstance(d, dict) or not isinstance(d.get("flights"), list) or set(d) - {"flights", "advance_m", "jump_height_m"}:
        raise MotionFormatError(f"dynamics: expected {{flights: [[first, last], ...], advance_m?, jump_height_m?}}, got {d!r}")

    def number(x) -> bool:
        return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)

    last = 0
    for f in d["flights"]:
        if not isinstance(f, (list, tuple)) or len(f) != 2 or not all(isinstance(x, int) and not isinstance(x, bool) for x in f):
            raise MotionFormatError(f"dynamics.flights: expected [first, last] frames, got {f!r}")
        a, b = f
        if not last < a <= b <= n - 2:
            raise MotionFormatError(f"dynamics.flights: {[a, b]} does not fit in 1..{n - 2} after the one before")
        last = b + 1
    ahead = d.get("advance_m", [0.0, 0.0])
    if not isinstance(ahead, (list, tuple)) or len(ahead) != 2 or not all(number(x) for x in ahead):
        raise MotionFormatError(f"dynamics.advance_m: expected [forward, left] in m, got {ahead!r}")
    if not number(d.get("jump_height_m", 1.0)) or d.get("jump_height_m", 1.0) <= 0:
        raise MotionFormatError(f"dynamics.jump_height_m: expected a height in m, got {d['jump_height_m']!r}")
    return {**d, "flights": [list(f) for f in d["flights"]]}


def _declared(d):
    from titere_motion.model import bar_places
    if d is None:
        return None
    if not isinstance(d, dict) or not d or any(bar_places.DECLARED.get(k) != v for k, v in d.items()):
        raise MotionFormatError(f"declared: expected some of {bar_places.DECLARED}, got {d!r}")
    return dict(d)


def _grip(g):
    """How the hands grip, when the spec says more than one type for both: see titere_motion.grip."""
    if g is None:
        return None
    if not isinstance(g, dict) or not g or set(g) - {"type", "style"} or not all(isinstance(v, dict) for v in g.values()) \
            or grip.problems({"grip": g}):
        raise MotionFormatError(f"grip: expected {{type: {{L, R}}, style: {{L, R}}}}, got {g!r}")
    return {k: dict(v) for k, v in g.items()}


def _dumbbell_path(doc: dict, props: dict):
    """The dumbbell press path the solver kept (offsets in metres): keypose names for its
    ends, the dumbbell held on each side, the offsets it declares and its lateral exponent."""
    dp = doc.get("dumbbell_path")
    if dp is None:
        return None
    if not isinstance(dp, dict) or dp.get("kind") != "dumbbell_press" or not isinstance(dp.get("sides"), dict) \
            or not all(isinstance(dp.get(k), str) for k in ("rack", "lockout")):
        raise MotionFormatError(f"dumbbell_path: expected {{kind: dumbbell_press, rack, lockout, sides, ...}}, got {dp!r}")
    for side, prop in dp["sides"].items():
        if side not in ("L", "R") or prop not in props:
            raise MotionFormatError(f"dumbbell_path.sides: {side!r} -> {prop!r} is not a side holding a prop")
    for k, v in dp.items():
        if k.endswith("_m") or k == "lateral_exponent":
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                raise MotionFormatError(f"dumbbell_path.{k}: expected a number, got {v!r}")
    return dict(dp)


WRIST_MOVES = tuple(f"{m}.{s}" for m in ("wrist_flex", "wrist_ulnar_dev") for s in ("L", "R"))


def _wrist_moves(w) -> list:
    if w is None:
        return []
    if not isinstance(w, list) or not w or any(m not in WRIST_MOVES for m in w) or len(set(w)) < len(w):
        raise MotionFormatError(f"wrist_moves: expected some of {', '.join(WRIST_MOVES)}, got {w!r}")
    return list(w)


BALANCE_OVER = ("midfoot", "base_of_support")


def _calibration(c):
    """The calibration set a motion was compiled under: absent (the default tables) or a set id."""
    if c is None:
        return None
    if not isinstance(c, str) or not c:
        raise MotionFormatError(f"calibration must be a calibration set id such as 'mpfb2@1', got {c!r}")
    return c


def _balance(b):
    """The spec's balance block: com_over midfoot (with a positive tol_H) or base_of_support."""
    if b is None:
        return None
    if not isinstance(b, dict) or b.get("com_over") not in BALANCE_OVER:
        raise MotionFormatError(f"balance.com_over must be one of {BALANCE_OVER}, got {b!r}")
    if b["com_over"] == "midfoot":
        tol = b.get("tol_H")
        if not isinstance(tol, (int, float)) or isinstance(tol, bool) or not tol > 0:
            raise MotionFormatError(f"balance with com_over midfoot needs a positive tol_H, got {b!r}")
    return dict(b)


def _targets(t: dict, phases: list) -> dict:
    """Keypose targets: each keypose must be one of the motion's phases, each target carries a
    unit (deg, H or m) and at least a value or a bound."""
    kps = {p.keypose for p in phases}
    for kp, targets in t.items():
        if kp not in kps:
            raise MotionFormatError(f"targets.{kp}: no phase holds or reaches that keypose")
        for name, spec in targets.items():
            if spec.get("unit") not in ("deg", "H", "m") or not ({"v", "min", "max"} & set(spec)):
                raise MotionFormatError(f"targets.{kp}.{name}: needs a unit (deg, H, m) and v, min or max")
    return t


def _rows(a) -> list:
    return [[float(x) for x in r] for r in np.asarray(a, float)]


def _array(v, shape, what) -> np.ndarray:
    a = np.asarray(v, float)
    if a.shape != shape:
        raise MotionFormatError(f"{what} must have shape {shape}, got {a.shape}")
    if not np.all(np.isfinite(a)):
        raise MotionFormatError(f"{what} has non-finite values")
    return a


def dumps(motion: CompiledMotion) -> str:
    return json.dumps(motion.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)


def save(motion: CompiledMotion, path) -> Path:
    path = Path(path)
    path.write_text(dumps(motion) + "\n")
    return path


def loads(text: str) -> CompiledMotion:
    return CompiledMotion.from_dict(json.loads(text))


def load(path) -> CompiledMotion:
    return loads(Path(path).read_text())
