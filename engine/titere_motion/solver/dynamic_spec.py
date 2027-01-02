"""What ``params.dynamics`` and the phases marked ``flight`` say, for one profile.

    "params": {"dynamics": true}                      moved by forces, every foot on the floor
    "params": {"dynamics": {"jump_height": {"v": 0.2, "unit": "m"}, ...}}
    "phases": [..., {"to": "landing", "dur": 0.1, "flight": true}, ...]

A spec with ``params.dynamics`` is solved over all its frames at once (solver.trajectory) and judged by what
its forces do (gates.dynamic): the centre of pressure, not the centre of mass, lies over the support, and the
speeds and accelerations have caps of their own (table ``dynamics``). Fields, all optional:

    jump_height    m, H    rise of the centre of mass over a level flight. Gravity turns it into the flight's
                           time, T = sqrt(8 h / g): the flight's ``dur`` is then only its share among several
                           flight phases, and the other phases share the rest of the rep as their ``dur`` say
    advance        m, H    the body ends the rep this far ahead of where it began, in the same pose: the loop
                           closes on itself moved forward
    advance_left   m, H    the same toward the subject's left
    heel_off       ratio   a foot whose heel leaves while its ball stays (contacts ``sole`` then ``forefoot``):
                           the share of that phase the heel still bears (HEEL_OFF without it)
    heel_down      ratio   the same foot coming down: the share of the phase before the heel bears (HEEL_DOWN)

Without ``jump_height`` a flight lasts its ``dur``, and the rise is what gravity makes of that time. The frame
grid rounds a flight to whole frames (1/30 s).

A flight is a phase, or several in a row, whose two ends are the last frame with a contact and the first one
with a contact again; its frames between have none."""

from __future__ import annotations

import dataclasses

G = 9.81
FIELDS = ("jump_height", "advance", "advance_left", "heel_off", "heel_down")
FEET = ("sole", "forefoot", "heel", "toe_tip", "mt1_head", "mt5_head", "foot_side")
HEEL_OFF = 0.6
HEEL_DOWN = 0.35


def identity() -> dict:
    return {"HEEL_OFF": HEEL_OFF, "HEEL_DOWN": HEEL_DOWN}


@dataclasses.dataclass(frozen=True)
class Dynamics:
    flights: tuple = ()               # ((last frame on the floor, first one on it again), ...)
    advance: tuple = (0.0, 0.0)       # (forward, left) in m over the rep
    heel_off: float = HEEL_OFF
    heel_down: float = HEEL_DOWN
    jump_height_m: float | None = None

    def in_flight(self, i: int) -> bool:
        return any(a < i < b for a, b in self.flights)

    @property
    def shift(self) -> tuple:
        """(x, y, z) in the world from the first frame to the last: forward is -Y, left +X."""
        return (self.advance[1], -self.advance[0], 0.0)

    def carried(self) -> dict:
        """What the compiled motion carries (motion.format ``dynamics``)."""
        out = {"flights": [[a + 1, b - 1] for a, b in self.flights]}
        if any(self.advance):
            out["advance_m"] = [float(v) for v in self.advance]
        if self.jump_height_m is not None:
            out["jump_height_m"] = float(self.jump_height_m)
        return out


def declared(params: dict):
    """The spec's ``params.dynamics`` as a dict of fields, or None for a spec without it."""
    d = params.get("dynamics")
    if d is None or d is False:
        return None
    return {} if d is True else d


def problems(doc: dict) -> list:
    """Why the spec's dynamics cannot be solved (empty when it can, or has none)."""
    params = doc.get("params", {})
    d = declared(params)
    phases = doc.get("phases", [])
    flights = [p for p in phases if p.get("flight")]
    if d is None:
        return ["phases: a flight needs params.dynamics"] if flights else []
    if not isinstance(d, dict):
        return [f"params.dynamics: true or an object with {', '.join(FIELDS)}, got {d!r}"]
    out = [f"params.dynamics.{k}: unknown field (it takes {', '.join(FIELDS)})" for k in sorted(set(d) - set(FIELDS))]
    for k in FIELDS:
        q = d.get(k)
        if q is None:
            continue
        units = ("ratio",) if k.startswith("heel") else ("m", "H")
        if not isinstance(q, dict) or q.get("unit") not in units or not isinstance(q.get("v"), (int, float)):
            out.append(f"params.dynamics.{k}: a quantity in {' or '.join(units)}, got {q!r}")
        elif k.startswith("heel") and not 0.0 <= q["v"] <= 1.0:
            out.append(f"params.dynamics.{k}: a share of its phase, 0 to 1, got {q['v']!r}")
        elif k == "jump_height" and not q["v"] > 0.0:
            out.append(f"params.dynamics.jump_height: must be positive, got {q['v']!r}")
    if "jump_height" in d and not flights:
        out.append("params.dynamics.jump_height: no phase is marked flight")
    if params.get("posture") != "stance":
        out.append("params.dynamics: solved for posture stance (on the feet)")
    out += unsupported(doc) + footing(doc)
    if not out:
        out += too_short(doc)
    for k, p in enumerate(phases):
        if p.get("flight") and "hold" in p:
            out.append(f"phase {k + 1}: a flight is a movement (to), nothing holds a body in the air")
    if phases and phases[0].get("flight"):
        out.append("phases: the rep starts on the floor; begin it at a landing or after it")
    if (doc.get("balance") or {}).get("com_over") == "midfoot":
        out.append("balance: com_over midfoot is for balanced poses; with params.dynamics the centre of pressure is judged "
                   "(com_over base_of_support)")
    if any(k in d for k in ("advance", "advance_left")) and phases:
        first, last = phases[0].get("hold"), phases[-1].get("hold", phases[-1].get("to"))
        kps = doc.get("keyposes", {})
        if first is None:
            out.append("params.dynamics.advance: begin the rep with a short hold of the pose it starts from")
        elif first != last and kps.get(first, {}).get("targets") != kps.get(last, {}).get("targets"):
            out.append(f"params.dynamics.advance: the rep ends in the pose it began; {last!r} needs the targets of {first!r}")
    return out


# the loads the trajectory carries and the things that stand still; any other kind, one added later too, is refused
LOADS = ("barbell", "dumbbell", "kettlebell")
KNOWN_PROPS = (*LOADS, "bench", "adjustable_bench", "box", "mat")


def unsupported(doc: dict) -> list:
    """What the trajectory has no forces for: refused, not solved as if it were not there."""
    from titere_motion import grip
    out, props = [], doc.get("props") or {}
    for name, p in sorted(props.items()):
        if p.get("kind") not in KNOWN_PROPS or "rail" in p:
            out.append(f"params.dynamics: the pull or the push of props.{name} on a moving body is not solved yet")
    for c in doc.get("contacts", []):
        sites = c["site"] if isinstance(c["site"], list) else [c["site"]]
        prop = props.get(c["on"].split(".")[1], {}) if c["on"].startswith("prop.") else {}
        if prop.get("kind") in LOADS:
            if c.get("phase", "all") != "all":
                out.append(f"params.dynamics: {c['on']} is held or borne through the whole rep; a load taken up, let go or "
                           "passed from one place to another is not solved yet")
        elif any(s.split(".")[0] not in FEET for s in sites):
            out.append(f"params.dynamics: {', '.join(sites)} on {c['on']}: only the feet carry the body of a dynamic spec yet")
    if grip.differ(doc.get("params", {})):
        out.append("params.dynamics: a different grip in each hand is not solved yet")
    return out


def name_of(phases: list, k: int) -> str:
    p = phases[k]
    return f"phase {k + 1} ({'hold' if 'hold' in p else 'to'} {p.get('hold', p.get('to'))!r})"


def footing(doc: dict) -> list:
    """Where the rep says nothing of what holds the body: a keypose outside a flight without a foot down, two of them that
    no foot joins, and a keypose a flight passes through with its feet down (they would be dropped without a word)."""
    phases, props = doc.get("phases", []), doc.get("props") or {}

    def down(kp) -> set:
        out = set()
        for k, c in enumerate(doc.get("contacts", [])):
            on, when = c["on"], c.get("phase", "all")
            if on.startswith("prop.") and props.get(on.split(".")[1], {}).get("kind") in LOADS:
                continue
            if when == "all" or kp == when or isinstance(when, list) and kp in when:
                out |= {(k, s) for s in (c["site"] if isinstance(c["site"], list) else [c["site"]])}
        return out

    def end(p):
        return p.get("hold", p.get("to"))

    out, bare = [], set()
    flights = groups(phases)
    air = {k for a, b in flights for k in range(a, b + 1)}
    for a, b in flights:
        for k in range(a, b):
            if down(end(phases[k])):
                out.append(f"{name_of(phases, k)}: a flight passes through {end(phases[k])!r} in the air, but contacts hold the "
                           "body there; give the keypose none (a contact without phase, or with phase all, is in every keypose), "
                           "or end the flight in it")
    for k, p in enumerate(phases):
        kp, before = end(p), end(phases[k - 1])
        lands = k not in air or k in {b for _, b in flights}
        if lands and not down(kp):
            if kp not in bare:
                out.append(f"{name_of(phases, k)}: no contact holds the body at {kp!r}; give it a foot on the floor, or mark the "
                           "phases that pass through the air flight: true")
            bare.add(kp)
        elif k not in air and "to" in p and down(before) and not down(before) & down(kp):
            out.append(f"{name_of(phases, k)}: no contact stays from {before!r} to {kp!r}, so nothing holds the body between "
                       "them; keep a foot in both, or mark the phase flight: true")
    return out


def too_short(doc: dict) -> list:
    """Flights the frame grid leaves without a frame in the air."""
    from titere_motion.solver import timing
    rep = (doc.get("params", {}).get("rep_duration") or {}).get("v")
    if not isinstance(rep, (int, float)) or rep <= 0:
        return []
    try:
        phases = timed(doc, rep, {"m": 1.0, "H": 1.7})
    except ValueError:
        return []                                    # said where the problem is built
    return in_air(phases, rep, timing.FPS)


def in_air(phases: list, rep_s: float, fps: int) -> list:
    """Of phases already timed: the flights whose two ends are less than two frames apart, as solver.timing lays them out."""
    n, ends, total = int(round(rep_s * fps)), [0], 0.0
    for p in phases:
        total += float(p["dur"])
        ends.append(int(round(total * n)))
    return [f"{name_of(phases, a)}: this flight lasts {sum(p['dur'] for p in phases[a:b + 1]) * rep_s:.3f} s and has no frame in "
            f"the air at {fps} fps; it takes {2 / fps:.3f} s, a jump_height of {1e3 * G * (2 / fps) ** 2 / 8:.0f} mm, at the least"
            for a, b in groups(phases) if ends[b + 1] - ends[a] < 2]


def groups(phases: list) -> list:
    """[(first, last) index of the phases of each flight], consecutive flight phases being one flight."""
    out = []
    for k, p in enumerate(phases):
        if p.get("flight"):
            if out and out[-1][1] == k - 1:
                out[-1] = (out[-1][0], k)
            else:
                out.append((k, k))
    return out


def timed(doc: dict, rep_s: float, scale: dict) -> list:
    """The spec's phases with the flights as long as ``jump_height`` makes them, the others sharing the rest of
    the rep in proportion to their ``dur``; as written without it."""
    phases = [dict(p) for p in doc.get("phases", [])]
    d = declared(doc.get("params", {})) or {}
    if "jump_height" not in d:
        return phases
    h = float(d["jump_height"]["v"]) * scale[d["jump_height"]["unit"]]
    each = (8.0 * h / G) ** 0.5 / rep_s
    air = groups(phases)
    rest = sum(p["dur"] for p in phases if not p.get("flight"))
    left = 1.0 - each * len(air)
    if left <= 0.0:
        raise ValueError(f"params.dynamics.jump_height: {len(air)} flight(s) of {each * rep_s:.2f} s do not fit in a rep of {rep_s:g} s")
    for a, b in air:
        own = sum(p["dur"] for p in phases[a:b + 1])
        for p in phases[a:b + 1]:
            p["dur"] = each * p["dur"] / own
    for p in phases:
        if not p.get("flight"):
            p["dur"] = left * p["dur"] / rest
    return phases


def build(doc: dict, timing, scale: dict):
    """Dynamics of a resolved spec on its frames (``timing``: laid out from ``timed``), or None."""
    d = declared(doc.get("params", {}))
    if d is None:
        return None
    spans = timing.spans

    def q(k, default=0.0):
        return float(d[k]["v"]) * (1.0 if d[k]["unit"] == "ratio" else scale[d[k]["unit"]]) if k in d else default

    return Dynamics(flights=tuple((spans[a].origin, spans[b].end) for a, b in groups(doc["phases"])),
                    advance=(q("advance"), q("advance_left")), heel_off=q("heel_off", HEEL_OFF),
                    heel_down=q("heel_down", HEEL_DOWN), jump_height_m=q("jump_height") if "jump_height" in d else None)


def heel_carry(problem) -> dict:
    """Problem.carry of a dynamic spec: on a transition where the sole of a foot is let go or taken while its
    forefoot stays, over how many frames of it the sole bears."""
    dyn, out = problem.dynamics, {}
    for sp in problem.timing.spans:
        if sp.name != "to" or dyn.in_flight(sp.start) and dyn.in_flight(sp.end - 1):
            continue
        length = sp.end - sp.start
        for c in problem.contacts:
            base, _, side = c.site.partition(".")
            if base != "sole" or c.active_in(sp.source) == c.active_in(sp.keypose):
                continue
            if not any(o.site == f"forefoot.{side}" and o.active_in(sp.source) and o.active_in(sp.keypose)
                       for o in problem.contacts):
                continue
            share = dyn.heel_off if c.active_in(sp.source) else 1.0 - dyn.heel_down
            out.setdefault(sp.start, {})[c.key] = int(round(share * length))
    return out
