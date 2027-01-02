"""Checks JSON Schema cannot express, on a resolved spec.

Errors: unknown sites/muscles/targets/props/keyposes/DOFs, phase durations
that do not sum to 1, holds that do not continue from the previous pose, an
open loop, degree targets outside the anatomical limits or the posture's
sanity range (hard, with the table's tolerance) or with no bound at all, knee
valgus over the threshold in an archetype where it fails, inconsistent
bounds, unresolved string references, references from a skeleton measure to
something that is not a quantity in its unit, a missing rep duration, quantities with
the wrong sign or unit (negative mass, non-positive widths and prop
dimensions, a width in kg), residuals beyond the bound or not increasing in
time (whichever layer wrote them), equipment the solver would refuse
(solver.equipment_props.problems), non-draft review recorded for all profiles
at once.

Warnings: technique-window breaches and knee valgus over the threshold
elsewhere (the physiotherapist reviews them), unused keyposes, phases shorter than 0.1 s.
"""

from dataclasses import dataclass, field

from titere_motion import muscles as muscle_vocab
from titere_motion import skeleton, tables
from titere_motion.model import arm_supports

PHASE_SUM_TOL = 1e-6
MIN_PHASE_S = 0.1
RESIDUAL_MAX_DEG = 10.0

# Implements gripped in a closed hand vs surfaces a flat palm can bear weight on.
SUPPORT_PROP_KINDS = frozenset({"mat", "bench", "adjustable_bench", "box", "pad", "ball"})
WRIST_MEASURES = frozenset({"wrist_flex", "wrist_ext"})
LENGTH_UNITS = ("H", "hip_width", "m", "shoulder_half")
LENGTH_NAMES = ("width", "radius", "length", "thickness", "height", "depth", "diameter")
PROP_UNITS = ("deg", "kg", "m")
PLACED_FIELDS = ("anchor", "rail", "axis")       # prop fields that hold a place: where a pulley, a rail or an axis stands
REACH_FIELDS = ("arm", "plates_arm")     # lengths of a machine set to the body: in H too
PLACE_NAMES = ("forward", "lateral")
TURN_OUT_MAX_DEG = 90.0         # a foot or a hand from pointing inward to pointing outward


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _lookup(obj, dotted: str):
    node = obj
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def muscle_problems(doc) -> list:
    """Why the muscle lists of a spec cannot stand: a name the vocabulary does not know, one in two roles."""
    m = doc.get("muscles", {})
    seen, out = {}, []
    for role in ("primary", "secondary", "stabilizer"):
        for name in m.get(role, []):
            if not muscle_vocab.is_muscle(name):
                out.append(f"unknown muscle {name!r}")
            if name in seen:
                out.append(f"muscle {name!r} is listed as both {seen[name]} and {role}")
            else:
                seen[name] = role
    return out


def _prop_of(on: str):
    return on.split(".")[1] if on.startswith("prop.") else None


def _check_contacts(doc, rep):
    props = doc.get("props", {})
    keyposes = doc.get("keyposes", {})
    for i, c in enumerate(doc.get("contacts", []), start=1):
        for s in _sites(c):
            if not skeleton.is_site(s):
                rep.errors.append(f"contact {i}: unknown site {s!r}")
            elif arm_supports.on_body(c["on"]) and arm_supports.contact_problem(s, c["on"]):
                rep.errors.append(f"contact {i}: {arm_supports.contact_problem(s, c['on'])}")
        prop = _prop_of(c["on"])
        if prop is not None and prop not in props:
            rep.errors.append(f"contact {i}: prop {prop!r} is not declared in props")
        phase = c.get("phase", "all")
        if phase != "all":
            for k in phase if isinstance(phase, list) else [phase]:
                if k not in keyposes:
                    rep.errors.append(f"contact {i}: phase refers to unknown keypose {k!r}")
            named = set(phase if isinstance(phase, list) else [phase])
            if named <= set(keyposes) and not named & {p.get("hold", p.get("to")) for p in doc.get("phases", [])}:
                rep.errors.append(f"contact {i}: active only in {', '.join(sorted(named))}, which no phase holds or "
                                  "reaches: it would never touch")
        for k, q in sorted(c.get("at", {}).items()):
            if (q["unit"] == "deg") != (k == "turn_out") or q["unit"] not in LENGTH_UNITS + ("deg",):
                rep.errors.append(f"contact {i}: at.{k} is in {'deg' if k == 'turn_out' else ', '.join(LENGTH_UNITS)}, "
                                  f"not {q['unit']}")
            elif k == "turn_out" and abs(q["v"]) > TURN_OUT_MAX_DEG:
                rep.errors.append(f"contact {i}: at.turn_out {q['v']!r} deg is outside "
                                  f"[-{TURN_OUT_MAX_DEG:g}, {TURN_OUT_MAX_DEG:g}] deg")


def _check_phases(doc, rep):
    phases = doc.get("phases", [])
    keyposes = doc.get("keyposes", {})
    if not phases:
        return
    total = sum(p["dur"] for p in phases)
    if abs(total - 1.0) > PHASE_SUM_TOL:
        rep.errors.append(f"phase durations sum to {round(total, 6):g}, expected 1")
    rep_s = (doc.get("params", {}).get("rep_duration") or {}).get("v")
    if isinstance(rep_s, (int, float)) and rep_s > 0:
        for i, p in enumerate(phases, start=1):
            if p["dur"] * rep_s < MIN_PHASE_S - 1e-9:
                rep.warnings.append(f"phase {i} lasts {p['dur'] * rep_s:.2f} s, under the {MIN_PHASE_S:g} s minimum")
    used = set()
    prev_end = None
    for i, p in enumerate(phases, start=1):
        k = p.get("hold", p.get("to"))
        used.add(k)
        if k not in keyposes:
            rep.errors.append(f"phase {i} refers to unknown keypose {k!r}")
        if "hold" in p and prev_end is not None and prev_end != k:
            rep.errors.append(f"phase {i} holds {k!r} but phase {i - 1} ends at {prev_end!r}")
        prev_end = k
    first = phases[0]
    dynamics = doc.get("params", {}).get("dynamics")
    advances = isinstance(dynamics, dict) and ("advance" in dynamics or "advance_left" in dynamics)
    if "hold" in first and prev_end != first["hold"] and not advances:      # dynamic_spec.problems compares the two poses
        rep.errors.append(f"loop not closed: the rep starts at {first['hold']!r} and ends at {prev_end!r}")
    for k in keyposes:
        if k not in used:
            rep.warnings.append(f"keypose {k!r} is not used by any phase")


def _sites(c):
    return c["site"] if isinstance(c["site"], list) else [c["site"]]


def _active_in(c, kp) -> bool:
    phase = c.get("phase", "all")
    return phase == "all" or kp == phase or (isinstance(phase, list) and kp in phase)


def _palm_support(doc, kp) -> set[str]:
    """Sides ('L', 'R') whose palm bears weight flat on the floor or a pad in keypose kp."""
    props = doc.get("props", {})
    sides = set()
    for c in doc.get("contacts", []):
        if not _active_in(c, kp):
            continue
        prop = _prop_of(c["on"])
        if prop is None:
            support = c["on"] == "floor"
        else:
            support = props.get(prop, {}).get("kind") in SUPPORT_PROP_KINDS
        if support:
            sides |= {s.split(".")[1] for s in _sites(c) if s.startswith("palm_center.")}
    return sides


def _condition(doc, kp, name, measure):
    """'palm_support' when the wrist target's side(s) bear weight on a flat palm in kp."""
    if measure not in WRIST_MEASURES:
        return None
    sides = _palm_support(doc, kp)
    side = name.rsplit(".", 1)[1] if name != measure else None
    wanted = {side} if side else {"L", "R"}
    return "palm_support" if sides and wanted <= sides else None


def _check_degrees(doc, kp, name, measure, t, fields, families, rep):
    where = f"keypose {kp!r}"
    posture = doc.get("params", {}).get("posture")
    posture = posture if isinstance(posture, str) else None
    condition = _condition(doc, kp, name, measure)
    n_errors = len(rep.errors)
    for f, x in fields.items():
        msg = tables.rom_violation(measure, x, posture=posture, condition=condition)
        if msg and "no anatomical limit" in msg:
            rep.errors.append(f"{where}: {name} {msg}")
            return
        if msg:
            label = name if _num(t) else f"{name} {f}"
            rep.errors.append(f"{where}: {label} {x!r} {msg}")
    if measure == "knee_valgus" and len(rep.errors) == n_errors:   # the hard limit already reported it
        worst = fields["max"] if "max" in fields else max(fields.values())   # largest valgus allowed
        sev = tables.knee_valgus_severity(worst, families)
        if sev:
            rule = tables.load("anatomical_limits")["rules"]["knee_valgus_over_threshold"]
            archetype = next((f for f in families if f in rule["fail_in"]), None)
            why = f"fails in {archetype}" if sev == "error" else "a warning outside " + ", ".join(rule["fail_in"])
            msg = (f"{where}: {name} allows {worst!r} deg, over the {rule['above_deg']} deg knee valgus "
                   f"threshold ({why}; {', '.join(rule['source'])})")
            (rep.errors if sev == "error" else rep.warnings).append(msg)


def _check_target(doc, kp, name, t, families, rep):
    where = f"keypose {kp!r}"
    props = doc.get("props", {})
    prop_target = name.startswith("prop.")
    if prop_target:
        m = skeleton.PROP_TARGET.match(name)
        if not m:
            rep.errors.append(f"{where}: unknown target {name!r}")
            return
        if m.group(1) not in props:
            rep.errors.append(f"{where}: prop {m.group(1)!r} is not declared in props")
            return
        measure = None
    else:
        measure = skeleton.measure_of(name)
        if measure is None:
            rep.errors.append(f"{where}: unknown target {name!r}")
            return
    if isinstance(t, str):
        found = _lookup(props.get(m.group(1), {}), t) if prop_target else None
        if found is None:
            found = _lookup(doc.get("params", {}), t)
        if found is None:
            rep.errors.append(f"{where}: target {name!r} refers to {t!r}, which is not defined")
            return
        if prop_target:
            return
        # A skeleton measure named by reference gets the same checks as the value written inline.
        if not (isinstance(found, dict) and "v" in found and "unit" in found):
            rep.errors.append(f"{where}: {name} refers to {t!r}, which is not a quantity {{v, unit}}")
            return
        unit = skeleton.MEASURES[measure]["unit"]
        if found["unit"] != unit:
            rep.errors.append(f"{where}: {name} refers to {t!r} in {found['unit']}, but {name} is in {unit}")
            return
        t = found
    fields = {"v": t} if _num(t) else {k: t[k] for k in ("v", "min", "max") if k in t}
    if "min" in fields and "max" in fields and fields["min"] > fields["max"]:
        rep.errors.append(f"{where}: {name} min {fields['min']!r} > max {fields['max']!r}")
    if "v" in fields and isinstance(t, dict) and (
            ("min" in fields and fields["v"] < fields["min"]) or ("max" in fields and fields["v"] > fields["max"])):
        rep.errors.append(f"{where}: {name} v {fields['v']!r} is outside its own [min, max]")
    if measure is None:
        return
    if skeleton.MEASURES[measure]["unit"] == "deg":
        _check_degrees(doc, kp, name, measure, t, fields, families, rep)
    hit = tables.window(families, kp, measure)
    if hit:
        fam, w = hit
        lo, hi = fields.get("min", fields.get("v")), fields.get("max", fields.get("v"))
        breach = ("v" in fields and not w["min"] <= fields["v"] <= w["max"]) or \
                 (lo is not None and lo > w["max"]) or (hi is not None and hi < w["min"])
        if breach:
            shown = fields["v"] if "v" in fields else [fields.get("min"), fields.get("max")]
            rep.warnings.append(
                f"{where}: {name} {shown!r} is outside the technique window [{w['min']}, {w['max']}] "
                f"({fam}; {', '.join(w['source'])})")


def where_kp(kp):
    return f"keypose {kp!r}"


def _check_keyposes(doc, families, rep):
    for kp, pose in doc.get("keyposes", {}).items():
        for name, t in pose["targets"].items():
            by_profile = t.get("by_profile") if isinstance(t, dict) else None
            if by_profile:
                t = {k: v for k, v in t.items() if k != "by_profile"}
            if t:
                _check_target(doc, kp, name, t, families, rep)
            measure = skeleton.measure_of(name)
            for profile, entry in sorted((by_profile or {}).items()):
                # a hard target for one profile gets every check an inline value gets
                if measure is not None and entry["unit"] != skeleton.MEASURES[measure]["unit"]:
                    rep.errors.append(f"{where_kp(kp)}: {name} by_profile.{profile} unit {entry['unit']} "
                                      f"does not fit: {name} is in {skeleton.MEASURES[measure]['unit']}")
                    continue
                _check_target(doc, kp, name, {"v": entry["v"]}, families, rep)


def _quantities(node, path):
    if isinstance(node, dict):
        if "v" in node and "unit" in node:
            yield path, node
        else:
            for k, v in node.items():
                yield from _quantities(v, f"{path}.{k}")


def _descriptive_marks(node, path):
    if isinstance(node, dict):
        if "descriptive" in node:
            yield path
        for k, v in node.items():
            yield from _descriptive_marks(v, f"{path}.{k}")


def _check_params(doc, rep):
    params = doc.get("params", {})
    rd = params.get("rep_duration")
    if not isinstance(rd, dict) or "unit" not in rd:
        rep.errors.append("params.rep_duration is required (unit s)")
    elif rd["unit"] != "s":
        rep.errors.append(f"params.rep_duration must be in s, not {rd['unit']}")
    elif rd["v"] <= 0:
        rep.errors.append("params.rep_duration must be positive")
    for path in _descriptive_marks(doc.get("props", {}), "props"):
        rep.errors.append(f"{path}: only a param may be marked descriptive; a prop's fields shape the "
                          "model and the gates")
    for where, root in (("params", params), ("props", doc.get("props", {}))):
        for path, q in _quantities(root, where):
            # a per-profile value (by_profile) gets every check v gets
            for p, value in [(path, q)] + [(f"{path}.by_profile.{k}", {**q, "v": x})
                                           for k, x in sorted((q.get("by_profile") or {}).items())]:
                if ("min" in q and value["v"] < q["min"]) or ("max" in q and value["v"] > q["max"]):
                    rep.errors.append(f"{p}: v {value['v']!r} is outside its own [min, max]")
                _check_quantity(p, value, in_props=(where == "props"), rep=rep)


def _check_grip(doc, rep):
    from titere_motion import grip
    rep.errors += grip.problems(doc.get("params"))


def _check_quantity(path, q, in_props, rep):
    """Sign and unit of a quantity: gravity and geometry are only as right as these."""
    parts = path.split(".by_profile.")[0].split(".")
    name = parts[-1]
    v, unit = q["v"], q["unit"]
    if in_props and len(parts) == 4 and parts[2] in PLACED_FIELDS:
        # where a machine stands from the world origin: signed offsets, a height above the floor
        if name == "tilt":
            if unit != "deg":
                rep.errors.append(f"{path}: a tilt is in deg, not {unit}")
        elif unit not in ("H", "m"):
            rep.errors.append(f"{path}: a place is in m or H, not {unit}")
        elif name == "height" and v <= 0:
            rep.errors.append(f"{path}: {v!r} {unit} must be positive")
        return
    if name == "stiffness" or unit == "N/m":
        if name != "stiffness" or unit != "N/m":
            rep.errors.append(f"{path}: a stiffness is in N/m, and N/m is only for a stiffness")
        elif v <= 0:
            rep.errors.append(f"{path}: {v!r} N/m must be positive")
        return
    if in_props and name == "load":
        if unit != "kg":
            rep.errors.append(f"{path}: a load is in kg, not {unit}")
        elif v <= 0:
            rep.errors.append(f"{path}: {v!r} kg must be positive")
        return
    if name == "mass" or name.endswith("_mass"):
        if unit != "kg":
            rep.errors.append(f"{path}: a mass is in kg, not {unit}")
        elif v < 0:
            rep.errors.append(f"{path}: mass {v!r} kg is negative")
        return
    is_length = any(name == n or name.endswith("_" + n) for n in LENGTH_NAMES)
    if is_length and unit not in LENGTH_UNITS:
        rep.errors.append(f"{path}: unit {unit} does not fit a length (expected one of {', '.join(LENGTH_UNITS)})")
        return
    if unit == "kg":
        rep.errors.append(f"{path}: kg is only for masses")
        return
    if in_props and len(parts) == 3 and name in REACH_FIELDS:
        if unit not in ("H", "m"):
            rep.errors.append(f"{path}: a reach is in m or H, not {unit}")
        elif v <= 0:
            rep.errors.append(f"{path}: {v!r} {unit} must be positive")
        return
    if in_props and unit not in PROP_UNITS:
        rep.errors.append(f"{path}: prop dimensions are in m, not {unit}")
        return
    if in_props and name in PLACE_NAMES:
        return                       # where a static prop stands: either side of the origin
    if (is_length or unit in ("hip_width", "shoulder_half") or (in_props and unit == "m")) and v <= 0:
        rep.errors.append(f"{path}: {v!r} {unit} must be positive")


def _check_review(doc, rep):
    review = doc.get("review")
    if isinstance(review, dict) and "status" in review and review["status"] != "draft":
        rep.errors.append(f"review: a {review['status']} status must be recorded per profile (review.profiles)")


def residual_problems(value) -> list[str]:
    """Why a residual track [[t, delta_deg], ...] is not acceptable (empty list when it is)."""
    if not isinstance(value, list) or not value:
        return ["a residual is a non-empty list of [t, delta_deg]"]
    out, last = [], None
    for pair in value:
        if (not isinstance(pair, list) or len(pair) != 2 or not all(_num(x) for x in pair)):
            return ["a residual is a list of [t, delta_deg] pairs"]
        t, d = pair
        if not 0 <= t <= 1:
            out.append(f"residual time {t} is outside [0, 1]")
        if last is not None and t <= last and "residual times must be strictly increasing" not in out:
            out.append("residual times must be strictly increasing")
        if abs(d) > RESIDUAL_MAX_DEG:
            out.append(f"residual {d} exceeds the {RESIDUAL_MAX_DEG} deg residual bound")
        last = t
    return out


def _check_residuals(doc, rep):
    """On the resolved document, so a residual is bounded whichever layer wrote it."""
    for dof, track in doc.get("residuals", {}).items():
        if dof not in skeleton.DOF_NAMES:
            rep.errors.append(f"residuals: unknown DOF {dof!r}")
        rep.errors += [f"residuals.{dof}: {m}" for m in residual_problems(track)]


def _check_equipment(doc, rep):
    """The equipment the solver would refuse: a cable without its load or its anchor, a field its attachment
    does not use."""
    from titere_motion.solver import bar_props, dynamic_spec, equipment_props, machine_props, problem, support_props
    rep.errors += equipment_props.problems(doc) + bar_props.problems(doc) + machine_props.problems(doc) + support_props.problems(doc) + \
        support_props.lean_problems(doc)
    rep.errors += dynamic_spec.problems(doc)
    if "moving_joint" in doc.get("params", {}):
        try:
            problem.wrist_moves(doc["params"], problem.keypose_targets(doc, {"H": 1.0}))
        except problem.ProblemError as err:
            rep.errors.append(str(err))


def posture_problems(doc: dict) -> list:
    """Why params.posture does not fit the spec: a name the postures table does not know (its bands and
    its start would be dropped in silence), or without the contacts that define it."""
    name = doc.get("params", {}).get("posture")
    if name is None:
        return []
    known = tables.load("postures")["defining_contacts"]["postures"]
    if name not in known:
        return [f"params.posture: unknown posture {name!r} (known: {', '.join(sorted(known))})"]
    have = {s.split(".")[0] for c in doc.get("contacts", []) for s in _sites(c)}
    return [f"params.posture: {name} needs a contact of {' or '.join(any_of)}" for any_of in known[name]
            if not have & set(any_of)]


def check(doc: dict, family=None) -> Report:
    """Semantic report for a resolved spec. `family`: template names, nearest first."""
    families = [family] if isinstance(family, str) else list(family or [])
    rep = Report()
    rep.errors += muscle_problems(doc)
    _check_contacts(doc, rep)
    _check_phases(doc, rep)
    _check_keyposes(doc, families, rep)
    _check_params(doc, rep)
    _check_grip(doc, rep)
    rep.errors += posture_problems(doc)
    _check_review(doc, rep)
    _check_residuals(doc, rep)
    if not rep.errors:
        _check_equipment(doc, rep)
    return rep
