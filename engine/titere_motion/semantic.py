"""Checks JSON Schema cannot express, on a resolved spec.

Errors: unknown sites/muscles/targets/props/keyposes/DOFs, phase durations
that do not sum to 1, holds that do not continue from the previous pose, an
open loop, keypose targets outside the anatomical limits (hard, with the
table's tolerance), inconsistent bounds, unresolved string references, a
missing rep duration, non-draft review recorded for all profiles at once.

Warnings: technique-window breaches (physiotherapist reviews them), unused
keyposes.
"""

from dataclasses import dataclass, field

from titere_motion import muscles as muscle_vocab
from titere_motion import skeleton, tables

PHASE_SUM_TOL = 1e-6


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


def _check_muscles(doc, rep):
    m = doc.get("muscles", {})
    seen = {}
    for role in ("primary", "secondary", "stabilizer"):
        for name in m.get(role, []):
            if not muscle_vocab.is_muscle(name):
                rep.errors.append(f"unknown muscle {name!r}")
            if name in seen:
                rep.errors.append(f"muscle {name!r} is listed as both {seen[name]} and {role}")
            else:
                seen[name] = role


def _prop_of(on: str):
    return on.split(".")[1] if on.startswith("prop.") else None


def _check_contacts(doc, rep):
    props = doc.get("props", {})
    keyposes = doc.get("keyposes", {})
    for i, c in enumerate(doc.get("contacts", []), start=1):
        sites = c["site"] if isinstance(c["site"], list) else [c["site"]]
        for s in sites:
            if not skeleton.is_site(s):
                rep.errors.append(f"contact {i}: unknown site {s!r}")
        prop = _prop_of(c["on"])
        if prop is not None and prop not in props:
            rep.errors.append(f"contact {i}: prop {prop!r} is not declared in props")
        phase = c.get("phase", "all")
        if phase != "all":
            for k in phase if isinstance(phase, list) else [phase]:
                if k not in keyposes:
                    rep.errors.append(f"contact {i}: phase refers to unknown keypose {k!r}")


def _check_phases(doc, rep):
    phases = doc.get("phases", [])
    keyposes = doc.get("keyposes", {})
    if not phases:
        return
    total = sum(p["dur"] for p in phases)
    if abs(total - 1.0) > PHASE_SUM_TOL:
        rep.errors.append(f"phase durations sum to {round(total, 6):g}, expected 1")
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
    if "hold" in first and prev_end != first["hold"]:
        rep.errors.append(f"loop not closed: the rep starts at {first['hold']!r} and ends at {prev_end!r}")
    for k in keyposes:
        if k not in used:
            rep.warnings.append(f"keypose {k!r} is not used by any phase")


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
    fields = {"v": t} if _num(t) else {k: t[k] for k in ("v", "min", "max") if k in t}
    if "min" in fields and "max" in fields and fields["min"] > fields["max"]:
        rep.errors.append(f"{where}: {name} min {fields['min']!r} > max {fields['max']!r}")
    if "v" in fields and isinstance(t, dict) and (
            ("min" in fields and fields["v"] < fields["min"]) or ("max" in fields and fields["v"] > fields["max"])):
        rep.errors.append(f"{where}: {name} v {fields['v']!r} is outside its own [min, max]")
    if measure is None:
        return
    for f, x in fields.items():
        msg = tables.rom_violation(measure, x)
        if msg:
            label = name if _num(t) else f"{name} {f}"
            rep.errors.append(f"{where}: {label} {x!r} {msg}")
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


def _check_keyposes(doc, families, rep):
    for kp, pose in doc.get("keyposes", {}).items():
        for name, t in pose["targets"].items():
            _check_target(doc, kp, name, t, families, rep)


def _quantities(node, path):
    if isinstance(node, dict):
        if "v" in node and "unit" in node:
            yield path, node
        else:
            for k, v in node.items():
                yield from _quantities(v, f"{path}.{k}")


def _check_params(doc, rep):
    params = doc.get("params", {})
    rd = params.get("rep_duration")
    if not isinstance(rd, dict) or "unit" not in rd:
        rep.errors.append("params.rep_duration is required (unit s)")
    elif rd["unit"] != "s":
        rep.errors.append(f"params.rep_duration must be in s, not {rd['unit']}")
    elif rd["v"] <= 0:
        rep.errors.append("params.rep_duration must be positive")
    for where, root in (("params", params), ("props", doc.get("props", {}))):
        for path, q in _quantities(root, where):
            if ("min" in q and q["v"] < q["min"]) or ("max" in q and q["v"] > q["max"]):
                rep.errors.append(f"{path}: v {q['v']!r} is outside its own [min, max]")


def _check_review(doc, rep):
    review = doc.get("review")
    if isinstance(review, dict) and "status" in review and review["status"] != "draft":
        rep.errors.append(f"review: a {review['status']} status must be recorded per profile (review.profiles)")


def _check_residuals(doc, rep):
    for dof in doc.get("residuals", {}):
        if dof not in skeleton.DOF_NAMES:
            rep.errors.append(f"residuals: unknown DOF {dof!r}")


def check(doc: dict, family=None) -> Report:
    """Semantic report for a resolved spec. `family`: template names, nearest first."""
    families = [family] if isinstance(family, str) else list(family or [])
    rep = Report()
    _check_muscles(doc, rep)
    _check_contacts(doc, rep)
    _check_phases(doc, rep)
    _check_keyposes(doc, families, rep)
    _check_params(doc, rep)
    _check_review(doc, rep)
    _check_residuals(doc, rep)
    return rep
