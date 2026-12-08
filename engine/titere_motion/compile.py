"""Compile a spec for a profile: resolve, solve, judge, write the outputs.

    python -m titere_motion compile <slug|path> --profile male|female [--specs-dir DIR] [--out DIR]

writes, in --out (default: the current directory):

    <slug>.<profile>.compiled.json     titere.compiled/1 (the motion; canonical JSON)
    <slug>.<profile>.qa.json           titere.qa/1 report of every gate, plus the solver's own
                                       audit ("solver": unmet rows, unused params, the measured
                                       keypose values, the anchors of the contacts)
    <slug>.<profile>.infeasible.json   titere.infeasible/1, only when something is unmet: the
                                       solver's items (what it could not satisfy, gate "solver")
                                       and every failed gate check. A weighted keypose target
                                       (w < 1) beyond its tolerance is a P5 item that does not
                                       block: the file is written, its status stays FEASIBLE

Exit code: 0 qa_green; 4 INFEASIBLE (the solver could not satisfy a blocking row of the
spec: a contact, a limit, balance, joint torque or a hard target, at its priority); 2 not
green otherwise (the solver met its rows but a gate it does not model fails, e.g. the full
inverse dynamics or contact-force equilibrium, or a gate disagrees with it). Non-blocking
P5 items never change the exit code.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from titere_motion import paths, report, resolve
from titere_motion.hashing import canonical_json
from titere_motion.motion import format as motion_format

EXIT_GREEN, EXIT_NOT_GREEN, EXIT_INFEASIBLE = 0, 2, 4
PRIORITY_ORDER = report.PRIORITY_ORDER


@dataclasses.dataclass
class CompileResult:
    slug: str
    profile: str
    motion: object
    qa: dict
    infeasible: dict
    exit_code: int
    files: dict


def resolve_target(target: str, roots):
    p = Path(target)
    if p.suffix == ".json" and p.is_file():
        return resolve.resolve_file(p, roots)
    return resolve.resolve_slug(target, roots)


def merge_infeasible(rep: dict, solver_items: list) -> dict:
    """The gates' INFEASIBLE items plus the solver's own (gate 'solver'), sorted by priority. A
    target both report appears twice: the solver knew it could not meet it, the gate measured it
    on the frames. INFEASIBLE when any item blocks."""
    items = [dict(it) for it in rep["infeasible"]["items"]] + [dict(it) for it in solver_items]
    items.sort(key=lambda it: (PRIORITY_ORDER[it["priority"]], it["gate"], it["check"], it["target"]))
    out = {"schema": "titere.infeasible/1", "motion_key": rep["motion_key"], "slug": rep["slug"],
           "profile": rep["profile"], "status": report.status_of(items), "items": items}
    report.validate_infeasible(out)
    return out


def compile_resolved(res, profile: str, out_dir=None) -> CompileResult:
    from titere_motion.solver import compile_resolved as solve
    motion, sol = solve(res, profile)
    rep = report.evaluate(motion)
    rep["solver"] = {
        "items": sol.items,
        "unused_params": sol.diagnostics.get("unused_params", []),
        "measured": {kp: {k: round(v, 6) for k, v in sorted(m.items())} for kp, m in sorted(sol.measured.items())},
        "anchors": {k: [[round(float(x), 6) for x in row] for row in (v.reshape(-1, 3))]
                    for k, v in sorted(sol.anchors.items())},
    }
    inf = merge_infeasible(rep, sol.items)
    blocking = [it for it in sol.items if it["blocking"]]
    code = EXIT_INFEASIBLE if blocking else (EXIT_GREEN if rep["qa_green"] else EXIT_NOT_GREEN)
    files = {}
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        stem = f"{motion.slug}.{profile}"
        files["compiled"] = motion_format.save(motion, out / f"{stem}.compiled.json")
        files["qa"] = out / f"{stem}.qa.json"
        files["qa"].write_bytes(canonical_json(rep) + b"\n")
        inf_path = out / f"{stem}.infeasible.json"
        if inf["items"]:
            inf_path.write_text(json.dumps(inf, sort_keys=True, indent=2) + "\n")
            files["infeasible"] = inf_path
        elif inf_path.exists():
            inf_path.unlink()
    return CompileResult(motion.slug, profile, motion, rep, inf, code, files)


def compile_target(target: str, profile: str, specs_dir=None, out_dir=None) -> CompileResult:
    roots = paths.discover(specs_dir)
    return compile_resolved(resolve_target(target, roots), profile, out_dir)


def summary(res: CompileResult) -> str:
    lines = [report.summary(res.qa).rstrip("\n")]
    items = res.qa["solver"]["items"]
    if items:
        nb = sum(1 for it in items if not it["blocking"])
        lines.append(f"  solver: {len(items)} unmet item(s) ({nb} weighted, not blocking); first "
                     f"{items[0]['priority']} {items[0]['target']}")
    if res.qa["solver"]["unused_params"]:
        lines.append(f"  params not used by the solver: {', '.join(res.qa['solver']['unused_params'])}")
    lines.append(f"  exit {res.exit_code}: " + {0: "qa_green", 2: "not green", 4: "INFEASIBLE"}[res.exit_code])
    for k, p in sorted(res.files.items()):
        lines.append(f"  wrote {p}")
    return "\n".join(lines) + "\n"
