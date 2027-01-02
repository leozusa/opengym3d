"""Compile a spec for a profile: resolve, solve, judge, write the outputs.

    python -m titere_motion compile <slug|path> --profile male|female [--specs-dir DIR] [--out DIR]

writes, in --out (default: the current directory):

    <slug>.<profile>.compiled.json     titere.compiled/1 (the motion; canonical JSON)
    <slug>.<profile>.qa.json           titere.qa/1 report of every gate, plus the solver's own
                                       audit ("solver": unmet rows, unused params, params marked
                                       descriptive, the measured keypose values, the anchors of
                                       the contacts) and what breaks the didactic tempo
                                       ("tempo", reported, not a gate); qa_green
                                       only when every gate passes and no solver item blocks
    <slug>.<profile>.infeasible.json   titere.infeasible/1, only when something is unmet: the
                                       solver's items (what it could not satisfy, gate "solver")
                                       and every failed gate check. A weighted keypose target
                                       (w < 1) beyond its tolerance is a P3 item marked weighted
                                       that does not block: the file is written, its status stays
                                       FEASIBLE

Exit code: 0 qa_green; 4 INFEASIBLE (the solver could not satisfy a blocking row of the
spec: a contact, a limit, a trajectory cap, balance, joint torque, symmetry, the posture or a
hard target, at its priority; or the spec declares a param the solver does not apply and does
not mark descriptive, a P3 item ``param:<name>``); 2 not green otherwise (the solver met its rows but a gate it
does not model fails, e.g. the full inverse dynamics or contact-force equilibrium, or a gate
disagrees with it). Weighted items never change the exit code.

A tempo too fast to sample (a phase shorter than one frame) has no frames to solve or judge:
the compile writes only the INFEASIBLE report, with one blocking P1 item
``trajectory:tempo`` (residual: how much shorter than one frame the phase is, in s), removes
a compiled motion or QA report left by an earlier compile of the same slug and profile, and
exits 4. A spec the solver cannot compile at all (a feature it does not support yet, a rep
without a positive duration), or whose linear algebra does not converge, is an error (exit 1), never a
traceback.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np

from titere_motion import paths, report, resolve, tempo
from titere_motion.errors import NumericalError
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
    message: str = ""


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


def tempo_infeasible(res, profile: str, err, out_dir=None) -> CompileResult:
    """No motion: a phase is shorter than one frame."""
    return no_motion(res, profile, err, {"target": "trajectory:tempo", "priority": "P1", "residual": round(err.shortfall_s, 6),
                                         "unit": "s", "check": "trajectory"}, out_dir)


def machine_infeasible(res, profile: str, err, out_dir=None) -> CompileResult:
    """No motion: a machine that cannot be set to its lifter."""
    return no_motion(res, profile, err, {"target": f"contact:machine@prop.{err.prop}:set", "priority": "P0",
                                         "residual": round(err.moved_m, 6), "unit": "m", "check": "contact"}, out_dir)


def no_motion(res, profile: str, err, item: dict, out_dir=None) -> CompileResult:
    """Nothing to judge: only the INFEASIBLE report is written, with its one item."""
    slug = res.doc["slug"]
    item = {**item, "frame_ranges": [], "gate": "solver", "blocking": True}
    inf = {"schema": "titere.infeasible/1", "motion_key": res.motion_key(profile), "slug": slug, "profile": profile,
           "status": report.status_of([item]), "items": [item]}
    report.validate_infeasible(inf)
    files = {}
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        stem = f"{slug}.{profile}"
        for kind in ("compiled", "qa"):
            stale = out / f"{stem}.{kind}.json"
            if stale.exists():
                stale.unlink()
        files["infeasible"] = out / f"{stem}.infeasible.json"
        files["infeasible"].write_text(json.dumps(inf, sort_keys=True, indent=2) + "\n")
    return CompileResult(slug, profile, None, None, inf, EXIT_INFEASIBLE, files, message=str(err))


def measured_report(measured: dict) -> dict:
    """The keyposes' measured target values for the QA report, rounded; a measure undefined at a
    keypose (NaN: the plane of elevation with the arm below 20 deg) is not listed."""
    return {kp: {k: round(v, 6) for k, v in sorted(m.items()) if math.isfinite(v)}
            for kp, m in sorted(measured.items())}


def compile_resolved(res, profile: str, out_dir=None) -> CompileResult:
    from titere_motion.solver import compile_resolved as solve
    from titere_motion.solver.machine_rows import MachineUnset
    from titere_motion.solver.timing import TempoInfeasible
    try:
        motion, sol = solve(res, profile)
    except TempoInfeasible as err:
        return tempo_infeasible(res, profile, err, out_dir)
    except MachineUnset as err:
        return machine_infeasible(res, profile, err, out_dir)
    except np.linalg.LinAlgError as err:
        raise NumericalError(f"{res.doc['slug']} [{profile}]: the solver did not converge ({err})") from err
    rep, inf, code = judged(motion, sol, res)
    if code != EXIT_GREEN and sol.diagnostics.get("closer"):
        # on a ball, a roller or straps: solved again the closer way (support_rows.CLOSER), and kept if that is green
        try:
            again = solve(res, profile, closer=True)
        except (MachineUnset, np.linalg.LinAlgError):
            pass
        else:
            second = judged(*again, res)
            if second[2] == EXIT_GREEN:
                (motion, sol), (rep, inf, code) = again, second
                rep["solver"]["closer"] = True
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


def judged(motion, sol, res) -> tuple:
    """(QA report, INFEASIBLE report, exit code) of a solved motion."""
    rep = report.evaluate(motion)
    rep["solver"] = {
        "items": sol.items,
        "unused_params": sol.diagnostics.get("unused_params", []),
        "descriptive_params": sol.diagnostics.get("descriptive_params", []),
        "measured": measured_report(sol.measured),
        "anchors": {k: [[round(float(x), 6) for x in row] for row in (v.reshape(-1, 3))]
                    for k, v in sorted(sol.anchors.items())},
    }
    # the didactic tempo of the spec (tempo.py): reported, not a gate
    rep["tempo"] = {"problems": tempo.tempo_problems(res.doc)}
    inf = merge_infeasible(rep, sol.items)
    blocking = [it for it in sol.items if it["blocking"]]
    # a blocking solver item (a row it could not meet, a param it does not apply) keeps the motion
    # out of qa_green whatever the gates say (design 7.1: draft -> qa_green only when it all holds)
    rep["qa_green"] = bool(rep["qa_green"] and not blocking)
    return rep, inf, EXIT_INFEASIBLE if blocking else (EXIT_GREEN if rep["qa_green"] else EXIT_NOT_GREEN)


def compile_target(target: str, profile: str, specs_dir=None, out_dir=None) -> CompileResult:
    roots = paths.discover(specs_dir)
    return compile_resolved(resolve_target(target, roots), profile, out_dir)


def summary(res: CompileResult) -> str:
    if res.qa is None:
        it = res.infeasible["items"][0]
        lines = [f"{res.slug} [{res.profile}]: no motion: {res.message}",
                 f"  INFEASIBLE: {it['priority']} {it['target']} ({it['residual']} {it['unit']} short)",
                 f"  exit {res.exit_code}: INFEASIBLE"]
        lines += [f"  wrote {p}" for _, p in sorted(res.files.items())]
        return "\n".join(lines) + "\n"
    lines = [report.summary(res.qa).rstrip("\n")]
    items = res.qa["solver"]["items"]
    if items:
        nb = sum(1 for it in items if not it["blocking"])
        lines.append(f"  solver: {len(items)} unmet item(s) ({nb} weighted, not blocking); first "
                     f"{items[0]['priority']} {items[0]['target']}")
    if res.qa["solver"]["unused_params"]:
        lines.append(f"  params not used by the solver: {', '.join(res.qa['solver']['unused_params'])}")
    if res.qa["solver"].get("descriptive_params"):
        lines.append("  params marked descriptive (not applied, not blocking): "
                     f"{', '.join(res.qa['solver']['descriptive_params'])}")
    lines += [f"  tempo: {p}" for p in res.qa.get("tempo", {}).get("problems", [])]
    lines.append(f"  exit {res.exit_code}: " + {0: "qa_green", 2: "not green", 4: "INFEASIBLE"}[res.exit_code])
    for k, p in sorted(res.files.items()):
        lines.append(f"  wrote {p}")
    return "\n".join(lines) + "\n"
