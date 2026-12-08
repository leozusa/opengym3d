"""QA report of a compiled motion: machine-readable JSON, a short text summary, and the
INFEASIBLE report (schema titere.infeasible/1) the F1b solver consumes.

Verdict: FAIL if any check fails, else WARN if any check warns (technique windows, torque
above the population mean: for the physiotherapist), else PASS. `qa_green` is true when
nothing fails (design 7.1: draft -> qa_green is automatic when every hard gate passes).

A motion is judged on the skeleton it was compiled on: the gates' context refuses a model built
under another calibration set (``CalibrationMismatch``). A calibrated report carries a
``calibration`` block (the set and its open blockers); a default-table report has none.
"""

from __future__ import annotations

import json

import jsonschema

from titere_motion.gates import GATES, Context
from titere_motion.gates.common import FAIL, worst
from titere_motion.hashing import canonical_json, sha256_hex
from titere_motion.motion.format import CompiledMotion
from titere_motion.paths import SCHEMA_DIR

FORMAT = "titere.qa/1"
PRIORITY_ORDER = {"P0": 0, "P1": 1, "P2": 2, "P3": 3, "P4": 4}


def evaluate(motion: CompiledMotion, gates=None, model=None) -> dict:
    ctx = Context(motion, model)
    names = list(GATES) if gates is None else list(gates)
    results = {g: GATES[g](ctx) for g in names}
    status = worst(r["status"] for r in results.values())
    rep = {
        "format": FORMAT,
        "motion_key": motion.motion_key,
        "slug": motion.slug,
        "profile": motion.profile,
        "n_frames": motion.n,
        "fps": motion.fps,
        "model": ctx.model.identity(),
        "verdict": status,
        "qa_green": status != FAIL,
        "gates": {g: results[g] for g in names},
    }
    if ctx.model.calibration is not None:
        rep["calibration"] = calibration_block(ctx.model.calibration)
    rep["infeasible"] = infeasible(rep)
    return rep


def calibration_block(set_id: str) -> dict:
    """The calibration set a calibrated motion was judged under and the set's open blockers
    (id and what each blocks): a calibrated verdict is read with them in mind. Absent from the
    reports of default-table motions, whose bytes do not change."""
    from titere_motion.calibration import switch
    return {"set": set_id, "open_blockers": [{"id": b["id"], "blocks": sorted(b.get("blocks", []))}
                                             for b in switch.open_blockers(set_id)]}


def infeasible(rep: dict) -> dict:
    items = []
    for g, r in rep["gates"].items():
        for name, c in r["checks"].items():
            inf = c.get("infeasible")
            if c["status"] != FAIL or inf is None:
                continue
            items.append({"target": inf["target"], "priority": inf["priority"], "residual": inf["residual"],
                          "unit": inf["unit"], "frame_ranges": c.get("fail_frames", []), "gate": g, "check": name,
                          "blocking": True})
    items.sort(key=lambda it: (PRIORITY_ORDER[it["priority"]], it["gate"], it["check"]))
    out = {"schema": "titere.infeasible/1", "motion_key": rep["motion_key"], "slug": rep["slug"],
           "profile": rep["profile"], "status": status_of(items), "items": items}
    validate_infeasible(out)
    return out


def status_of(items: list) -> str:
    """INFEASIBLE when an item blocks (every item but a weighted P3 target)."""
    return "INFEASIBLE" if any(it["blocking"] for it in items) else "FEASIBLE"


def validate_infeasible(doc: dict) -> None:
    schema = json.loads((SCHEMA_DIR / "titere.infeasible-1.schema.json").read_text())
    jsonschema.validate(doc, schema)


def dumps(rep: dict) -> str:
    """Canonical JSON (sorted keys, no whitespace): equal reports give equal bytes."""
    return canonical_json(rep).decode("utf-8")


def report_key(rep: dict) -> str:
    return sha256_hex(canonical_json(rep))


def summary(rep: dict) -> str:
    """A short human-readable summary: one line per gate, then every non-PASS check."""
    lines = [f"{rep['slug'] or '(motion)'} [{rep['profile']}] {rep['n_frames']} frames @ {rep['fps']:g} fps: "
             f"{rep['verdict']}" + ("" if rep["qa_green"] else " (not qa_green)")]
    for g, r in rep["gates"].items():
        counts = {}
        for c in r["checks"].values():
            counts[c["status"]] = counts.get(c["status"], 0) + 1
        lines.append(f"  {g:<10} {r['status']:<4}  " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    for g, r in rep["gates"].items():
        for name, c in r["checks"].items():
            if c["status"] == "PASS":
                continue
            where = c.get("fail_frames") or c.get("warn_frames") or []
            frames = ", ".join(f"{a}-{b}" if a != b else f"{a}" for a, b in where[:4])
            lines.append(f"  {c['status']} {g}.{name}: worst {c['worst']} {c['unit']} at frame {c['worst_frame']}"
                         + (f" (frames {frames})" if frames else ""))
    cal = rep.get("calibration")
    if cal is not None:
        blk = "; ".join(f"{b['id']} (blocks {', '.join(b['blocks'])})" for b in cal["open_blockers"]) or "none"
        lines.append(f"  calibration {cal['set']}: open blockers: {blk}")
    inf = rep["infeasible"]
    if inf["status"] == "INFEASIBLE":
        lines.append(f"  INFEASIBLE: {len(inf['items'])} item(s); first {inf['items'][0]['priority']} "
                     f"{inf['items'][0]['target']}")
    return "\n".join(lines) + "\n"
