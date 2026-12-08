"""Calibration commands.

    python -m titere_motion.calibration fit [--set mpfb2@1] [--check]
    python -m titere_motion.calibration gate [--set mpfb2@1] [--json OUT]

``fit`` rebuilds the set's calibrated tables from its measurement files (``--check``: compare
with the committed bytes instead of writing; exit 1 when they differ). ``gate`` prints the
canonical-to-MPFB2 joint residuals per profile with the default tables (before) and with the
set's tables (after), the segment lengths, the anatomical plausibility of the calibrated
skeleton against the default (anatomical) one and the set's open blockers; exit 3 when a
residual of the calibrated skeleton is beyond the set's gate, else 5 when the calibrated
skeleton fails the plausibility screen, else 0. A set that copies the rig's joints passes the
residual gate by construction; the plausibility screen is what tells whether the joints it
copied are anatomical. The measurement files come from Blender
(``tools/mpfb2_measure.py``); neither command needs it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from titere_motion import hashing, tables
from titere_motion.calibration import fit, residual, switch


def set_files(set_id: str) -> dict:
    man = switch.manifest(set_id)
    meas = {sex: fit.CAL_DIR / f for sex, f in man["measurements"].items()}
    return {"manifest": man, "measurements": meas}


def build_tables(set_id: str) -> dict:
    """{table file name: bytes} of the set's calibrated tables, from its measurements."""
    sf = set_files(set_id)
    man = sf["manifest"]
    subjects, sha = {}, {}
    for sex in fit.SEXES:
        p = sf["measurements"][sex]
        doc = fit.load_measurement(p)
        if doc["subject"] != sex:
            raise ValueError(f"{p}: subject {doc['subject']!r}, expected {sex!r}")
        subjects[sex] = fit.Subject.from_doc(doc)
        sha[sex] = {"file": p.name, "sha256": hashing.sha256_hex(p.read_bytes())}
    out = {}
    target = man["tables"]["anthropometry"]
    name, _, ver = target.partition("@")
    bname, _, bver = man["base_tables"]["anthropometry"].partition("@")
    base = tables.load(bname, int(bver))
    t = fit.calibrated_table(base, subjects, sha, name, int(ver), set_id)
    out[f"{name}@{ver}.json"] = fit.table_bytes(t)
    return out


def cmd_fit(args) -> int:
    built = build_tables(args.set)
    bad = 0
    for fname, data in built.items():
        path = tables.TABLE_DIR / fname
        if args.check:
            same = path.exists() and path.read_bytes() == data
            print(f"{fname}: {'reproduced byte for byte' if same else 'DIFFERS from the committed table'}")
            bad += not same
        else:
            path.write_bytes(data)
            print(f"wrote {path}")
    return 1 if bad else 0


def report(set_id: str) -> dict:
    """Residuals and lengths before (default tables) and after (the set's tables)."""
    from titere_motion.model import build_model, profile
    sf = set_files(set_id)
    limit = sf["manifest"]["gate"]["joint_residual_max_m"]["value"]
    rel_tol = sf["manifest"]["gate"]["anatomical_plausibility"]["rel_tol"]
    out = {"set": set_id, "limit_m": limit, "plausibility_rel_tol": rel_tol, "profiles": {},
           "open_blockers": switch.open_blockers(set_id)}
    saved = os.environ.get(switch.ENV)
    try:
        for sex in fit.SEXES:
            sub = fit.Subject.from_doc(fit.load_measurement(sf["measurements"][sex]))
            row = {"trunk_rest_deg": -sub.phi * 180.0 / 3.141592653589793, "mpfb_stature_m": sub.H}
            reference = None                       # the anatomical skeleton: the default tables
            for label, value in (("before", None), ("after", set_id)):
                if value is None:
                    os.environ.pop(switch.ENV, None)
                else:
                    os.environ[switch.ENV] = value
                m = build_model(profile(sex))
                reference = m if reference is None else reference
                res = residual.residuals(m, sub)
                row[label] = {"model_key": m.key, "residuals": res, "lengths": residual.lengths(m, sub),
                              "gate": residual.gate(res, limit),
                              "plausibility": residual.plausibility(m, reference, rel_tol)}
            out["profiles"][sex] = row
    finally:
        if saved is None:
            os.environ.pop(switch.ENV, None)
        else:
            os.environ[switch.ENV] = saved
    return out


def cmd_gate(args) -> int:
    rep = report(args.set)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rep, f, indent=1, sort_keys=True)
            f.write("\n")
    for sex, row in rep["profiles"].items():
        print(f"{sex}: MPFB2 skin {row['mpfb_stature_m']:.4f} m, trunk rest rotation {row['trunk_rest_deg']:+.2f} deg")
        print(f"  {'joint':16s} {'before cm':>10s} {'after cm':>9s} {'after bound cm':>15s}")
        for k in residual.JOINT_ORDER:
            b, a = row["before"]["residuals"][k], row["after"]["residuals"][k]
            print(f"  {k:16s} {100 * b['residual_m']:10.2f} {100 * a['residual_m']:9.2f} {100 * a['bound_m']:15.2f}")
        for label in ("before", "after"):
            g = row[label]["gate"]
            print(f"  gate {label}: {g['verdict']} (worst {g['worst']} {100 * g['worst_m']:.2f} cm, limit {100 * g['limit_m']:.1f} cm)")
        copied = [k for k in residual.JOINT_ORDER if row["after"]["residuals"][k]["residual_m"] < 5e-5]
        if len(copied) >= len(residual.JOINT_ORDER) - 1:
            print(f"  note: the residual gate passes by construction: the table copies the rig at "
                  f"{len(copied)} of {len(residual.JOINT_ORDER)} joints; it does not show the rig is anatomical")
        pl = row["after"]["plausibility"]
        print(f"  anatomical plausibility against the default skeleton (+-{100 * pl['rel_tol']:.0f} %):")
        print(f"  {'quantity':26s} {'reference':>10s} {'after':>9s} {'unit':>4s} {'change':>8s}")
        for k, q in pl["quantities"].items():
            unit, f = ("cm", 100.0) if "value_m" in q else ("", 1.0)
            ref, val = (q["reference_m"], q["value_m"]) if unit else (q["reference"], q["value"])
            mark = "" if q["verdict"] == "PASS" else "  FAIL"
            print(f"  {k:26s} {f * ref:10.2f} {f * val:9.2f} {unit or 'ratio':>4s} {100 * q['rel_dev']:+7.1f}%{mark}")
        print(f"  plausibility after: {pl['verdict']} (worst {pl['worst']} {100 * pl['worst_rel_dev']:+.1f} %)")
    for b in rep["open_blockers"]:
        print(f"open blocker {b['id']} (blocks {', '.join(b['blocks'])})")
    if not all(r["after"]["gate"]["verdict"] == "PASS" for r in rep["profiles"].values()):
        return 3
    if not all(r["after"]["plausibility"]["verdict"] == "PASS" for r in rep["profiles"].values()):
        return 5
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m titere_motion.calibration")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--set", default="mpfb2@1")
    f.add_argument("--check", action="store_true")
    g = sub.add_parser("gate")
    g.add_argument("--set", default="mpfb2@1")
    g.add_argument("--json")
    args = ap.parse_args(argv)
    args.set = switch.resolve(args.set)
    return {"fit": cmd_fit, "gate": cmd_gate}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
