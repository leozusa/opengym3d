"""Calibration commands.

    python -m titere_motion.calibration fit [--set mpfb2@1] [--check]
    python -m titere_motion.calibration gate [--set mpfb2@1] [--json OUT]

``fit`` rebuilds the set's calibrated tables from its measurement files (``--check``: compare
with the committed bytes instead of writing; exit 1 when they differ). ``gate`` prints the
canonical-to-MPFB2 joint residuals per profile with the default tables (before) and with the
set's tables (after), and the segment lengths; exit 3 when a residual of the calibrated
skeleton is beyond the set's gate. The measurement files come from Blender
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
    out = {"set": set_id, "limit_m": limit, "profiles": {}}
    saved = os.environ.get(switch.ENV)
    try:
        for sex in fit.SEXES:
            sub = fit.Subject.from_doc(fit.load_measurement(sf["measurements"][sex]))
            row = {"trunk_rest_deg": -sub.phi * 180.0 / 3.141592653589793, "mpfb_stature_m": sub.H}
            for label, value in (("before", None), ("after", set_id)):
                if value is None:
                    os.environ.pop(switch.ENV, None)
                else:
                    os.environ[switch.ENV] = value
                m = build_model(profile(sex))
                res = residual.residuals(m, sub)
                row[label] = {"model_key": m.key, "residuals": res, "lengths": residual.lengths(m, sub),
                              "gate": residual.gate(res, limit)}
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
    ok = all(r["after"]["gate"]["verdict"] == "PASS" for r in rep["profiles"].values())
    return 0 if ok else 3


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
