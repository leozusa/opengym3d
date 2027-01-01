"""Calibration commands.

    python -m titere_motion.calibration measure [--set mpfb2] [--mpfb2-data DIR] [--check]
    python -m titere_motion.calibration fit [--set mpfb2] [--check]
    python -m titere_motion.calibration gate [--set mpfb2] [--json OUT]

``measure`` rebuilds the set's subjects from MPFB2's data files with numpy (no Blender;
``--mpfb2-data`` or ``$TITERE_MPFB2_DATA``) and writes the format-2 measurement files the set
names (``--check``: compare bytes). ``fit`` rebuilds the set's calibrated tables from its
measurement files (``--check``: compare with the committed bytes instead of writing; exit 1 when
they differ): the anthropometry, and for a set that lists them the fitted collision proxies and
the reviewed allow-list. ``gate`` prints per profile the joint residuals of the default skeleton
against the rig, of the set's skeleton against the rig as it is and against the rig corrected
by the set's per-joint offsets (gated), the offsets, the anatomical plausibility of the
calibrated skeleton (a hard check) and the set's open blockers; exit 3 when a gated residual is
beyond the set's gate, else 5 when the calibrated skeleton fails the plausibility screen, else
0. The format-1 files of mpfb2@1 came from Blender (``tools/mpfb2_measure.py``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from titere_motion import hashing, tables
from titere_motion.calibration import anatomy, fit, proxies, residual, switch


def set_files(set_id: str) -> dict:
    man = switch.manifest(set_id)
    meas = {sex: fit.CAL_DIR / f for sex, f in man["measurements"].items()}
    return {"manifest": man, "measurements": meas}


def _ref(ref: str) -> tuple[str, int]:
    name, _, ver = ref.partition("@")
    return name, int(ver)


def subjects(set_id: str) -> dict:
    """sex -> {"doc", "subject" (fit.Subject), "joints" (anatomy.joints or None), "sha"} of a set:
    a set whose manifest says "joints": "anatomical" places the anatomical joint centres, else the
    rig's joints (mpfb2@1)."""
    sf = set_files(set_id)
    man = sf["manifest"]
    anatomical = man.get("joints", "rig") == "anatomical"
    base = tables.load(*_ref(man["base_tables"]["anthropometry"]))
    out = {}
    for sex in fit.SEXES:
        p = sf["measurements"][sex]
        doc = fit.load_measurement(p)
        if doc["subject"] != sex:
            raise ValueError(f"{p}: subject {doc['subject']!r}, expected {sex!r}")
        jts = anatomy.joints(doc, base) if anatomical else None
        sub = fit.Subject.from_doc(doc, override={k: v["point"] for k, v in jts.items()} if jts else None)
        out[sex] = {"doc": doc, "subject": sub, "joints": jts,
                    "sha": {"file": p.name, "sha256": hashing.sha256_hex(p.read_bytes())}}
    return out


def lying_patches(anth: dict, sex: str, lm: dict) -> dict:
    """The patches a body lies on whose place an anthropometry table calibrates: name -> (height,
    posterior offset by default, posterior offset in the table), fractions of H."""
    from titere_motion.model.mjcf import SITE_DEFAULTS
    cal = anth["geometry"]["sites"]
    z = {"sacrum": lm["midh"][2] + SITE_DEFAULTS["sacrum"]["above_midh_H"], "upper_back": 0.5 * (lm["xyph"][2] + lm["sjc"][2])}
    return {k: (float(z[k]), SITE_DEFAULTS[k]["posterior_H"], float(cal[k]["posterior_H"][sex])) for k in z}


def build_tables(set_id: str) -> dict:
    """{table file name: bytes} of the set's calibrated tables, from its measurements."""
    man = switch.manifest(set_id)
    subs = subjects(set_id)
    sha = {sex: s["sha"] for sex, s in subs.items()}
    anat = {sex: s["joints"] for sex, s in subs.items()} if man.get("joints") == "anatomical" else None
    out = {}
    name, ver = _ref(man["tables"]["anthropometry"])
    base = tables.load(*_ref(man["base_tables"]["anthropometry"]))
    t = fit.calibrated_table(base, {sex: s["subject"] for sex, s in subs.items()}, sha, name, ver, set_id,
                             anatomical=anat)
    out[f"{name}@{ver}.json"] = fit.table_bytes(t)
    if "model_geometry" in man["tables"]:
        from titere_motion.model.anthropometry import anthropometry_from_table, profile
        gname, gver = _ref(man["tables"]["model_geometry"])
        gbase = tables.load(*_ref(man["base_tables"]["model_geometry"]))
        fits, cover, overlaps, sites = {}, {}, {}, {}
        for sex, s in subs.items():
            prof = profile(sex)
            lm = {k: v / prof.stature_m for k, v in anthropometry_from_table(t, prof).landmarks.items()}
            skin = proxies.canonical_skin(s["doc"], s["subject"], s["joints"], lm)
            fits[sex] = proxies.fit_capsules(skin, gbase, lm)
            caps = proxies.capsules_world(fits[sex], proxies.layout(gbase), lm)
            cover[sex] = proxies.coverage(skin, caps)
            overlaps[sex] = (proxies.rest_overlaps(caps), prof.stature_m)
            if "contact_sites" in gbase:
                lm0 = {k: v / prof.stature_m for k, v in anthropometry_from_table(base, prof).landmarks.items()}
                sites[sex] = proxies.fit_sites(gbase, proxies.table_capsules(gbase, sex, lm0), lm0, caps, lm,
                                               lying_patches(t, sex, lm))
        g = proxies.calibrated_table(gbase, fits, cover, sha, gname, gver, set_id, sites or None)
        out[f"{gname}@{gver}.json"] = fit.table_bytes(g)
        if "collision_allowlist" in man["tables"]:
            aname, aver = _ref(man["tables"]["collision_allowlist"])
            abase = tables.load(*_ref(man["base_tables"]["collision_allowlist"]))
            thr = tables.load("gate_thresholds")["collision"]["self_overlap_max_m"]["value"]
            a = proxies.calibrated_allowlist(abase, overlaps, thr, aname, aver, set_id)
            out[f"{aname}@{aver}.json"] = fit.table_bytes(a)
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
    """Residuals, lengths and plausibility per profile.

    ``before``: the default (anatomical) skeleton against the rig. ``rig``: the set's skeleton
    against the rig as it is (for an anatomical set: the correction the offsets make). ``after``:
    the set's skeleton against the rig moved by the set's per-joint offsets (anatomical sets) or
    as it is (rig-following sets): the gated residual."""
    from titere_motion.model import build_model, profile
    man = switch.manifest(set_id)
    limit = man["gate"]["joint_residual_max_m"]["value"]
    pl = man["gate"]["anatomical_plausibility"]
    rel_tol, absolute = pl["rel_tol"], pl.get("absolute", {})
    quantities = tuple(pl["quantities"])
    subs = subjects(set_id)
    out = {"set": set_id, "joints": man.get("joints", "rig"), "limit_m": limit, "plausibility_rel_tol": rel_tol,
           "plausibility_absolute": absolute, "profiles": {}, "open_blockers": switch.open_blockers(set_id)}
    saved = os.environ.get(switch.ENV)
    try:
        for sex in fit.SEXES:
            doc = subs[sex]["doc"]
            rig = fit.Subject.from_doc(doc)
            row = {"trunk_rest_deg": -subs[sex]["subject"].phi * 180.0 / 3.141592653589793, "mpfb_stature_m": rig.H}
            os.environ.pop(switch.ENV, None)
            ref = build_model(profile(sex))
            os.environ[switch.ENV] = set_id
            cal = build_model(profile(sex))
            offs = residual.rig_offsets(sex)
            corrected = residual.offset_subject(doc, offs)
            for label, m, sub in (("before", ref, rig), ("rig", cal, rig), ("after", cal, corrected)):
                res = residual.residuals(m, sub)
                row[label] = {"model_key": m.key, "residuals": res, "lengths": residual.lengths(m, sub),
                              "gate": residual.gate(res, limit),
                              "plausibility": residual.plausibility(m, ref, rel_tol, absolute, quantities)}
            row["rig_offsets"] = offs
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
            json.dump(rep, f, indent=1, sort_keys=True, default=float)
            f.write("\n")
    anatomical = rep["joints"] == "anatomical"
    for sex, row in rep["profiles"].items():
        print(f"{sex}: MPFB2 skin {row['mpfb_stature_m']:.4f} m, trunk rest rotation {row['trunk_rest_deg']:+.2f} deg, "
              f"canonical joints: {rep['joints']}")
        head = ["joint", "default vs rig cm", "set vs rig cm", "after offsets cm" if anatomical else "after cm"]
        print(f"  {head[0]:16s} {head[1]:>18s} {head[2]:>14s} {head[3]:>17s}")
        for k in residual.JOINT_ORDER:
            b, r, a = (row[x]["residuals"][k]["residual_m"] for x in ("before", "rig", "after"))
            print(f"  {k:16s} {100 * b:18.2f} {100 * r:14.2f} {100 * a:17.2f}")
        for label in ("before", "rig", "after"):
            g = row[label]["gate"]
            print(f"  gate {label}: {g['verdict']} (worst {g['worst']} {100 * g['worst_m']:.2f} cm, limit {100 * g['limit_m']:.1f} cm)")
        if anatomical:
            for k, e in sorted((row["rig_offsets"] or {}).items()):
                print(f"  rig offset {k:5s} ({e['bone']}): {100 * float(np.linalg.norm(e['offset_m'])):.2f} cm "
                      f"[{', '.join(f'{100 * x:+.2f}' for x in e['offset_m'])}] cm at the MPFB2 skin height")
        else:
            copied = [k for k in residual.JOINT_ORDER if row["after"]["residuals"][k]["residual_m"] < 5e-5]
            if len(copied) >= len(residual.JOINT_ORDER) - 1:
                print(f"  note: the residual gate passes by construction: the table copies the rig at "
                      f"{len(copied)} of {len(residual.JOINT_ORDER)} joints; it does not show the rig is anatomical")
        pl = row["after"]["plausibility"]
        print(f"  anatomical plausibility against the default skeleton (+-{100 * pl['rel_tol']:.0f} %; bounds where given):")
        print(f"  {'quantity':26s} {'reference':>10s} {'after':>9s} {'unit':>5s} {'change':>8s}")
        for k, q in pl["quantities"].items():
            unit, f = ("cm", 100.0) if "value_m" in q else ("ratio", 1.0)
            ref, val = (q["reference_m"], q["value_m"]) if unit == "cm" else (q["reference"], q["value"])
            extra = f" bounds [{q['bounds'][0]}, {q['bounds'][1]}]" if "bounds" in q else ""
            mark = "" if q["verdict"] == "PASS" else "  FAIL"
            print(f"  {k:26s} {f * ref:10.3f} {f * val:9.3f} {unit:>5s} {100 * q['rel_dev']:+7.1f}%{extra}{mark}")
        print(f"  plausibility after: {pl['verdict']} (worst {pl['worst']} {100 * pl['worst_rel_dev']:+.1f} %)")
    for b in rep["open_blockers"]:
        print(f"open blocker {b['id']} (blocks {', '.join(b['blocks'])})")
    if not all(r["after"]["gate"]["verdict"] == "PASS" for r in rep["profiles"].values()):
        return 3
    if not all(r["after"]["plausibility"]["verdict"] == "PASS" for r in rep["profiles"].values()):
        return 5
    return 0


MPFB2_DATA_ENV = "TITERE_MPFB2_DATA"


def cmd_measure(args) -> int:
    """Measure the set's subjects from MPFB2's data files (numpy, no Blender) and write the
    format-2 measurement files the set names (``--check``: compare bytes instead)."""
    from titere_motion.calibration import mpfb2_mesh
    data = args.mpfb2_data or os.environ.get(MPFB2_DATA_ENV)
    if not data:
        print(f"measure needs --mpfb2-data DIR or ${MPFB2_DATA_ENV} (MPFB2's data directory)", file=sys.stderr)
        return 2
    sf = set_files(args.set)
    bad = 0
    for sex in fit.SEXES:
        path = sf["measurements"][sex]
        data_bytes = mpfb2_mesh.doc_bytes(mpfb2_mesh.measurement_doc(data, sex))
        if args.check:
            same = path.exists() and path.read_bytes() == data_bytes
            print(f"{path.name}: {'reproduced byte for byte' if same else 'DIFFERS from the committed file'}")
            bad += not same
        else:
            path.write_bytes(data_bytes)
            print(f"wrote {path}")
    return 1 if bad else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m titere_motion.calibration")
    sub = ap.add_subparsers(dest="cmd", required=True)
    me = sub.add_parser("measure")
    me.add_argument("--set", default="mpfb2")
    me.add_argument("--mpfb2-data")
    me.add_argument("--check", action="store_true")
    f = sub.add_parser("fit")
    f.add_argument("--set", default="mpfb2")
    f.add_argument("--check", action="store_true")
    g = sub.add_parser("gate")
    g.add_argument("--set", default="mpfb2")
    g.add_argument("--json")
    args = ap.parse_args(argv)
    args.set = switch.resolve(args.set)
    return {"measure": cmd_measure, "fit": cmd_fit, "gate": cmd_gate}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
