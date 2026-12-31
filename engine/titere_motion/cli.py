"""Command line: python -m titere_motion validate|resolve|model|check|compile|golden|sheet|scene|edit ..."""

import argparse
import json
import sys

from titere_motion import __version__, paths, resolve
from titere_motion.errors import MotionError
from titere_motion.validate import validate_file


def _roots(args):
    return paths.discover(args.specs_dir)


def cmd_validate(args) -> int:
    roots = _roots(args)
    failed = 0
    for p in args.paths:
        rep = validate_file(p, roots)
        if rep.ok:
            print(f"ok {p} ({rep.kind})")
        else:
            failed += 1
            print(f"FAIL {p}")
            for e in rep.errors:
                print(f"  error: {e}")
        for w in rep.warnings:
            print(f"  warning: {w}")
    print(f"{len(args.paths) - failed}/{len(args.paths)} valid")
    return 1 if failed else 0


def cmd_resolve(args) -> int:
    res = resolve.resolve_slug(args.slug, _roots(args))
    out = {
        "resolved": res.doc,
        "templates": [{"ref": t.ref, "sha256": t.sha256} for t in res.templates],
        "overlay_ops": res.overlay_ops,
        "motion_key": {p: res.motion_key(p) for p in resolve.PROFILES},
        "provenance": dict(sorted(res.provenance.items())),
    }
    json.dump(out, sys.stdout, indent=2, sort_keys=False)
    sys.stdout.write("\n")
    return 0


def cmd_model(args) -> int:
    from titere_motion.model import build_model, profile
    props = json.loads(args.props) if args.props else {}
    m = build_model(profile(args.profile, args.stature, args.mass), props)
    if args.info:
        info = m.identity()
        info.update({"nq": m.mj.nq, "nv": m.mj.nv, "dofs": len(m.dof_names), "body_mass_kg": round(m.body_mass, 6),
                     "standing_com_height_m": round(m.standing_com_height, 6)})
        json.dump(info, sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
    else:
        sys.stdout.write(m.xml)
    return 0


def cmd_check(args) -> int:
    from titere_motion import report
    from titere_motion.motion import load
    motion = load(args.motion)
    rep = report.evaluate(motion, args.gate or None)
    text = report.dumps(rep)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    if args.infeasible:
        with open(args.infeasible, "w", encoding="utf-8") as f:
            f.write(json.dumps(rep["infeasible"], sort_keys=True, indent=2) + "\n")
    if args.json:
        sys.stdout.write(text + "\n")
    else:
        sys.stdout.write(report.summary(rep))
    return 0 if rep["qa_green"] else 2


def cmd_golden(args) -> int:
    from titere_motion import golden
    from titere_motion.motion import load
    cur = golden.curves(load(args.motion))
    if args.action == "save":
        golden.save(cur, args.golden)
        print(f"saved {args.golden}")
        return 0
    d = golden.diff(golden.load(args.golden), cur)
    json.dump(d, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0 if d["pass"] else 3


def cmd_sheet(args) -> int:
    from titere_motion import sheet
    from titere_motion.motion import load
    frames = [int(f) for f in args.frames.split(",")] if args.frames else None
    views = [v for v in args.views.split(",") if v] if args.views else None
    try:
        out = sheet.write(load(args.motion), args.out, frames, views=views, panel=args.panel)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote {out}")
    return 0


def cmd_compile(args) -> int:
    from titere_motion import compile as compile_mod
    res = compile_mod.compile_target(args.target, args.profile, args.specs_dir, args.out or ".")
    sys.stdout.write(compile_mod.summary(res))
    return res.exit_code


def cmd_scene(args) -> int:
    from titere_motion import scene
    from titere_motion.motion import load
    motion = load(args.motion)
    qa = None
    if args.qa:
        with open(args.qa, encoding="utf-8") as f:
            qa = json.load(f)
        if qa.get("motion_key") != motion.motion_key:
            print(f"error: the QA file {args.qa} is for motion_key {qa.get('motion_key')!r}, but the motion "
                  f"{args.motion} has motion_key {motion.motion_key!r}", file=sys.stderr)
            return 2
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(scene.dumps_scene(scene.export_scene(motion, qa, added=args.added)) + "\n")
    print(f"wrote {args.out}")
    return 0


def cmd_edit(args) -> int:
    from titere_motion import edit_cli
    return edit_cli.run(args.specs_dir, sys.stdin.read(), sys.stdout)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="titere_motion", description="titere.motion/1 specs")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="validate spec, template and overlay files")
    v.add_argument("paths", nargs="+")
    v.add_argument("--specs-dir", help=f"private spec root (default: ${paths.ENV}, then engine/private)")
    v.set_defaults(func=cmd_validate)
    r = sub.add_parser("resolve", help="print a resolved spec with provenance and motion keys")
    r.add_argument("slug")
    r.add_argument("--specs-dir", help=f"private spec root (default: ${paths.ENV}, then engine/private)")
    r.set_defaults(func=cmd_resolve)
    mo = sub.add_parser("model", help="print the MJCF of a profile (or --info)")
    mo.add_argument("--profile", default="male", choices=("male", "female"))
    mo.add_argument("--stature", type=float, help="stature in m (default: the table's)")
    mo.add_argument("--mass", type=float, help="body mass in kg (default: the table's)")
    mo.add_argument("--props", help='props as JSON, e.g. {"bar": {"kind": "barbell", "mass_kg": 60}}')
    mo.add_argument("--info", action="store_true", help="print the model identity instead of the XML")
    mo.set_defaults(func=cmd_model)
    c = sub.add_parser("check", help="run the QA gates on a compiled motion (exit 2 when not qa_green)")
    c.add_argument("motion")
    c.add_argument("--gate", action="append", choices=("contact", "rom", "geometry", "balance", "collision",
                                                         "dynamics", "targets"), help="only these gates (repeatable)")
    c.add_argument("--out", help="write the JSON report here")
    c.add_argument("--infeasible", help="write the INFEASIBLE report here")
    c.add_argument("--json", action="store_true", help="print the JSON report instead of the summary")
    c.set_defaults(func=cmd_check)
    cp = sub.add_parser("compile", help="solve a spec for a profile and judge it (exit 0 qa_green, 2 not green, "
                                        "4 INFEASIBLE)")
    cp.add_argument("target", help="spec slug, or a path to a spec file")
    cp.add_argument("--profile", required=True, choices=("male", "female"))
    cp.add_argument("--specs-dir", help=f"private spec root (default: ${paths.ENV}, then engine/private)")
    cp.add_argument("--out", help="output directory (default: the current directory)")
    cp.set_defaults(func=cmd_compile)
    g = sub.add_parser("golden", help="save or diff golden curves (exit 3 on a diff beyond tolerance)")
    g.add_argument("action", choices=("save", "diff"))
    g.add_argument("motion")
    g.add_argument("golden")
    g.set_defaults(func=cmd_golden)
    sh = sub.add_parser("sheet", help="draw an 8-frame stick-figure contact sheet (front and side) as PNG")
    sh.add_argument("motion", help="compiled motion (titere.compiled/1)")
    sh.add_argument("--out", required=True, help="PNG file to write")
    sh.add_argument("--frames", help="comma-separated frames instead of the default eight (e.g. 0,66)")
    sh.add_argument("--views", help="comma-separated rows to draw, from front,side (default: both)")
    sh.add_argument("--panel", type=int, help="side of each square panel in px (default 280)")
    sh.set_defaults(func=cmd_sheet)
    sc = sub.add_parser("scene", help="export a compiled motion as a scene bundle for the player (exit 2 when the "
                                      "QA file belongs to another motion)")
    sc.add_argument("motion", help="compiled motion (titere.compiled/1)")
    sc.add_argument("--qa", help="QA report of this motion (python -m titere_motion check --out): adds its issues")
    sc.add_argument("--added", action="append", default=[], metavar="KEYPOSE",
                    help="a keypose an overlay added (repeatable): marked added and freely removable")
    sc.add_argument("--out", required=True, help="scene bundle (JSON) to write")
    sc.set_defaults(func=cmd_scene)
    ed = sub.add_parser("edit", help="build structural overlay ops from a JSON request on stdin "
                                     "(actions: add, remove, retime, dependents); prints a JSON answer")
    ed.add_argument("--specs-dir", help=f"private spec root (default: ${paths.ENV}, then engine/private)")
    ed.set_defaults(func=cmd_edit)
    args = ap.parse_args(argv)
    try:
        return args.func(args)
    except (MotionError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
