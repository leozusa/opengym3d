"""Command line: python -m titere_motion validate|resolve ..."""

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
    args = ap.parse_args(argv)
    try:
        return args.func(args)
    except (MotionError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
