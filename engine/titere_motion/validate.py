"""Validate spec, template and overlay files end to end."""

import json
from dataclasses import dataclass, field
from pathlib import Path

from titere_motion import overlay, resolve, schema, semantic
from titere_motion.errors import MotionError
from titere_motion.paths import root_of
from titere_motion.templates import FILE, TemplateStore


@dataclass
class Report:
    path: Path
    kind: str = "unknown"
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _roots_for(path: Path, roots):
    own = root_of(path)
    if own is None:
        return list(roots)
    return [own] + [r for r in roots if r.path != own.path]


def _ext_schema(key: str, roots):
    for r in roots:
        f = r.schemas / f"{key}.schema.json"
        if f.is_file():
            return json.loads(f.read_text())
    return None


def _review_freshness(res, rep):
    review = res.doc.get("review", {})
    for profile, block in review.get("profiles", {}).items():
        if block.get("status") == "draft" or "motion_key" not in block:
            continue
        current = res.motion_key(profile)
        if block["motion_key"] != current:
            fallback = "qa_green until the physiotherapist signs the new key" \
                if block["status"] == "physio_approved" else "draft until the gates pass again"
            rep.errors.append(f"review.profiles.{profile}: motion_key is stale (spec changed since review; "
                              f"status falls back to {fallback}); current key {current}")


def _check_resolved(res, roots, rep: Report):
    """Everything after resolution: resolved schema, semantics, extension blocks, review freshness."""
    rep.errors += [f"resolved {e}" for e in schema.validate_document(res.doc, kind="resolved")]
    sem = semantic.check(res.doc, family=res.families)
    rep.errors += sem.errors
    rep.warnings += sem.warnings
    for key in sorted(k for k in res.doc if k.startswith("x_")):
        ext = _ext_schema(key, roots)
        if ext is None:
            rep.warnings.append(f"no schema for extension block {key}")
        else:
            rep.errors += [f"{key}{e}" for e in schema.validate_extension(res.doc[key], ext)]
    if not rep.errors:
        _review_freshness(res, rep)


def _validate_spec(path: Path, roots, rep: Report):
    doc = json.loads(path.read_text())
    errs = schema.validate_document(doc, kind="spec")
    if errs:
        rep.errors += errs
        return
    _check_resolved(resolve.resolve_file(path, roots), roots, rep)


def _validate_template(path: Path, roots, rep: Report):
    doc = json.loads(path.read_text())
    errs = schema.validate_document(doc, kind="template")
    if errs:
        rep.errors += errs
        return
    m = FILE.match(path.name)
    declared = f"{doc['template']}@{doc['version']}"
    if not m or path.stem != declared:
        rep.errors.append(f"file name must be {declared}.json")
    TemplateStore(roots).chain(doc.get("extends"), start=declared)


def _validate_overlay(path: Path, roots, rep: Report):
    """The overlay applied to its spec, checked exactly like a spec: a correction that breaks
    ROM, loop closure or the residual bound fails on its own (pre-commit/CI validate one file)."""
    ops = overlay.load(path)
    slug = path.stem
    for r in roots:
        spec_path = r.spec_file(slug)
        if spec_path.is_file():
            spec = resolve.load_spec(spec_path)
            errs = schema.validate_document(spec, kind="spec")
            if errs:
                rep.errors += [f"spec {slug}: {e}" for e in errs]
                return
            spec_roots = [r] + [x for x in roots if x.path != r.path]
            res = resolve.resolve_doc(spec, spec_roots, ops, spec_path, r)
            _check_resolved(res, spec_roots, rep)
            return
    rep.warnings.append(f"no spec named {slug!r} to apply this overlay to")


def validate_file(path, roots=()) -> Report:
    path = Path(path)
    rep = Report(path)
    if not path.is_file():
        rep.errors.append("file not found")
        return rep
    roots = _roots_for(path, roots)
    try:
        if path.suffix == ".jsonl":
            rep.kind = "overlay"
            _validate_overlay(path, roots, rep)
            return rep
        doc = json.loads(path.read_text())
        rep.kind = schema.kind_of(doc)
        if rep.kind == "template":
            _validate_template(path, roots, rep)
        else:
            _validate_spec(path, roots, rep)
    except json.JSONDecodeError as e:
        rep.errors.append(f"invalid JSON: {e}")
    except MotionError as e:
        rep.errors.append(str(e))
    return rep
