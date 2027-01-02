"""Resolve a spec: extends chain (pinned templates) -> spec -> correction overlay.

Merge rules (later layer wins):
* objects merge member by member;
* arrays (contacts, phases, muscle lists) and quantity/target objects (any object
  with v, min or max) are replaced as a whole;
* identity, review, provenance and x_* blocks come from the spec only.

Every resolved value carries the layer it came from: `provenance` maps JSON
Pointers to {layer: template|spec|overlay, ref, source, ...}; a value's layer is
the entry at its pointer or its nearest ancestor (`provenance_of`).
"""

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path

from titere_motion import hashing, overlay, pointer, schema
from titere_motion.errors import OverlayError, ResolveError, SchemaError
from titere_motion.paths import SpecRoot
from titere_motion.templates import Template, TemplateStore

BODY = ("muscles", "params", "props", "contacts", "keyposes", "phases", "balance", "residuals")
HEAD = ("schema", "slug", "rev", "extends")
TAIL = ("review", "provenance")
PROFILES = ("male", "female")


@dataclass
class Resolved:
    doc: dict
    provenance: dict
    templates: list[Template]
    overlay_ops: int = 0
    spec_path: Path | None = None
    root: SpecRoot | None = None
    warnings: list[str] = field(default_factory=list)

    def provenance_of(self, ptr: str):
        p = ptr
        while True:
            if p in self.provenance:
                return self.provenance[p]
            if p == "":
                return None
            p = p.rsplit("/", 1)[0]

    @property
    def families(self) -> list[str]:
        return [t.name for t in self.templates]

    def motion_key(self, profile: str, assets: dict | None = None) -> str:
        if profile not in PROFILES:
            raise ValueError(f"profile must be one of {PROFILES}")
        from titere_motion.solver import dynamic_spec
        return hashing.motion_key_of(
            spec=hashing.motion_spec_part(self.doc),
            templates=[(t.ref, t.sha256) for t in self.templates],
            compiler=hashing.compiler_identity(dynamic_spec.declared(self.doc.get("params") or {}) is not None),
            profile=profile,
            assets=assets or {},
        )


def _merge(dst: dict, src: dict, prov: dict, layer: dict, ptr: str = ""):
    for k, v in src.items():
        p = pointer.join(ptr, k)
        cur = dst.get(k)
        if (isinstance(v, dict) and not pointer.is_atomic(v)
                and isinstance(cur, dict) and not pointer.is_atomic(cur)):
            _merge(cur, v, prov, layer, p)
        else:
            dst[k] = copy.deepcopy(v)
            for old in [q for q in prov if pointer.is_under(q, p)]:
                del prov[old]
            prov[p] = dict(layer)


def resolve_doc(spec: dict, roots=(), overlay_ops=None, spec_path=None, root=None) -> Resolved:
    errs = schema.validate_document(spec, kind="spec")
    if errs:
        raise SchemaError("; ".join(errs))
    store = TemplateStore(roots)
    chain = store.chain(spec.get("extends"), start=None)
    doc: dict = {}
    prov: dict = {}
    body: dict = {}
    for t in reversed(chain):
        layer = {"layer": "template", "ref": t.ref, "source": "template"}
        _merge(body, {k: t.doc[k] for k in BODY if k in t.doc}, prov, layer)
    spec_layer = {"layer": "spec", "ref": f"{spec['slug']}@rev{spec['rev']}", "source": "spec"}
    _merge(body, {k: spec[k] for k in BODY if k in spec}, prov, spec_layer)
    for k in HEAD:
        if k in spec:
            doc[k] = copy.deepcopy(spec[k])
            prov[pointer.join("", k)] = dict(spec_layer)
    for k in BODY:
        if k in body:
            doc[k] = body[k]
    for k in list(TAIL) + sorted(k for k in spec if k.startswith("x_")):
        if k in spec:
            doc[k] = copy.deepcopy(spec[k])
            prov[pointer.join("", k)] = dict(spec_layer)
    ops = overlay_ops or []
    if ops:
        overlay.apply(doc, prov, ops, spec["rev"])
        errs = schema.validate_document(doc, kind="spec")
        if errs:
            raise OverlayError(f"after applying {ops[0].file}: " + "; ".join(errs))
    return Resolved(doc, prov, chain, len(ops), spec_path, root)


def load_spec(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text())
    except json.JSONDecodeError as e:
        raise SchemaError(f"invalid JSON: {e}") from None


def resolve_file(path: Path, roots=()) -> Resolved:
    """Resolve a spec file; its overlay is corrections/<slug>.jsonl in the file's own root."""
    path = Path(path)
    from titere_motion.paths import root_of
    root = root_of(path)
    all_roots = ([root] if root else []) + [r for r in roots if not root or r.path != root.path]
    spec = load_spec(path)
    ops = []
    if root is not None and isinstance(spec, dict) and isinstance(spec.get("slug"), str):
        if spec["slug"] != path.stem:
            raise ResolveError(f"{path.name}: slug {spec['slug']!r} does not match the file name")
        of = root.overlay_file(spec["slug"])
        if of.is_file():
            ops = overlay.load(of)
    return resolve_doc(spec, all_roots, ops, path, root)


def find_spec(slug: str, roots) -> tuple[SpecRoot, Path]:
    for r in roots:
        f = r.spec_file(slug)
        if f.is_file():
            return r, f
    searched = ", ".join(str(r.specs) for r in roots) or "no spec roots"
    raise ResolveError(f"no spec named {slug!r} (searched {searched})")


def resolve_slug(slug: str, roots) -> Resolved:
    root, path = find_spec(slug, roots)
    roots = [root] + [r for r in roots if r.path != root.path]
    spec = load_spec(path)
    ops = overlay.load(root.overlay_file(slug)) if root.overlay_file(slug).is_file() else []
    return resolve_doc(spec, roots, ops, path, root)
