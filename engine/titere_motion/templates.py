"""Template store: <name>@<N>.json files, looked up by pinned reference name@N."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

from titere_motion import schema
from titere_motion.errors import ResolveError, SchemaError
from titere_motion.hashing import canonical_json, sha256_hex
from titere_motion.paths import PACKAGE_TEMPLATES

REF = re.compile(r"^(?P<name>[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*)@(?P<version>[1-9][0-9]*)$")
FILE = re.compile(r"^(?P<name>[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*)@(?P<version>[1-9][0-9]*)\.json$")


def parse_ref(ref: str) -> tuple[str, int]:
    m = REF.match(ref)
    if not m:
        raise ResolveError(f"template reference {ref!r} must be pinned as name@N")
    return m["name"], int(m["version"])


@dataclass(frozen=True)
class Template:
    ref: str
    name: str
    version: int
    doc: dict
    path: Path
    sha256: str


class TemplateStore:
    """Templates from each spec root's templates/ dir, then the package's own."""

    def __init__(self, roots=()):
        self.dirs = [r.templates for r in roots] + [PACKAGE_TEMPLATES]
        self._index: dict[str, dict[int, list[Path]]] = {}
        for d in self.dirs:
            if not d.is_dir():
                continue
            for p in sorted(d.glob("*.json")):
                m = FILE.match(p.name)
                if m:
                    self._index.setdefault(m["name"], {}).setdefault(int(m["version"]), []).append(p)

    def names(self) -> list[str]:
        return sorted(self._index)

    def get(self, ref: str) -> Template:
        name, version = parse_ref(ref)
        if name not in self._index:
            raise ResolveError(f"unknown template {name} (referenced as {ref})")
        versions = self._index[name]
        if version not in versions:
            avail = ", ".join(str(v) for v in sorted(versions))
            raise ResolveError(f"unknown template version {ref} (available: {avail})")
        loaded = []
        for p in versions[version]:
            try:
                doc = json.loads(p.read_text())
            except json.JSONDecodeError as e:
                raise ResolveError(f"{p}: invalid JSON: {e}") from None
            loaded.append((p, doc, sha256_hex(canonical_json(doc))))
        first_path, doc, sha = loaded[0]
        for p, _, other in loaded[1:]:
            if other != sha:
                raise ResolveError(f"{ref} is defined differently in {first_path} and {p}")
        errs = schema.validate_document(doc, kind="template")
        if errs:
            raise SchemaError(f"{first_path}: " + "; ".join(errs))
        declared = f"{doc['template']}@{doc['version']}"
        if declared != ref:
            raise ResolveError(f"{first_path} is filed as {ref} but declares {declared}")
        return Template(ref, name, version, doc, first_path, sha)

    def chain(self, ref: str | None, start: str | None = None) -> list[Template]:
        """Templates from `ref` up to the root, nearest first. `start` names the
        document doing the extending (for cycle messages)."""
        out: list[Template] = []
        seen = [start] if start else []
        while ref:
            if ref in seen:
                path = " -> ".join(seen[seen.index(ref):] + [ref])
                raise ResolveError(f"extends cycle: {path}")
            seen.append(ref)
            t = self.get(ref)
            out.append(t)
            ref = t.doc.get("extends")
        return out
