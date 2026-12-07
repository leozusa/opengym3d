"""JSON Schema validation (draft 2020-12) for specs, templates and overlay ops."""

import json
from functools import lru_cache

from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from titere_motion.paths import SCHEMA_DIR

SPEC_SCHEMA = SCHEMA_DIR / "titere.motion-1.schema.json"
OVERLAY_SCHEMA = SCHEMA_DIR / "titere.overlay-1.schema.json"
KINDS = ("spec", "template", "resolved")


@lru_cache(maxsize=None)
def load_schema() -> dict:
    return json.loads(SPEC_SCHEMA.read_text())


@lru_cache(maxsize=None)
def load_overlay_schema() -> dict:
    return json.loads(OVERLAY_SCHEMA.read_text())


@lru_cache(maxsize=None)
def _validator(kind: str | None) -> Draft202012Validator:
    root = load_schema()
    if kind is None:
        return Draft202012Validator(root)
    registry = Registry().with_resource(root["$id"], Resource.from_contents(root))
    return Draft202012Validator({"$ref": f"{root['$id']}#/$defs/{kind}"}, registry=registry)


def kind_of(doc) -> str:
    return "template" if isinstance(doc, dict) and "template" in doc else "spec"


def _where(err) -> str:
    return "/" + "/".join(str(p) for p in err.absolute_path)


def _flatten(err) -> list:
    """Leaf errors; for oneOf/anyOf keep only the branch that got furthest into the document."""
    if err.validator not in ("oneOf", "anyOf") or not err.context:
        return [err]
    branches: dict = {}
    for e in err.context:
        branches.setdefault(e.relative_schema_path[0], []).append(e)
    best, best_score = [err], None
    for errs in branches.values():
        leaves = [leaf for e in errs for leaf in _flatten(e)]
        depth = max(len(e.absolute_path) for e in leaves)
        only_type = all(e.validator == "type" for e in leaves)
        score = (depth, not only_type, -len(leaves))
        if best_score is None or score > best_score:
            best, best_score = leaves, score
    return best


def _messages(validator, doc) -> list[str]:
    out = []
    for err in sorted(validator.iter_errors(doc), key=lambda e: (list(map(str, e.absolute_path)), e.message)):
        for e in _flatten(err):
            msg = f"{_where(e)}: {e.message}"
            if msg not in out:
                out.append(msg)
    return out


def validate_document(doc, kind: str | None = None) -> list[str]:
    """Error messages ('<pointer>: <message>'); empty when valid. kind=None picks spec/template."""
    if kind is not None and kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    return _messages(_validator(kind), doc)


@lru_cache(maxsize=None)
def _overlay_validator() -> Draft202012Validator:
    return Draft202012Validator(load_overlay_schema())


def validate_overlay_op(op) -> list[str]:
    return _messages(_overlay_validator(), op)


def validate_extension(block, ext_schema: dict) -> list[str]:
    return _messages(Draft202012Validator(ext_schema), block)
