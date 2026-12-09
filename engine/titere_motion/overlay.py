"""Correction overlay: corrections/<slug>.jsonl (design section 6).

Each line is one op {op, path, value, base_rev, source, author, ts, evidence_sha}.
Precedence: template < spec < video < human edit. Ops are applied in order of
(source rank, timestamp, line), so a lower-ranked source never overrides a
higher-ranked one however late it was written; within a rank the latest wins.
The physiotherapist's notes (source physio) rank with human edits.

Rules:
* base_rev must equal the spec's rev (optimistic concurrency): a correction made
  against another revision is an error, never silently re-applied.
* /contacts and /balance (the P0 constraints) change only through 'constraint'.
* 'residual' writes /residuals/<dof>: sparse [[t, delta_deg], ...], t strictly
  increasing in [0, 1], |delta| <= RESIDUAL_MAX_DEG. The same rule runs again in
  semantic.check on the resolved document, so a residual written directly in a
  spec is bounded too.
* 'revert' ({"cids": [...]}, path "/") skips every op whose optional 'cid' is listed, so
  undoing a saved correction never edits history. A revert is itself an op with a cid: reverting
  it restores what it skipped (the latest effective revert wins; chronological by ts, then line).
* A 'set' of null on /keyposes/<name> removes that keypose (with its targets).
* identity, review and provenance are never changed by an overlay.
"""

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from titere_motion import pointer, schema
from titere_motion.semantic import RESIDUAL_MAX_DEG, residual_problems  # noqa: F401 (re-exported)
from titere_motion.errors import ConcurrencyError, OverlayError
from titere_motion.skeleton import DOF_NAMES

RANK = {"template": 0, "spec": 1, "video": 2, "web_editor": 3, "json": 3, "agent": 3, "physio": 3}
SET_ROOTS = ("muscles", "params", "props", "keyposes", "phases")
CONSTRAINT_ROOTS = ("contacts", "balance", "keyposes")


@dataclass(frozen=True)
class Op:
    data: dict
    file: str
    line: int

    @property
    def where(self) -> str:
        return f"{self.file}:{self.line}"

    @property
    def ts(self) -> datetime:
        return datetime.fromisoformat(self.data["ts"])


def load(path: Path) -> list[Op]:
    path = Path(path)
    ops = []
    for n, raw in enumerate(path.read_text().splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as e:
            raise OverlayError(f"{path.name}:{n}: invalid JSON: {e.msg}") from None
        errs = schema.validate_overlay_op(data)
        if errs:
            raise OverlayError(f"{path.name}:{n}: " + "; ".join(errs))
        ops.append(Op(data, path.name, n))
    return ops


def _check_residual(op: Op, tokens: list[str]):
    if len(tokens) != 2 or tokens[0] != "residuals":
        raise OverlayError(f"{op.where}: residual ops write /residuals/<dof>, not {op.data['path']}")
    if tokens[1] not in DOF_NAMES:
        raise OverlayError(f"{op.where}: unknown DOF {tokens[1]!r}")
    problems = residual_problems(op.data["value"])
    if problems:
        raise OverlayError(f"{op.where}: " + "; ".join(problems))


def _check_allowed(op: Op, tokens: list[str]):
    kind = op.data["op"]
    if kind == "revert":
        return
    root = tokens[0]
    if root in ("schema", "slug", "rev", "extends", "review", "provenance") or root.startswith("x_"):
        raise OverlayError(f"{op.where}: overlay ops may not change /{root}")
    if kind == "residual":
        _check_residual(op, tokens)
    elif kind == "set":
        if root in ("contacts", "balance"):
            raise OverlayError(f"{op.where}: only a 'constraint' op may change /{root}")
        if root == "residuals":
            raise OverlayError(f"{op.where}: use a 'residual' op for /residuals")
        if root not in SET_ROOTS:
            raise OverlayError(f"{op.where}: overlay ops may not change /{root}")
    elif kind == "revert":
        pass
    elif kind == "constraint":
        if root not in CONSTRAINT_ROOTS:
            raise OverlayError(f"{op.where}: constraint ops apply to /contacts, /balance or keypose targets")


def _set(doc: dict, tokens: list[str], value, op: Op) -> str:
    """Set value at tokens; returns the concrete pointer written."""
    node = doc
    ptr = ""
    for i, tok in enumerate(tokens):
        last = i == len(tokens) - 1
        if isinstance(node, dict):
            if last:
                if value is None and ptr == "/keyposes":
                    node.pop(tok, None)         # removing a keypose drops it with its targets
                else:
                    node[tok] = value
                return pointer.join(ptr, tok)
            if tok not in node:
                node[tok] = {}
            node, ptr = node[tok], pointer.join(ptr, tok)
        elif isinstance(node, list):
            if tok == "-" and last:
                node.append(value)
                return pointer.join(ptr, len(node) - 1)
            if not tok.isdigit() or int(tok) >= len(node):
                raise OverlayError(f"{op.where}: {ptr or '/'} has no element {tok}")
            if last:
                node[int(tok)] = value
                return pointer.join(ptr, tok)
            node, ptr = node[int(tok)], pointer.join(ptr, tok)
        else:
            raise OverlayError(f"{op.where}: cannot descend into a value at {ptr}")
    raise OverlayError(f"{op.where}: empty path")


def reverted_cids(ops) -> set[str]:
    """cids skipped by the effective revert ops (Op objects or dicts).

    Reverts are walked latest first: a revert whose own cid was already skipped by a later revert
    is itself undone, so what it skipped applies again."""
    data = [getattr(o, "data", o) for o in ops]
    order = sorted(range(len(data)), key=lambda i: (datetime.fromisoformat(data[i]["ts"]), i), reverse=True)
    skipped: set[str] = set()
    for i in order:
        d = data[i]
        if d["op"] != "revert" or d.get("cid") in skipped:
            continue
        skipped.update(d["value"]["cids"])
    return skipped


def apply(doc: dict, provenance: dict, ops: list[Op], rev: int) -> None:
    """Apply ops in precedence order, updating doc and provenance in place."""
    for op in ops:
        if op.data["base_rev"] != rev:
            raise ConcurrencyError(
                f"{op.where}: base_rev {op.data['base_rev']} != spec rev {rev}; "
                f"rebase the correction on the current spec")
    skipped = reverted_cids(ops)
    for op in sorted(ops, key=lambda o: (RANK[o.data["source"]], o.ts, o.line)):
        if op.data["op"] == "revert" or op.data.get("cid") in skipped:
            continue
        tokens = pointer.split(op.data["path"])
        _check_allowed(op, tokens)
        written = _set(doc, tokens, json.loads(json.dumps(op.data["value"])), op)
        for p in [p for p in provenance if pointer.is_under(p, written)]:
            del provenance[p]
        provenance[written] = {"layer": "overlay", "ref": op.where, "source": op.data["source"],
                               "author": op.data["author"], "ts": op.data["ts"], "op": op.data["op"]}
