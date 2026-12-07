"""Shared helpers: build throwaway spec roots (specs/, templates/, corrections/)."""

import json
from pathlib import Path

import pytest

ENGINE = Path(__file__).resolve().parents[1]
REPO = ENGINE.parent
EXAMPLES = ENGINE / "examples"


def write_json(path: Path, doc) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n")
    return path


def write_jsonl(path: Path, ops) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(op) + "\n" for op in ops))
    return path


TPL_BASE = {
    "schema": "titere.motion/1.0",
    "template": "t.base",
    "version": 1,
    "muscles": {"primary": ["quadriceps"]},
    "params": {
        "rep_duration": {"v": 3.0, "unit": "s"},
        "stance_width": {"v": 1.2, "unit": "hip_width"},
        "grip": {"type": "pronated", "half_width": {"v": 1.5, "unit": "shoulder_half"}},
    },
    "contacts": [{"site": ["sole.L", "sole.R"], "on": "floor", "lock": "full", "phase": "all"}],
    "keyposes": {
        "top": {"targets": {"knee_flex": {"max": 5}, "trunk_incl": 0}},
        "bottom": {"targets": {"knee_flex": {"v": 100, "w": 0.8}, "trunk_incl": {"v": 30, "w": 0.5}}},
    },
    "phases": [
        {"hold": "top", "dur": 0.1},
        {"to": "bottom", "dur": 0.4, "ease": "smooth"},
        {"hold": "bottom", "dur": 0.1},
        {"to": "top", "dur": 0.4, "ease": "smooth"},
    ],
    "provenance": {"authored_by": "test", "sources": ["test fixture"]},
}

TPL_CHILD = {
    "schema": "titere.motion/1.0",
    "template": "t.child",
    "version": 1,
    "extends": "t.base@1",
    "params": {"stance_width": {"v": 1.4, "unit": "hip_width"}},
    "keyposes": {"bottom": {"targets": {"trunk_incl": {"v": 40, "w": 0.5}}}},
    "provenance": {"authored_by": "test", "sources": ["test fixture"]},
}

SPEC = {
    "schema": "titere.motion/1.0",
    "slug": "demo_squat",
    "rev": 3,
    "extends": "t.child@1",
    "params": {"grip": {"half_width": {"v": 1.8, "unit": "shoulder_half"}}},
    "review": {"status": "draft"},
    "provenance": {"authored_by": "test", "sources": ["test fixture"]},
}


@pytest.fixture
def make_root(tmp_path):
    """make_root(templates=[...], specs=[...], corrections={slug: [ops]}) -> root dir."""

    def _make(templates=(), specs=(), corrections=None, name="root"):
        root = tmp_path / name
        (root / "specs").mkdir(parents=True, exist_ok=True)
        for t in templates:
            write_json(root / "templates" / f"{t['template']}@{t['version']}.json", t)
        for s in specs:
            write_json(root / "specs" / f"{s['slug']}.json", s)
        for slug, ops in (corrections or {}).items():
            write_jsonl(root / "corrections" / f"{slug}.jsonl", ops)
        return root

    return _make


def op(**kw):
    base = {
        "op": "set",
        "path": "/params/stance_width/v",
        "value": 1.3,
        "base_rev": 3,
        "source": "json",
        "author": "tester",
        "ts": "2026-12-07T10:00:00Z",
        "evidence_sha": None,
    }
    base.update(kw)
    return base
