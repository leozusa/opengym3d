"""Where specs, templates, corrections and extension schemas live.

A *spec root* is a directory with any of:

    specs/<slug>.json            exercise specs
    templates/<name>@<N>.json    templates (in addition to the package's own)
    corrections/<slug>.jsonl     correction overlay for that slug
    schemas/<x_name>.schema.json schema for an extension block x_name

Roots are searched in order: the private root (``--specs-dir``, else
``$TITERE_SPECS_DIR``, else the ``engine/private`` git submodule when it is
checked out), then the public examples shipped with the engine.
"""

import os
from dataclasses import dataclass
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ENGINE = PACKAGE.parent
PACKAGE_TEMPLATES = PACKAGE / "templates"
SCHEMA_DIR = PACKAGE / "schema"
DATA = PACKAGE / "data"
EXAMPLES = ENGINE / "examples"
SUBMODULE = ENGINE / "private"
ENV = "TITERE_SPECS_DIR"


@dataclass(frozen=True)
class SpecRoot:
    path: Path

    def __post_init__(self):
        object.__setattr__(self, "path", Path(self.path))

    @property
    def specs(self) -> Path:
        return self.path / "specs"

    @property
    def templates(self) -> Path:
        return self.path / "templates"

    @property
    def corrections(self) -> Path:
        return self.path / "corrections"

    @property
    def schemas(self) -> Path:
        return self.path / "schemas"

    def spec_file(self, slug: str) -> Path:
        return self.specs / f"{slug}.json"

    def overlay_file(self, slug: str) -> Path:
        return self.corrections / f"{slug}.jsonl"


def _usable(p: Path) -> bool:
    return p.is_dir() and any((p / d).is_dir() for d in ("specs", "templates"))


def discover(specs_dir=None, env=None) -> list[SpecRoot]:
    """Private root first (flag > env > submodule), then the public examples."""
    env = os.environ if env is None else env
    roots: list[SpecRoot] = []
    chosen = specs_dir or env.get(ENV)
    if chosen:
        p = Path(chosen).expanduser()
        if not p.is_dir():
            raise FileNotFoundError(f"specs dir not found: {p}")
        roots.append(SpecRoot(p.resolve()))
    elif _usable(SUBMODULE):
        roots.append(SpecRoot(SUBMODULE))
    if EXAMPLES.is_dir() and all(r.path != EXAMPLES for r in roots):
        roots.append(SpecRoot(EXAMPLES))
    return roots


def root_of(path: Path) -> SpecRoot | None:
    """<root>/{specs,corrections,templates}/<file> -> <root>; None for a file outside a root."""
    path = Path(path).resolve()
    if path.parent.name in ("specs", "corrections", "templates"):
        return SpecRoot(path.parent.parent)
    return None
