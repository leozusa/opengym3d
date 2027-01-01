"""Compiled public examples shared by the tests of the supports (one compile per profile and process)."""

import copy
import json
from functools import lru_cache

from conftest import ENGINE

from titere_motion import compile as compile_mod
from titere_motion import paths, resolve, validate
from titere_motion.gates import Context

ROOTS = paths.discover(None, env={})
PROFILES = ("male", "female")


@lru_cache(maxsize=None)
def compiled(slug, profile):
    return compile_mod.compile_target(slug, profile)


@lru_cache(maxsize=None)
def context(slug, profile):
    return Context(compiled(slug, profile).motion)


def without(motion, *sites):
    """The motion with the contacts of these sites (no side) taken away."""
    out = copy.deepcopy(motion)
    out.contacts = [c for c in out.contacts if c.site.split(".")[0] not in sites]
    return out


def at(ctx, kp):
    return ctx.motion.keypose_frames()[kp][0]


def spec(slug, **kw):
    doc = json.loads((ENGINE / "examples" / "specs" / f"{slug}.json").read_text())
    doc.update(kw)
    return doc


def changed(slug, change, profile="male"):
    """The compile of an example with its spec changed in place by ``change(doc)``."""
    res = copy.deepcopy(resolve.resolve_slug(slug, ROOTS))
    change(res.doc)
    return compile_mod.compile_resolved(res, profile)


def check_valid(slug):
    rep = validate.validate_file(ENGINE / "examples" / "specs" / f"{slug}.json", ROOTS)
    assert rep.ok and not rep.warnings, rep.errors + rep.warnings


def check_green_and_steady(slug, profile):
    res = compiled(slug, profile)
    assert res.qa["qa_green"], json.dumps(res.infeasible, indent=1)[:3000]
    # nothing jumps from one frame to the next: well under the geometry gate's caps
    g = res.qa["gates"]["geometry"]["checks"]
    assert g["joint_acceleration"]["worst"] < 2500.0
    assert g["root_acceleration"]["worst"] < 6.0
