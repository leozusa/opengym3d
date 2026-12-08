"""Solved public example specs shared by the solver tests (one solve per profile and process)."""

from functools import lru_cache

from titere_motion import paths, resolve
from titere_motion.solver import problem as pm
from titere_motion.solver import run

ROOTS = paths.discover(None, env={})


@lru_cache(maxsize=None)
def problem(slug="example_pushup", profile="male"):
    return pm.build(resolve.resolve_slug(slug, ROOTS), profile)


@lru_cache(maxsize=None)
def solution(slug="example_pushup", profile="male"):
    return run.solve(problem(slug, profile))


@lru_cache(maxsize=None)
def problem_file(path, profile="male"):
    """Problem of a spec file under the engine directory (the designed-to-fail specs)."""
    from conftest import ENGINE
    return pm.build(resolve.resolve_file(ENGINE / path, ROOTS), profile)
