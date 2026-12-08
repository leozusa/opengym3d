"""F1b solver: timing, priority differential IK, keypose and per-frame solves.

    from titere_motion.solver import compile_resolved
    motion, solution = compile_resolved(resolve.resolve_slug("example_pushup", roots), "male")
"""

from __future__ import annotations


def compile_resolved(resolved, profile: str):
    """(CompiledMotion, Solution) of a resolved spec for a profile."""
    from titere_motion.solver import problem as problem_mod
    from titere_motion.solver import run
    prob = problem_mod.build(resolved, profile)
    sol = run.solve(prob)
    return run.emit(prob, sol), sol
