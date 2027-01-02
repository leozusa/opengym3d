"""F1b solver: timing, priority differential IK, keypose and per-frame solves.

    from titere_motion.solver import compile_resolved
    motion, solution = compile_resolved(resolve.resolve_slug("example_pushup", roots), "male")
"""

from __future__ import annotations


def compile_resolved(resolved, profile: str, closer: bool = False):
    """(CompiledMotion, Solution) of a resolved spec for a profile; ``closer``: support_rows.CLOSER."""
    from titere_motion.solver import problem as problem_mod
    from titere_motion.solver import run
    prob = problem_mod.build(resolved, profile)
    prob.closer = closer
    sol = run.solve(prob)
    return run.emit(prob, sol), sol
