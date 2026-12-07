"""Criterion 8: bitwise determinism and speed of one rep."""

import json
import os
import subprocess
import sys

import pytest

SCRIPT = (
    "import json; from s0_myofullbody import model, reps; "
    "b = model.load(); r = reps.run(b, reps.REPS['deadlift']); "
    "print(json.dumps({'sha': r.sha256(), 'secs': r.summary['inverse_plus_so_s']}))"
)


def _run_in_fresh_process():
    env = dict(os.environ, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    out = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, env=env, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_two_runs_are_bitwise_identical_and_fast(results):
    second = _run_in_fresh_process()
    assert results["deadlift"].sha256() == second["sha"]
    assert second["secs"] <= 60.0


@pytest.mark.parametrize("name", ["squat", "deadlift"])
def test_one_rep_of_inverse_dynamics_and_static_optimization_takes_at_most_60_s(results, name):
    assert results[name].summary["inverse_plus_so_s"] <= 60.0
