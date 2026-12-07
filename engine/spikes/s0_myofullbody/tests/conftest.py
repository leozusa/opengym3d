import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import pytest  # noqa: E402

from s0_myofullbody import model as fb  # noqa: E402
from s0_myofullbody import reps  # noqa: E402


@pytest.fixture(scope="session")
def body():
    """The compiled MyoFullBody model (floating root ensured), shared by the session."""
    return fb.load()


@pytest.fixture(scope="session")
def results(body):
    """Both synthetic reps, inverse dynamics + static optimization, shared by the session."""
    return {name: reps.run(body, reps.REPS[name]) for name in ("squat", "deadlift")}
