import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import pytest  # noqa: E402

from s0_myofullbody import model as fb  # noqa: E402


@pytest.fixture(scope="session")
def body():
    """The compiled MyoFullBody model (floating root ensured), shared by the session."""
    return fb.load()
