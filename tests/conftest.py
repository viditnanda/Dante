import numpy as np
import pytest


@pytest.fixture
def rng():
    return np.random.default_rng(20261209)


def random_grid(rng, shape, n, lo=-3, hi=3):
    """Integer vertex values (exact arithmetic downstream)."""
    return rng.integers(lo, hi + 1, tuple(s + 1 for s in shape) + (n,))
