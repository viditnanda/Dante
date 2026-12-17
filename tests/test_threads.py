"""Threads: results do not depend on the number of threads."""
import numpy as np
import pytest

import dante
from dante import configs

from conftest import random_grid


@pytest.fixture
def restore_threads():
    yield
    dante.set_threads(0)


@pytest.mark.parametrize("d,shape,n,depth,batch", [(2, (9, 8), 2, 4, False), (2, (6, 6), 2, 3, True),
                                                    (3, (4, 5, 4), 1, 3, False), (1, (60,), 3, 4, True)])
def test_threads_do_not_change_results(rng, restore_threads, d, shape, n, depth, batch):
    if batch:
        X = np.stack([random_grid(rng, shape, n).astype(float) for _ in range(5)])
    else:
        X = random_grid(rng, shape, n).astype(float)
    dante.set_threads(1)
    one = dante.signature(X, depth, batch=batch)
    dante.set_threads(7)
    assert dante.get_threads() == 7
    many = dante.signature(X, depth, batch=batch)
    for c in one:
        np.testing.assert_array_equal(np.asarray(one[c]), np.asarray(many[c]))


def test_thread_setting(restore_threads):
    dante.set_threads(3)
    assert dante.get_threads() == 3
    dante.set_threads(0)
    assert dante.get_threads() >= 1


def test_errors_from_workers_reach_python(rng, restore_threads):
    dante.set_threads(4)
    X = random_grid(rng, (4, 4), 2).astype(float)
    bad = [dante.Config(["a", "a"], {"a": 0})] * 50 + [dante.Config(["a", "a"], {"a": 5})]
    with pytest.raises(ValueError):
        dante.coordinates(X, bad)
