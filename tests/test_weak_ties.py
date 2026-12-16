"""The single weak network with polynomial ties against the block-network formula and Virgil."""
import numpy as np
import pytest

import dante
from dante import _core, configs, virgil

from conftest import random_grid


@pytest.fixture
def restore_ties():
    yield
    _core.set_weak_ties(True, 16)
    dante.clear_plan_cache()


@pytest.mark.parametrize("d,shape,n,kmax", [(1, (5,), 2, 5), (2, (3, 4), 2, 4), (3, (2, 3, 2), 1, 3), (4, (2, 1, 2, 2), 1, 2)])
def test_weak_ties_match_blocks_and_virgil(rng, restore_ties, d, shape, n, kmax):
    X = random_grid(rng, shape, n)
    cfgs = [c for k in range(1, kmax + 1) for c in configs(d, k, n)]
    vals = {}
    for mode, args in {"blocks": (False, 16), "weak": (True, 1), "default": (True, 16)}.items():
        _core.set_weak_ties(*args)
        dante.clear_plan_cache()
        vals[mode] = dante.coordinates(X.astype(float), cfgs)
    faces = dante.face_arrays(X, d)
    want = np.array([float(virgil.coordinate(X, c, faces)) for c in cfgs])
    for v in vals.values():
        np.testing.assert_allclose(v, want, rtol=1e-10, atol=1e-9)


def test_explain_reports_the_strategy(restore_ties):
    _core.set_weak_ties(True, 16)
    dante.clear_plan_cache()
    long_chain = dante.Config(["abcd", "abcd"])     # 64 block networks, no four-cycle
    assert "polynomial ties" in dante.explain(long_chain, grid=[32, 32])
    short = dante.Config(["ab", "ab"])              # 4 block networks: below the threshold
    assert "polynomial ties" not in dante.explain(short, grid=[32, 32])
    hard = dante.Config(["abcd", "bdac"])           # a hard pattern: the four-cycle kernel needs strict orders
    assert "four-cycle" in dante.explain(hard, grid=[32, 32])
