"""Colour-batched evaluation and the Chen path in parameter dimension one."""
import numpy as np
import pytest

import dante
from dante import Config, _core, configs, virgil

from conftest import random_grid


@pytest.fixture
def restore():
    yield
    _core.set_colour_batch(True)
    _core.set_weak_ties(True, 16)
    dante.clear_plan_cache()


@pytest.mark.parametrize("d,shape,n,depth", [(1, (7,), 3, 5), (2, (3, 4), 3, 3), (2, (3, 3), 2, 4), (3, (2, 2, 3), 2, 2)])
def test_batched_matches_single_and_virgil(rng, restore, d, shape, n, depth):
    X = random_grid(rng, shape, n)
    S = {}
    for on in (True, False):
        _core.set_colour_batch(on)
        dante.clear_plan_cache()
        S[on] = dante.signature(X.astype(float), depth)
    cfgs = list(S[True])
    np.testing.assert_allclose([S[True][c] for c in cfgs], [S[False][c] for c in cfgs], rtol=1e-11, atol=1e-11)
    faces = dante.face_arrays(X, d)
    sample = cfgs[:: max(1, len(cfgs) // 150)]
    want = [float(virgil.coordinate(X, c, faces)) for c in sample]
    np.testing.assert_allclose([S[True][c] for c in sample], want, rtol=1e-10, atol=1e-9)


def test_partial_requests_and_batches(rng, restore):
    X = random_grid(rng, (3, 3), 3).astype(float)
    every = [c for c in configs(2, 3, 3)]
    some = every[::3]                                    # a third of the colourings: still batched
    few = [c for c in every if set(c.channels) == {0}]   # one colouring per shape: single evaluation
    for chosen in (some, few):
        got = dante.coordinates(X, chosen)
        _core.set_colour_batch(False)
        want = dante.coordinates(X, chosen)
        _core.set_colour_batch(True)
        np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-11)
    Xs = np.stack([X, 2 * X, X[::-1, ::-1]])
    got = dante.coordinates(Xs, some, batch=True)
    for b in range(3):
        np.testing.assert_allclose(got[b], dante.coordinates(Xs[b], some), rtol=1e-12, atol=1e-12)


def test_chen_path_in_dimension_one(rng, restore):
    P = rng.normal(size=(50, 3)).cumsum(0)
    sig = _core.chen_signature(P, 4)
    assert sig.shape == (3 + 9 + 27 + 81,)
    _core.set_colour_batch(False)
    dante.clear_plan_cache()
    S = dante.signature(P, 4)
    for c, v in S.items():
        word = [ch for _, ch in sorted(zip([p[0] for p in c.positions], c.channels))]
        k = len(word)
        idx = sum(3 ** j for j in range(1, k)) + int(np.ravel_multi_index(word, (3,) * k))
        assert abs(sig[idx] - v) < 1e-10 * max(1, abs(v))
    # level one is the increment, level two's symmetric part is half its square
    inc = P[-1] - P[0]
    np.testing.assert_allclose(sig[:3], inc)
    L2 = sig[3:12].reshape(3, 3)
    np.testing.assert_allclose(L2 + L2.T, np.outer(inc, inc), rtol=1e-12, atol=1e-12)
