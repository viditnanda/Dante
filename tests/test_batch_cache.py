"""The process-wide plan cache and the batched entry point."""
import numpy as np
import pytest

import dante
from dante import Config, configs
from dante import virgil

from conftest import random_grid


@pytest.mark.parametrize("d,shape,n,kmax", [(1, (5,), 2, 4), (2, (3, 4), 3, 3), (3, (2, 3, 2), 2, 2)])
def test_batch_matches_one_input_at_a_time(rng, d, shape, n, kmax):
    Xs = np.stack([random_grid(rng, shape, n).astype(float) for _ in range(4)])
    cfgs = [c for k in range(1, kmax + 1) for c in configs(d, k, n)]
    got = dante.coordinates(Xs, cfgs, batch=True)
    assert got.shape == (4, len(cfgs))
    for b in range(4):
        np.testing.assert_allclose(got[b], dante.Engine(Xs[b]).coordinates(cfgs), rtol=1e-12, atol=1e-12)
    S = dante.signature(Xs, kmax, batch=True)
    assert all(v.shape == (4,) for v in S.values())
    np.testing.assert_allclose(np.array([S[c] for c in cfgs]).T, got, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dante.coordinate(Xs, cfgs[-1], batch=True), got[:, -1])


def test_plans_are_shared_across_colourings_and_values_stay_right(rng):
    dante.clear_plan_cache()
    X = random_grid(rng, (3, 3), 3)
    shapes = list(configs(2, 3, 1))
    coloured = [c for c in configs(2, 3, 3)]
    got = dante.coordinates(X.astype(float), coloured)
    assert dante.plan_cache_info()[0] == len(shapes)        # one plan per uncoloured shape
    faces = dante.face_arrays(X, 2)
    want = np.array([float(virgil.coordinate(X, c, faces)) for c in coloured])
    np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-9)


def test_cache_distinguishes_grid_shapes(rng):
    cfgs = [c for k in range(1, 4) for c in configs(2, k, 1)]
    for shape in [(2, 3), (3, 2), (4, 4), (2, 3)]:
        X = random_grid(rng, shape, 1)
        faces = dante.face_arrays(X, 2)
        want = np.array([float(virgil.coordinate(X, c, faces)) for c in cfgs])
        np.testing.assert_allclose(dante.coordinates(X.astype(float), cfgs), want, rtol=1e-10, atol=1e-9)


def test_clear_plan_cache(rng):
    X = random_grid(rng, (3, 3), 1).astype(float)
    cfgs = list(configs(2, 2, 1))
    before = dante.coordinates(X, cfgs)
    dante.clear_plan_cache()
    assert dante.plan_cache_info() == (0, 0)
    np.testing.assert_array_equal(dante.coordinates(X, cfgs), before)
    assert dante.plan_cache_info()[0] == len(cfgs)


def test_batch_errors(rng):
    with pytest.raises(ValueError):
        dante.coordinates(np.zeros((3, 4)), [Config(["a", "a"])], batch=True)   # no room for a batch axis
    Xs = np.zeros((2, 3, 3, 1))
    with pytest.raises(ValueError):
        dante.coordinates(Xs, [Config(["a"])], batch=True)                      # d mismatch
    with pytest.raises(ValueError):
        dante.coordinates(Xs, [Config(["a", "a"], {"a": 1})], batch=True)       # channel out of range
    assert dante.coordinates(Xs, [], batch=True).shape == (2, 0)
    assert dante.coordinates(Xs, [Config.empty(2)], batch=True).tolist() == [[1.0], [1.0]]
