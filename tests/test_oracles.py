import itertools
from fractions import Fraction
from math import factorial

import numpy as np
import pytest

import dante
from dante import Config, configs
from dante.virgil import coordinate, coordinate_by_refinement, path_signature_coordinate

from conftest import random_grid


@pytest.mark.parametrize("d,shape,n,k", [(1, (3,), 2, 3), (2, (2, 2), 2, 2), (2, (2, 3), 1, 3), (3, (1, 2, 2), 1, 2)])
def test_two_oracles_agree(rng, d, shape, n, k):
    X = random_grid(rng, shape, n)
    for j in range(1, k + 1):
        for cfg in configs(d, j, n):
            assert coordinate(X, cfg) == coordinate_by_refinement(X, cfg), cfg


@pytest.mark.parametrize("d,shape,n,k,factor", [(2, (2, 2), 2, 3, 2), (2, (1, 2), 1, 4, (3, 2)), (3, (1, 1, 2), 1, 2, 2)])
def test_refinement_invariance(rng, d, shape, n, k, factor):
    """Subdividing with the interpolant's own values changes no coordinate."""
    X = random_grid(rng, shape, n)
    Xr = dante.refine(X, factor)
    for j in range(1, k + 1):
        for cfg in configs(d, j, n):
            assert coordinate(Xr, cfg) == coordinate(X, cfg), cfg


def test_dimension_one_is_chen(rng):
    P = random_grid(rng, (4,), 2)
    for k in range(1, 5):
        for word in itertools.product(range(2), repeat=k):
            cfg = Config([list(range(k))], dict(enumerate(word)))
            assert coordinate(P, cfg) == path_signature_coordinate(P, word)


def test_additive_maps_factor(rng):
    """X = u(s) + v(t): C vanishes and edge-only coordinates are products of path integrals."""
    u = rng.integers(-3, 4, (4, 1))
    v = rng.integers(-3, 4, (4, 1))
    X = u[:, None, :] + v[None, :, :]
    for k in range(1, 4):
        for cfg in configs(2, k):
            val = coordinate(X, cfg)
            if any(len(S) == 2 for S in cfg.active_sets):
                assert val == 0
            else:
                a = sum(1 for S in cfg.active_sets if S == (0,))
                b = k - a
                expect = path_signature_coordinate(u, [0] * a) * path_signature_coordinate(v, [0] * b)
                assert val == expect


def test_product_maps(rng):
    """X = u(s) v(t) with u(0) = v(0) = 0: only perfect matchings survive, with value (u(1)v(1))^m/(m!)^2."""
    u = np.concatenate([[0], rng.integers(-3, 4, 3)])
    v = np.concatenate([[0], rng.integers(-3, 4, 3)])
    X = (u[:, None] * v[None, :])[:, :, None]
    for k in range(1, 4):
        for cfg in configs(2, k):
            val = coordinate(X, cfg)
            if cfg.is_perfect():
                assert val == Fraction(int(u[-1] * v[-1]) ** k, factorial(k) ** 2)
            else:
                assert val == 0


def test_density_regime(rng):
    W = rng.integers(-3, 4, (3, 3, 2))
    X = dante.from_density(W)
    for cfg in configs(2, 2, 2):
        if not cfg.is_perfect():
            assert coordinate(X, cfg) == 0
    np.testing.assert_array_equal(dante.face_arrays(X)[(0, 1)], W)


def test_homogeneity(rng):
    X = random_grid(rng, (2, 2), 1)
    for k in range(1, 4):
        for cfg in configs(2, k):
            assert coordinate(3 * X, cfg) == 3 ** k * coordinate(X, cfg)


def test_opening_example_on_grids():
    """The 1/36 coordinate distinguishes s+t from s+t+s(1-s)t(1-t); interpolants converge to it."""
    cfg = Config(["ac", "bc"])
    vals = []
    for N in (4, 8):
        s = np.array([Fraction(i, N) for i in range(N + 1)], dtype=object)
        X = (s[:, None] + s[None, :])[:, :, None]
        Y = (s[:, None] + s[None, :] + np.outer(s * (1 - s), s * (1 - s)))[:, :, None]
        assert coordinate(X, cfg) == 0
        vals.append(coordinate(Y, cfg))
    assert abs(vals[1] - Fraction(1, 36)) < abs(vals[0] - Fraction(1, 36))
    assert abs(vals[1] - Fraction(1, 36)) < Fraction(1, 200)
