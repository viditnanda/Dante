"""Arrangement integrals: expansion, symmetry and evaluation."""
from fractions import Fraction
import itertools
import random

import numpy as np
import pytest

import dante
from dante import ArrangementIntegral, CornerConfig, configs, expand_combination, evaluate_combination
from dante.virgil.expansion import arrangement_indices


def _random_grid(shape, n, seed, lo=-3, hi=3):
    rng = random.Random(seed)
    X = np.empty(tuple(s + 1 for s in shape) + (n,), dtype=object)
    for idx in itertools.product(*(range(s + 1) for s in shape)):
        for i in range(n):
            X[idx + (i,)] = Fraction(rng.randint(lo, hi))
    return X


def _all_indices(d, k, r, n):
    for T, choice in arrangement_indices(d, k, r):
        for ch in itertools.product(range(n), repeat=k):
            yield ArrangementIntegral._from_data(d, T, choice, ch)


@pytest.mark.parametrize("d,k", [(1, 3), (2, 2), (2, 3), (3, 2)])
def test_corner_roundtrip(d, k):
    for cfg in configs(d, k, n=2):
        A = ArrangementIntegral.from_corner(cfg)
        assert A.is_corner
        assert A.to_corner() == cfg
        assert A.expand() == {cfg: 1}
        assert ArrangementIntegral([list(w) for w in cfg.orders], channels=dict(enumerate(cfg.channels))) == A


def test_degree_one_stokes():
    # bottom + right = left + top, as expansions
    bottom = ArrangementIntegral(["a", ""], ties={"a": [None, 0]})
    right = ArrangementIntegral(["", "a"], ties={"a": [1, None]})
    left = ArrangementIntegral(["", "a"], ties={"a": [0, None]})
    top = ArrangementIntegral(["a", ""], ties={"a": [None, 1]})
    assert expand_combination({bottom: 1, right: 1, left: -1, top: -1}) == {}


def test_jacobian_expansion_terms():
    J = ArrangementIntegral(["a", "b"], ties={"a": [None, "b"], "b": ["a", None]}, channels={"a": 0, "b": 1})
    assert J.is_directional and J.order == 1 and J.degree == 2
    assert sum(J.expand().values()) == 4


def test_green_theorem_exact():
    # int int det(X_s, X_t) = loop integral of X^0 dX^1 over the boundary, on bilinear interpolants
    J01 = ArrangementIntegral(["a", "b"], ties={"a": [None, "b"], "b": ["a", None]}, channels={"a": 0, "b": 1})
    J10 = ArrangementIntegral(["a", "b"], ties={"a": [None, "b"], "b": ["a", None]}, channels={"a": 1, "b": 0})
    for seed in range(4):
        X = _random_grid((3, 2), 2, seed)
        N1, N2 = 3, 2
        loop = [(i, 0) for i in range(N1 + 1)] + [(N1, j) for j in range(1, N2 + 1)] \
            + [(i, N2) for i in range(N1 - 1, -1, -1)] + [(0, j) for j in range(N2 - 1, -1, -1)]
        green = Fraction(0)
        for p, q in zip(loop, loop[1:]):
            x0, x1 = X[p + (0,)], X[q + (0,)]
            y0, y1 = X[p + (1,)], X[q + (1,)]
            green += (x0 + x1) / 2 * (y1 - y0)
        assert evaluate_combination({J01: 1, J10: -1}, X, exact=True) == green


@pytest.mark.parametrize("d,k,r,shape", [(2, 1, 2, (2, 2)), (2, 2, 1, (2, 1)), (2, 2, 2, (1, 2)), (3, 1, 3, (1, 2, 1)),
                                         (3, 2, 1, (1, 1, 1))])
def test_reflection_identity_exact(d, k, r, shape):
    """Phi_G(X o R_c) = (-1)^{p_c} Phi_{R_c G}(X) for every arrangement index."""
    X = _random_grid(shape, 2, 7 + d + k + r)
    indices = list(_all_indices(d, k, r, 2))
    random.Random(1).shuffle(indices)
    for A in indices[:60]:
        for c in range(d):
            sign, B = A.reflect(c)
            Xr = np.flip(X, axis=c)
            assert A.evaluate(Xr, exact=True) == sign * B.evaluate(X, exact=True)


def test_reflection_is_involution():
    for A in itertools.islice(_all_indices(2, 2, 2, 1), 200):
        for c in range(2):
            s1, B = A.reflect(c)
            s2, C = B.reflect(c)
            assert s1 * s2 == 1 and C == A


def test_engine_matches_exact():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(4, 3, 2))
    Xe = np.vectorize(lambda v: Fraction(v))(X).astype(object)
    for A in itertools.islice(_all_indices(2, 2, 2, 2), 0, 400, 37):
        assert abs(A.evaluate(X) - float(A.evaluate(Xe, exact=True))) < 1e-10


def test_quadrature_smooth_map():
    """A directional integral with a tie to the upper endpoint, against direct quadrature."""
    X0 = lambda s, t: np.sin(1.3 * s) * (1 + t ** 2)
    X1 = lambda s, t: s * t + np.cos(t)
    d0s = lambda s, t: 1.3 * np.cos(1.3 * s) * (1 + t ** 2)
    d1t = lambda s, t: s - np.sin(t)
    # point a owns s (level s) with t tied to 1; point b owns t (level t) with s tied to a's level
    A = ArrangementIntegral(["a", "b"], ties={"a": [None, 1], "b": ["a", None]}, channels={"a": 0, "b": 1})
    g, w = np.polynomial.legendre.leggauss(40)
    g, w = (g + 1) / 2, w / 2
    S, T = np.meshgrid(g, g, indexing="ij")
    direct = np.sum(np.outer(w, w) * d0s(S, 1.0) * d1t(S, T))
    errs = []
    for N in (16, 64):
        u = np.linspace(0, 1, N + 1)
        Su, Tu = np.meshgrid(u, u, indexing="ij")
        X = np.stack([X0(Su, Tu), X1(Su, Tu)], axis=-1)
        errs.append(abs(A.evaluate(X) - direct))
    assert errs[1] < 2e-3 and errs[1] < errs[0] / 3
