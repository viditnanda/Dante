import itertools
from math import comb

import numpy as np
import pytest

import dante
from dante import configs
from dante.virgil import coordinate, coproduct, shuffle

from conftest import random_grid


@pytest.mark.parametrize("d,shape,n,kmax", [(2, (2, 2), 2, 2), (3, (1, 1, 1), 1, 2)])
def test_shuffle_identity(rng, d, shape, n, kmax):
    X = random_grid(rng, shape, n)
    faces = dante.face_arrays(X, d)
    cfgs = [c for k in range(1, kmax + 1) for c in configs(d, k, n)]
    for D, E in itertools.islice(itertools.product(cfgs, repeat=2), 0, None, 7):
        prod = shuffle(D, E)
        assert sum(prod.values()) == np.prod([comb(p + q, p) for p, q in zip(D.lengths, E.lengths)])
        rhs = sum(m * coordinate(X, F, faces) for F, m in prod.items())
        assert coordinate(X, D, faces) * coordinate(X, E, faces) == rhs


@pytest.mark.parametrize("d,sx,sy,n,k", [(2, (2, 1), (1, 2), 2, 3), (3, (1, 1, 1), (1, 1, 1), 1, 2)])
def test_diagonal_chen(rng, d, sx, sy, n, k):
    X = random_grid(rng, sx, n)
    Y = random_grid(rng, sy, n)
    Z = dante.diagonal_concatenation(X, Y)
    fx, fy, fz = dante.face_arrays(X, d), dante.face_arrays(Y, d), dante.face_arrays(Z, d)
    for j in range(1, k + 1):
        for D in configs(d, j, n):
            rhs = sum(coordinate(X, L, fx) * coordinate(Y, R, fy) for L, R in coproduct(D))
            assert coordinate(Z, D, fz) == rhs, D


def test_coproduct_counit():
    for D in configs(2, 3):
        cuts = coproduct(D)
        assert (dante.Config.empty(2), D) in cuts and (D, dante.Config.empty(2)) in cuts
        assert len(cuts) == len(set(cuts))


def test_coassociativity():
    from collections import Counter
    for D in configs(2, 3, 2):
        left, right = Counter(), Counter()
        for A, BC in coproduct(D):
            for B, C in coproduct(BC):
                right[(A, B, C)] += 1
        for AB, C in coproduct(D):
            for A, B in coproduct(AB):
                left[(A, B, C)] += 1
        assert left == right
