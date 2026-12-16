import itertools
import string
from fractions import Fraction

import numpy as np
import pytest

import dante
from dante import Config
from dante.virgil import coordinate
from dante.virgil import patterns as P


def weights(rng, m, N1, N2=None, exact=False):
    N2 = N1 if N2 is None else N2
    W = [rng.integers(-3, 4, (N1, N2)) for _ in range(m)]
    if exact:
        W = [dante.as_exact(w) for w in W]
    return W


def test_dichotomy_classes():
    assert len(P.EASY4) == 8 and len(P.HARD4) == 16
    assert set(P.EASY4) == {P.parse(s) for s in ["1234", "4321", "1243", "2134", "3421", "4312", "2143", "3412"]}
    assert P.is_hard("1324") and P.is_hard("2413")
    # the classes are closed under the symmetries of the square
    for pi in P.EASY4:
        for g in (P.reverse, P.complement, P.inverse):
            assert not P.is_hard(g(pi))


def test_symmetry_identities(rng):
    for pi in itertools.permutations(range(1, 5)):
        W = weights(rng, 4, 6, 5)
        base = P.strict_sum(pi, W)
        assert P.strict_sum(P.reverse(pi), [np.flip(w, 0) for w in W[::-1]]) == base
        assert P.strict_sum(P.complement(pi), [np.flip(w, 1) for w in W]) == base
        inv = P.inverse(pi)
        assert P.strict_sum(inv, [W[inv[j] - 1].T for j in range(4)]) == base


@pytest.mark.parametrize("pi", list(itertools.permutations(range(1, 5))))
def test_fast_sums(rng, pi):
    W = weights(rng, 4, 7, 6)
    assert P.fast_sum(pi, W) == P.strict_sum(pi, W)
    if P.is_hard(pi):
        assert P.fast_sum(pi, W, dyadic=True) == P.strict_sum(pi, W)


@pytest.mark.parametrize("pi", P.HARD4)
def test_reverse_reduction(rng, pi):
    A, B, C, D = (rng.integers(-3, 4, (3, 3)) for _ in range(4))
    W = P.from_four_cycle(pi, A, B, C, D)
    assert W[0].shape == (8, 8)
    assert P.strict_sum(pi, W) == P.four_cycle(A, B, C, D)


@pytest.mark.parametrize("pi", ["2413", "1324", "1234", "2143"])
def test_strict_from_exact(rng, pi):
    W = weights(rng, 4, 3, exact=True)
    assert P.exact_sum(pi, P.strict_from_exact_instance(pi, W)) == P.strict_sum(pi, W)


@pytest.mark.parametrize("pi", ["2413", "1342", "1243"])
def test_exact_from_strict(rng, pi):
    W = weights(rng, 4, 2, exact=True)
    assert P.exact_from_strict(pi, W) == P.exact_sum(pi, W)


@pytest.mark.parametrize("pi", ["2413", "1234", "312"])
def test_exact_sum_is_a_perfect_matching_coordinate(rng, pi):
    """The exact sum is the coordinate of the interpolant whose mixed increments are the weights."""
    pi = P.parse(pi)
    m = len(pi)
    W = weights(rng, m, 3)
    X = dante.from_density(np.stack(W, axis=-1))
    letters = string.ascii_lowercase[:m]
    vertical = "".join(letters[i] for i in sorted(range(m), key=lambda i: pi[i]))
    cfg = Config([letters, vertical], {letters[i]: i for i in range(m)})
    assert coordinate(X, cfg) == P.exact_sum(pi, [dante.as_exact(w) for w in W])


@pytest.mark.parametrize("pi", list(itertools.permutations(range(1, 5))))
def test_middle_levels_lemma(rng, pi):
    W = weights(rng, 4, 6, 5)
    assert P.middle_levels_sum(pi, W) == P.strict_sum(pi, W)
    pairs = {(sg, tg) for _, sg, tg in P.middle_levels(pi, W)}
    assert (len(pairs) == 4) == P.is_hard(pi)
    if not P.is_hard(pi):
        assert P.quadratic_sum(pi, W) == P.strict_sum(pi, W)
