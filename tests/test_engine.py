"""The compiled engine against Virgil and against the theory."""
from collections import Counter
from math import factorial

import numpy as np
import pytest

import dante
from dante import Config, configs
from dante import virgil
from dante.virgil import patterns as P

from conftest import random_grid


@pytest.mark.parametrize(
    "d,shape,n,kmax",
    [(1, (6,), 2, 4), (2, (3, 4), 2, 3), (2, (3, 3), 1, 4), (3, (2, 2, 3), 1, 3), (3, (2, 1, 2), 2, 2), (4, (1, 2, 1, 2), 1, 2)],
)
def test_engine_matches_virgil(rng, d, shape, n, kmax):
    X = random_grid(rng, shape, n)
    faces = dante.face_arrays(X, d)
    eng = dante.Engine(X)
    cfgs = [c for k in range(1, kmax + 1) for c in configs(d, k, n)]
    got = eng.coordinates(cfgs)
    want = np.array([float(virgil.coordinate(X, c, faces)) for c in cfgs])
    np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-9)


def test_engine_refinement_invariance(rng):
    X = random_grid(rng, (3, 2), 2).astype(float)
    Xr = dante.refine(X, (2, 3))
    cfgs = [c for k in range(1, 4) for c in configs(2, k, 2)]
    np.testing.assert_allclose(dante.coordinates(Xr, cfgs), dante.coordinates(X, cfgs), rtol=1e-9, atol=1e-9)


def test_engine_shuffle_and_chen(rng):
    X = random_grid(rng, (3, 3), 2).astype(float)
    Y = random_grid(rng, (2, 3), 2).astype(float)
    ex, ey, ez = dante.Engine(X), dante.Engine(Y), dante.Engine(dante.diagonal_concatenation(X, Y))
    cfgs = [c for k in range(1, 3) for c in configs(2, k, 2)]
    for D in cfgs[::3]:
        for E in cfgs[::5]:
            prod = virgil.shuffle(D, E)
            rhs = sum(m * ex.coordinate(F) for F, m in prod.items())
            assert ex.coordinate(D) * ex.coordinate(E) == pytest.approx(rhs, rel=1e-10, abs=1e-9)
    for D in configs(2, 3, 2):
        rhs = sum(ex.coordinate(L) * ey.coordinate(R) for L, R in virgil.coproduct(D))
        assert ez.coordinate(D) == pytest.approx(rhs, rel=1e-10, abs=1e-9)


def test_product_map_closed_form_on_a_large_grid(rng):
    N = 40
    u = np.concatenate([[0.0], rng.normal(size=N)])
    v = np.concatenate([[0.0], rng.normal(size=N)])
    X = (u[:, None] * v[None, :])[:, :, None]
    eng = dante.Engine(X)
    # Floating-point error is controlled by the variation scale (sum |du|)^k/k! (sum |dv|)^k/k!,
    # as in the stability estimate, not by the (possibly much smaller) value itself.
    scale = (np.abs(np.diff(u)).sum() * np.abs(np.diff(v)).sum()) ** 4 / factorial(4) ** 2
    for cfg in configs(2, 4, family="perfect"):
        want = (u[-1] * v[-1]) ** 4 / factorial(4) ** 2
        assert abs(eng.coordinate(cfg) - want) <= 1e-13 * scale


def test_perfect_matching_coordinates_are_pattern_sums(rng):
    W = [rng.integers(-3, 4, (12, 12)).astype(float) for _ in range(4)]
    X = dante.from_density(np.stack(W, axis=-1))
    eng = dante.Engine(X)
    for pi in P.ALL4:
        word = "".join("abcd"[i] for i in sorted(range(4), key=lambda i: pi[i]))
        cfg = Config(["abcd", word], {ch: i for i, ch in enumerate("abcd")})
        # strict pattern sums are the exact sums on the 4-fold separated instance
        inst = P.strict_from_exact_instance(pi, [w.astype(int) for w in W[:]])
        Xs = dante.from_density(np.stack([w.astype(float) for w in inst], axis=-1))
        assert dante.coordinate(Xs, cfg) == pytest.approx(float(P.fast_sum(pi, [w.astype(int) for w in W])), rel=1e-10)


def test_cost_exponents_realise_the_dichotomy():
    """Every coordinate of degree <= 3 is quadratic; in degree 4 exactly the 16 hard patterns are cubic."""
    for k in range(1, 4):
        assert all(dante.cost_exponent(c) <= 2 for c in configs(2, k))
    ex = Counter(3 if dante.cost_exponent(c) == 3 else 2 for c in configs(2, 4))
    assert ex == Counter({2: 123, 3: 16})
    hard = {c for c in configs(2, 4) if dante.cost_exponent(c) == 3}
    assert all(c.is_perfect() for c in hard)
    perms = {tuple(sorted(range(4), key=lambda a: c.orders[1].index(a)).index(i) + 1 for i in range(4)) for c in hard}
    assert len(perms) == 16 and all(P.is_hard(p) for p in perms)


def test_errors():
    X = np.zeros((3, 3, 2))
    eng = dante.Engine(X)
    with pytest.raises(ValueError):
        eng.coordinate(Config(["a"]))
    with pytest.raises(ValueError):
        eng.coordinate(Config(["a", "a"], {"a": 2}))
    assert eng.coordinate(Config.empty(2)) == 1.0
    assert eng.grid == (2, 2)


def _pattern(c):
    return tuple(sorted(range(4), key=lambda a: c.orders[1].index(a)).index(i) + 1 for i in range(4))


@pytest.mark.parametrize("shape", [(12, 5), (5, 12)])
def test_four_cycle_kernel_both_orientations(rng, shape):
    X = random_grid(rng, shape, 1)
    faces = dante.face_arrays(X, 2)
    eng = dante.Engine(X)
    hard = [c for c in configs(2, 4, family="perfect") if P.is_hard(_pattern(c))]
    assert len(hard) == 16
    for c in hard:
        assert "four-cycle kernel" in eng.explain(c)
        assert eng.coordinate(c) == pytest.approx(float(virgil.coordinate(X, c, faces)), rel=1e-10, abs=1e-9)
