"""Exact grid integration (Section 9, Theorem E(i)): formula, identities, refinement.

* The exact grid formula agrees with an independent evaluation that uses only
  strict sums on refined grids.
* Refinement by the interpolant's own values leaves every coordinate fixed.
* Shuffle identities and the diagonal Chen identity hold exactly on
  multilinear interpolants, in dimensions two and three.
* Perfect-matching coordinates are the exact pattern sums, and strict and
  exact pattern sums are related by refinement (a supplementary check; the
  paper's exact reductions are Lemma 10.6 and Corollary 10.7, in
  verify_exact_middle.py).

Usage:  python paper/verify_grid.py
"""
import itertools
import time

import numpy as np
from _common import check, finish, section

import dante
from dante import configs
from dante.virgil import coordinate, coordinate_by_refinement, coproduct, shuffle
from dante.virgil import patterns as P


def main():
    rng = np.random.default_rng(1009)
    t0 = time.time()

    section("Exact grid formula against the refinement oracle")
    for d, shape, n, kmax in [(2, (2, 2), 2, 2), (2, (2, 3), 1, 3), (3, (1, 2, 1), 2, 2)]:
        X = rng.integers(-3, 4, tuple(s + 1 for s in shape) + (n,))
        bad = [c for k in range(1, kmax + 1) for c in configs(d, k, n)
               if coordinate(X, c) != coordinate_by_refinement(X, c)]
        check(f"d={d} grid {shape} n={n} degree<={kmax}", not bad)

    section("Refinement invariance")
    for d, shape, n, kmax, f in [(2, (2, 2), 2, 3, 2), (2, (1, 2), 1, 4, (3, 2)), (3, (1, 1, 2), 1, 3, 2)]:
        X = rng.integers(-3, 4, tuple(s + 1 for s in shape) + (n,))
        Xr = dante.refine(X, f)
        fx, fr = dante.face_arrays(X, d), dante.face_arrays(Xr, d)
        bad = [c for k in range(1, kmax + 1) for c in configs(d, k, n) if coordinate(X, c, fx) != coordinate(Xr, c, fr)]
        check(f"d={d} grid {shape} refined by {f}, degree<={kmax}", not bad)

    section("Shuffle and diagonal Chen identities on interpolants")
    for d, shape, n, kmax in [(2, (2, 2), 2, 2), (3, (1, 1, 1), 1, 2)]:
        X = rng.integers(-3, 4, tuple(s + 1 for s in shape) + (n,))
        fx = dante.face_arrays(X, d)
        cfgs = [c for k in range(1, kmax + 1) for c in configs(d, k, n)]
        ok = all(coordinate(X, D, fx) * coordinate(X, E, fx) ==
                 sum(m * coordinate(X, F, fx) for F, m in shuffle(D, E).items())
                 for D, E in itertools.product(cfgs, repeat=2))
        check(f"shuffle, d={d}, all pairs of degree<={kmax}", ok)
    for d, sx, sy, n, kmax in [(2, (2, 1), (1, 2), 2, 3), (3, (1, 1, 1), (1, 1, 1), 1, 3)]:
        X = rng.integers(-3, 4, tuple(s + 1 for s in sx) + (n,))
        Y = rng.integers(-3, 4, tuple(s + 1 for s in sy) + (n,))
        Z = dante.diagonal_concatenation(X, Y)
        fx, fy, fz = (dante.face_arrays(A, d) for A in (X, Y, Z))
        ok = all(coordinate(Z, D, fz) == sum(coordinate(X, L, fx) * coordinate(Y, R, fy) for L, R in coproduct(D))
                 for k in range(1, kmax + 1) for D in configs(d, k, n))
        check(f"diagonal Chen, d={d}, degree<={kmax}", ok)

    section("Pattern sums: strict and exact sums related by refinement")
    for pi in itertools.permutations(range(1, 5)):
        W = [dante.as_exact(rng.integers(-3, 4, (3, 3))) for _ in range(4)]
        ok1 = P.exact_sum(pi, P.strict_from_exact_instance(pi, W)) == P.strict_sum(pi, W)
        W2 = [dante.as_exact(rng.integers(-3, 4, (2, 2))) for _ in range(4)]
        ok2 = P.exact_from_strict(pi, W2) == P.exact_sum(pi, W2)
        check(f"{''.join(map(str, pi))}: strict via exact, exact via strict", ok1 and ok2)
    finish(t0)


if __name__ == "__main__":
    main()
