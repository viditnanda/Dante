"""The length-four dichotomy for weighted pattern sums (Theorem E(ii), Theorem 10.5).

* Exactly eight patterns are easy ({pi(1), pi(2)} = {1,2} or {3,4}); they are
  evaluated by O(N^2) cumulative-sum formulas.
* Each of the sixteen hard patterns equals an ordered four-cycle contraction
  after cumulative sums (upper bound N^omega via dyadic matrix products), and
  an arbitrary four-cycle is realised by one hard pattern sum on a grid of
  side 2N+2 (lower bound via Baur--Strassen).
* These are Lemmas 10.1-10.3 and Theorem 10.5 of the paper; the exact-integration
  versions (Lemma 10.6, Corollary 10.7) are checked in verify_exact_middle.py.

Usage:  python paper/verify_patterns.py
"""
import itertools
import time

import numpy as np
from _common import check, finish, section

from dante.virgil import patterns as P


def main():
    rng = np.random.default_rng(2413)
    t0 = time.time()
    s = lambda pi: "".join(map(str, pi))

    section("Classification")
    check("8 easy, 16 hard", len(P.EASY4) == 8 and len(P.HARD4) == 16, "easy: " + " ".join(map(s, P.EASY4)))
    closed = all(P.is_hard(g(pi)) == P.is_hard(pi) for pi in itertools.permutations(range(1, 5))
                 for g in (P.reverse, P.complement, P.inverse))
    check("classes closed under the eight symmetries of the square", closed)

    section("Middle-levels lemma (all 24 patterns)")
    for pi in itertools.permutations(range(1, 5)):
        W = [rng.integers(-3, 4, (7, 6)) for _ in range(4)]
        pairs = {(sg, tg) for _, sg, tg in P.middle_levels(pi, W)}
        ok = P.middle_levels_sum(pi, W) == P.strict_sum(pi, W) and (len(pairs) == 4) == P.is_hard(pi)
        check(s(pi), ok, f"{len(pairs)} distinct (horizontal, vertical) pairs")

    section("Easy patterns: one quadrant sum after the middle-levels lemma")
    for pi in P.EASY4:
        ok = all(P.quadratic_sum(pi, W) == P.strict_sum(pi, W)
                 for W in ([rng.integers(-3, 4, (7, 6)) for _ in range(4)] for _ in range(3)))
        check(s(pi) + " (uniform)", ok)

    section("Easy patterns: explicit cumulative-sum formulas")
    for pi in P.EASY4:
        ok = all(P.fast_sum(pi, W) == P.strict_sum(pi, W)
                 for W in ([rng.integers(-3, 4, (7, 6)) for _ in range(4)] for _ in range(3)))
        check(s(pi), ok)

    section("Hard patterns: four-cycle form, dyadic algorithm, reverse reduction")
    for pi in P.HARD4:
        W = [rng.integers(-3, 4, (8, 7)) for _ in range(4)]
        ref = P.strict_sum(pi, W)
        ok_cubic = P.fast_sum(pi, W) == ref
        ok_dyadic = P.fast_sum(pi, W, dyadic=True) == ref
        A, B, C, D = (rng.integers(-3, 4, (4, 4)) for _ in range(4))
        ok_rev = P.strict_sum(pi, P.from_four_cycle(pi, A, B, C, D)) == P.four_cycle(A, B, C, D)
        check(s(pi), ok_cubic and ok_dyadic and ok_rev,
              f"cubic {ok_cubic}, dyadic {ok_dyadic}, reverse {ok_rev}")
    finish(t0)


if __name__ == "__main__":
    main()
