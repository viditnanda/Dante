"""Ranks of the expansion of low-order arrangement integrals in the corner basis.

Supports Theorem A: (ii) first derivatives span on the square; (iii) the
order bound ceil(d/2), its sharpness for two channels, and the scalar data in
dimension three.  Ranks are computed modulo the prime 2^61 - 1.  The matrices
have integer entries, so a full rank modulo p is a full rank over Q; a
deficient rank modulo p is a lower bound, and the matching upper bound is the
sharpness theorem.

Usage:  python paper/verify_scalar_rank.py [--quick]
"""
import sys
import time

from _common import check, finish, section

from dante.virgil.expansion import expansion_rank

FULL = [
    # (d, k, r, n) : order-r integrals span A_{d,k}(n)
    (2, 1, 1, 1), (2, 2, 1, 1), (2, 3, 1, 1), (2, 4, 1, 1),
    (2, 1, 1, 2), (2, 2, 1, 2), (2, 3, 1, 2),
    (3, 1, 1, 1), (3, 2, 1, 1), (3, 3, 1, 1),
    (3, 2, 2, 2),
    (4, 2, 2, 1), (4, 2, 2, 2),
]
DEFICIENT = [
    # (d, k, r, n, rank mod p) : order r < d/2 fails in degree two
    (3, 2, 1, 2, 219),
    (4, 2, 1, 1, 292),
    (4, 2, 1, 2, 1161),
]
QUICK_SKIP = {(2, 4, 1, 1), (3, 3, 1, 1), (2, 3, 1, 2), (4, 2, 2, 2), (4, 2, 1, 2)}


def main():
    quick = "--quick" in sys.argv
    t0 = time.time()
    section("Spanning: order-r arrangement integrals versus dim A_{d,k}(n)")
    for case in FULL:
        if quick and case in QUICK_SKIP:
            continue
        d, k, r, n = case
        rank, dim = expansion_rank(d, k, r, n)
        check(f"d={d} k={k} r={r} n={n}", rank == dim, f"rank {rank} = dim {dim}")
    section("Sharpness: rank deficits when 2r < d")
    for d, k, r, n, expect in DEFICIENT:
        if quick and (d, k, r, n) in QUICK_SKIP:
            continue
        rank, dim = expansion_rank(d, k, r, n)
        check(f"d={d} k={k} r={r} n={n}", rank == expect and rank < dim, f"rank {rank} < dim {dim}")
    finish(t0)


if __name__ == "__main__":
    main()
