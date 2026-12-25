"""The number of invariant distributions (Proposition 3.2 and Theorem 3.1(ii)).

I_{d,k} is the space of continuous functionals on smooth functions of k points
of the d-cube which are invariant under all diffeomorphisms isotopic to the
identity.  The paper bounds its dimension by sorting distributions by their
support, and shows that iterated integrals attain the bound.  This script uses
neither argument.  A functional in I_{d,k} is determined by its values on
polynomials, and it vanishes on

    v(x_1).grad_1 phi + ... + v(x_k).grad_k phi

for every polynomial phi and every polynomial vector field v tangent to the
faces of the cube.  We compute the dimension of the polynomials of degree at
most D modulo the span of these expressions with deg v + deg phi <= D + 1, and
compare it with formula (14).

The cube is taken to be [-1,1]^d, so that the parity of the degree in each
direction splits the problem into 2^d blocks; permuting the directions
identifies some of them.  Ranks are computed modulo the prime 2^61 - 1.  A rank
modulo p is a lower bound for the rank over Q.  The check covers the degrees D
listed below; it is not a proof for all D.

Usage:  python paper/verify_invariants.py [--quick]
"""
import sys
import time
from collections import Counter
from fractions import Fraction
from itertools import product
from math import comb, factorial

from _common import check, finish, section

P = (1 << 61) - 1

QUICK = [(1, 2, 6), (1, 2, 8), (1, 3, 9), (1, 3, 11), (2, 1, 3), (2, 2, 6), (2, 2, 8), (3, 2, 6), (2, 3, 9)]
SLOW = [(1, 4, 12), (3, 2, 8), (2, 3, 10), (3, 3, 9), (2, 4, 12)]


def bound(d, k):
    """k! times the coefficient of z^k in (14)."""
    def mul(a, b):
        return [sum(a[i] * b[m - i] for i in range(m + 1)) for m in range(k + 1)]

    def exp(a):
        total = term = [Fraction(int(m == 0)) for m in range(k + 1)]
        for j in range(1, k + 1):
            term = [c / j for c in mul(term, a)]
            total = [s + t for s, t in zip(total, term)]
        return total

    faces = [comb(d, q) * 2 ** (d - q) for q in range(d + 1)]
    series = exp([Fraction((2 ** d - faces[1]) * int(m == 1)) for m in range(k + 1)])
    for _ in range(faces[1]):
        series = mul(series, [Fraction(1)] * (k + 1))
    for q in range(2, d + 1):
        series = mul(series, exp([Fraction(faces[q] * comb(b - 1, q), factorial(b)) if b > q else Fraction(0)
                                  for b in range(k + 1)]))
    value = series[k] * factorial(k)
    assert value.denominator == 1
    return int(value)


def exponents(length, degree):
    """All exponent vectors of the given length and total degree at most `degree`."""
    if length == 0:
        yield ()
        return
    for a in range(degree + 1):
        for rest in exponents(length - 1, degree - a):
            yield (a,) + rest


def block_rank(rows):
    """Rank modulo P of sparse rows {column: coefficient}; pivots are the largest columns."""
    pivots = {}
    for row in rows:
        while row:
            lead = max(row)
            pivot = pivots.get(lead)
            if pivot is None:
                inverse = pow(row[lead], P - 2, P)
                pivots[lead] = [(c, v * inverse % P) for c, v in row.items() if c != lead]
                break
            factor = P - row.pop(lead)
            for c, v in pivot:
                value = (row.get(c, 0) + factor * v) % P
                if value:
                    row[c] = value
                else:
                    row.pop(c, None)
    return len(pivots)


def quotient_dimension(d, k, D):
    """Polynomials of degree <= D in k points, modulo the expressions above."""
    def parity(f):
        return tuple(sum(f[c::d]) % 2 for c in range(d))

    monomials = sorted(exponents(d * k, D), key=lambda f: (sum(f), f))
    index = {f: i for i, f in enumerate(monomials)}
    size = Counter(map(parity, monomials))
    # v = x^e (x_c^2 - 1) d/dx_c, and phi = x^f
    fields = [(e, c) for e in exponents(d, D - 1) for c in range(d)]
    rows = {p: [] for p in product((0, 1), repeat=d) if p == tuple(sorted(p))}
    for f in monomials[1:]:
        for e, c in fields:
            if sum(e) + sum(f) + 1 > D:
                continue
            target = [(a + b) % 2 for a, b in zip(parity(f), e)]
            target[c] ^= 1
            if tuple(target) not in rows:
                continue
            row = {}
            for a in range(k):
                m = f[a * d + c]
                if m:
                    g = list(f)
                    for j in range(d):
                        g[a * d + j] += e[j]
                    g[a * d + c] -= 1
                    low = index[tuple(g)]
                    g[a * d + c] += 2
                    high = index[tuple(g)]
                    row[high] = row.get(high, 0) + m
                    row[low] = row.get(low, 0) - m
            row = {i: v % P for i, v in row.items() if v % P}
            if row:
                rows[tuple(target)].append(row)
    total = 0
    for p, block in rows.items():
        block.sort(key=max)
        total += comb(d, sum(p)) * (size[p] - block_rank(block))
    return total


def main():
    t0 = time.time()
    section("Invariant distributions: polynomials modulo infinitesimal diffeomorphisms")
    for d, k, D in QUICK + ([] if "--quick" in sys.argv else SLOW):
        dimension, expected = quotient_dimension(d, k, D), bound(d, k)
        check(f"d={d} k={k} D={D}", dimension == expected, f"dimension {dimension}, formula {expected}")
    finish(t0)


if __name__ == "__main__":
    main()
