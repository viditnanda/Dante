"""Section 2 and 4 numbers: basis dimensions, Hilbert series, directional indices, Witt counts.

Usage:  python paper/verify_counts.py
"""
import time
from fractions import Fraction
from math import comb, factorial

from _common import check, finish, section

from dante import configs, count


def mobius(n: int) -> int:
    res, p, m = 1, 2, n
    while p * p <= m:
        if m % p == 0:
            m //= p
            if m % p == 0:
                return 0
            res = -res
        p += 1
    return -res if m > 1 else res


def witt_counts(d: int, n: int, K: int) -> list[int]:
    """Number of polynomial generators of A_d(n) in degrees 1..K (Witt-type formula)."""
    a = [count(d, k) for k in range(K + 1)]
    L = [Fraction(0)] * (K + 1)  # coefficients of log h_d
    for k in range(1, K + 1):
        L[k] = a[k] - Fraction(1, k) * sum(j * L[j] * a[k - j] for j in range(1, k))
    out = []
    for l in range(1, K + 1):
        g = Fraction(1, l) * sum(mobius(l // b) * b * L[b] * n ** b for b in range(1, l + 1) if l % b == 0)
        assert g.denominator == 1
        out.append(int(g))
    return out


def main():
    t0 = time.time()
    section("Basis dimensions (Theorem 2.3)")
    d2 = [count(2, k) for k in range(7)]
    check("d=2 scalar dimensions 1,3,9,32,139,729,4515", d2 == [1, 3, 9, 32, 139, 729, 4515], str(d2))
    check("d=2 closed form n^k sum_c c! C(k+c+1, 2c+1)",
          all(count(2, k) == sum(factorial(c) * comb(k + c + 1, 2 * c + 1) for c in range(k + 1)) for k in range(12)))
    check("d=3 scalar dimensions 1,7,55,624", [count(3, k) for k in range(4)] == [1, 7, 55, 624])
    for d, kmax in [(1, 6), (2, 5), (3, 3), (4, 2)]:
        ok = all(sum(1 for _ in configs(d, k)) == count(d, k) for k in range(kmax + 1))
        check(f"enumeration agrees with formula, d={d}, k<={kmax}", ok)

    section("Hilbert series (eq. hilbert)")
    # sum_c c! (nz)^c / (1-nz)^(2c+2), coefficient of z^k at n=1
    def coeff(k):
        return sum(factorial(c) * comb(k - c + 2 * c + 1, 2 * c + 1) for c in range(k + 1))
    check("Hilbert series coefficients", all(coeff(k) == count(2, k) for k in range(12)))

    section("Directional index table (Section 2)")
    rows = {1: [4, 17, 88, 558], 3: [12, 153, 2376, 45198]}
    for n, expect in rows.items():
        got = [n ** k * sum((q + 2) ** p * (p + 2) ** q for p in range(k + 1) for q in [k - p]) for k in range(1, 5)]
        check(f"directional indices n={n}", got == expect, str(got))
    check("basis n=3 row 9,81,864,11259", [count(2, k, 3) for k in range(1, 5)] == [9, 81, 864, 11259])

    section("Witt-type generator counts (eq. witt)")
    for n, expect in [(1, [3, 3, 13, 61]), (2, [6, 15, 110, 1003])]:
        got = witt_counts(2, n, 4)
        check(f"d=2, n={n}", got == expect, str(got))
    pm = [factorial(j) for j in range(8)]
    check("perfect-matching subalgebra Hilbert series sum_j j! z^j",
          all(sum(1 for _ in configs(2, j, family="perfect")) == pm[j] for j in range(6)))
    finish(t0)


if __name__ == "__main__":
    main()
