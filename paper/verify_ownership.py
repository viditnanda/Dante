"""Dimensions of the ownership complex and its Euler characteristic (Theorem A(ii), Theorem 4.3).

The alternating sum of dim O_j must equal the number of labelled corner-face
integrals, and O_0 must be k! times the number of directional indices.

Usage:  python paper/verify_ownership.py
"""
import time
from math import factorial

from _common import check, finish, section

from dante.virgil.ownership import euler_check


def main():
    t0 = time.time()
    section("Ownership complex on the square, labelled points")
    for k in range(1, 5):
        dims, chi, basis = euler_check(k)
        check(f"k={k}: chi = labelled basis", chi == basis, f"dims {dims}, chi {chi}, basis {basis}")
        o0 = factorial(k) * sum((q + 2) ** p * (p + 2) ** q for p in range(k + 1) for q in [k - p])
        check(f"k={k}: O_0 = k! * directional indices", dims[0] == o0, f"{dims[0]}")
        check(f"k={k}: complex stops in degree k", max(dims) == k)
    finish(t0)


if __name__ == "__main__":
    main()
