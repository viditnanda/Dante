"""Proposition 3.5: a grid with sum_l l*g_l intervals per direction realises the character variety.

The truncated cubical signature of a multilinear interpolant is a polynomial
map of its increments (the mixed differences on the corner faces).  Its image
is Zariski dense in the character variety Ch_k, of dimension D = sum_{l<=k} g_l,
exactly when its Jacobian has rank D at some point.  For several (d, n, k) this
script computes, exactly over Q at a random rational point, the rank of the
Jacobian of all corner-face coordinates of degree <= k on grids with m
intervals in each direction, finds the least m at which the rank reaches D,
and checks that it does not exceed the bound sum_l l*g_l of Proposition 3.5.
The rank never exceeds D, which is a further check of Theorem 3.4.

Run: python verify_effective.py [--quick]
"""
from __future__ import annotations

import itertools
import random
import sys
import time
from fractions import Fraction
from math import prod

from _common import check, finish, section
from verify_counts import witt_counts

from dante.config import configs
from dante.virgil.oracle import _run_weight


def random_faces(d: int, n: int, m: int, rng: random.Random):
    faces = {}
    for r in range(1, d + 1):
        for S in itertools.combinations(range(d), r):
            for cell in itertools.product(range(m), repeat=len(S)):
                for ch in range(n):
                    faces[(S, cell, ch)] = Fraction(rng.randint(1, 97), rng.randint(1, 13))
    return faces


def gradient(cfg, faces, m: int) -> dict:
    """Gradient of the exact grid formula with respect to the increments."""
    pts = [(S, tuple(p[c] for c in S), ch) for (p, ch), S in zip(cfg.points, cfg.active_sets)]
    lists = [list(itertools.combinations_with_replacement(range(m), L)) for L in cfg.lengths]
    grad: dict = {}
    for idx in itertools.product(*lists):
        w = prod(_run_weight(seq) for seq in idx)
        keys = [(S, tuple(idx[c][j] for c, j in zip(S, pos)), ch) for S, pos, ch in pts]
        vals = [faces[k] for k in keys]
        for j, key in enumerate(keys):
            others = prod(vals[:j] + vals[j + 1:]) if len(vals) > 1 else Fraction(1)
            grad[key] = grad.get(key, 0) + others / w
    return grad


def rank(rows: list[dict]) -> int:
    pivots: dict = {}
    r = 0
    for row in rows:
        v = {c: x for c, x in row.items() if x}
        while v:
            c = min(v)
            if c in pivots:
                f = v[c]
                for cc, x in pivots[c].items():
                    y = v.get(cc, 0) - f * x
                    if y:
                        v[cc] = y
                    else:
                        v.pop(cc, None)
            else:
                inv = 1 / v[c]
                pivots[c] = {cc: x * inv for cc, x in v.items()}
                r += 1
                break
    return r


def main():
    t0 = time.time()
    quick = "--quick" in sys.argv
    cases = [(1, 1, 3), (1, 2, 2), (2, 1, 2), (2, 2, 2), (2, 1, 3), (3, 1, 2)]
    if quick:
        cases = cases[:4]
    section("Least grid realising the character variety (Proposition 3.5)")
    rng = random.Random(20261223)
    for d, n, k in cases:
        g = witt_counts(d, n, k)
        D = sum(g)
        bound = sum(l * gl for l, gl in enumerate(g, start=1))
        cfgs = [c for e in range(1, k + 1) for c in configs(d, e, n=n)]
        found = None
        for m in range(1, bound + 1):
            faces = random_faces(d, n, m, rng)
            r = rank([gradient(c, faces, m) for c in cfgs])
            if r > D:
                check(f"d={d} n={n} k={k}: rank never exceeds D={D}", False, f"rank {r} at m={m}")
                break
            if r == D:
                found = m
                break
        check(f"d={d} n={n} k={k}: D={D}, bound sum l*g_l={bound}, rank D first reached at m={found}",
              found is not None and found <= bound)
    finish(t0)


if __name__ == "__main__":
    main()
