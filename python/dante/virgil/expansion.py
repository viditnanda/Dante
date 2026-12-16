"""Arrangement integrals and their expansion in the corner-face basis.

An *arrangement index* fixes, in each direction, a total order of the levels
owned by the points together with, for each non-owning point, a tie: to the
lower endpoint ('Z'), the upper endpoint ('O'), or to one of the owned
levels.  Each point owns a nonempty set T_a of directions, and every free
level is owned exactly once.  The fundamental theorem of calculus expands
the integral into corner-face integrals with nonnegative integer
coefficients; this module computes that expansion and the ranks of the
resulting matrices.

The ranks are computed modulo a large prime.  Since the matrices have
integer entries, full rank modulo p implies full rank over Q; a rank below
full modulo p is only a lower bound for the rank over Q.
"""
from __future__ import annotations

import itertools
from collections import Counter

from ..config import Config

__all__ = ["arrangement_indices", "expand", "expansion_rank", "PRIME"]

PRIME = 2 ** 61 - 1


def _subsets(d: int, rmax: int):
    return [frozenset(s) for r in range(1, rmax + 1) for s in itertools.combinations(range(d), r)]


def arrangement_indices(d: int, k: int, r: int):
    """Labelled arrangement indices with |T_a| <= r: yields (T, per-direction data).

    Per-direction data is (perm, ties): ``perm`` lists the owners of direction
    c in increasing order of their levels, and ``ties`` maps each non-owner to
    'Z', 'O' or the position of an owned level.
    """
    for T in itertools.product(_subsets(d, r), repeat=k):
        per_dir = []
        for c in range(d):
            owners = [a for a in range(k) if c in T[a]]
            non = [a for a in range(k) if c not in T[a]]
            opts = []
            for perm in itertools.permutations(owners):
                for pos in itertools.product(["Z", "O"] + list(range(len(perm))), repeat=len(non)):
                    opts.append((perm, dict(zip(non, pos))))
            per_dir.append(opts)
        for choice in itertools.product(*per_dir):
            yield T, choice


def expand(d: int, k: int, T, choice) -> Counter:
    """Expansion of one arrangement integral: labelled corner data -> coefficient.

    Each point a chooses S_a containing T_a; for every extra direction its
    coordinate becomes a new integration variable bounded above by its tie
    (the term vanishes for a tie to 0, and is unconstrained for a tie to 1).
    Refining the resulting partial orders into total orders gives labelled
    corner configurations, recorded as (S, orders).
    """
    res = Counter()
    opts = []
    for a in range(k):
        extra = [c for c in range(d) if c not in T[a]]
        lst = []
        for m in range(len(extra) + 1):
            for E in itertools.combinations(extra, m):
                if any(choice[c][1][a] == "Z" for c in E):
                    continue
                lst.append(frozenset(T[a]) | frozenset(E))
        opts.append(lst)
    for S in itertools.product(*opts):
        dir_orders = []
        for c in range(d):
            perm, ties = choice[c]
            new = [a for a in range(k) if c in S[a] and c not in T[a]]
            items = [("L", a) for a in perm] + [("U", a) for a in new]
            exts = []
            for o in itertools.permutations(items):
                if [x[1] for x in o if x[0] == "L"] != list(perm):
                    continue
                idx = {x: i for i, x in enumerate(o)}
                if all(ties[a] == "O" or idx[("U", a)] < idx[("L", perm[ties[a]])] for a in new):
                    exts.append(tuple(x[1] for x in o))
            dir_orders.append(exts)
        for ords in itertools.product(*dir_orders):
            res[(S, ords)] += 1
    return res


def _canon(d, S, ords, col) -> Config:
    return Config(list(ords), {a: col[a] for a in range(len(S))})


def _rank_mod_p(rows, p=PRIME) -> int:
    pivots: dict[int, dict[int, int]] = {}
    rank = 0
    for row in rows:
        v = {c: x % p for c, x in row.items() if x % p}
        while v:
            c = min(v)
            if c in pivots:
                f = v[c]
                for cc, x in pivots[c].items():
                    y = (v.get(cc, 0) - f * x) % p
                    if y:
                        v[cc] = y
                    else:
                        v.pop(cc, None)
            else:
                inv = pow(v[c], p - 2, p)
                pivots[c] = {cc: x * inv % p for cc, x in v.items()}
                rank += 1
                break
    return rank


def expansion_rank(d: int, k: int, r: int, n: int = 1) -> tuple[int, int]:
    """(rank of the expansion of all order-<=r arrangement integrals, dim A_{d,k}(n)).

    Rows are the coloured arrangement integrals; columns are the coloured
    unlabelled corner configurations.
    """
    from ..config import count

    colidx: dict[Config, int] = {}
    rows = []
    for T, choice in arrangement_indices(d, k, r):
        ex = expand(d, k, T, choice)
        for col in itertools.product(range(n), repeat=k):
            row: Counter = Counter()
            for (S, ords), v in ex.items():
                cfg = _canon(d, S, ords, col)
                j = colidx.setdefault(cfg, len(colidx))
                row[j] += v
            rows.append(row)
    return _rank_mod_p(rows), count(d, k, n)
