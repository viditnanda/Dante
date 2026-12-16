"""Dimensions of the ownership complex on the square.

For d = 2 and labelled points, a cell of the arrangement is specified by an
ordered partition of the points with a free coordinate in each direction
(the other points sitting at 0 or 1).  Its level graph has the free levels as
vertices, a point with both coordinates free as an edge, and a point with one
free coordinate as a half-edge.  By the local lemma, closed single-ownership
decorations exist only when every component is a tree with one half-edge, a
unicycle without half-edges (two orientations), or a tree without half-edges
(one closed form, raising the homological degree by one).

The alternating sum of the resulting dimensions must equal the number of
labelled corner-face integrals; ``euler_check`` verifies this.
"""
from __future__ import annotations

import itertools
from collections import defaultdict
from math import comb

from ..config import ordered_subset_count

__all__ = ["ownership_dimensions", "labelled_basis_dimension", "euler_check"]


def _ordered_partitions(items):
    items = list(items)
    if not items:
        yield []
        return
    for r in range(1, len(items) + 1):
        for first in itertools.combinations(items, r):
            rest = [x for x in items if x not in first]
            for p in _ordered_partitions(rest):
                yield [set(first)] + p


def _cells_1d(k):
    """(number of free levels, map point -> level) for each cell of [0,1]^k in one direction."""
    for assign in itertools.product("ZOF", repeat=k):
        free = [a for a in range(k) if assign[a] == "F"]
        for part in _ordered_partitions(free):
            yield len(part), {a: i for i, blk in enumerate(part) for a in blk}


def ownership_dimensions(k: int) -> dict[int, int]:
    """dim O_j for j = 0..k (labelled, one channel per point)."""
    cells = list(_cells_1d(k))
    dims: dict[int, int] = defaultdict(int)
    for p, lx in cells:
        for q, ly in cells:
            if any(a not in lx and a not in ly for a in range(k)):
                continue
            verts = [("x", i) for i in range(p)] + [("y", j) for j in range(q)]
            parent = {v: v for v in verts}

            def find(v):
                while parent[v] != v:
                    parent[v] = parent[parent[v]]
                    v = parent[v]
                return v

            for a in range(k):
                if a in lx and a in ly:
                    parent[find(("x", lx[a]))] = find(("y", ly[a]))
            comp = defaultdict(lambda: [0, 0, 0])  # vertices, edges, half-edges
            for v in verts:
                comp[find(v)][0] += 1
            for a in range(k):
                if a in lx and a in ly:
                    comp[find(("x", lx[a]))][1] += 1
                elif a in lx:
                    comp[find(("x", lx[a]))][2] += 1
                else:
                    comp[find(("y", ly[a]))][2] += 1
            dim, j = 1, 0
            for v, e, h in comp.values():
                if e + h == v and h == 1:
                    pass
                elif e + h == v and h == 0:
                    dim *= 2
                elif e + h == v - 1 and h == 0:
                    j += 1
                else:
                    dim = 0
                    break
            if dim:
                assert p + q == k + j
                dims[j] += dim
    return dict(sorted(dims.items()))


def labelled_basis_dimension(d: int, k: int) -> int:
    return sum((-1) ** (k - j) * comb(k, j) * ordered_subset_count(j) ** d for j in range(k + 1))


def euler_check(k: int) -> tuple[dict[int, int], int, int]:
    dims = ownership_dimensions(k)
    chi = sum((-1) ** j * v for j, v in dims.items())
    return dims, chi, labelled_basis_dimension(2, k)
