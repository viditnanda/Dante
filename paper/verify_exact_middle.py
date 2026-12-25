"""Exact middle levels (Lemma 10.6 and Corollary 10.7 of *Iterated cubical integrals*).

Each core level is a pair (grid index, position in [0,1)), ordered lexicographically.
Summing out the four outer levels applies, in each summed direction,
    below a kept level (z, th):  sum_{s<z} W(s) + th * W(z)
    above a kept level (z, th):  sum_{s>z} W(s) + (1 - th) * W(z).

* For every permutation of length four, each core position occurs in exactly one
  array, affinely, and the exact (1/b!-weighted) pattern sum equals the ordered
  middle-level sum of the position-averaged arrays (half-weighted cumulative sums)
  plus the tied terms T (x = y or u = v); compared with Virgil's exact sum.
* Corollary 10.7, lower bound: for each hard pattern, half-weighted cumulative sums
  are inverted by triangular recursions, so an arbitrary weighted four-cycle equals
  one exact pattern sum on a grid of side 2N minus the tied terms T.

Usage:  python paper/verify_exact_middle.py
"""
import itertools
import random
import time
from fractions import Fraction as Fr

import numpy as np
from _common import check, finish, section

from dante.virgil.patterns import exact_sum, is_hard

HALF = Fr(1, 2)


def layout(pi):
    """Kept levels and summed directions of each point (Lemma 10.1)."""
    rank_of = {pi[i]: i for i in range(4)}
    sig = ["x", "x", "y", "y"]
    tau = ["u" if pi[i] <= 2 else "v" for i in range(4)]
    hsum = ["lo", None, None, "hi"]
    vsum = [None] * 4
    vsum[rank_of[1]], vsum[rank_of[4]] = "lo", "hi"
    return sig, tau, hsum, vsum


def parts(kind, z, N):
    """(index range, polynomial in the kept position) pieces of one summation operator."""
    if kind == "lo":
        return [(range(z), {0: 1}), ([z], {1: 1})]
    if kind == "hi":
        return [(range(z + 1, N), {0: 1}), ([z], {0: 1, 1: -1})]
    return [([z], {0: 1})]


def poly_arrays(W, pi):
    """F_i^theta as dicts {(a, b): coefficient} of (horizontal position)^a (vertical position)^b."""
    N = len(W[0])
    sig, tau, hsum, vsum = layout(pi)
    F = []
    for i in range(4):
        Fi = {}
        for js in range(N):
            for jt in range(N):
                P = {}
                for hr, hp in parts(hsum[i], js, N):
                    for vr, vp in parts(vsum[i], jt, N):
                        w = sum(W[i][s][t] for s in hr for t in vr)
                        for a, ca in hp.items():
                            for b, cb in vp.items():
                                P[(a, b)] = P.get((a, b), 0) + w * ca * cb
                Fi[(js, jt)] = P
        F.append(Fi)
    return F


def averaged(P):
    return sum(c * HALF ** (a + b) for (a, b), c in P.items())


def tri(a, b, tied):
    """Integral of p^a q^b over 0<p<q<1 (tied) or over the unit square."""
    return Fr(1, (a + 1) * (a + b + 2)) if tied else Fr(1, (a + 1) * (b + 1))


def split(pi, W):
    """(ordered middle-level sum of averaged arrays, tied terms T) for the exact sum."""
    N = len(W[0])
    sig, tau, hsum, vsum = layout(pi)
    F = poly_arrays(W, pi)
    strict = tied = Fr(0)
    for jx, jy in itertools.combinations_with_replacement(range(N), 2):
        for ju, jv in itertools.combinations_with_replacement(range(N), 2):
            J = {"x": jx, "y": jy, "u": ju, "v": jv}
            if jx < jy and ju < jv:
                term = Fr(1)
                for i in range(4):
                    term *= averaged(F[i][(J[sig[i]], J[tau[i]])])
                strict += term
                continue
            poly = {(0, 0, 0, 0): Fr(1)}
            for i in range(4):
                new = {}
                for e, c in poly.items():
                    for (a, b), cc in F[i][(J[sig[i]], J[tau[i]])].items():
                        if cc == 0:
                            continue
                        e2 = list(e)
                        e2["xyuv".index(sig[i])] += a
                        e2["xyuv".index(tau[i])] += b
                        new[tuple(e2)] = new.get(tuple(e2), 0) + c * cc
                poly = new
            for (ex, ey, eu, ev), c in poly.items():
                tied += c * tri(ex, ey, jx == jy) * tri(eu, ev, ju == jv)
    return strict, tied


def one_position_each(pi):
    sig, tau, hsum, vsum = layout(pi)
    carried = [sig[i] for i in range(4) if hsum[i]] + [tau[i] for i in range(4) if vsum[i]]
    return sorted(carried) == ["u", "v", "x", "y"]


def invert_half(F, kind, axis):
    """Solve for W with (half-weighted cumulative sum of W along axis) = F."""
    F = np.array(F, dtype=object)
    if axis == 1:
        return invert_half(F.T, kind, 0).T
    N = F.shape[0]
    W = np.zeros_like(F)
    order = range(N) if kind == "lo" else range(N - 1, -1, -1)
    acc = np.array([Fr(0)] * F.shape[1], dtype=object)
    for z in order:
        W[z] = 2 * (F[z] - acc)
        acc = acc + W[z]
    return W


def averaged_arrays(W, pi):
    F = poly_arrays(W, pi)
    N = len(W[0])
    return [[[averaged(F[i][(s, t)]) for t in range(N)] for s in range(N)] for i in range(4)]


def main():
    random.seed(9)
    t0 = time.time()

    section("Lemma 10.6: exact sum = ordered sum of averaged arrays + tied terms")
    for pi in itertools.permutations((1, 2, 3, 4)):
        ok = one_position_each(pi)
        for N in (1, 2, 3, 4):
            W = [[[Fr(random.randint(-3, 3)) for _ in range(N)] for _ in range(N)] for _ in range(4)]
            strict, tied = split(pi, W)
            ok &= strict + tied == exact_sum(pi, [np.array(w, dtype=object) for w in W])
        check(f"{''.join(map(str, pi))}: one position per array; identity for N = 1..4", ok)

    section("Corollary 10.7: an arbitrary four-cycle is one exact pattern sum minus T")
    N = 2
    for pi in itertools.permutations((1, 2, 3, 4)):
        if not is_hard(pi):
            continue
        sig, tau, hsum, vsum = layout(pi)
        M = {(a, b): [[Fr(random.randint(-3, 3)) for _ in range(N)] for _ in range(N)] for a in "xy" for b in "uv"}
        cyc = sum(M["x", "u"][x][u] * M["x", "v"][x][v] * M["y", "u"][y][u] * M["y", "v"][y][v]
                  for x in range(N) for y in range(N) for u in range(N) for v in range(N))
        block = {"x": 0, "y": N, "u": 0, "v": N}
        W = []
        for i in range(4):
            target = np.array([[Fr(0)] * (2 * N) for _ in range(2 * N)], dtype=object)
            m = M[sig[i], tau[i]]
            for a in range(N):
                for b in range(N):
                    target[block[sig[i]] + a, block[tau[i]] + b] = m[a][b]
            Wi = target
            if vsum[i]:
                Wi = invert_half(Wi, vsum[i], 1)
            if hsum[i]:
                Wi = invert_half(Wi, hsum[i], 0)
            W.append(Wi.tolist())
        targets_ok = True
        Fbar = averaged_arrays(W, pi)
        for i in range(4):
            for a in range(2 * N):
                for b in range(2 * N):
                    want = M[sig[i], tau[i]][a - block[sig[i]]][b - block[tau[i]]] \
                        if 0 <= a - block[sig[i]] < N and 0 <= b - block[tau[i]] < N else 0
                    targets_ok &= Fbar[i][a][b] == want
        strict, tied = split(pi, W)
        exact = exact_sum(pi, [np.array(w, dtype=object) for w in W])
        check(f"{''.join(map(str, pi))}: averaged arrays as prescribed; Cyc(M) = exact - T",
              targets_ok and exact - tied == cyc and strict == cyc)
    finish(t0)


if __name__ == "__main__":
    main()
