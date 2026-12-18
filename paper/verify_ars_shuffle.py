"""The shuffle product in the convention of arXiv:2610.16724 (Remark 3.6 of *Iterated cubical integrals*, v4).

There, sigma_(w,tau) integrates prod_j d12 X_{w_j}(s_j, t_{tau(j)}) over ordered s and ordered t.
Their Def. 2.6 prints the permutation of each summand as  lambda o (tau1 |> tau2)^{-1} o pi^{-1}.
The shuffle identity holds with  lambda o (tau1 |> tau2) o pi^{-1}  and word (pi . w)(i) = w(pi^{-1}(i)).

* The bump example: sigma(1,1) * sigma(234,231) = 1, the printed right hand side is 0,
  and the corrected one is 1.
* On random grid data the corrected product satisfies the shuffle identity, and the
  printed one fails, under either reading of the action of pi on words.

Usage:  python paper/verify_ars_shuffle.py
"""
import itertools
import random
import time
from fractions import Fraction as Fr

import numpy as np
from _common import check, finish, section

import dante
from dante import Config


def comp(a, b):
    return tuple(a[b[i] - 1] for i in range(len(b)))


def inv(a):
    r = [0] * len(a)
    for i, x in enumerate(a):
        r[x - 1] = i + 1
    return tuple(r)


def shuffles(m, n):
    return [p for p in itertools.permutations(range(1, m + n + 1))
            if list(p[:m]) == sorted(p[:m]) and list(p[m:]) == sorted(p[m:])]


def tri(t1, t2):
    return tuple(t1) + tuple(x + len(t1) for x in t2)


def sigma(X, w, t):
    """ARS coordinate (w, tau) as a Virgil perfect-matching configuration."""
    L = "abcdefgh"[:len(w)]
    vertical = "".join(L[j] for j in sorted(range(len(w)), key=lambda j: t[j]))
    return dante.virgil.coordinate(X, Config([L, vertical], {L[j]: w[j] - 1 for j in range(len(w))}))


def product(X, a, ta, b, tb, printed, inverse_action=True):
    m, n = len(a), len(b)
    total = 0
    for p in shuffles(m, n):
        q = inv(p) if inverse_action else p
        word = tuple((a + b)[q[i] - 1] for i in range(m + n))
        for lam in shuffles(m, n):
            middle = inv(tri(ta, tb)) if printed else tri(ta, tb)
            total += sigma(X, word, comp(comp(lam, middle), inv(p)))
    return total


def vertex_values(W):
    """Vertex values with zero lower edges and mixed increments W[i, j, c]."""
    N1, N2, d = W.shape
    X = np.zeros((N1 + 1, N2 + 1, d), dtype=object)
    for i in range(N1):
        for j in range(N2):
            X[i + 1, j + 1] = X[i + 1, j] + X[i, j + 1] - X[i, j] + W[i, j]
    return X


def main():
    t0 = time.time()
    section("The bump example")
    tau = (1, 3, 4, 2)
    W = np.zeros((4, 4, 4), dtype=object)
    W[...] = Fr(0)
    for c in range(1, 5):
        W[c - 1, tau[c - 1] - 1, c - 1] = Fr(1)
    X = vertex_values(W)
    lhs = sigma(X, (1,), (1,)) * sigma(X, (2, 3, 4), (2, 3, 1))
    check("sigma(1234,1342) = 1", sigma(X, (1, 2, 3, 4), tau) == 1)
    check("sigma(1,1) * sigma(234,231) = 1", lhs == 1)
    check("printed right hand side = 0", product(X, (1,), (1,), (2, 3, 4), (2, 3, 1), True) == 0)
    check("corrected right hand side = 1", product(X, (1,), (1,), (2, 3, 4), (2, 3, 1), False) == 1)

    section("Random grid data, two channels")
    random.seed(3)
    X = np.array([[[Fr(random.randint(-3, 3)) for _ in range(2)] for _ in range(4)] for _ in range(4)], dtype=object)
    gen = lambda k: [(w, t) for w in itertools.product((1, 2), repeat=k) for t in itertools.permutations(range(1, k + 1))]
    pairs = [(a, b) for m, n in [(1, 1), (1, 2), (2, 2), (1, 3)] for a in gen(m)[::3] for b in gen(n)[::5]]
    for printed, inverse_action, expect in [(False, True, True), (True, True, False), (True, False, False), (False, False, False)]:
        holds = all(sigma(X, *a) * sigma(X, *b) == product(X, *a, *b, printed, inverse_action) for a, b in pairs)
        label = ("printed" if printed else "corrected") + " middle factor, word " + ("w o pi^-1" if inverse_action else "w o pi")
        check(f"{label}: identity {'holds' if expect else 'fails'} on {len(pairs)} products", holds == expect)
    finish(t0)


if __name__ == "__main__":
    main()
