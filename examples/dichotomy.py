"""The length-four dichotomy: 2143 is quadratic, 2413 is a weighted four-cycle.

Eight of the twenty-four fully matched coordinates of degree four reduce to
cumulative sums (O(N^2) on an N x N grid); the other sixteen encode a weighted
four-cycle and have the arithmetic complexity exponent of matrix
multiplication.  Dante evaluates the hard ones with a streaming O(N^3)
four-cycle kernel.  At small N the constant factors are comparable (the
easy patterns carry polynomial tie factors); the exponents separate as N grows.
"""
import time

import numpy as np

import dante
from dante import CornerConfig
from dante.virgil.patterns import is_hard


def perfect(pi):
    letters = "abcd"
    vertical = "".join(letters[i] for i in sorted(range(4), key=lambda i: pi[i]))
    return CornerConfig(["abcd", vertical], {"a": 0, "b": 1, "c": 2, "d": 3})


hard = [p for p in __import__("itertools").permutations((1, 2, 3, 4)) if is_hard(p)]
print(f"{len(hard)} hard patterns:", " ".join("".join(map(str, p)) for p in hard))

rng = np.random.default_rng(0)
print("\nN      2143 (easy)   2413 (hard)")
for N in (256, 512, 1024, 2048):
    X = rng.normal(size=(N + 1, N + 1, 4))
    row = []
    for pi in ((2, 1, 4, 3), (2, 4, 1, 3)):
        cfg = perfect(pi)
        dante.coordinate(X[:9, :9], cfg)          # plan once
        t = time.perf_counter(); dante.coordinate(X, cfg); row.append(time.perf_counter() - t)
    print(f"{N:<6d} {row[0]:9.4f} s   {row[1]:9.4f} s")
print("\ncost exponents:", dante.cost_exponent(perfect((2, 1, 4, 3)), [1024, 1024]),
      dante.cost_exponent(perfect((2, 4, 1, 3)), [1024, 1024]))
