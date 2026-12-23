"""Arrangement integrals: the spanning family, and their corner-face expansion.

An arrangement integral places k points in the cube.  In each direction a
point either owns a free level or is tied to 0, to 1, or to another point's
level; each point is differentiated once in each direction it owns.
"""
from fractions import Fraction

import numpy as np

import dante
from dante import ArrangementIntegral, expand_combination

# The integral of the Jacobian minor X^0_s X^1_t - X^1_s X^0_t over the square:
# two points at the same place, one owning each direction.
def minor(i, j):
    return ArrangementIntegral(["a", "b"], ties={"a": [None, "b"], "b": ["a", None]}, channels={"a": i, "b": j})

J = {minor(0, 1): 1, minor(1, 0): -1}
print("Jacobian integral in the corner-face basis:")
for cfg, coeff in sorted(expand_combination(J).items(), key=lambda kv: str(kv[0])):
    print(f"  {coeff:+d}  {cfg}")

# Green's theorem holds exactly on multilinear interpolants.
rng = np.random.default_rng(0)
X = rng.integers(-5, 6, size=(4, 3, 2)).astype(object)
X = np.vectorize(Fraction)(X).astype(object)
loop = [(i, 0) for i in range(4)] + [(3, j) for j in (1, 2)] + [(i, 2) for i in (2, 1, 0)] + [(0, 1), (0, 0)]
green = sum((X[p][0] + X[q][0]) / 2 * (X[q][1] - X[p][1]) for p, q in zip(loop, loop[1:]))
print("\nexact Jacobian integral:", dante.evaluate_combination(J, X, exact=True), "  boundary integral:", green)

# The reflection x_1 -> 1 - x_1 acts by signed permutation of arrangement integrals.
A = ArrangementIntegral(["ab", "b"], ties={"a": [None, 1]}, channels={"a": 0, "b": 1})
sign, B = A.reflect(0)
print(f"\nreflecting {A} in direction 0 gives {sign:+d} x {B}")
print("check:", A.evaluate(np.flip(X, axis=0), exact=True), "=", sign * B.evaluate(X, exact=True))
