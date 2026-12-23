"""The planar maps of the introduction of *Iterated cubical integrals*.

    X(s, t) = (s + t, t(1 - t)),    Y(s, t) = (s + t + s(1 - s)t(1 - t), t(1 - t)).

They agree on the boundary of the square, and the boundary, Jacobian, image
and multiplicative surface signatures do not distinguish them.  The
corner-face integral of degree three with a boundary point on each edge
through the corner and one interior point,

    int_{s1 < s2, t1 < t2} A(s1) B(t1) C(s2, t2),

is 0 for X and 1/36 for Y.  Here both maps are sampled on N x N grids; Dante
computes the coordinates of their multilinear interpolants exactly.
"""
import numpy as np

import dante
from dante import ArrangementIntegral, CornerConfig, configs


def sample(f, N):
    u = np.linspace(0.0, 1.0, N + 1)
    S, T = np.meshgrid(u, u, indexing="ij")
    return np.stack(f(S, T), axis=-1)


X = lambda s, t: (s + t, t * (1 - t))
Y = lambda s, t: (s + t + s * (1 - s) * t * (1 - t), t * (1 - t))

boundary_interior = CornerConfig(["ac", "bc"])   # A at s1, B at t1, C at (s2, t2); channel 0 throughout
jacobian = {ArrangementIntegral(["a", "b"], ties={"a": [None, "b"], "b": ["a", None]}, channels={"a": 0, "b": 1}): 1,
            ArrangementIntegral(["a", "b"], ties={"a": [None, "b"], "b": ["a", None]}, channels={"a": 1, "b": 0}): -1}

print("N      coordinate(X)   coordinate(Y)   1/36 - coordinate(Y)")
for N in (8, 32, 128, 512):
    vx = dante.coordinate(sample(X, N), boundary_interior)
    vy = dante.coordinate(sample(Y, N), boundary_interior)
    print(f"{N:<6d} {vx: .3e}      {vy:.10f}    {1 / 36 - vy: .2e}")

N = 64
GX, GY = sample(X, N), sample(Y, N)
perfect = [c for k in (1, 2, 3) for c in configs(2, k, n=2) if c.is_perfect()]
print(f"\nimage signature (perfect matchings, degree <= 3, {len(perfect)} coordinates):")
print("  largest |value| for X:", np.abs(dante.coordinates(GX, perfect)).max())
print("  largest |value| for Y:", np.abs(dante.coordinates(GY, perfect)).max())
print("integral of the Jacobian determinant:",
      dante.evaluate_combination(jacobian, GX), dante.evaluate_combination(jacobian, GY))
