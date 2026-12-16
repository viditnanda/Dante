"""Grid data: vertex values, corner fields, refinement and concatenation.

Grid data are an array of vertex values of shape (N_1+1, ..., N_d+1, n).
They determine a unique continuous multilinear interpolant on [0,1]^d, and
index 0 along each axis is the distinguished corner.  Grid spacing plays no
role: every coordinate depends only on the order of the grid levels.

All functions accept integer, ``Fraction`` (object) and floating arrays;
exact input stays exact.
"""
from __future__ import annotations

import itertools
from fractions import Fraction
from typing import Dict, Tuple

import numpy as np

__all__ = [
    "as_exact",
    "face_arrays",
    "nonempty_subsets",
    "diagonal_concatenation",
    "refine",
    "from_density",
    "grid_shape",
]

Faces = Dict[Tuple[int, ...], np.ndarray]


def as_exact(X) -> np.ndarray:
    """Copy of X as an object array of Fractions."""
    A = np.asarray(X)
    out = np.empty(A.shape, dtype=object)
    for idx in np.ndindex(A.shape):
        v = A[idx]
        out[idx] = v if isinstance(v, Fraction) else Fraction(v)
    return out


def grid_shape(X: np.ndarray, d: int) -> tuple[int, ...]:
    """Numbers of intervals (N_1, ..., N_d)."""
    if X.ndim != d + 1:
        raise ValueError(f"expected an array with {d} grid axes and one channel axis, got shape {X.shape}")
    return tuple(s - 1 for s in X.shape[:d])


def nonempty_subsets(d: int):
    for r in range(1, d + 1):
        yield from itertools.combinations(range(d), r)


def face_arrays(X: np.ndarray, d: int | None = None) -> Faces:
    """Corner fields of the multilinear interpolant, as cell arrays.

    For each nonempty S (a sorted tuple of directions) the array has shape
    (N_c for c in S) + (n,), and its entry at a box Q of the face I^S is the
    mixed |S|-fold difference of the vertex values over Q.  This equals
    D_S X|_Q * |Q|, the integral of the corner field over Q.
    """
    X = np.asarray(X)
    if d is None:
        d = X.ndim - 1
    grid_shape(X, d)
    faces: Faces = {}
    for S in nonempty_subsets(d):
        idx = tuple(slice(None) if c in S else 0 for c in range(d)) + (slice(None),)
        F = X[idx]
        for ax in range(len(S)):
            F = np.diff(F, axis=ax)
        faces[S] = F
    return faces


def from_density(W: np.ndarray) -> np.ndarray:
    """Vertex values whose full mixed derivative has cell integrals W.

    W has shape (N_1, ..., N_d, n).  All lower face fields of the result
    vanish, so every coordinate with a point that is not active in all
    directions is zero: this is the perfect-matching (image signature) regime.
    """
    W = np.asarray(W)
    d = W.ndim - 1
    X = W
    for ax in range(d):
        pad = [(0, 0)] * W.ndim
        pad[ax] = (1, 0)
        X = np.cumsum(np.pad(X, pad), axis=ax)
    return X


def diagonal_concatenation(X: np.ndarray, Y: np.ndarray, d: int | None = None) -> np.ndarray:
    """Vertex values of X <> Y on the concatenated grid.

    The interpolant of the result is (X <> Y)(x) = X(lambda(x)) + Y(mu(x)),
    up to translation, with lambda and mu the two halves of the diagonal ramp.
    """
    X = np.asarray(X)
    Y = np.asarray(Y)
    if d is None:
        d = X.ndim - 1
    NX, NY = grid_shape(X, d), grid_shape(Y, d)
    n = X.shape[-1]
    shape = tuple(a + b + 1 for a, b in zip(NX, NY)) + (n,)
    Z = np.empty(shape, dtype=np.result_type(X, Y))
    y0 = Y[(0,) * d]
    for idx in np.ndindex(shape[:d]):
        ix = tuple(min(i, a) for i, a in zip(idx, NX))
        iy = tuple(max(i - a, 0) for i, a in zip(idx, NX))
        Z[idx] = X[ix] + Y[iy] - y0
    return Z


def refine(X: np.ndarray, factor: int | tuple[int, ...], d: int | None = None) -> np.ndarray:
    """Subdivide every grid interval into ``factor`` equal pieces.

    The new vertex values are those of the same multilinear interpolant, so
    the interpolant -- and hence every coordinate -- is unchanged.  Exact
    input yields exact output.
    """
    X = np.asarray(X)
    if d is None:
        d = X.ndim - 1
    factors = (factor,) * d if isinstance(factor, int) else tuple(factor)
    exact = X.dtype == object or np.issubdtype(X.dtype, np.integer)
    if exact:
        X = as_exact(X)
    for ax, m in enumerate(factors):
        if m == 1:
            continue
        N = X.shape[ax] - 1
        pieces = []
        for i in range(N):
            a = np.take(X, i, axis=ax)
            b = np.take(X, i + 1, axis=ax)
            for j in range(m):
                t = Fraction(j, m) if exact else j / m
                pieces.append(a * (1 - t) + b * t)
        pieces.append(np.take(X, N, axis=ax))
        X = np.stack(pieces, axis=ax)
    return X
