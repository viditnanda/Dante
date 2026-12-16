"""Virgil's two independent exact evaluators of corner-face coordinates.

``coordinate`` evaluates the exact grid formula directly: a sum over weakly
increasing index lists in each direction, each run of b equal indices in one
direction weighted by 1/b!.

``coordinate_by_refinement`` never uses factorial weights.  It refines every
grid interval into M pieces, gives each refined box the value of its
original box, takes the *strict* ordered sum, and reads the weak sum off as
the leading coefficient of the resulting polynomial in M.  The two routes
share nothing beyond the face arrays, so their agreement is a genuine check.

Both are written for clarity rather than speed and are intended for small
grids.
"""
from __future__ import annotations

import itertools
from fractions import Fraction
from math import comb, factorial, prod

import numpy as np

from ..config import Config
from ..grid import face_arrays, grid_shape

__all__ = ["coordinate", "coordinate_by_refinement", "signature", "path_signature_coordinate"]


def _is_exact(faces) -> bool:
    for F in faces.values():
        return F.dtype == object or np.issubdtype(F.dtype, np.integer)
    return True


def _run_weight(seq) -> int:
    w = 1
    for _, grp in itertools.groupby(seq):
        w *= factorial(sum(1 for _ in grp))
    return w


def _point_data(cfg: Config):
    data = []
    for (p, ch), S in zip(cfg.points, cfg.active_sets):
        data.append((S, tuple(p[c] for c in S), ch))
    return data


def coordinate(X, cfg: Config, faces=None):
    """The coordinate I_D(X) of the multilinear interpolant of X (exact grid formula)."""
    d = cfg.d
    if faces is None:
        faces = face_arrays(np.asarray(X), d)
        N = grid_shape(np.asarray(X), d)
    else:
        N = tuple(faces[(c,)].shape[0] for c in range(d))
    if cfg.degree == 0:
        return Fraction(1) if _is_exact(faces) else 1.0
    exact = _is_exact(faces)
    pts = _point_data(cfg)
    lists = [list(itertools.combinations_with_replacement(range(N[c]), L)) for c, L in enumerate(cfg.lengths)]
    total = Fraction(0) if exact else 0.0
    for idx in itertools.product(*lists):
        w = prod(_run_weight(seq) for seq in idx)
        term = 1
        for S, pos, ch in pts:
            term = term * faces[S][tuple(idx[c][j] for c, j in zip(S, pos)) + (ch,)]
            if term == 0:
                break
        if term == 0:
            continue
        total += Fraction(term) / w if exact else term / w
    return total


def coordinate_by_refinement(X, cfg: Config, faces=None):
    """Independent evaluation via strict sums on refined grids (exact input only)."""
    d = cfg.d
    if faces is None:
        faces = face_arrays(np.asarray(X), d)
    if not _is_exact(faces):
        raise ValueError("the refinement oracle requires exact input")
    if cfg.degree == 0:
        return Fraction(1)
    N = tuple(faces[(c,)].shape[0] for c in range(d))
    pts = _point_data(cfg)
    P = sum(cfg.lengths)

    def strict_sum(M: int) -> Fraction:
        if M == 0:
            return Fraction(0)
        lists = [list(itertools.combinations(range(N[c] * M), L)) for c, L in enumerate(cfg.lengths)]
        tot = Fraction(0)
        for idx in itertools.product(*lists):
            term = Fraction(1)
            for S, pos, ch in pts:
                term *= faces[S][tuple(idx[c][j] // M for c, j in zip(S, pos)) + (ch,)]
                if term == 0:
                    break
            tot += term
        return tot

    # p(M) is a polynomial of degree at most P with p(0) = 0; its leading
    # coefficient is the P-th finite difference at 0 divided by P!.
    vals = [strict_sum(M) for M in range(P + 1)]
    lead = sum((-1) ** (P - j) * comb(P, j) * vals[j] for j in range(P + 1))
    return Fraction(lead, factorial(P))


def signature(X, d: int, depth: int, n: int | None = None, family=None) -> dict:
    """All coordinates of degree 1..depth (exact grid formula), as a dict."""
    from ..config import configs

    X = np.asarray(X)
    faces = face_arrays(X, d)
    n = X.shape[-1] if n is None else n
    out = {}
    for k in range(1, depth + 1):
        for cfg in configs(d, k, n, family):
            out[cfg] = coordinate(X, cfg, faces)
    return out


def path_signature_coordinate(path, word) -> Fraction:
    """Chen's iterated integral of a piecewise-linear path along a word.

    Independent of the cubical machinery: built from the exponential
    signature of each segment and Chen's identity.  ``path`` has shape
    (N+1, n); ``word`` is a sequence of channels.
    """
    P = np.asarray(path)
    k = len(word)
    # sig[j] = coordinate of the prefix word[:j] for the path so far
    sig = [Fraction(1)] + [Fraction(0)] * k
    for i in range(P.shape[0] - 1):
        v = [Fraction(x) for x in (P[i + 1] - P[i])]
        new = [Fraction(0)] * (k + 1)
        for j in range(k + 1):
            # Chen: sig_new(word[:j]) = sum_r sig_old(word[:r]) * seg(word[r:j])
            acc = Fraction(0)
            for r in range(j + 1):
                seg = Fraction(1, factorial(j - r))
                for a in word[r:j]:
                    seg *= v[a]
                acc += sig[r] * seg
            new[j] = acc
        sig = new
    return sig[k]
