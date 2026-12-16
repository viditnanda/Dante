"""Weighted permutation-pattern sums: the perfect-matching coordinates on a square.

For a permutation pi of [m] (given in one-line notation, 1-indexed: pi[i] is
the vertical rank of the i-th point in horizontal order) and arrays
W_1, ..., W_m on an N_1 x N_2 grid, the *strict pattern sum* is

    P_pi(W) = sum over s_1 < ... < s_m and t's ordered by pi of  prod_i W_i(s_i, t_i).

The *exact sum* uses weak orders with weight 1/b! for each run of b equal
indices in each direction; it is the perfect-matching coordinate of the
bilinear interpolant whose mixed rectangle increments are the W_i.

Length four exhibits a dichotomy.  The pattern pi is *hard* exactly when
{pi(1), pi(2)} meets both {1,2} and {3,4}.  The eight easy patterns are
evaluated here with O(N^2) cumulative-sum formulas; each of the sixteen hard
patterns is the ordered four-cycle contraction

    sum over x<y, u<v of  F_xu(x,u) F_xv(x,v) F_yu(y,u) F_yv(y,v),

after cumulative sums, which has the arithmetic complexity of matrix
multiplication.  This module provides brute-force sums, the fast formulas,
the dyadic matrix-multiplication algorithm, the reverse reduction from an
arbitrary four-cycle, and the strict/exact reductions -- everything needed to
verify the dichotomy theorem.
"""
from __future__ import annotations

import itertools
from fractions import Fraction
from math import factorial, prod

import numpy as np

__all__ = [
    "parse",
    "strict_sum",
    "exact_sum",
    "reverse",
    "complement",
    "inverse",
    "is_hard",
    "EASY4",
    "HARD4",
    "fast_sum",
    "middle_levels",
    "middle_levels_sum",
    "quadratic_sum",
    "four_cycle_factors",
    "ordered_four_cycle",
    "ordered_four_cycle_dyadic",
    "four_cycle",
    "from_four_cycle",
    "strict_from_exact_instance",
    "exact_from_strict",
]


def parse(pi) -> tuple[int, ...]:
    """Accept '2413', (2,4,1,3) or [2,4,1,3]; return a 1-indexed tuple."""
    if isinstance(pi, str):
        t = tuple(int(ch) for ch in pi)
    else:
        t = tuple(int(x) for x in pi)
    if sorted(t) != list(range(1, len(t) + 1)):
        raise ValueError(f"not a permutation: {pi!r}")
    return t


def reverse(pi):
    pi = parse(pi)
    return pi[::-1]


def complement(pi):
    pi = parse(pi)
    m = len(pi)
    return tuple(m + 1 - r for r in pi)


def inverse(pi):
    pi = parse(pi)
    inv = [0] * len(pi)
    for i, r in enumerate(pi, 1):
        inv[r - 1] = i
    return tuple(inv)


def is_hard(pi) -> bool:
    pi = parse(pi)
    if len(pi) != 4:
        raise ValueError("the dichotomy concerns patterns of length four")
    lo = {pi[0], pi[1]}
    return not (lo == {1, 2} or lo == {3, 4})


ALL4 = [p for p in itertools.permutations(range(1, 5))]
EASY4 = [p for p in ALL4 if not is_hard(p)]
HARD4 = [p for p in ALL4 if is_hard(p)]


# ------------------------------------------------------------------ brute force

def _zero(W):
    return Fraction(0) if W[0].dtype == object else 0


def strict_sum(pi, W):
    pi = parse(pi)
    m = len(pi)
    N1, N2 = W[0].shape
    tot = _zero(W)
    for s in itertools.combinations(range(N1), m):
        for t in itertools.combinations(range(N2), m):
            term = 1
            for i in range(m):
                term = term * W[i][s[i], t[pi[i] - 1]]
            tot += term
    return tot


def _run_weight(seq) -> int:
    return prod(factorial(sum(1 for _ in g)) for _, g in itertools.groupby(seq))


def exact_sum(pi, W):
    """Weak orders with factorial weights (exact integration on the interpolant)."""
    pi = parse(pi)
    m = len(pi)
    N1, N2 = W[0].shape
    tot = Fraction(0)
    for s in itertools.combinations_with_replacement(range(N1), m):
        ws = _run_weight(s)
        for t in itertools.combinations_with_replacement(range(N2), m):
            term = Fraction(1, ws * _run_weight(t))
            for i in range(m):
                term *= W[i][s[i], t[pi[i] - 1]]
            tot += term
    return tot


# ------------------------------------------------------------------ cumulative sums

def _pre(F, axis):
    """Strict prefix sum: G[i] = sum_{j<i} F[j] along ``axis``."""
    C = np.cumsum(F, axis=axis)
    G = np.zeros_like(F)
    sl_to = [slice(None)] * F.ndim
    sl_from = [slice(None)] * F.ndim
    sl_to[axis] = slice(1, None)
    sl_from[axis] = slice(None, -1)
    G[tuple(sl_to)] = C[tuple(sl_from)]
    return G


def _suf(F, axis):
    """Strict suffix sum: G[i] = sum_{j>i} F[j] along ``axis``."""
    return np.flip(_pre(np.flip(F, axis=axis), axis), axis=axis)


def _quad(F):
    """Strict lower-left quadrant sum."""
    return _pre(_pre(F, 0), 1)


# ------------------------------------------------------------------ fast evaluation

def _easy_rep(pi):
    """Write pi = g(rep) with rep in {1234, 1243, 2143} and g in <reverse, complement>."""
    for rep in ((1, 2, 3, 4), (1, 2, 4, 3), (2, 1, 4, 3)):
        for r in (False, True):
            for c in (False, True):
                q = rep
                if r:
                    q = reverse(q)
                if c:
                    q = complement(q)
                if q == pi:
                    return rep, r, c
    raise ValueError(f"{pi} is not one of the eight easy patterns")


def _apply_sym(W, r: bool, c: bool):
    """Weights for rep, given weights for g(rep): see the identities in the docstrings."""
    W = list(W)
    if c:  # P_{pi^c}(W) = P_pi(W flipped vertically)
        W = [np.flip(w, axis=1) for w in W]
    if r:  # P_{pi^r}(W_1..W_m) = P_pi(flip_s W_m, ..., flip_s W_1)
        W = [np.flip(w, axis=0) for w in W[::-1]]
    return W


def _easy_rep_sum(rep, W):
    W1, W2, W3, W4 = W
    if rep == (1, 2, 3, 4):
        F = W1
        for w in (W2, W3, W4):
            F = w * _quad(F)
        return F.sum()
    if rep == (1, 2, 4, 3):
        F2 = W2 * _quad(W1)
        G = _suf(W3, 1) * _suf(W4, 0)
        return (G * _quad(F2)).sum()
    if rep == (2, 1, 4, 3):
        G1 = _pre(W1, 0) * _pre(W2, 1)
        G2 = _suf(W3, 1) * _suf(W4, 0)
        return (G2 * _quad(G1)).sum()
    raise AssertionError


_S_MODE = {1: "pre", 2: "x", 3: "y", 4: "suf"}
_T_MODE = {1: "pre", 2: "u", 3: "v", 4: "suf"}


def middle_levels(pi, W) -> list:
    """The arrays F_i of the middle-levels lemma, with their kept levels.

    Returns a list of (F_i, sigma_i, tau_i), where F_i is W_i summed strictly
    below x (leftmost point), strictly above y (rightmost point), strictly
    below u (rank one) and strictly above v (rank four), and sigma_i in
    {"x","y"}, tau_i in {"u","v"} name the kept levels it depends on.
    """
    pi = parse(pi)
    if len(pi) != 4:
        raise ValueError("the middle-levels lemma concerns patterns of length four")
    out = []
    for i, w in enumerate(W, 1):
        F = w
        if i == 1:
            F = _pre(F, 0)
        elif i == 4:
            F = _suf(F, 0)
        if pi[i - 1] == 1:
            F = _pre(F, 1)
        elif pi[i - 1] == 4:
            F = _suf(F, 1)
        out.append((F, "x" if i <= 2 else "y", "u" if pi[i - 1] <= 2 else "v"))
    return out


def middle_levels_sum(pi, W):
    """sum over x<y, u<v of prod_i F_i(sigma_i, tau_i): equals strict_sum (any pi of length four)."""
    facs = middle_levels(pi, W)
    N1, N2 = W[0].shape
    tot = _zero(W)
    for x, y in itertools.combinations(range(N1), 2):
        for u, v in itertools.combinations(range(N2), 2):
            lv = {"x": x, "y": y, "u": u, "v": v}
            term = 1
            for F, sg, tg in facs:
                term = term * F[lv[sg], lv[tg]]
            tot += term
    return tot


def quadratic_sum(pi, W):
    """O(N^2) evaluation of an easy pattern via the middle-levels lemma and one quadrant sum."""
    pi = parse(pi)
    if is_hard(pi):
        raise ValueError(f"{pi} is hard")
    facs = middle_levels(pi, W)
    G = facs[0][0] * facs[1][0]   # points 1, 2: depend on (x, tau)
    H = facs[2][0] * facs[3][0]   # points 3, 4: depend on (y, other vertical level)
    if {pi[0], pi[1]} == {1, 2}:  # sum_{x<y, u<v} G(x,u) H(y,v)
        return (H * _quad(G)).sum()
    # {3,4}: sum_{x<y, u<v} G(x,v) H(y,u) = sum_{x,v} G(x,v) * sum_{y>x, u<v} H(y,u)
    return (G * _pre(_suf(H, 0), 1)).sum()


def four_cycle_factors(pi, W) -> dict:
    """For a hard pattern, the four factors F_xu, F_xv, F_yu, F_yv.

    Keep the second and third horizontal levels (x < y) and the two middle
    vertical levels (u < v).  Point i contributes W_i summed over its other
    coordinates: strictly below x if it is the leftmost point, strictly above
    y if it is the rightmost, and likewise vertically.
    """
    pi = parse(pi)
    if not is_hard(pi):
        raise ValueError(f"{pi} is not hard")
    out = {}
    for i, w in enumerate(W, 1):
        F = w
        sm, tm = _S_MODE[i], _T_MODE[pi[i - 1]]
        if sm == "pre":
            F = _pre(F, 0)
        elif sm == "suf":
            F = _suf(F, 0)
        if tm == "pre":
            F = _pre(F, 1)
        elif tm == "suf":
            F = _suf(F, 1)
        sv = "x" if i <= 2 else "y"
        tv = "u" if pi[i - 1] <= 2 else "v"
        out[sv + tv] = F
    assert len(out) == 4
    return out


def ordered_four_cycle(Fxu, Fxv, Fyu, Fyv):
    """sum_{x<y, u<v} Fxu[x,u] Fxv[x,v] Fyu[y,u] Fyv[y,v] in O(N^3) operations."""
    N1, N2 = Fxu.shape
    tot = _zero([Fxu])
    for x in range(N1):
        # r[y, u] = Fxu[x,u] * Fyu[y,u] for y > x; then strict prefix over u
        R = _pre(Fxu[x][None, :] * Fyu[x + 1:], 1)
        tot += (R * Fxv[x][None, :] * Fyv[x + 1:]).sum()
    return tot


def ordered_four_cycle_dyadic(Fxu, Fxv, Fyu, Fyv):
    """The same sum via dyadic blocks and matrix products (the omega upper bound).

    Every pair x < y lies in L x R for exactly one node of the binary
    subdivision tree (their least common ancestor), and likewise u < v.  On
    each pair of nodes the order constraints disappear and the sum is
    <(F_xu[L,U] F_yu[R,U]^T), (F_xv[L,V] F_yv[R,V]^T)>.
    """
    N1, N2 = Fxu.shape
    P1 = 1 << max(0, (N1 - 1).bit_length())
    P2 = 1 << max(0, (N2 - 1).bit_length())

    def pad(F):
        G = np.zeros((P1, P2), dtype=F.dtype)
        if F.dtype == object:
            G[:] = Fraction(0)
        G[:N1, :N2] = F
        return G

    A, C, D, B = pad(Fxu), pad(Fxv), pad(Fyu), pad(Fyv)

    def nodes(P):
        h = 1
        while h < P:
            for a in range(0, P, 2 * h):
                yield slice(a, a + h), slice(a + h, a + 2 * h)
            h *= 2

    tot = _zero([Fxu])
    tnodes = list(nodes(P2))
    for L, R in nodes(P1):
        for U, V in tnodes:
            tot += ((A[L, U] @ D[R, U].T) * (C[L, V] @ B[R, V].T)).sum()
    return tot


def fast_sum(pi, W, dyadic: bool = False):
    """Strict sum for any pattern of length four, by the dichotomy algorithms."""
    pi = parse(pi)
    if not is_hard(pi):
        rep, r, c = _easy_rep(pi)
        return _easy_rep_sum(rep, _apply_sym(W, r, c))
    F = four_cycle_factors(pi, W)
    f = ordered_four_cycle_dyadic if dyadic else ordered_four_cycle
    return f(F["xu"], F["xv"], F["yu"], F["yv"])


# ------------------------------------------------------------------ reductions

def four_cycle(A, B, C, D):
    """The unrestricted weighted four-cycle  tr(A D^T B C^T) = sum A_xu C_xv B_yv D_yu."""
    return np.trace(A @ D.T @ B @ C.T)


def _inv_pre(F, axis):
    # F[i] = sum_{j<i} W[j] with F[0] = 0 (zero layer)  =>  W[j] = F[j+1] - F[j], F[end+1] = 0
    G = np.concatenate([np.take(F, range(1, F.shape[axis]), axis=axis),
                        np.zeros_like(np.take(F, [0], axis=axis))], axis=axis)
    return G - F


def _inv_suf(F, axis):
    return np.flip(_inv_pre(np.flip(F, axis=axis), axis), axis=axis)


def from_four_cycle(pi, A, B, C, D):
    """Weights W with P_pi(W) = four_cycle(A, B, C, D), for a hard pattern pi.

    The n x n matrices are placed in disjoint ordered blocks of a grid of side
    2n + 2 (an exterior zero layer at each end), as factors F_xu = A,
    F_xv = C, F_yv = B, F_yu = D; the cumulative sums of
    ``four_cycle_factors`` are then inverted by finite differences.
    """
    pi = parse(pi)
    if not is_hard(pi):
        raise ValueError(f"{pi} is not hard")
    n = A.shape[0]
    M = 2 * n + 2
    blk = {"x": slice(1, n + 1), "y": slice(n + 1, 2 * n + 1), "u": slice(1, n + 1), "v": slice(n + 1, 2 * n + 1)}
    mats = {"xu": A, "xv": C, "yv": B, "yu": D}
    W = []
    for i in range(1, 5):
        sv = "x" if i <= 2 else "y"
        tv = "u" if pi[i - 1] <= 2 else "v"
        F = np.zeros((M, M), dtype=A.dtype)
        if A.dtype == object:
            F[:] = Fraction(0)
        F[blk[sv], blk[tv]] = mats[sv + tv]
        sm, tm = _S_MODE[i], _T_MODE[pi[i - 1]]
        if tm == "pre":
            F = _inv_pre(F, 1)
        elif tm == "suf":
            F = _inv_suf(F, 1)
        if sm == "pre":
            F = _inv_pre(F, 0)
        elif sm == "suf":
            F = _inv_suf(F, 0)
        W.append(F)
    return W


def strict_from_exact_instance(pi, W):
    """Weights W' on a refined grid with exact_sum(pi, W') == strict_sum(pi, W).

    Each interval is split into m pieces; channel a lives only in horizontal
    piece m+1-a and vertical piece m+1-pi(a), which are in the reverse of the
    required order, so no two factors can share an original grid index.
    """
    pi = parse(pi)
    m = len(pi)
    N1, N2 = W[0].shape
    out = []
    for a, w in enumerate(W, 1):
        G = np.zeros((N1 * m, N2 * m), dtype=object)
        G[:] = Fraction(0)
        G[(m - a)::m, (m - pi[a - 1])::m] = w
        out.append(G)
    return out


def exact_from_strict(pi, W, strict=None):
    """Exact sum as the leading coefficient of M |-> strict sum on M-fold refinements.

    ``strict`` is the strict evaluator to use (default: ``fast_sum`` for
    length four, else ``strict_sum``).  Uses 2m+1 refinement factors.
    """
    pi = parse(pi)
    m = len(pi)
    if strict is None:
        strict = fast_sum if m == 4 else strict_sum
    pts = list(range(1, 2 * m + 2))
    vals = []
    for M in pts:
        WM = [np.repeat(np.repeat(w, M, axis=0), M, axis=1) for w in W]
        vals.append(Fraction(strict(pi, WM)))
    lead = Fraction(0)
    for j, Mj in enumerate(pts):
        den = 1
        for i, Mi in enumerate(pts):
            if i != j:
                den *= Mj - Mi
        lead += vals[j] / den
    return lead
