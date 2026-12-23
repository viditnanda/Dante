"""Arrangement integrals: the spanning family of the algebra of iterated cubical integrals.

Place k points in the cube [0,1]^d.  In each direction a point either *owns*
a free coordinate level, or its coordinate is tied: to the lower endpoint 0,
to the upper endpoint 1, or to the level owned by another point.  The free
levels in each direction are totally ordered, and every free level is owned
by exactly one point.  Each point carries a channel i and is differentiated
once in each direction that it owns.  The *arrangement integral* is

    Phi(X) = integral over the ordered free levels of
             prod_a  (partial_{T_a} X^{i_a})(x_a),

where T_a is the set of directions owned by point a and x_a is its position,
determined by the levels and ties.

Special cases:

* corner configurations (``dante.CornerConfig``): every point owns all of its
  free coordinates and all other coordinates are tied to 0.  These are the
  corner-face integrals, a basis of the algebra;
* directional integrals: every point owns exactly one direction.  A Jacobian
  minor integral is a difference of two of these.

``ArrangementIntegral.expand`` writes an arrangement integral in the
corner-face basis (by the fundamental theorem of calculus; the coefficients
are nonnegative integers), and ``ArrangementIntegral.evaluate`` evaluates it
on grid data, exactly or with the compiled engine.
"""
from __future__ import annotations

import itertools
from collections import Counter
from fractions import Fraction
from typing import Hashable, Mapping, Sequence

import numpy as np

from .config import CornerConfig

__all__ = ["ArrangementIntegral", "expand_combination", "evaluate_combination"]

_ENDPOINTS = {"0": "Z", 0: "Z", "1": "O", 1: "O"}


class ArrangementIntegral:
    """An arrangement integral, given by its owners, ties and channels.

    Parameters
    ----------
    orders:
        A sequence of d words.  Word c lists, in increasing order of their
        levels, the points that own direction c.  Every point must own at least
        one direction.
    ties:
        For each point, the ties of the directions it does not own: either a
        sequence of length d (entries for owned directions are ignored and may
        be ``None``) or a mapping from direction to tie.  A tie is ``0`` or
        ``"0"`` (lower endpoint), ``1`` or ``"1"`` (upper endpoint), or the name
        of a point owning that direction (so ``0``, ``1``, ``"0"`` and ``"1"``
        always mean endpoints, never points).  Unspecified ties default to ``0``,
        so that ``ArrangementIntegral(words)`` is the corner-face integral of
        ``CornerConfig(words)``.
    channels:
        Mapping from point name to channel (default 0).

    Examples
    --------
    The integral of X_s^0 X_t^1 over the square: two points sharing both
    levels, ``a`` owning the horizontal one and ``b`` the vertical one.

    >>> J = ArrangementIntegral(["a", "b"], ties={"a": [None, "b"], "b": ["a", None]},
    ...                         channels={"a": 0, "b": 1})
    >>> J.order, J.is_directional, J.is_corner
    (1, True, False)
    >>> sorted((str(c), m) for c, m in J.expand().items())
    [('ab|a ; a1 b0', 1), ('ab|ba ; a1 b0', 1), ('a|ab ; a0 b1', 1), ('a|b ; a0 b1', 1)]

    These are the four terms of X_s = A + int C dt and X_t = B + int C ds: the
    products A B, A C, C B and C C, with the orders forced by the ties.
    """

    __slots__ = ("_d", "_names", "_T", "_dirs", "_ch", "_key")

    def __init__(self, orders: Sequence[Sequence[Hashable]], ties=None,
                 channels: Mapping[Hashable, int] | None = None):
        words = [list(w) for w in orders]
        d = len(words)
        if d < 1:
            raise ValueError("an arrangement integral needs at least one direction")
        names: list[Hashable] = []
        for w in words:
            if len(set(w)) != len(w):
                raise ValueError(f"a point owns two levels in the word {w!r}")
            for a in w:
                if a not in names:
                    names.append(a)
        idx = {a: i for i, a in enumerate(names)}
        ties = dict(ties or {})
        channels = dict(channels or {})
        for extra in (set(ties) | set(channels)) - set(names):
            raise ValueError(f"point {extra!r} owns no direction; every point must own at least one")
        T = [frozenset(c for c in range(d) if a in words[c]) for a in names]
        dirs = []
        for c in range(d):
            perm = tuple(idx[a] for a in words[c])
            pos = {a: j for j, a in enumerate(perm)}
            tie = {}
            for a, name in enumerate(names):
                if c in T[a]:
                    continue
                spec = ties.get(name)
                if spec is None:
                    t = 0
                elif isinstance(spec, Mapping):
                    t = spec.get(c, 0)
                else:
                    if len(spec) != d:
                        raise ValueError(f"ties for {name!r} must have length d={d}")
                    t = spec[c]
                    if t is None:
                        raise ValueError(f"point {name!r} does not own direction {c} and needs a tie there")
                if (isinstance(t, str) and t in ("0", "1")) or (type(t) is int and t in (0, 1)):
                    tie[a] = _ENDPOINTS[t]
                elif t in idx:
                    b = idx[t]
                    if c not in T[b]:
                        raise ValueError(f"{name!r} is tied to {t!r} in direction {c}, which {t!r} does not own")
                    tie[a] = pos[b]
                else:
                    raise ValueError(f"unknown tie {t!r} for point {name!r} in direction {c}")
            dirs.append((perm, tie))
        self._d = d
        self._names = tuple(names)
        self._T = tuple(T)
        self._dirs = tuple(dirs)
        self._ch = tuple(int(channels.get(a, 0)) for a in names)
        self._key = None

    # ------------------------------------------------------------------ constructors
    @classmethod
    def _from_data(cls, d, T, dirs, ch) -> "ArrangementIntegral":
        obj = object.__new__(cls)
        obj._d = d
        obj._names = tuple(range(len(T)))
        obj._T = tuple(frozenset(t) for t in T)
        obj._dirs = tuple((tuple(p), dict(t)) for p, t in dirs)
        obj._ch = tuple(ch)
        obj._key = None
        return obj

    @classmethod
    def from_corner(cls, cfg: CornerConfig) -> "ArrangementIntegral":
        """The corner-face integral of a corner configuration, as an arrangement integral."""
        k, d = cfg.degree, cfg.d
        T = [frozenset(c for c in range(d) if p[c] >= 0) for p in cfg.positions]
        dirs = []
        for c in range(d):
            perm = tuple(sorted((a for a in range(k) if c in T[a]), key=lambda a: cfg.positions[a][c]))
            dirs.append((perm, {a: "Z" for a in range(k) if c not in T[a]}))
        return cls._from_data(d, T, dirs, cfg.channels)

    # ------------------------------------------------------------------ basic data
    @property
    def d(self) -> int:
        return self._d

    @property
    def degree(self) -> int:
        return len(self._T)

    @property
    def owned(self) -> tuple[frozenset, ...]:
        """The set of owned directions of each point, in the internal labelling."""
        return self._T

    @property
    def channels(self) -> tuple[int, ...]:
        return self._ch

    @property
    def order(self) -> int:
        """The order of differentiation: the largest number of directions owned by a point."""
        return max((len(t) for t in self._T), default=0)

    @property
    def is_directional(self) -> bool:
        return all(len(t) == 1 for t in self._T)

    @property
    def is_corner(self) -> bool:
        return all(t == "Z" for _, ties in self._dirs for t in ties.values())

    def to_corner(self) -> CornerConfig:
        """The corner configuration, if this is a corner-face integral."""
        if not self.is_corner:
            raise ValueError("not a corner-face integral: some coordinate is tied away from 0")
        return CornerConfig([list(p) for p, _ in self._dirs], dict(enumerate(self._ch)))

    # ------------------------------------------------------------------ canonical form
    def _encode(self, perm_labels) -> tuple:
        inv = {a: i for i, a in enumerate(perm_labels)}
        enc_pts = tuple((tuple(sorted(self._T[a])), self._ch[a]) for a in perm_labels)
        enc_dirs = []
        for p, ties in self._dirs:
            enc_dirs.append((tuple(inv[a] for a in p),
                             tuple(sorted((inv[a], str(t)) for a, t in ties.items()))))
        return (self._d, enc_pts, tuple(enc_dirs))

    def key(self) -> tuple:
        """A canonical key: equal keys mean equal unlabelled arrangement indices."""
        if self._key is None:
            k = self.degree
            if k <= 7:
                self._key = min(self._encode(p) for p in itertools.permutations(range(k)))
            else:  # pragma: no cover - large indices are compared as labelled
                self._key = self._encode(tuple(range(k)))
        return self._key

    def __eq__(self, other) -> bool:
        return isinstance(other, ArrangementIntegral) and self.key() == other.key()

    def __hash__(self) -> int:
        return hash(self.key())

    def __repr__(self) -> str:
        return f"ArrangementIntegral({self})"

    def __str__(self) -> str:
        letters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
        nm = [letters[a] if a < len(letters) else f"p{a}" for a in range(self.degree)]
        words = "|".join("".join(nm[a] for a in p) for p, _ in self._dirs)
        tie_txt = []
        for a in range(self.degree):
            entries = []
            for c, (p, ties) in enumerate(self._dirs):
                if c in self._T[a]:
                    entries.append("*")
                else:
                    t = ties[a]
                    entries.append("0" if t == "Z" else "1" if t == "O" else nm[p[t]])
            tie_txt.append(f"{nm[a]}[{','.join(entries)}]{self._ch[a]}")
        return f"{words} ; {' '.join(tie_txt)}"

    # ------------------------------------------------------------------ symmetry
    def reflect(self, c: int) -> tuple[int, "ArrangementIntegral"]:
        """Reflection x_c -> 1 - x_c.

        Returns (sign, other) with Phi_self(X o R_c) = sign * Phi_other(X), where
        R_c is the reflection; the sign is (-1)^(number of levels in direction c).
        """
        if not 0 <= c < self._d:
            raise ValueError("direction out of range")
        dirs = list(self._dirs)
        p, ties = dirs[c]
        m = len(p)
        newties = {}
        for a, t in ties.items():
            newties[a] = "O" if t == "Z" else "Z" if t == "O" else m - 1 - t
        dirs[c] = (tuple(reversed(p)), newties)
        return (-1) ** m, ArrangementIntegral._from_data(self._d, self._T, dirs, self._ch)

    # ------------------------------------------------------------------ expansion
    def expand(self) -> dict[CornerConfig, int]:
        """The expansion in the corner-face basis (Lemma 2.2 of the paper).

        Every coefficient is a positive integer.
        """
        from .virgil.expansion import expand as _expand

        k, d = self.degree, self._d
        raw = _expand(d, k, [set(t) for t in self._T], [(p, t) for p, t in self._dirs])
        out: Counter = Counter()
        col = dict(enumerate(self._ch))
        for (S, ords), m in raw.items():
            out[CornerConfig([list(o) for o in ords], col)] += m
        return dict(out)

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, X, *, exact: bool = False, batch: bool = False):
        """Evaluate on grid data of shape (N_1+1, ..., N_d+1, n).

        With ``exact=True`` the exact reference implementation is used (rational
        for integer or ``Fraction`` data); otherwise the compiled engine.
        """
        return evaluate_combination({self: 1}, X, exact=exact, batch=batch)


def expand_combination(combo: Mapping[ArrangementIntegral, object]) -> dict[CornerConfig, object]:
    """Expand a linear combination of arrangement integrals in the corner-face basis."""
    out: dict[CornerConfig, object] = {}
    for A, coeff in combo.items():
        for cfg, m in A.expand().items():
            out[cfg] = out.get(cfg, 0) + coeff * m
    return {c: v for c, v in out.items() if v != 0}


def evaluate_combination(combo: Mapping[ArrangementIntegral, object], X, *, exact: bool = False,
                         batch: bool = False):
    """Evaluate a linear combination of arrangement integrals on grid data."""
    expansion = expand_combination(combo)
    if not expansion:
        return Fraction(0) if exact else 0.0
    cfgs = list(expansion)
    if exact:
        if batch:
            raise ValueError("exact evaluation takes one input at a time")
        from .virgil.oracle import coordinate
        return sum((expansion[c] * coordinate(X, c) for c in cfgs), Fraction(0))
    from .engine import coordinates
    vals = coordinates(X, cfgs, batch=batch)
    w = np.array([float(expansion[c]) for c in cfgs])
    return vals @ w
