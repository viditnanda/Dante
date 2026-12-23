"""Corner configurations: the index set of the cubical signature.

A configuration of degree k in parameter dimension d consists of k points,
each carrying a channel, together with d words -- one for each direction --
over the alphabet of points.  Each point occurs at most once in each word and
in at least one word; the directions in which it occurs form its *active set*.
For d = 1 a configuration is a word, and the coordinate is Chen's iterated
integral.  For d = 2 it is a partial matching between two ordered lists.

Relabelling the points does not change the coordinate, and the symmetric
group acts freely on labelled configurations.  Consequently a point is
determined by its *position tuple* (its position in each word, or -1 when it
is absent).  Sorting the points by (first active direction, position there,
position tuple, channel) is therefore a canonical form computable in
O(k log k).  It names points in horizontal order first, so a perfect matching
on the square reads as ``abcd|<permutation>``, matching the convention
(w, tau) of Amendola--Riffo--Schmitz.
"""
from __future__ import annotations

import itertools
import string
from functools import lru_cache
from math import comb, factorial
from typing import Hashable, Iterable, Iterator, Mapping, Sequence

__all__ = ["CornerConfig", "Config", "configs", "count", "ordered_subset_count"]


def _sortkey(pt):
    p, ch = pt
    c0 = next(c for c, x in enumerate(p) if x >= 0)
    return (c0, p[c0], p, ch)

_LETTERS = string.ascii_lowercase + string.ascii_uppercase


class CornerConfig:
    """A corner configuration, stored in canonical form.

    Corner configurations index the corner-face integrals, the canonical basis
    of the algebra of arrangement integrals (see ``dante.ArrangementIntegral``).
    ``Config`` is an alias.

    Parameters
    ----------
    orders:
        A sequence of d words.  Each word is a sequence (or string) of point
        names; every name must occur in at least one word and at most once in
        each word.
    channels:
        Mapping from point name to channel (default 0 for every point).

    Examples
    --------
    The degree-three coordinate of the opening example of the paper: point
    ``a`` lies on the bottom edge, ``b`` on the left edge and ``c`` in the
    interior, with ``a`` before ``c`` horizontally and ``b`` before ``c``
    vertically.

    >>> CornerConfig(["ac", "bc"])
    CornerConfig('ab|cb')
    >>> print(CornerConfig.parse("ac|bc ; a0 b1 c0"))   # points are renamed canonically
    ab|cb ; a0 b0 c1
    """

    __slots__ = ("_d", "_pts")

    def __init__(self, orders: Sequence[Sequence[Hashable]], channels: Mapping[Hashable, int] | None = None):
        words = [list(w) for w in orders]
        d = len(words)
        if d < 1:
            raise ValueError("a configuration needs at least one direction")
        names: list[Hashable] = []
        seen: set = set()
        for w in words:
            if len(set(w)) != len(w):
                raise ValueError(f"a point occurs twice in the word {w!r}")
            for a in w:
                if a not in seen:
                    seen.add(a)
                    names.append(a)
        channels = dict(channels or {})
        unknown = set(channels) - seen
        if unknown:
            raise ValueError(f"channels given for points that occur in no word: {sorted(map(str, unknown))}")
        pos = {a: [-1] * d for a in names}
        for c, w in enumerate(words):
            for j, a in enumerate(w):
                pos[a][c] = j
        pts = tuple(sorted(((tuple(pos[a]), int(channels.get(a, 0))) for a in names), key=_sortkey))
        self._d = d
        self._pts = pts

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_points(cls, d: int, points: Iterable[tuple[Sequence[int], int]]) -> "Config":
        """Build from (position tuple, channel) pairs, validating positions."""
        raw = [(tuple(int(x) for x in p), int(ch)) for p, ch in points]
        for p, ch in raw:
            if len(p) != d:
                raise ValueError("position tuple of wrong length")
            if all(x < 0 for x in p):
                raise ValueError("every point must be active in some direction")
            if ch < 0:
                raise ValueError("channels are nonnegative")
        pts = tuple(sorted(raw, key=_sortkey))
        for c in range(d):
            occ = sorted(p[c] for p, _ in pts if p[c] >= 0)
            if occ != list(range(len(occ))):
                raise ValueError(f"positions in direction {c} must be 0..p-1 without repetition")
        obj = object.__new__(cls)
        obj._d = d
        obj._pts = pts
        return obj

    @classmethod
    def empty(cls, d: int) -> "Config":
        return cls.from_points(d, ())

    @classmethod
    def parse(cls, text: str) -> "Config":
        """Parse ``"w_1|...|w_d"`` optionally followed by ``" ; a0 b1 ..."``.

        Point names are single letters; channels default to 0.
        """
        if ";" in text:
            words, chans = text.split(";", 1)
        else:
            words, chans = text, ""
        orders = [w.strip() for w in words.split("|")]
        channels = {}
        for tok in chans.split():
            name, ch = tok[0], tok[1:]
            channels[name] = int(ch)
        return cls(orders, channels)

    # ------------------------------------------------------------------ basic data
    @property
    def d(self) -> int:
        return self._d

    @property
    def degree(self) -> int:
        return len(self._pts)

    def __len__(self) -> int:
        return len(self._pts)

    @property
    def points(self) -> tuple[tuple[tuple[int, ...], int], ...]:
        """Canonically ordered (position tuple, channel) pairs."""
        return self._pts

    @property
    def positions(self) -> tuple[tuple[int, ...], ...]:
        return tuple(p for p, _ in self._pts)

    @property
    def channels(self) -> tuple[int, ...]:
        return tuple(ch for _, ch in self._pts)

    @property
    def active_sets(self) -> tuple[tuple[int, ...], ...]:
        return tuple(tuple(c for c in range(self._d) if p[c] >= 0) for p, _ in self._pts)

    @property
    def lengths(self) -> tuple[int, ...]:
        """Number of active levels p_c in each direction."""
        return tuple(sum(1 for p, _ in self._pts if p[c] >= 0) for c in range(self._d))

    @property
    def orders(self) -> tuple[tuple[int, ...], ...]:
        """For each direction, the canonical point indices in increasing order."""
        out = []
        for c in range(self._d):
            act = [(p[c], i) for i, (p, _) in enumerate(self._pts) if p[c] >= 0]
            out.append(tuple(i for _, i in sorted(act)))
        return tuple(out)

    @property
    def key(self) -> tuple:
        return (self._d, self._pts)

    def is_perfect(self) -> bool:
        """Every point active in every direction (the image-signature family)."""
        return all(min(p) >= 0 for p, _ in self._pts)

    def with_channels(self, channels: Sequence[int]) -> "Config":
        if len(channels) != len(self._pts):
            raise ValueError("one channel per point")
        return Config.from_points(self._d, ((p, ch) for (p, _), ch in zip(self._pts, channels)))

    def uncoloured(self) -> "Config":
        return self.with_channels([0] * len(self._pts))

    # ------------------------------------------------------------------ dunder
    def __eq__(self, other) -> bool:
        return isinstance(other, Config) and self.key == other.key

    def __hash__(self) -> int:
        return hash(self.key)

    def __lt__(self, other: "Config") -> bool:
        return (self._d, len(self), [_sortkey(q) for q in self._pts]) < (
            other._d, len(other), [_sortkey(q) for q in other._pts])

    def __str__(self) -> str:
        if len(self._pts) > len(_LETTERS):
            return f"CornerConfig(d={self._d}, degree={len(self._pts)})"
        words = "|".join("".join(_LETTERS[i] for i in o) for o in self.orders)
        if any(self.channels):
            words += " ; " + " ".join(f"{_LETTERS[i]}{ch}" for i, ch in enumerate(self.channels))
        return words

    def __repr__(self) -> str:
        return f"CornerConfig({str(self)!r})"


# ---------------------------------------------------------------------- counting


Config = CornerConfig

def ordered_subset_count(j: int) -> int:
    """Number of ordered subsets (arrangements) of a j-element set."""
    return sum(factorial(j) // factorial(j - r) for r in range(j + 1))


def count(d: int, k: int, n: int = 1) -> int:
    """dim A_{d,k}(n): number of coloured unlabelled configurations of degree k.

    This is the closed formula of the basis theorem,
    n^k/k! * sum_j (-1)^(k-j) C(k,j) L_j^d.
    """
    if k == 0:
        return 1
    s = sum((-1) ** (k - j) * comb(k, j) * ordered_subset_count(j) ** d for j in range(k + 1))
    q, r = divmod(s, factorial(k))
    assert r == 0
    return q * n ** k


# ---------------------------------------------------------------------- enumeration

@lru_cache(maxsize=None)
def _uncoloured_keys(d: int, k: int) -> tuple[tuple[tuple[int, ...], ...], ...]:
    """Canonical position-tuple lists of all uncoloured configurations.

    Generated as labelled configurations (an ordered subset of the k labels
    in each direction, jointly covering all labels), keeping exactly one
    labelled representative per orbit: the one whose labels are already in
    canonical order.  The action is free, so no deduplication is needed.
    """
    if k == 0:
        return ((),)
    labels = range(k)
    per_dir = [list(itertools.permutations(s)) for r in range(k + 1) for s in itertools.combinations(labels, r)]
    per_dir = [w for group in per_dir for w in group]
    out = []
    for words in itertools.product(per_dir, repeat=d):
        pos = [[-1] * d for _ in labels]
        for c, w in enumerate(words):
            for j, a in enumerate(w):
                pos[a][c] = j
        tuples = [tuple(p) for p in pos]
        if any(max(t) < 0 for t in tuples):
            continue
        keys = [_sortkey((t, 0)) for t in tuples]
        if all(keys[i] < keys[i + 1] for i in range(k - 1)):
            out.append(tuple(tuples))
    out.sort(key=lambda ts: [_sortkey((t, 0)) for t in ts])
    return tuple(out)


def configs(d: int, k: int, n: int = 1, family: str | None = None) -> Iterator[Config]:
    """Enumerate all configurations of degree k, dimension d, with n channels.

    ``family`` may be ``None``/``"all"`` or ``"perfect"``.  The order is
    deterministic: by uncoloured key, then lexicographically by colouring.
    """
    fam = family or "all"
    if fam not in ("all", "perfect"):
        raise ValueError(f"unknown family {family!r}")
    for tuples in _uncoloured_keys(d, k):
        if fam == "perfect" and any(min(t) < 0 for t in tuples):
            continue
        for col in itertools.product(range(n), repeat=k):
            yield Config.from_points(d, zip(tuples, col))
