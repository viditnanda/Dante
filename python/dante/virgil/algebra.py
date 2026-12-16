"""The Hopf-algebraic structure on configurations: shuffles and diagonal cuts.

These are purely combinatorial and are checked against evaluations in the
test suite: products of coordinates equal sums over shuffles, and coordinates
of diagonal concatenations equal sums over admissible cuts.
"""
from __future__ import annotations

import itertools
from collections import Counter

from ..config import Config

__all__ = ["shuffle", "coproduct", "interleavings"]


def interleavings(p: int, q: int):
    """Positions of the first word inside each shuffle of words of lengths p, q."""
    yield from itertools.combinations(range(p + q), p)


def shuffle(D: Config, E: Config) -> Counter:
    """The expansion of I_D * I_E as a multiset of configurations.

    Each direction is shuffled independently; points keep their channels and
    active sets.  Repetitions are counted with multiplicity.
    """
    if D.d != E.d:
        raise ValueError("configurations of different dimensions")
    d, k = D.d, D.degree
    Do, Eo = D.orders, E.orders
    channels = {i: ch for i, ch in enumerate(D.channels)}
    channels.update({k + i: ch for i, ch in enumerate(E.channels)})
    per_dir = []
    for c in range(d):
        a = list(Do[c])
        b = [k + i for i in Eo[c]]
        words = []
        for pos in interleavings(len(a), len(b)):
            w, ia, ib, ps = [], 0, 0, set(pos)
            for t in range(len(a) + len(b)):
                if t in ps:
                    w.append(a[ia]); ia += 1
                else:
                    w.append(b[ib]); ib += 1
            words.append(w)
        per_dir.append(words)
    out = Counter()
    for words in itertools.product(*per_dir):
        out[Config(words, channels)] += 1
    return out


def coproduct(D: Config) -> list[tuple[Config, Config]]:
    """Admissible diagonal cuts (D^-, D^+) of a corner configuration.

    In each direction the word is cut at some position; a cut is admissible
    when every point lies entirely in the prefix part or entirely in the
    suffix part.  The split of points determines the cuts, so this list has
    no repetitions.
    """
    d = D.d
    pts = D.points
    out = []
    for cuts in itertools.product(*(range(L + 1) for L in D.lengths)):
        side = []
        ok = True
        for p, _ in pts:
            sides = {p[c] >= cuts[c] for c in range(d) if p[c] >= 0}
            if len(sides) != 1:
                ok = False
                break
            side.append(sides.pop())
        if not ok:
            continue
        left = [(p, ch) for (p, ch), s in zip(pts, side) if not s]
        right = [(tuple(x - cuts[c] if x >= 0 else -1 for c, x in enumerate(p)), ch)
                 for (p, ch), s in zip(pts, side) if s]
        out.append((Config.from_points(d, left), Config.from_points(d, right)))
    return out
