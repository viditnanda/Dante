"""The compiled engine: planned contraction of corner-face integrals.

Every coordinate is compiled once (per grid shape) into a plan: the weak
orders are split into strict networks, one for each way of grouping equal
grid indices, and each network is contracted by eliminating one grid level
at a time.  A level whose order neighbour appears in no other factor is
summed by a cumulative sum rather than a mask.  ``explain`` shows the plan
and its cost exponent.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Iterable, Sequence

import numpy as np

from . import _core
from .config import Config, configs

__all__ = ["Engine", "coordinate", "coordinates", "signature", "explain", "cost_exponent",
           "plan_cache_info", "clear_plan_cache", "set_threads", "get_threads"]


def _as_input(X, batch: bool = False) -> np.ndarray:
    X = np.ascontiguousarray(X, dtype=np.float64)
    if X.ndim < 2 + batch:
        lead = "a batch axis, then " if batch else ""
        raise ValueError(f"expected {lead}grid axes followed by one channel axis, e.g. shape "
                         f"({'B, ' if batch else ''}N1+1, N2+1, n)")
    return X


def _encode(cfg: Config) -> tuple[list[list[int]], list[int]]:
    return [list(p) for p in cfg.positions], list(cfg.channels)


class Engine:
    """Face arrays of one input, with a cache of compiled plans.

    Parameters
    ----------
    X:
        Vertex values of shape (N_1+1, ..., N_d+1, n).  Index 0 along each
        grid axis is the distinguished corner.
    """

    def __init__(self, X):
        X = _as_input(X)
        self.d = X.ndim - 1
        self.n = X.shape[-1]
        self._core = _core.Engine(X)

    @property
    def grid(self) -> tuple[int, ...]:
        """Numbers of intervals (N_1, ..., N_d)."""
        return tuple(self._core.grid)

    def _check(self, cfg: Config) -> None:
        if cfg.d != self.d:
            raise ValueError(f"configuration has d={cfg.d} but the data have d={self.d}")

    def coordinate(self, cfg: Config) -> float:
        self._check(cfg)
        if cfg.degree == 0:
            return 1.0
        return self._core.coordinate(*_encode(cfg))

    def coordinates(self, cfgs: Iterable[Config]) -> np.ndarray:
        cfgs = list(cfgs)
        for c in cfgs:
            self._check(c)
        nonempty = [i for i, c in enumerate(cfgs) if c.degree]
        out = np.ones(len(cfgs))
        if nonempty:
            pos, ch = zip(*(_encode(cfgs[i]) for i in nonempty))
            out[nonempty] = self._core.coordinates(list(pos), list(ch))
        return out

    def explain(self, cfg: Config) -> str:
        self._check(cfg)
        return f"{cfg}\n" + self._core.explain(*_encode(cfg))


def _pack(cfgs) -> np.ndarray:
    """int32 array: for each configuration k, then its k*d positions, then its k channels."""
    out = []
    for c in cfgs:
        out.append(c.degree)
        for p in c.positions:
            out.extend(p)
        out.extend(c.channels)
    return np.asarray(out, dtype=np.int32)


def _evaluate(X, cfgs, batch: bool, packed=None) -> np.ndarray:
    X = _as_input(X, batch)
    d = X.ndim - 1 - batch
    if packed is None:
        for c in cfgs:
            if c.d != d:
                raise ValueError(f"configuration has d={c.d} but the data have d={d}")
        packed = _pack(cfgs)
    return _core.evaluate_packed(X, packed, len(cfgs), batch)


@lru_cache(maxsize=64)
def _family(d: int, depth: int, n: int, family: str | None):
    """Configurations of degree 1..depth and their packed encoding, built once per process."""
    cfgs = tuple(c for k in range(1, depth + 1) for c in configs(d, k, n, family))
    return cfgs, _pack(cfgs)


def coordinate(X, cfg: Config, *, batch: bool = False):
    """One coordinate of the multilinear interpolant of X.

    With ``batch=True`` the leading axis of X indexes inputs and the result
    is an array with one value per input.
    """
    out = _evaluate(X, [cfg], batch)
    return out[:, 0] if batch else float(out[0])


def coordinates(X, cfgs: Iterable[Config], *, batch: bool = False) -> np.ndarray:
    """Selected coordinates, in the order given.

    With ``batch=True`` the leading axis of X indexes inputs and the result
    has shape (B, len(cfgs)).  Plans are cached for the whole process, so
    repeated calls on grids of the same shape do not plan again.
    """
    return _evaluate(X, list(cfgs), batch)


def signature(X, depth: int, family: str | None = None, *, batch: bool = False) -> dict[Config, float]:
    """All coordinates of degree 1..depth, keyed by configuration.

    ``family`` may be ``None``/``"all"`` or ``"perfect"``.  With ``batch=True``
    the leading axis of X indexes inputs and each value is an array over the
    batch.  For large d prefer ``coordinates`` with a chosen list: the number
    of configurations grows very quickly with d and depth (see ``dante.count``).
    """
    X = _as_input(X, batch)
    d, n = X.ndim - 1 - batch, X.shape[-1]
    cfgs, encoded = _family(d, depth, n, family)
    vals = _evaluate(X, cfgs, batch, encoded)
    return dict(zip(cfgs, vals.T if batch else vals))


def set_threads(threads: int) -> None:
    """Number of threads used by ``coordinates``, ``coordinate`` and ``signature``.

    0 restores the default: the environment variable ``DANTE_NUM_THREADS`` if
    set, otherwise all hardware threads.  Results do not depend on it.
    """
    _core.set_threads(int(threads))


def get_threads() -> int:
    """Number of threads evaluation will use."""
    return int(_core.get_threads())


def plan_cache_info() -> tuple[int, int]:
    """(number of cached configuration plans, number of memoised network plans)."""
    return tuple(_core.plan_cache_info())


def clear_plan_cache() -> None:
    """Drop every cached plan (they are rebuilt on demand)."""
    _core.clear_plan_cache()


def explain(cfg: Config, grid: Sequence[int]) -> str:
    """Plan summary for a configuration on a grid with the given numbers of intervals."""
    shape = tuple(int(s) + 1 for s in grid) + (max(cfg.channels, default=0) + 1,)
    return Engine(np.zeros(shape)).explain(cfg)


def cost_exponent(cfg: Config, grid: Sequence[int] | None = None) -> int:
    """Largest number of grid axes touched by one step of the compiled plan."""
    N = list(grid) if grid is not None else [64] * cfg.d
    pos, ch = _encode(cfg)
    return _core.plan_summary(cfg.d, pos, ch, N)[0]
