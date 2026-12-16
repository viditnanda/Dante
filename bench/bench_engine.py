"""Timings of the compiled engine (single thread).

Usage:  python bench/bench_engine.py [--large]
"""
import sys
import time

import numpy as np

import dante
from dante import Config


def walk(rng, shape):
    """A random field with independent mixed increments (rough image-like data)."""
    X = rng.normal(size=shape)
    for ax in range(len(shape) - 1):
        X = X.cumsum(axis=ax)
    return X


def main():
    rng = np.random.default_rng(0)
    sizes = (128, 256, 512, 1024) if "--large" in sys.argv else (128, 256, 512)
    cases = [("1234 (easy)", Config(["abcd", "abcd"])), ("2143 (easy)", Config(["abcd", "badc"])),
             ("2413 (hard)", Config(["abcd", "cadb"])), ("1324 (hard)", Config(["abcd", "acbd"])),
             ("ac|bc (partial)", Config(["ac", "bc"]))]
    print(f"{'coordinate':<18}" + "".join(f"{f'N={N}':>12}" for N in sizes))
    rows = {name: [] for name, _ in cases}
    for N in sizes:
        eng = dante.Engine(walk(rng, (N + 1, N + 1, 1)))
        for name, c in cases:
            eng.coordinate(c)  # plan once
            t = time.perf_counter()
            eng.coordinate(c)
            rows[name].append(time.perf_counter() - t)
    for name, ts in rows.items():
        print(f"{name:<18}" + "".join(f"{t:>11.3f}s" for t in ts))

    print("\nfull truncated signatures")
    for d, N, depth in [(2, 256, 3), (2, 256, 4), (3, 32, 2), (3, 32, 3), (4, 12, 2)]:
        X = walk(rng, (N + 1,) * d + (1,))
        t = time.perf_counter()
        s = dante.signature(X, depth)
        print(f"  d={d} N={N} depth {depth}: {len(s):>5} coordinates in {time.perf_counter() - t:.2f}s")


if __name__ == "__main__":
    main()
