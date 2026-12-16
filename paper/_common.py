"""Shared helpers for the verification scripts: a check registry and a report."""
from __future__ import annotations

import sys
import time

_results: list[tuple[str, bool]] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    _results.append((label, bool(ok)))
    mark = "ok " if ok else "FAIL"
    print(f"  [{mark}] {label}" + (f"  ({detail})" if detail else ""), flush=True)


def section(title: str) -> None:
    print(f"\n{title}\n" + "-" * len(title), flush=True)


def finish(t0: float) -> None:
    bad = [l for l, ok in _results if not ok]
    print(f"\n{len(_results) - len(bad)}/{len(_results)} checks passed in {time.time() - t0:.1f}s")
    if bad:
        print("FAILED:", *bad, sep="\n  ")
        sys.exit(1)
