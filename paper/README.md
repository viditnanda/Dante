# Verification scripts for *Iterated cubical integrals*

Each script prints its checks and exits nonzero if any fails. All arithmetic
is exact (rationals), except the rank computations, which work modulo the
prime 2^61 − 1. A full rank modulo p implies a full rank over Q.

| Script | Supports |
|---|---|
| `verify_counts.py` | Basis dimensions and the closed formula (Theorem 2.4); the Hilbert series; the table of directional indices; Witt-type generator counts; the perfect-matching subalgebra. |
| `verify_ownership.py` | Dimensions of the ownership complex O_j on the square for k ≤ 4. Its Euler characteristic equals the labelled basis dimension, and O_0 is the space of single-ownership diagrams (Theorem A(i)). |
| `verify_scalar_rank.py` | Order-r arrangement integrals span the corner algebra: r = 1 on the square, scalar d = 3 up to degree 3, and r = 2 for d = 3, 4. Rank deficits occur when 2r < d (Theorem A(ii) and its sharpness). For d = 3 with two channels, exactly one dimension is missing in degree two. |
| `verify_grid.py` | The exact grid formula against an independent strict-sum/refinement oracle; refinement invariance; shuffle and diagonal Chen identities on interpolants for d = 2, 3; strict ↔ exact pattern-sum reductions for all 24 patterns of length four. |
| `verify_patterns.py` | The length-four dichotomy (Theorem C). It checks that the eight easy patterns have quadratic formulas. For the sixteen hard patterns it checks the four-cycle form, the dyadic matrix-product algorithm and the reverse reduction from an arbitrary weighted four-cycle. |

`run_all.py` runs them in sequence; `--quick` skips the largest rank computations.
