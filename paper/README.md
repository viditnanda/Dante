# Verification scripts for *Iterated cubical integrals*

Theorem numbers refer to version 4 of the manuscript.

Each script prints its checks and exits nonzero if any fails. All arithmetic
is exact (rationals), except the rank computations, which work modulo the
prime 2^61 − 1. A full rank modulo p implies a full rank over Q.

| Script | Supports |
|---|---|
| `verify_counts.py` | Basis dimensions and the closed formula (Theorem 2.3); the Hilbert series; the table of directional indices; Witt-type generator counts; the perfect-matching subalgebra. |
| `verify_ownership.py` | Dimensions of the ownership complex O_j on the square for k ≤ 4. Its Euler characteristic equals the labelled basis dimension, and O_0 is the space of single-ownership diagrams (Theorem A(i)). |
| `verify_scalar_rank.py` | Order-r arrangement integrals span the corner algebra: r = 1 on the square, scalar d = 3 up to degree 3, and r = 2 for d = 3, 4. Rank deficits occur when 2r < d (Theorem A(ii) and its sharpness). For d = 3 with two channels, exactly one dimension is missing in degree two. |
| `verify_grid.py` | The exact grid formula against an independent strict-sum/refinement oracle; refinement invariance; shuffle and diagonal Chen identities on interpolants for d = 2, 3; strict and exact pattern sums related by refinement, for all 24 patterns of length four (Theorem C(i)). |
| `verify_patterns.py` | The length-four dichotomy (Theorem C). It checks that the eight easy patterns have quadratic formulas. For the sixteen hard patterns it checks the four-cycle form, the dyadic matrix-product algorithm and the reverse reduction from an arbitrary weighted four-cycle (Lemmas 9.1–9.3, Theorem 9.5). |
| `verify_exact_middle.py` | Exact integration of the length-four patterns (Lemma 9.6, Corollary 9.7): with levels written as (grid index, position), each core position lies in one array, the exact sum is the ordered middle-level sum of half-weighted cumulative sums plus tied terms, and half-weighted sums invert so that an arbitrary four-cycle is one exact pattern sum on the same-size grid. |
| `verify_ars_shuffle.py` | The two-parameter shuffle product in the convention of arXiv:2610.16724 (Remark 3.6): their printed formula fails on a bump example and on random data, and the corrected one holds. |

`run_all.py` runs them in sequence; `--quick` skips the largest rank computations.
