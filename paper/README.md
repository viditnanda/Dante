# Verification scripts for *Iterated cubical integrals*

Theorem numbers refer to version 6 of the manuscript.

Each script prints its checks and exits nonzero if any fails. All arithmetic
is exact (rationals), except the rank computations in `verify_scalar_rank.py`,
which work modulo the prime 2^61 − 1; a full rank modulo p implies a full rank
over Q.

| Script | Supports |
|---|---|
| `verify_counts.py` | Basis dimensions and the closed formula (Theorem 2.3); the Hilbert series; the table of directional indices; Witt-type generator counts (Section 3); the perfect-matching subalgebra (Corollary 3.7). |
| `verify_effective.py` | The explicit grid of Proposition 3.5: the exact rank of the Jacobian of the truncated signature in the increments reaches the dimension of the character variety on a grid no larger than the bound, and never exceeds it. |
| `verify_ars_shuffle.py` | The two-parameter shuffle product in the convention of arXiv:2610.16724v1 (Remark 3.6): the printed formula fails on a bump example and on random data, and the corrected one holds. |
| `verify_ownership.py` | Dimensions of the ownership complex on the square for k ≤ 4; its Euler characteristic equals the labelled basis dimension, and its degree-zero part is spanned by single-ownership diagrams (Theorem 4.3, Theorem A(ii)). |
| `verify_ownership_chain.py` | The ownership resolution at chain level: it builds the cellular boundary maps on closed decorations, checks ∂² = 0, and computes all ranks exactly over Q for k ≤ 4. The zeroth homology is 3, 18, 192, 3336 and all higher homology vanishes (Theorem 4.3). Written independently of Dante. |
| `verify_scalar_rank.py` | Order-r arrangement integrals span the corner algebra: r = 1 on the square, scalar d = 3 up to degree 3, and r = 2 for d = 3, 4. Rank deficits occur exactly when 2r < d (Theorem 5.1, Theorem A(iii)). For d = 3 with two channels, exactly one dimension is missing in degree two. |
| `verify_grid.py` | The exact grid formula (Proposition 8.1, Theorem D(i)) against an independent strict-sum/refinement oracle; refinement invariance; shuffle and diagonal Chen identities on interpolants for d = 2, 3; strict and exact pattern sums related by refinement, for all 24 patterns of length four. |
| `verify_patterns.py` | The length-four dichotomy (Theorem 9.5, Theorem D(ii)): quadratic formulas for the eight easy patterns; for the sixteen hard ones, the four-cycle form, the dyadic matrix-product algorithm and the reverse reduction from an arbitrary weighted four-cycle (Lemmas 9.1–9.3). |
| `verify_exact_middle.py` | Exact integration of the length-four patterns (Lemma 9.6, Corollary 9.7): the exact sum is the ordered middle-level sum of half-weighted cumulative sums plus tied terms, and half-weighted sums invert, so an arbitrary four-cycle is one exact pattern sum on a grid of the same size. This checks the identities, not the running time of the tie corrections. |

The test `tests/test_arrangement.py` checks, exactly, the expansion of
arrangement integrals in the corner-face basis (Lemma 2.2), the action of the
reflections of the cube described in Section 2, and Green's theorem for the
Jacobian integral.

`run_all.py` runs every script; `--quick` shortens the largest computations.
