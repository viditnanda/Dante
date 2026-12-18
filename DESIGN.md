# Dante — design document

Draft 0.3 · 9 December 2026 · MIT licence · M0 and M1 complete · Python package `dante_sig`, import name `dante`

Dante computes the cubical signature of multilinear interpolants of grid data on the d-cube, in every parameter dimension d. The integrals are computed exactly, not discretised. Its reference companion, **Virgil**, is a pure-Python exact implementation used as a test oracle and as the paper's supplementary verification code. Virgil ships inside the package as `dante.virgil`.

---

## 1. Scope

**What it does.** Grid data X on a tensor-product grid in [0,1]^d with values in R^n determines a unique continuous multilinear interpolant. Dante evaluates the corner-face integrals of that interpolant, together with their linear images (other signatures), exactly up to floating-point or rational arithmetic.

**What nobody else does.**
- Arbitrary parameter dimension d. Images, video, voxels and spatiotemporal volumes are all the same code.
- The full corner-face algebra: partial matchings and their higher-dimensional analogues, not only perfect matchings or Jacobian minors.
- Every algebraic identity of the smooth theory holds on the nose: shuffle, diagonal Chen, Stokes relations among directional coordinates, and reparametrisation invariance. This is what exact integration of the interpolant buys over discretised derivatives.
- A planner that knows the complexity theory. Each coordinate is compiled to a contraction plan built from cumulative sums and matrix products, and the planner reports its cost exponent.

**Supported envelope.**

| | Full truncation | Selected coordinates |
|---|---|---|
| d = 2 | degree ≤ 5 (6 with patience) | any degree |
| d = 3 | degree ≤ 3 (4 selectively) | any degree |
| d ≥ 4 | degree ≤ 2 | low degree, chosen families |

Scalar configuration counts, before the factor n^k for channels:

| d | k=1 | k=2 | k=3 | k=4 | k=5 |
|---|---|---|---|---|---|
| 2 | 3 | 9 | 32 | 139 | 729 |
| 3 | 7 | 55 | 624 | 10,790 | 277,605 |
| 4 | 15 | 297 | 10,618 | 733,007 | 9.3×10⁷ |

**Non-goals for v1.** Rough or stochastic data; GPU backend (planned for later; the kernels are dense array operations, so it is a natural extension).

---

## 2. Mathematical conventions

**Input.** One public convention: an array of vertex values of shape `(N_1+1, …, N_d+1, n)`, optionally with a leading batch axis. Pixels and voxels are vertex samples of the interpolant. Index 0 along each axis is the distinguished corner, so the user changes corner by flipping axes. No grid spacing is accepted, because coordinates depend only on the order of grid levels. This is reparametrisation invariance, and the documentation should say so.

**Corner fields.** For each nonempty S ⊆ [d], the face array `Δ_S X` has shape `(N_c for c in S) × n`. It is the mixed |S|-fold finite difference of X restricted to the face where coordinates outside S have index 0. Total storage is at most `(N+1)^d · n`. These are computed once per input and are the only data the kernels touch.

**Advanced entry point.** `dante.FaceArrays` accepts corner fields directly, bypassing differencing. This serves data that are already derivatives (for example measured gradients), and it avoids amplifying noise through d-fold differences. The helper `dante.from_density(W)` treats W as the density of the full mixed derivative, with every lower face field set to zero. It is documented as putting the user in the perfect-matching regime, since every coordinate with a point not active in all directions then vanishes.

**Coordinate.** For a configuration D, the coordinate is a sum over weakly increasing index lists in each direction. Each point contributes the entry of its face array at its box. Each run of b equal indices in one direction contributes weight 1/b!. This is the exact grid formula of the paper.

---

## 3. Configurations

**Representation.** A configuration of degree k is
- k points, each carrying a channel, and
- d words, one per direction, over the alphabet of points, with each point appearing at most once in each word and in at least one word.

A point's active set is the set of directions whose word contains it. For d = 1 a configuration is literally a word, so Dante reduces to the path signature of the piecewise-linear path. For d = 2 it is a partial matching between two ordered lists.

```python
cfg = dante.Config(orders=["ac", "bc"], channels={"a": 0, "b": 1, "c": 0})
# a: horizontal only (bottom edge), b: vertical only (left edge),
# c: both (interior) — the coordinate of the opening example
dante.Config.parse("ac|bc ; a0 b1 c0")   # string form, same object
```

**Canonical form.** Relabelling points does not change the integral. Because the symmetric group acts freely, each point is determined by its tuple of positions: for each direction, its position in that word, or "absent". Sorting points by (position tuple, channel) therefore gives a canonical labelling in O(k log k) time, with no search over k! relabellings. Configurations hash and compare by canonical form.

**Enumeration.** `dante.configs(d, k, n=1, family=None)` enumerates canonical configurations of degree k. Families include `"all"`, `"perfect"` (every point active in every direction), `"active=S"`, and user predicates. The test suite checks the counts against the paper's closed formula.

**Interoperability.** Converters for d = 2 perfect matchings ↔ the pairs (w, τ) of Améndola–Riffo–Schmitz, and Jacobian-minor indices ↔ the coordinates of Giusti–Lee–Nanda–Oberhauser.

---

## 4. Evaluation engine

### 4.1 Weak orders reduce to strict contractions

Write each direction's word as a sequence of consecutive nonempty blocks, where a block means "these levels share a grid index". There are ∏_c 2^{p_c − 1} such block patterns.
- Each block becomes a single variable and contributes weight 1/|block|!.
- Distinct blocks are strictly ordered.
- Points whose variables coincide in every direction they share multiply pointwise.

So the weak sum of D is a weighted sum of strict contractions of merged networks. A merged network is not itself a configuration, since its factors can be pointwise products of fields. However, it is canonicalisable, and the same merged network arises from many configurations. Merged networks are therefore cached globally. This is the main source of sharing (§4.4).

An older route (in v3 of the paper), which extracts the leading coefficient of a polynomial in the refinement factor, is numerically unstable. Only Virgil uses it, as an independent oracle. From v4 the paper handles ties exactly as the engine does, through positions within grid intervals (Lemma 9.6).

### 4.5 Threads

`evaluate_many` (cpp/src/evaluate.cpp) splits a call into units: one configuration evaluated on its own, one colour-batched group of a shape, or, in d = 1, the whole Chen signature of an input. Shapes not yet planned are planned in parallel; execution runs in parallel over the inputs of a batch when there are at least as many inputs as threads, and otherwise over the units of each input, largest estimated cost first. A plain pool of `std::thread`s pulls work from an atomic counter (no TBB dependency), and the first exception raised in a worker is rethrown in the caller. Every unit writes its own outputs and runs single-threaded internally, so results are bitwise independent of the number of threads (checked in the C++ tests on 72,953 values, 1 vs 8 threads; CI also runs the C++ tests under ThreadSanitizer). Calls with little work stay on one thread. Thread count: `dante.set_threads`, `DANTE_NUM_THREADS`, default all hardware threads.

### 4.1b The weak four-cycle

The hard patterns used to pay for ties twice: of the 64 block networks of a degree-4 perfect matching, 16 keep the four-cycle core (every merge of an outer level into a core level) and each is a full N³ kernel call. The weak network instead runs to the core x < y, u < v with polynomial ties and splits the lexicographic sum by cell indices:

1. j_x < j_y and j_u < j_v: the positions are free, so each matrix is integrated over its two positions and one ordinary ordered four-cycle is evaluated. This factorisation needs each core level's position polynomial to sit in one matrix only; the outer eliminations produce exactly that, and otherwise the planner falls back to block networks.
2. j_x = j_y, j_u < j_v: per row, E(u) = ∫ A D dp_u and F(v) = ∫ C B dp_v are polynomials in (p_x, p_y); a prefix sum over u and the triangle integral ∫∫_{p_x < p_y} p_x^m p_y^n = 1/((m+1)(m+n+2)) finish it in O(N² K).
3. j_x < j_y, j_u = j_v: the same with the roles of the directions exchanged.
4. Both equal: one cell, two triangle integrals.

The kernel itself streams v for each x with the inner loop over a block of y (operands transposed), and is compiled twice with run-time dispatch to an AVX2 clone where the toolchain supports it. 2413 at N = 1024 went from 12.1 s (16 scalar kernel calls plus 48 quadratic networks) to 1.1 s.

### 4.1a One weak network with polynomial ties (default for ≥ 16 block networks)

The block patterns can be avoided altogether. Write a point's coordinate along direction c as (j, u): the cell index j and the position u ∈ [0, 1) inside the cell. Consecutive levels of a word are ordered lexicographically, (j_a, u_a) < (j_b, u_b), so equal cell indices are allowed and resolved by the u's. Every corner field is constant on cells, so nothing but the order depends on the u's, and the exact grid formula is the integral over them.

Contract the finest network (one variable per level) in any elimination order. Eliminating a level x with lower neighbour lo and upper neighbour hi gives, for fixed values of the other indices,

G(j_lo, j_hi) = [j_lo < j_hi] ( Σ_{j_lo < j < j_hi} I(j) + A(j_lo) + B(j_hi) ) + [j_lo = j_hi] C(j_lo),

where p is the product of the operands at cell j of x and I, A, B, C are its integrals in u_x over [0, 1], [u_lo, 1], [0, u_hi] and [u_lo, u_hi]. The results are polynomials in the neighbours' u's, so intermediates carry a small block of polynomial coefficients after their grid axes. Each of I, A, B, C is a fixed sparse map on coefficients (u_x^r integrates to 1/(r+1), or shifts the exponent of u_lo or u_hi by r+1), computed at compile time. The new order edge lo < hi carries the rest of the lexicographic constraint, including u_lo < u_hi when j_lo = j_hi. The 1/b! weights appear automatically; the degree in each u is at most p_c − 1. Linearity lets the kernel take prefix sums of the raw products first and apply each map O(n) times per row.

This replaces ∏_c 2^{p_c − 1} networks by one whose intermediates are larger by the polynomial factor. Measured (one thread, two-core machine, timings noisy to about ±30%): with 4–8 block networks the block patterns are as fast or faster; from 16 on the weak network wins: 2–3× for chain words of lengths 3–4, 6.3× for length 4 at N = 1024 (where the block networks also thrash the cache), 1.4× for the full degree-3 truncation in d = 3 and 2.5× in d = 4. The planner therefore uses the weak network when ∏_c 2^{p_c − 1} ≥ 16 (`PlannerOptions::weak_min_networks`), unless the plan of the finest network ends with the four-cycle kernel, which needs strict orders; those configurations keep the block patterns until the four-cycle kernel is generalised.

Checks: a prototype in exact arithmetic agreed with Virgil on 4,293 (configuration, random elimination order) pairs in d = 1, 2, 3; the C++ test compares the weak and block strategies on every configuration of degree ≤ 5 (d = 1), ≤ 4 (d = 2), ≤ 3 (d = 3) and ≤ 2 (d = 4).

### 4.2 Strict contraction networks (the IR)

- **Variables:** grid levels, each with a direction and therefore a range of N_c values.
- **Factors:** dense arrays over sets of variables. These are face arrays, their pointwise products, and intermediates.
- **Order constraints:** a strict chain on the variables of each direction. These are not stored as arrays. They are bare indicators, eliminated by cumulative sums.

### 4.3 Planner and kernels

**Kernels.**
- **K1** Pointwise product and broadcast.
- **K2** Strict prefix or suffix cumulative sum along an axis, optionally compensated or pairwise for accuracy.
- **K3** Reduction (full or partial sum).
- **K4** GEMM: a contraction of two factors over one shared variable.
- **K5** The ordered four-cycle kernel: Σ over x<y and u<v of A(x,u)C(x,v)B(y,v)D(y,u), via dyadic decomposition of both order constraints into GEMM blocks.

**Cost model.** Eliminating variable x costs N^e, where e is the number of neighbours of x plus one, minus one more if x has a chain neighbour y that occurs in no other factor of x. In that case the sum over x is a cumulative sum. Under this model:

| d = 2 degree | Configurations | Exponent 2 | Exponent 3 |
|---|---|---|---|
| ≤ 3 | all | all | none |
| 4 | 139 | 123 | 16 |
| 5 | 729 | 457 | 272 |

The 16 cubic configurations at degree 4 are exactly the hard perfect matchings of the length-4 dichotomy. Each is an ordered four-cycle after cumulative sums, and so goes to K5. Exponent 3 at degree 5 is an upper bound from this model only. The planner will also look for K5 subproblems there.

**Planning.**
- Small networks (≤ 12 variables): exhaustive memoised search over elimination orders, minimising total cost and then peak memory.
- Larger networks: min-degree heuristic.
- Elimination steps of matrix-product shape are routed to K4. Ordered four-cycles are routed to K5.

### 4.4 Plans as data and global sharing

A **plan** is a small straight-line program of kernel calls on named intermediates. Plans are compiled once per (set of requested coordinates, d, grid shape) and reused across every input in a batch. They are serialisable and inspectable:

```python
dante.explain(cfg, d=2)   # plan, cost exponent, peak memory per input
```

When the whole truncated signature is requested, the planner builds one DAG for all coordinates and merges identical subcomputations by canonical hashing. These include cumulative sums of each face array, merged networks (§4.1), and partial contractions shared by configurations with common sub-structure. This is the analogue of prefix sharing for path signatures. There is no Chen-type streaming along an edge, and the paper's edge-gluing obstruction proves that none with finite-dimensional state exists. So contraction with sharing is the right architecture, not an implementation shortcut.

---

## 5. Parallelism

There are three nested levels:
1. **Batch:** independent inputs.
2. **DAG tasks:** coordinates and shared intermediates. Distinct configurations, including distinct permutations, are independent once their shared inputs exist. At d = 2, degree 4 with three channels there are about 11,000 coordinates, each costing N² to N³ operations, so the granularity is good.
3. **Within kernels:** cumulative sums by row or column, threaded GEMM, and independent dyadic blocks in K5.

**Scheduler.** A task graph (TBB flow graph, with an OpenMP-tasks fallback).
- When level 1 or 2 is wide, BLAS runs single-threaded to avoid oversubscription.
- When it is narrow (one large input, few coordinates), BLAS gets the cores.

Intermediates are reference-counted and freed eagerly. The planner reports peak memory, and the scheduler respects a user memory cap.

**Reproducibility.** A deterministic mode fixes reduction orders, so results are bitwise reproducible across thread counts.

---

## 6. Arithmetic

**Floating-point error.** The rounding error of a coordinate of degree k is controlled by the variation scale ∏ (Σ|increments|)^k/k!, as in the stability estimate. It is not controlled by the value, which can be far smaller. This is the same behaviour as path signatures computed by Chen's identity. The tests use this scale. Compensated cumulative sums will tighten the constant.

- `float64` (default) and `float32`. Compensated cumulative sums are available, because prefix sums of increments accumulate error linearly in N.
- **Exact mode:**
  - Integer or rational input uses GMP rationals (or integers with a common denominator, since every weight divides (k!)^d) and exact accumulation.
  - It is intended for verification and for users who need identities exactly.
  - It is slower, but uses the same plans.

---

## 7. Transforms (linear images and structure)

Each of these is a precomputed sparse rational matrix, or a Hopf-algebraic operation, applied after evaluation:
- **Directional coordinates** (Horozov's first-derivative integrals) via the expansion matrix.
- **Jacobian signature** (Giusti–Lee–Nanda–Oberhauser) in any d.
- **Image signature** (Diehl–Ebrahimi-Fard–Harang–Tindel): the perfect-matching subfamily.
- **Multiplicative surface signature and its logarithm** (Chevyrev–Diehl–Ebrahimi-Fard–Tapia), weight by weight.
- **Paired boundary path signatures** and prefix clocks (the reconstruction section).
- **Diagonal concatenation:** signatures of X⋄Y from those of X and Y (coproduct).
- **Later:** polynomial generators and log-coordinates via the Hopf structure.

**Gradients (v1).** Plans are straight-line programs of multilinear kernels, so each plan has a reverse-mode adjoint plan:
- K1: pointwise products, with the usual adjoints;
- K2: a strict prefix sum's adjoint is the strict suffix sum;
- K4: GEMM's adjoints are GEMMs;
- K5: the four-cycle's partial derivatives are ordered matrix products masked by the same dyadic blocks.

The vertex-value gradient applies the transpose of the finite differences that produce the face arrays. By Baur–Strassen, gradients cost a constant multiple of evaluation, which is the same theorem used in the paper's lower bound. The planner emits forward and adjoint plans together and keeps the intermediates the adjoint needs, subject to the memory cap, with recomputation as the fallback. v1 ships a PyTorch `autograd.Function` wrapping both C++ plans; JAX (`custom_vjp`) follows. Gradient tests compare against finite differences in float64 and against exact rational derivatives in Virgil.

---

## 8. Python API (sketch)

```python
import dante

S = dante.signature(X, depth=4)                 # X: (N1+1, ..., Nd+1, n) or batched
S[cfg]                                           # one coordinate
S.to_array(order="canonical")                    # dense vector, documented ordering
S.configs                                        # the index set

dante.coordinates(X, cfgs)                       # selected coordinates
dante.signature(X, depth=3, family="perfect")
dante.signature(X, depth=4, exact=True)          # rationals

dante.jacobian_signature(X, depth=2)
dante.image_signature(X, depth=3)
dante.surface_signature(X, weight=4, log=True)

dante.explain(cfg, d=3)
dante.configs(d=3, k=2, n=2)
```

The C++ API mirrors this with plans exposed explicitly (`Plan`, `Executor`, `FaceArrays`).

---

## 9. Repository, build, packaging

- **Language and build:** C++20 core, header-light, built with CMake.
- **Bindings and packaging:** nanobind bindings; `scikit-build-core` packaging; `cibuildwheel` wheels for Linux, macOS (Accelerate) and Windows.
- **Dependencies:** BLAS required (OpenBLAS / MKL / Accelerate); TBB and GMP optional at build time.
- **Layout:** `cpp/` (core, kernels, planner), `python/dante/`, `virgil/`, `tests/`, `bench/`, `paper/` (scripts reproducing every number, table and figure in the paper).
- **Hosting:** GitHub (`viditnanda/dante`) and the Oxford papers page, alongside Perseus and Helmer.

---

## 10. Virgil and testing

**Virgil.** Pure Python using `fractions.Fraction`, with two independent oracles:
1. Brute force over all index lists with factorial weights, straight from the definition.
2. Strict sums on refined grids plus interpolation of the leading coefficient (the strict-to-weak reduction).

Virgil also carries the paper's verification scripts:
- the ranks of the expansion matrices (Theorem A(i) and (ii) data);
- the Euler characteristics of the ownership complex;
- the four-cycle reduction for all 16 hard patterns;
- the closed-form counts.

**Test families** (all run in exact mode, and in floating point with tolerances):
- Enumeration counts against the closed formula, for d ≤ 4.
- Agreement with Virgil on random small grids, for d ≤ 3 and k ≤ 4.
- Shuffle identities and diagonal Chen.
- Stokes relations among directional coordinates computed on the same interpolant.
- **Refinement invariance.** Subdivide the grid by inserting the interpolant's own values. Every coordinate must be unchanged. This is a sharp test of the weak-order weights.
- Reflection actions and coordinate permutations.
- **Closed forms:**
  - d = 1 against a standard path-signature library on piecewise-linear paths;
  - separable product maps, where coordinates factor;
  - the opening example (value 1/36 for the smooth map, approximated under refinement).
- Planner property tests: every plan, executed in exact mode, equals the unplanned brute-force contraction.

---

## 11. Benchmarks for the paper

- **B1 Identity preservation.** Shuffle and Stokes residuals as functions of N, for Dante against a naive discretisation (cell-centred first-derivative differences). Dante is at rounding level; the naive scheme does not converge to zero residual at fixed N.
- **B2 Complexity classes.** Time against N for representative coordinates: quadratic patterns, hard four-patterns via K5 (GEMM) and via the cubic loop, for d = 2 and 3. This shows the dichotomy empirically.
- **B3 Full truncations.** Time and memory against depth and d, and parallel speedup against cores.
- **B4 Cross-checks.** Agreement with existing d = 2 implementations on the perfect-matching subfamily, at small sizes.

---

## 12. Milestones

- **M0** ✅ Virgil, configuration enumeration and canonical forms, and verification scripts.
- **M1** ✅ Strict engine: block networks, planner (exhaustive ≤ 11 levels, greedy above), cumulative-sum kernels, general d, `float64`, single thread. The streaming form of K5 (O(N³) work, O(N²) memory) was brought forward from M3. Without it the hard degree-4 coordinates built N³ arrays and took 82 s at N = 512; with it they take 1.4 s.
- **Item 1 (pre-release)** ✅ Process-wide plan cache keyed by uncoloured configuration and grid shape, memoised network planning, compiled plans with reusable scratch buffers, `batch=True`.
- **Item 2 (pre-release)** ✅ One weak network with polynomial ties (§4.1a).
- **Item 3 (pre-release)** ✅ Sharing across colourings: every point gets a channel variable that is never eliminated, so one contraction of an uncoloured shape gives all n^k colourings (used when ≥ 1/4 of them are requested, if no part needs the four-cycle kernel and the largest intermediate stays under `batch_max_doubles`). In d = 1 the Chen recursion replaces the engine for whole signatures. Configurations cross into C++ as one packed int32 array, and `signature` caches its configuration lists.
- **Item 4 (pre-release)** ✅ Weak four-cycle and a vectorised kernel (§4.1b). Classical BLAS was rejected: the dyadic matrix-product route costs N³ log N with classical products, against N³ for the streaming kernel; the exponent ω needs fast matrix multiplication.
- **Item 6 (pre-release), measured and shelved.** Memory layout is not where the d ≥ 3 time goes: the heaviest weak steps carry up to 27 polynomial coefficients per cell (three in-cell positions of degree 2). Two remedies were built and measured, and neither is merged. (i) Splitting some directions into block networks and keeping the others weak (per-direction strict edges in the weak compiler; correct on 52,494 forced plans) never beat the better of all-weak and all-blocks in aggregate. (ii) An exhaustive search over all 9! elimination orders of the three slowest d = 3 shapes found orders with only 1.1–2.2× less estimated work than the planner's, too little to pay for a polynomial-aware search over the ~10⁴ shapes of a d = 4 truncation. The d ≥ 3 cost per core is close to what exact tie handling costs.
- **Item 5 (pre-release)** ✅ Threads (§4.5).
- **M2** Merged-network cache and global DAG sharing (across shapes; partly superseded by item 3). Measured priority: a perfect matching of degree 4 has 64 block networks. Most of them reappear across configurations, and they dominate the cost of full truncations (183 coordinates at 256² take 3.9 s).
- **M3** Dyadic GEMM form of K5 (exponent ω), BLAS when available, and K5 with batch axes for hard cores inside larger networks (degree ≥ 5).
- **M4** Parallel scheduler, memory cap, deterministic mode.
- **M5** Exact mode.
- **M6** Adjoint plans, PyTorch layer, gradient tests.
- **M6b** Transforms (§7), including their adjoints, which are transposes of sparse matrices.
- **M7** Packaging, documentation, wheels.
- **M8** Benchmarks B1–B4 and the paper scripts.

## 13. Decisions taken

1. **Licence:** MIT.
2. **Gradients:** in v1 (§7, M6).
3. **Virgil:** ships in the package as `dante.virgil`.
4. **Input:** vertex values are the one public convention. Corner fields can be supplied directly through `FaceArrays`, and `from_density` is a documented convenience.
