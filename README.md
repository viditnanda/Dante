# Dante

Iterated cubical integrals of grid data, in every parameter dimension.

Dante computes the *cubical signature* of the multilinear interpolant of grid
data on the d-cube: images (d = 2), video and voxels (d = 3), and
spatiotemporal volumes (d = 4). The integrals are evaluated exactly, not by
discretising derivatives, so every algebraic identity of the smooth theory
holds on the nose. These include the shuffle identities, diagonal Chen,
Stokes relations and reparametrisation invariance.

The index set is simple to state. A coordinate of degree k is given by k
points, each with a channel, and d words over those points: one word for
each direction. Every point appears at most once in each word and in at
least one word. When d = 1 this is a word, and the coordinate is Chen's
iterated integral.

```python
import numpy as np
import dante
from dante import Config

X = np.random.default_rng(0).normal(size=(257, 257, 3))   # vertex values on a 256x256 grid, 3 channels
S = dante.signature(X, depth=3)                            # {Config: float}, compiled engine
cfg = Config(["ac", "bc"], {"b": 1})                       # boundary, boundary, interior
dante.coordinate(X, cfg)
print(dante.explain(Config(["abcd", "cadb"]), grid=[256, 256]))   # the plan for the 2413 coordinate

dante.virgil.coordinate(X.round().astype(int), cfg)        # exact rational reference value

Xs = np.random.default_rng(1).normal(size=(64, 33, 33, 3)) # a batch of 64 inputs on the leading axis
F = dante.coordinates(Xs, list(S), batch=True)             # shape (64, len(S)), planned once
```

## Status

Milestones M0 and M1 of [DESIGN.md](DESIGN.md) are done.

**Compiled engine (C++20, nanobind).** It runs in any parameter dimension and single-threaded.
- Ties between equal grid indices are handled by one weak network whose intermediates carry polynomials in the in-cell positions (DESIGN §4.1a); configurations with fewer than 16 block patterns use the weighted sum of strict block networks instead. Hard patterns finish with a weak four-cycle: one vectorised ordered four-cycle on integrated matrices plus three quadratic tie corrections (DESIGN §4.1b).
- Each network is planned by an exhaustive memoised search over elimination orders (greedy for large networks) and executed with cumulative-sum kernels.
- Ordered four-cycles go to a streaming kernel that uses O(N²) memory.
- Plans are cached for the whole process, keyed by the uncoloured configuration and the grid shape, so all colourings of a shape share one plan; planning of individual networks is memoised as well (`dante.plan_cache_info`, `dante.clear_plan_cache`).
- Each plan is compiled once into a fixed sequence of steps with precomputed strides, and executed with reusable scratch buffers.
- `coordinates`, `coordinate` and `signature` take `batch=True` for a leading batch axis; the whole batch is evaluated in one call to the compiled core.
- When at least a quarter of the colourings of a shape are requested (always the case for `signature`), all n^k of them are computed in one contraction with a channel axis per point, within a memory cap.
- Evaluation uses all hardware threads by default (`dante.set_threads(k)` or the environment variable `DANTE_NUM_THREADS` to change it); results do not depend on the number of threads.
- In parameter dimension one the interpolant is the piecewise-linear path and Chen's identity is exact, so whole signatures are computed by the classical segment-exponential recursion with Horner's rule (`dante._core.chen_signature`).
- `dante.explain` shows a plan and its cost exponent.

**Python layer (M0):**

- `dante.Config`, `dante.configs` and `dante.count` provide configurations, canonical forms and enumeration.
- Grid utilities: corner (face) arrays, refinement, diagonal concatenation and `from_density`.
- **Virgil** (`dante.virgil`) is the exact pure-Python reference implementation. It provides:
  - two independent evaluators;
  - the shuffle product and the diagonal coproduct;
  - weighted pattern sums with the length-four dichotomy algorithms;
  - expansion ranks and ownership-complex dimensions.

Next are sharing across coordinates (M2), the dyadic matrix-product four-cycle kernel (M3), threads (M4), exact mode (M5) and gradients (M6).

`python bench/bench_engine.py` prints timings.

## Tests and paper verification

```
pip install -e .[test]     # builds the C++ extension (CMake >= 3.20, a C++20 compiler)
pytest
python paper/run_all.py
```

The core can also be built and tested without Python:
`cmake -S . -B build && cmake --build build && ctest --test-dir build`.

The scripts in `paper/` reproduce every computational claim in the paper
*Iterated cubical integrals*; see `paper/README.md`.

## Licence

MIT. Copyright (c) 2026 Vidit Nanda.
