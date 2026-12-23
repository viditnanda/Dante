# Dante

Iterated cubical integrals of grid data, in every parameter dimension.

Dante computes the iterated integrals of the multilinear interpolant of grid
data on the d-cube: images (d = 2), video and voxels (d = 3), and
spatiotemporal volumes (d = 4). It is the software companion to the paper
*Iterated cubical integrals*. The integrals are evaluated exactly, not by
discretising derivatives, so every algebraic identity of the smooth theory
holds to rounding error: the shuffle identities, diagonal Chen, Stokes
relations and reparametrisation invariance.

```
pip install dante_sig
```

## What it computes

An **arrangement integral** places k points in the cube. In each direction a
point either owns a free coordinate level or has its coordinate tied to 0, to
1, or to another point's level; the free levels in each direction are ordered,
and each is owned by exactly one point. Each point is differentiated once in
every direction it owns, and the product of these derivatives is integrated
over the free levels. Jacobian minors, image signatures, boundary path
signatures and Chen's iterated integrals are all arrangement integrals or
linear combinations of them.

The arrangement integrals span an algebra with a canonical basis: the
**corner-face integrals**, in which each point carries the mixed derivative on
a face through the zero corner. A corner configuration of degree k is given by
k points, each with a channel, and d words over those points, one for each
direction; every point appears at most once in each word and in at least one
word. For d = 1 this is a word and the integral is Chen's; for d = 2 it is a
partial matching between two ordered lists. The collection of corner-face
integrals is the **cubical signature**.

```python
import numpy as np
import dante
from dante import CornerConfig, ArrangementIntegral

X = np.random.default_rng(0).normal(size=(257, 257, 3))   # vertex values on a 256 x 256 grid, 3 channels

# corner-face integrals
S = dante.signature(X, depth=3)                            # {CornerConfig: float}
cfg = CornerConfig(["ac", "bc"], {"b": 1})                 # boundary, boundary, interior
dante.coordinate(X, cfg)
print(dante.explain(CornerConfig(["abcd", "cadb"]), grid=[256, 256]))   # the plan for the 2413 coordinate

# any arrangement integral, e.g. the integral of X^0_s X^1_t over the square
A = ArrangementIntegral(["a", "b"], ties={"a": [None, "b"], "b": ["a", None]}, channels={"a": 0, "b": 1})
A.expand()                                                 # its exact corner-face expansion
A.evaluate(X)

# exact rational reference values
dante.virgil.coordinate(X[:9, :9].round().astype(int), cfg)

# batches on a leading axis are planned once
Xs = np.random.default_rng(1).normal(size=(64, 33, 33, 3))
F = dante.coordinates(Xs, list(S), batch=True)             # shape (64, len(S))
```

The `examples/` folder has three short scripts: the planar maps of the paper's
introduction, which no other surface signature separates; arrangement
integrals, Green's theorem and the reflections of the cube; and the length-four
dichotomy between quadratic and matrix-multiplication-hard coordinates.

## How it works

Each corner-face integral is compiled, once per grid shape, into a plan.

- **Ties.** Equal grid indices are handled by writing each level as a grid
  interval together with a position inside it. Intermediates of the
  contraction then carry polynomials in these positions, so one weak network
  replaces the sum over block decompositions.
- **Contraction.** Each network is planned by an exhaustive memoised search
  over elimination orders (greedy for large networks). Levels that meet the
  rest only through an order constraint are summed by cumulative sums.
- **Four-cycles.** Configurations that the paper shows to be as hard as matrix
  multiplication (sixteen of the twenty-four perfect matchings of degree four)
  finish with an ordered weighted four-cycle. A
  vectorised streaming kernel computes it with O(N³) work and O(N²) memory;
  the O(N^ω) algorithm of the paper is not implemented.
- **Sharing.** Plans are cached for the whole process by uncoloured shape and
  grid, and all colourings of a shape are contracted together when many are
  requested.
- **Threads.** Evaluation uses all hardware threads by default
  (`dante.set_threads(k)` or the environment variable `DANTE_NUM_THREADS`).
  Results do not depend on the number of threads.
- **d = 1.** The interpolant is a piecewise-linear path, and whole signatures
  use Chen's identity with Horner's rule.

`dante.explain` shows a plan and its cost exponent.

**Virgil** (`dante.virgil`) is the exact pure-Python reference
implementation, written for clarity: two independent exact evaluators, the
shuffle product and the diagonal coproduct, the corner-face expansion of
arrangement integrals, weighted pattern sums with the length-four dichotomy
algorithms, and the ownership complex. The compiled engine is tested against
it.

Comparisons with iisignature, pySigLib, fast-iterated-sums and
SignatureTensors.jl are in `bench/compare/`.

## Not yet included

Gradients (planned for a later release), sharing of subnetworks across different
configurations, the O(N^ω) four-cycle kernel, and an exact rational mode for
the compiled engine (Virgil provides exact values on small grids). See
[DESIGN.md](DESIGN.md).

## Tests and paper verification

```
pip install -e .[test]     # builds the C++ extension (CMake >= 3.20, a C++20 compiler)
pytest
python paper/run_all.py
```

The core can also be built and tested without Python:
`cmake -S . -B build && cmake --build build && ctest --test-dir build`.

The scripts in `paper/` reproduce every computational claim in the paper;
see `paper/README.md`.

## Citing

If you use Dante, please cite the paper *Iterated cubical integrals* and the
software; see [CITATION.cff](CITATION.cff).

## Licence

MIT. Copyright (c) 2026 Vidit Nanda.
