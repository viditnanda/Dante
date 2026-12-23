# Changelog

## 0.1.0 (unreleased)

First public release, accompanying the paper *Iterated cubical integrals*.

- Corner-face integrals (`CornerConfig`, `coordinate`, `coordinates`,
  `signature`) of the multilinear interpolant of grid data, in every
  parameter dimension, evaluated exactly by a compiled C++20 engine with
  Python bindings.
- Arrangement integrals (`ArrangementIntegral`): any configuration of points
  with owned directions and ties, expanded exactly in the corner-face basis
  and evaluated on grids; reflections of the cube.
- One weak network per coordinate with polynomial ties; an exhaustive planner
  with cumulative-sum kernels; a vectorised streaming kernel for ordered
  four-cycles.
- A process-wide plan cache, batched evaluation on a leading axis, colour
  batching, and multithreading with results independent of the number of
  threads.
- Whole path signatures in parameter dimension one by Chen's identity.
- Virgil (`dante.virgil`), the exact pure-Python reference implementation.
- Verification scripts for every computational claim in the paper
  (`paper/`), and comparisons with other libraries (`bench/compare/`).
- `Config` is now called `CornerConfig`; `Config` remains as an alias.
