# Comparisons with other signature software

Measured on 23 December 2026 with Dante 0.1.0 on a two-core x86-64 Linux
machine, Python 3.13, with every library single-threaded
(`dante.set_threads(1)`, `torch.set_num_threads(1)`). Run
`python compare_final.py` to reproduce; it needs `iisignature`, `pysiglib`,
`torch`, and a clone of
[fast-iterated-sums](https://github.com/diehlj/fast-iterated-sums) whose
path is given in the environment variable `FIS_PATH`.

The libraries compute different things, so each comparison is restricted to
what they have in common.

## Parameter dimension one: path signatures

The multilinear interpolant of a sequence is a piecewise-linear path, and all
three libraries compute its signature exactly. Whole truncated signatures:

| N | channels | depth | Dante | iisignature | pySigLib |
|---|---|---|---|---|---|
| 100 | 2 | 4 | 0.03 ms | 0.02 ms | 0.02 ms |
| 1,000 | 3 | 4 | 0.18 ms | 0.37 ms | 0.07 ms |
| 10,000 | 3 | 4 | 1.38 ms | 3.91 ms | 0.58 ms |
| 1,000 | 2 | 6 | 0.31 ms | 0.55 ms | 0.11 ms |
| 1,000 | 5 | 5 | 4.85 ms | 7.40 ms | 0.86 ms |

Dante agrees with both to rounding error (`d1.py`). It is 1.4–5.7 times slower
than pySigLib, which is specialised to paths, and faster than iisignature
except on the smallest input.

## Images: chain words against fast-iterated-sums

fast-iterated-sums (Diehl, Ibraheem, Schmitz and Wu) computes inclusive
discrete iterated sums of cell values; Dante computes exact integrals of the
interpolant, with ties between equal grid indices weighted by 1/b!. The two
are related by explicit linear identities, checked to rounding error in
`fis.py` (for instance J = I + R/2 + Cc/2 + 3D/4 in degree two). Times are for
all 3^k chain (identity-pattern) words on three channels:

| N | k | Dante | fast-iterated-sums | ratio |
|---|---|---|---|---|
| 256 | 2 | 0.014 s | 0.012 s | 1.1 |
| 256 | 3 | 0.220 s | 0.049 s | 4.5 |
| 256 | 4 | 1.30 s | 0.20 s | 6.5 |
| 1024 | 2 | 1.07 s | 0.43 s | 2.5 |
| 1024 | 3 | 7.09 s | 2.54 s | 2.8 |
| 1024 | 4 | 36.1 s | 11.4 s | 3.2 |

The difference is the price of exactness: the tie weights make each in-cell
position a polynomial variable, which strict or inclusive sums do not need.
fast-iterated-sums evaluates only words given by corner trees; Dante evaluates
every partial matching, including the hard patterns below, in every parameter
dimension.

## Coordinates no other library computes

| Computation | Time |
|---|---|
| The hard pattern 2413, N = 256 | 0.029 s |
| The hard pattern 2413, N = 1024 | 1.0 s |
| d = 2, N = 256, all 183 scalar coordinates of degree ≤ 4 | 1.5 s |
| d = 3, N = 64, all 686 scalar coordinates of degree ≤ 3 | 12.0 s |
| d = 4, N = 16, all 10,930 scalar coordinates of degree ≤ 3 | 55.6 s |
| d = 5, N = 8, all 1,562 scalar coordinates of degree ≤ 2 | 0.29 s |
| Fixed cost per coordinate (2 × 2 grid, cached plans) | 5.7 µs |

With both cores (the default) these take roughly half as long.

## SignatureTensors.jl

`st_translit.py` compares exact Python transliterations of three routines of
SignatureTensors.jl 1.0.0 (Julia/OSCAR) with Virgil. The congruence
construction and `sig_lott` agree on every case. The `:p2` wrapper for the
LS26 algorithm, documented there as not yet supported, applies the
permutation to the channel word rather than to the second-axis order; on a
2 × 2 scalar diagonal example it returns 3/2 where the integral is 1/2.
`make_julia_check.py` writes `julia/check_signaturetensors.jl`, which runs the
same comparison against the real package (with the reference values
embedded) for anyone with Julia and OSCAR installed. This has not yet been
run against the package itself.

`dscale.py` tabulates the number of coordinates and the cost of full
truncations as the parameter dimension grows.
