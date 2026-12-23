"""d = 1: Dante against iisignature and pySigLib on piecewise-linear paths."""
import time, numpy as np, dante, iisignature, pysiglib
from dante import Config
rng = np.random.default_rng(1)
def word_cfg(word):              # word = tuple of channels
    letters = "abcdefghijklmnop"[:len(word)]
    return Config([letters], {l: c for l, c in zip(letters, word)})
def iis_index(word, n):          # flat index of a word in iisignature's output (levels 1..k concatenated)
    k = len(word); off = sum(n**j for j in range(1, k)); idx = 0
    for c in word: idx = idx * n + c
    return off + idx
for (N, n, depth) in [(100, 2, 4), (1000, 3, 4), (10000, 3, 4), (1000, 2, 6)]:
    X = rng.normal(size=(N + 1, n)).cumsum(0) / np.sqrt(N)
    t = time.perf_counter(); S = dante.signature(X, depth); td = time.perf_counter() - t
    t = time.perf_counter(); I = iisignature.sig(X, depth); ti = time.perf_counter() - t
    t = time.perf_counter(); P = np.asarray(pysiglib.sig(X, depth)); tp = time.perf_counter() - t
    err_i = max(abs(v - I[iis_index(tuple(cfg.channels), n)]) for cfg, v in S.items())
    err_p = max(abs(v - P[iis_index(tuple(cfg.channels), n)]) for cfg, v in S.items())
    print(f"N={N:6d} n={n} depth={depth}: {len(S):5d} coords | max|dante-iis|={err_i:.1e} |dante-pysiglib|={err_p:.1e} | "
          f"dante {td*1e3:8.1f} ms  iisignature {ti*1e3:6.2f} ms  pysiglib {tp*1e3:6.2f} ms")
