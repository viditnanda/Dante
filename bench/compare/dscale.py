"""Scaling in the parameter dimension d: configuration counts, block networks, cost exponents, timings."""
import time, math, statistics, numpy as np, dante
from dante import Config
print("scalar configuration counts  count(d, k)   [perfect matchings = (k!)^(d-1)]")
for d in range(1, 6):
    print(f"  d={d}: " + "  ".join(f"k={k}:{dante.count(d, k, 1):>12,}" for k in range(1, 6)))
print("\nper-degree profile of the scalar family: #configs, mean block networks, max cost exponent")
for d in (2, 3, 4):
    for k in (1, 2, 3):
        cf = list(dante.configs(d, k, 1))
        if len(cf) > 6000: cf = cf[::len(cf)//6000]
        nets, exps = [], []
        for c in cf:
            s = dante.explain(c, grid=[16]*d).splitlines()
            nets.append(int(s[1].split(":")[1])); exps.append(int(s[2].split(":")[1].split()[0]))
        print(f"  d={d} k={k}: {dante.count(d,k,1):>9,} configs | networks mean {statistics.mean(nets):7.1f} max {max(nets):5d} | max exponent {max(exps)}")
print("\nfull scalar truncation timings (single thread)")
rng = np.random.default_rng(3)
for d, N, depth in [(2, 128, 3), (3, 32, 2), (3, 32, 3), (3, 64, 3), (4, 16, 2), (4, 16, 3), (5, 8, 2)]:
    X = rng.normal(size=(N + 1,) * d + (1,))
    t = time.perf_counter(); S = dante.signature(X, depth); dt = time.perf_counter() - t
    print(f"  d={d} N={N:4d} depth={depth}: {len(S):>7,} coords in {dt:8.2f} s  ({dt/len(S)*1e3:7.2f} ms/coord, grid {(N+1)**d:,} vertices)")
