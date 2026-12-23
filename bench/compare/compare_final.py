import time, itertools, sys, numpy as np, dante, iisignature, pysiglib, torch
from dante import Config
import os; sys.path.insert(0, os.environ.get("FIS_PATH", "fast-iterated-sums"))  # a clone of github.com/diehlj/fast-iterated-sums
from src.models.sums import sum_tree
torch.set_num_threads(1)
dante.set_threads(1)  # compare single-threaded throughout
rng = np.random.default_rng(1)
def tm(f, reps=3):
    f(); best = 1e9
    for _ in range(reps):
        t = time.perf_counter(); f(); best = min(best, time.perf_counter() - t)
    return best
print("== d = 1: whole signatures")
for (N, n, depth) in [(100, 2, 4), (1000, 3, 4), (10000, 3, 4), (1000, 2, 6), (1000, 5, 5)]:
    X = rng.normal(size=(N + 1, n)).cumsum(0) / np.sqrt(N)
    S = dante.signature(X, depth); I = iisignature.sig(X, depth)
    td = tm(lambda: dante.signature(X, depth), 10); ti = tm(lambda: iisignature.sig(X, depth), 10); tp = tm(lambda: pysiglib.sig(X, depth), 10)
    print(f"N={N:6d} n={n} depth={depth}: Dante {td*1e3:7.2f} ms | iisignature {ti*1e3:7.2f} ms | pySigLib {tp*1e3:6.2f} ms | Dante/pySigLib {td/tp:4.1f}", flush=True)
print("== d = 2: chain words against fast-iterated-sums (3 channels, all n^k words)")
def mixed(X): return X[1:, 1:] - X[1:, :-1] - X[:-1, 1:] + X[:-1, :-1]
def chain_tree(chs, n):
    e = lambda c: torch.eye(n, dtype=torch.float64)[c]; t = [e(chs[0]), []]
    for c in chs[1:]: t = [e(c), [("NW", t)]]
    return t
for N in (256, 1024):
    X = rng.normal(size=(N + 1, N + 1, 3)); x = torch.from_numpy(np.ascontiguousarray(mixed(X).transpose(2, 0, 1)))
    for k in (2, 3, 4):
        words = list(itertools.product(range(3), repeat=k)); L = "abcd"[:k]
        cf = [Config([L, L], dict(zip(L, w))) for w in words]
        td = tm(lambda: dante.coordinates(X, cf), 1)
        tf = tm(lambda: [float(sum_tree(x, chain_tree(w, 3)).sum()) for w in words], 1)
        print(f"N={N:5d} k={k}: Dante {td:8.3f} s | fast-iterated-sums {tf:7.3f} s | ratio {td/tf:5.2f}", flush=True)
print("== hard pattern 2413 (d = 2, scalar)")
for N in (256, 1024):
    X = rng.normal(size=(N + 1, N + 1, 1))
    print(f"N={N}: {tm(lambda: dante.coordinate(X, Config(['abcd','bdac'])), 1):.3f} s", flush=True)
print("== full scalar truncations in higher d (single thread)")
for d, N, depth in [(2, 256, 4), (3, 64, 3), (4, 16, 3), (5, 8, 2)]:
    X = rng.normal(size=(N + 1,) * d + (1,))
    t = tm(lambda: dante.signature(X, depth), 1)
    print(f"d={d} N={N} depth={depth}: {sum(dante.count(d,k,1) for k in range(1,depth+1)):,} coords in {t:.2f} s", flush=True)
print("== fixed cost: 2x2 grid, all 183 scalar coordinates of degree <= 4")
X = rng.normal(size=(3, 3, 1)); cf = [c for k in range(1, 5) for c in dante.configs(2, k, 1)]
print(f"{tm(lambda: dante.coordinates(X, cf), 20)/183*1e6:.1f} us per coordinate")
