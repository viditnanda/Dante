"""Dante against fast-iterated-sums (Diehl-Ibraheem-Schmitz-Wu) on corner-tree / chain sums, d = 2.
Their sums use inclusive cumulative sums (ties weighted 1); Dante's exact integrals weight a tie group of
size m on an axis by 1/m!. At degree 2 the two are related by J = I + R/2 + Cc/2 + 3D/4 (see below)."""
import sys, time, itertools, numpy as np, torch, dante
from dante import Config
import os; sys.path.insert(0, os.environ.get("FIS_PATH", "fast-iterated-sums"))  # a clone of github.com/diehlj/fast-iterated-sums
from src.models.sums import sum_tree
torch.set_num_threads(1)
rng = np.random.default_rng(2)

def mixed(X):                       # box increments: the corner field the interpolant integrates
    return X[1:, 1:] - X[1:, :-1] - X[:-1, 1:] + X[:-1, :-1]
def chain_tree(channels, n):        # root = last point; each child lies weakly NW (earlier in both indices)
    e = lambda c: torch.eye(n, dtype=torch.float64)[c]
    t = [e(channels[0]), []]
    for c in channels[1:]:
        t = [e(c), [("NW", t)]]
    return t
def fis_chain(C, channels):         # C: (N, N, n) numpy
    x = torch.from_numpy(np.ascontiguousarray(C.transpose(2, 0, 1)))
    return float(sum_tree(x, chain_tree(channels, C.shape[2])).sum())
def id_cfg(channels):               # identity pattern: same order in both directions
    L = "abcdefgh"[:len(channels)]
    return Config([L, L], dict(zip(L, channels)))

# --- 1. correctness at degree 2 ------------------------------------------------------------
print("degree-2 consistency  (J = fast-iterated-sums inclusive sum, I = Dante exact integral)")
for N in (8, 64, 256):
    X = rng.normal(size=(N + 1, N + 1, 2))
    C = mixed(X)
    for a, b in itertools.product(range(2), repeat=2):
        J = fis_chain(C, (a, b))
        I = dante.coordinate(X, id_cfg((a, b)))
        A, B = C[..., a], C[..., b]
        D = (A * B).sum()                                             # same box
        R = sum((np.cumsum(A[i])[:-1] * B[i, 1:]).sum() for i in range(N))      # same row, a strictly before b
        Cc = sum((np.cumsum(A[:, j])[:-1] * B[1:, j]).sum() for j in range(N))  # same column
        print(f"  N={N:4d} word={a}{b}:  |J - (I + R/2 + Cc/2 + 3D/4)| = {abs(J - (I + R/2 + Cc/2 + 0.75*D)):.1e}   (|J| = {abs(J):.2f})")

# --- 2. timing on chain words: all n^k colourings, k = 2..4 --------------------------------
print("\ntiming: all identity-pattern words of length k, n = 3 channels, one thread")
for N in (256, 1024):
    X = rng.normal(size=(N + 1, N + 1, 3)); C = mixed(X)
    for k in (2, 3, 4):
        words = list(itertools.product(range(3), repeat=k))
        t = time.perf_counter(); [fis_chain(C, w) for w in words]; tf = time.perf_counter() - t
        cfgs = [id_cfg(w) for w in words]
        t = time.perf_counter(); dante.coordinates(X, cfgs); td = time.perf_counter() - t
        print(f"  N={N:5d} k={k}: {len(words):3d} words | fast-iterated-sums {tf:7.3f} s | Dante {td:7.3f} s | ratio {tf/td:5.2f}")
