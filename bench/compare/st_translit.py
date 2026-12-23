"""Exact transliteration of SignatureTensors.jl (v1.0.0) membrane routines, compared with Dante/Virgil.
congruence_p2 : sigAxis_p2_ClosedForm + applyMatrixToTTA   (sequence_type :p2, algorithm :congruence)
lott          : sig_lott (LS26 linear-time id-signature)
ls26_p2       : sigPiecewiseBilinear_TA_p2 (calls sig_lott on the channel-permuted word)
Input convention (theirs): membrane[c][i, j] = mixed increment of channel c on box (i, j), i = first axis."""
import itertools, math, random
from fractions import Fraction as F
import numpy as np, dante
from dante import Config

def axis_core(idx):                       # sigAxis_TA_ClosedForm: 1/prod(counts!) if nondecreasing else 0
    if any(a > b for a, b in zip(idx, idx[1:])): return F(0)
    out = F(1)
    for c in set(idx): out /= math.factorial(idx.count(c))
    return out
def congruence_p2(A, word, perm):          # perm: tuple of 1-based indices, second-axis order perm[0], perm[1], ...
    m, n = len(A[0]), len(A[0][0]); k = len(word); tot = F(0)
    for boxes in itertools.product(itertools.product(range(m), range(n)), repeat=k):
        I = [b[0] for b in boxes]; J = [b[1] for b in boxes]
        w = axis_core(I) * axis_core([J[p - 1] for p in perm])
        if w:
            for t in range(k): w *= A[word[t]][boxes[t][0]][boxes[t][1]]
            tot += w
    return tot
def weighted_shift(M):
    K = len(M); out = [[F(0)] * K for _ in range(K)]
    for i in range(1, K):
        for j in range(1, K): out[i][j] = M[i - 1][j - 1] / (i * j)
    return out
def lott(A, word):                          # line-by-line sig_lott (0-based)
    m, n = len(A[0]), len(A[0][0]); k = len(word)
    sheet = [[[[F(0)] * (k + 1) for _ in range(k + 1)] for _ in range(n)] for _ in range(m)]
    for i in range(m):
        for j in range(n): sheet[i][j][0][0] += 1
    for p in range(k):
        mat = A[word[p]]
        for i in range(m):
            for j in range(n):
                S = [[x * mat[i][j] for x in row] for row in sheet[i][j]]
                sheet[i][j] = weighted_shift(S)
        for i in range(m - 1):
            rsum = [[sum(row) for row in sheet[i][j]] for j in range(n)]
            for j in range(n):
                for a in range(k + 1): sheet[i + 1][j][a][0] += rsum[j][a]
        for j in range(n - 1):
            csum = [[sum(sheet[i][j][a][b] for a in range(k + 1)) for b in range(k + 1)] for i in range(m)]
            for i in range(m):
                for b in range(k + 1): sheet[i][j + 1][0][b] += csum[i][b]
    return sum(sum(row) for row in sheet[m - 1][n - 1])
def ls26_p2(A, word, perm): return lott(A, [word[q - 1] for q in perm])

def virgil(A, word, perm):
    m, n = len(A[0]), len(A[0][0]); d = len(A)
    X = np.zeros((m + 1, n + 1, d), dtype=object)          # vertex values with these mixed increments, zero edges
    for c in range(d):
        for i in range(m):
            for j in range(n):
                X[i + 1, j + 1, c] = X[i + 1, j, c] + X[i, j + 1, c] - X[i, j, c] + A[c][i][j]
    L = "abcdefgh"[:len(word)]
    cfg = Config([L, "".join(L[p - 1] for p in perm)], dict(zip(L, word)))
    return dante.virgil.coordinate(X, cfg), dante.coordinate(X.astype(float), cfg)

random.seed(5)
for (m, n, d, k) in [(2, 3, 1, 2), (3, 3, 2, 2), (3, 2, 2, 3), (3, 3, 1, 3)]:
    A = [[[F(random.randint(-3, 3)) for _ in range(n)] for _ in range(m)] for _ in range(d)]
    bad_cong = bad_lott = bad_ls = 0; total = 0; maxfloat = 0.0
    for word in itertools.product(range(d), repeat=k):
        for perm in itertools.permutations(range(1, k + 1)):
            v, fl = virgil(A, word, perm); total += 1
            maxfloat = max(maxfloat, abs(float(v) - fl))
            bad_cong += congruence_p2(A, word, perm) != v
            bad_ls += ls26_p2(A, word, perm) != v
            if perm == tuple(range(1, k + 1)): bad_lott += lott(A, word) != v
    print(f"grid {m}x{n}, {d} channel(s), level {k}: {total} (word, perm) pairs | "
          f"congruence != Virgil: {bad_cong} | sig_lott(id) != Virgil: {bad_lott} | LS26 :p2 != Virgil: {bad_ls} | max|Dante-Virgil| {maxfloat:.1e}")
# smallest witness for the LS26 :p2 issue: scalar membrane, level 2, permutation 21
A = [[[F(1), F(0)], [F(0), F(1)]]]          # unit mass on the two diagonal boxes
print("witness 2x2 diagonal, scalar, word 00, perm 21:  congruence", congruence_p2(A, (0, 0), (2, 1)),
      " LS26", ls26_p2(A, (0, 0), (2, 1)), " Virgil", virgil(A, (0, 0), (2, 1))[0])
