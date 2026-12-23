"""Write julia/check_signaturetensors.jl: exact cross-check of SignatureTensors.jl (:p2id and :p2, congruence and LS26)
against Virgil values computed here, plus LS26 timings to set beside Dante's."""
import itertools, random, time
from fractions import Fraction as F
import numpy as np, dante
from dante import Config
random.seed(11)
def vertex(A):                     # A[c][i][j] mixed increments -> vertex values with zero edges
    d, m, n = len(A), len(A[0]), len(A[0][0]); X = np.zeros((m + 1, n + 1, d), dtype=object)
    for c in range(d):
        for i in range(m):
            for j in range(n): X[i+1, j+1, c] = X[i+1, j, c] + X[i, j+1, c] - X[i, j, c] + A[c][i][j]
    return X
cases = []
for (m, n, d, k) in [(2, 3, 1, 3), (3, 3, 2, 2), (3, 2, 2, 3), (4, 3, 1, 4)]:
    A = [[[random.randint(-3, 3) for _ in range(n)] for _ in range(m)] for _ in range(d)]
    X = vertex(A); vals = {}
    for word in itertools.product(range(d), repeat=k):
        for perm in itertools.permutations(range(1, k + 1)):
            L = "abcd"[:k]
            vals[(word, perm)] = dante.virgil.coordinate(X, Config([L, "".join(L[p-1] for p in perm)], dict(zip(L, word))))
    cases.append((m, n, d, k, A, vals))
jl = ['# Exact cross-check of SignatureTensors.jl against Dante/Virgil. Run from a clone of',
      '# github.com/leonardSchmitz/signature-tensors-in-OSCAR with:  julia --project=. check_signaturetensors.jl',
      'using Oscar, SignatureTensors', 'const ST = SignatureTensors', 'q(a, b) = QQ(a) // QQ(b)',
      'nbad = Dict{String,Int}(); ntot = Dict{String,Int}()',
      'function check(label, got, want)', '  ntot[label] = get(ntot, label, 0) + 1',
      '  if got != want; nbad[label] = get(nbad, label, 0) + 1; end', 'end']
for ci, (m, n, d, k, A, vals) in enumerate(cases):
    coef = "[" + "; ".join(" ".join(str(A[c][i][j]) for i in range(m) for j in range(n)) for c in range(d)) + "]"
    jl += [f'# case {ci}: {m}x{n} grid, {d} channel(s), level {k}', f'let A = {coef}',
           f'  Tid = TruncatedTensorAlgebra(QQ, {d}, {k}; sequence_type=:p2id)',
           f'  Tp2 = TruncatedTensorAlgebra(QQ, {d}, {k}; sequence_type=:p2)',
           f'  sid_c = tensor_sequence(sig(Tid, :pwbln; coef=A, shape=[{m},{n}], algorithm=:congruence))[{k}+1]',
           f'  sid_l = tensor_sequence(sig(Tid, :pwbln; coef=A, shape=[{m},{n}], algorithm=:LS26))[{k}+1]',
           f'  sp2_c = tensor_sequence(sig(Tp2, :pwbln; coef=A, shape=[{m},{n}], algorithm=:congruence))[{k}+1]',
           f'  sp2_l = tensor_sequence(sig(Tp2, :pwbln; coef=A, shape=[{m},{n}], algorithm=:LS26))[{k}+1]',
           f'  perms = collect(ST.permutations_1_to_j({k}))']
    for (word, perm), v in vals.items():
        w = ", ".join(str(c + 1) for c in word); p = "(" + ", ".join(map(str, perm)) + ("," if k == 1 else "") + ")"
        want = f"q({v.numerator}, {v.denominator})"
        jl.append(f'  pidx = findfirst(==({p}), perms); check("p2 congruence", sp2_c[{w}, pidx], {want}); check("p2 LS26", sp2_l[{w}, pidx], {want})')
        if perm == tuple(range(1, k + 1)):
            jl.append(f'  check("p2id congruence", sid_c[{w}], {want}); check("p2id LS26", sid_l[{w}], {want})')
    jl.append('end')
jl += ['for lab in sort(collect(keys(ntot))); println(rpad(lab, 18), ": ", get(nbad, lab, 0), " mismatches out of ", ntot[lab]); end',
       '', '# Timing: LS26 :p2id, scalar random integer membrane on N x N boxes, all levels <= k (exact over QQ)',
       'for (N, k) in [(8, 3), (16, 3), (32, 3), (16, 4), (32, 4), (64, 3)]',
       '  A = rand(-3:3, 1, N*N); T = TruncatedTensorAlgebra(QQ, 1, k; sequence_type=:p2id)',
       '  sig(T, :pwbln; coef=rand(-3:3, 1, 4), shape=[2,2], algorithm=:LS26)   # warm-up / compile',
       '  t = @elapsed sig(T, :pwbln; coef=A, shape=[N,N], algorithm=:LS26)',
       '  println("LS26 p2id  N=$N  k<=$k : $(round(t, digits=3)) s")', 'end']
open("julia/check_signaturetensors.jl", "w").write("\n".join(jl) + "\n")
print("wrote julia/check_signaturetensors.jl,", sum(len(c[5]) for c in cases), "(word, perm) values")
# Dante timings for the same scalar timing table (float), for comparison
rng = np.random.default_rng(0)
for (N, k) in [(8, 3), (16, 3), (32, 3), (16, 4), (32, 4), (64, 3)]:
    X = rng.integers(-3, 4, size=(N + 1, N + 1, 1)).astype(float)
    cfgs = [Config(["abcd"[:j], "abcd"[:j]]) for j in range(1, k + 1)]
    t = time.perf_counter(); dante.coordinates(X, cfgs); dt = time.perf_counter() - t
    print(f"Dante id chain levels<= {k}, N={N}: {dt*1e3:.2f} ms")
