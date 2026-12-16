// SPDX-License-Identifier: MIT
//
// Parameter dimension one.  The multilinear interpolant of a 1-d grid is the
// piecewise-linear path, and Chen's identity is exact for it: the signature
// is the product over segments of exp(delta).  Multiplying the running
// signature S by exp(delta) is done level by level from the top, with
// Horner's rule:
//   S_k <- (((S_0 d/k + S_1) d/(k-1) + S_2) d/(k-2) + ... + S_{k-1}) d/1 + S_k,
// which costs about n^k per level and segment.  This is the classical
// algorithm of the path-signature libraries; in higher parameter dimension no
// finite Chen state exists, and the contraction engine takes over.
#include <stdexcept>
#include <vector>

#include "dante/core.hpp"

namespace dante {

void chen_signature(const double* X, Index points, int n, int depth, double* out) {
  if (n < 1 || depth < 1) throw std::invalid_argument("chen_signature: need n >= 1 and depth >= 1");
  std::vector<Index> size(depth + 1), offset(depth + 1);
  size[0] = 1;
  for (int k = 1; k <= depth; ++k) size[k] = size[k - 1] * n;
  offset[1] = 0;
  for (int k = 2; k <= depth; ++k) offset[k] = offset[k - 1] + size[k - 1];
  const Index total = offset[depth] + size[depth];
  std::fill(out, out + total, 0.0);
  std::vector<double> d(n), B, T;
  B.reserve(static_cast<std::size_t>(size[depth]));
  T.reserve(static_cast<std::size_t>(size[depth]));
  std::vector<double> dd(n);
  for (Index s = 0; s + 1 < points; ++s) {
    for (int i = 0; i < n; ++i) d[i] = X[(s + 1) * n + i] - X[s * n + i];
    for (int k = depth; k >= 1; --k) {
      double* Sk = out + offset[k];
      if (k == 1) {
        for (int i = 0; i < n; ++i) Sk[i] += d[i];
        continue;
      }
      // B = d / k, then B <- (B + S_m) (x) d / (k - m) for m = 1 .. k-2, and the
      // last factor (m = k-1) is accumulated straight into S_k.
      B.resize(static_cast<std::size_t>(n));
      const double ik = 1.0 / k;
      for (int i = 0; i < n; ++i) B[i] = d[i] * ik;
      for (int m = 1; m < k; ++m) {
        const double* Sm = out + offset[m];
        const Index sz = size[m];
        const double inv = 1.0 / (k - m);
        for (int i = 0; i < n; ++i) dd[i] = d[i] * inv;
        if (m == k - 1) {
          for (Index t = 0; t < sz; ++t) {
            const double bt = B[t] + Sm[t];
            double* row = Sk + t * n;
            for (int i = 0; i < n; ++i) row[i] += bt * dd[i];
          }
        } else {
          T.resize(static_cast<std::size_t>(sz * n));
          for (Index t = 0; t < sz; ++t) {
            const double bt = B[t] + Sm[t];
            double* row = T.data() + t * n;
            for (int i = 0; i < n; ++i) row[i] = bt * dd[i];
          }
          B.swap(T);
        }
      }
    }
  }
}

}  // namespace dante
