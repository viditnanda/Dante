// SPDX-License-Identifier: MIT
//
// The ordered four-cycle sum.  For each x the kernel streams v upwards,
// keeping for every y > x the running sums
//   acc[y] = sum_{u < v} A[x,u] D[y,u],   s[y] += acc[y] C[x,v] B[y,v],
// with y innermost, so D and B are read transposed (v-major) and the inner
// loop is a plain vector loop over a block of y.  Work: na^2 nb / 2 fused
// multiply-adds, the classical bound; the paper's dyadic matrix-product
// formulation reaches exponent omega only with fast matrix multiplication, and
// with classical (BLAS) products it would cost an extra logarithmic factor.
#include "fourcycle.hpp"

#include <algorithm>
#include <vector>

// Function multiversioning resolves through an ifunc, which the dynamic loader
// runs before a sanitizer runtime has started; sanitized builds get one version.
#if defined(__has_feature)
#if __has_feature(thread_sanitizer) || __has_feature(address_sanitizer)
#define DANTE_SANITIZED 1
#endif
#endif
#if defined(__SANITIZE_THREAD__) || defined(__SANITIZE_ADDRESS__)
#define DANTE_SANITIZED 1
#endif

#if defined(__x86_64__) && defined(__linux__) && (defined(__GNUC__) || defined(__clang__)) && !defined(DANTE_NO_CLONES) && \
    !defined(DANTE_SANITIZED)
#define DANTE_TARGET_CLONES __attribute__((target_clones("avx2", "default")))
#else
#define DANTE_TARGET_CLONES
#endif

namespace dante {

namespace {

constexpr Index kBlock = 256;

DANTE_TARGET_CLONES
double stream(const double* A, const double* C, const double* Dt, const double* Bt, Index na, Index nb, double* acc,
              double* s) {
  double total = 0;
  for (Index x = 0; x + 1 < na; ++x) {
    const double* ax = A + x * nb;
    const double* cx = C + x * nb;
    for (Index y0 = x + 1; y0 < na; y0 += kBlock) {
      const Index m = std::min(na, y0 + kBlock) - y0;
      for (Index j = 0; j < m; ++j) acc[j] = s[j] = 0.0;
      for (Index v = 0; v < nb; ++v) {
        const double av = ax[v], cv = cx[v];
        const double* dv = Dt + v * na + y0;
        const double* bv = Bt + v * na + y0;
        for (Index j = 0; j < m; ++j) {
          s[j] += acc[j] * cv * bv[j];
          acc[j] += av * dv[j];
        }
      }
      for (Index j = 0; j < m; ++j) total += s[j];
    }
  }
  return total;
}

}  // namespace

double ordered_four_cycle(const double* A, const double* C, const double* D, const double* B, Index na, Index nb) {
  if (na < 2 || nb < 2) return 0.0;
  thread_local std::vector<double> Dt, Bt, acc, s;
  Dt.resize(static_cast<std::size_t>(na * nb));
  Bt.resize(static_cast<std::size_t>(na * nb));
  for (Index y = 0; y < na; ++y)
    for (Index v = 0; v < nb; ++v) {
      Dt[v * na + y] = D[y * nb + v];
      Bt[v * na + y] = B[y * nb + v];
    }
  acc.resize(kBlock);
  s.resize(kBlock);
  return stream(A, C, Dt.data(), Bt.data(), na, nb, acc.data(), s.data());
}

}  // namespace dante
