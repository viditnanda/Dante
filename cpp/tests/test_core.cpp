// Standalone checks of the C++ core against closed forms (no Python needed).
// SPDX-License-Identifier: MIT
#include <cmath>
#include <cstdio>
#include <vector>

#include "dante/core.hpp"

using namespace dante;

static int failures = 0;

static void expect_close(double got, double want, const char* what) {
  double tol = 1e-9 * std::max(1.0, std::fabs(want));
  if (std::fabs(got - want) > tol) {
    std::printf("FAIL %s: got %.15g want %.15g\n", what, got, want);
    ++failures;
  } else {
    std::printf("ok   %s\n", what);
  }
}

static double factorial(int k) { return k <= 1 ? 1 : k * factorial(k - 1); }

int main() {
  // X(s,t) = u(s) v(t) with u(0) = v(0) = 0 on a 5x4 grid: only perfect
  // matchings survive, each with value (u(1) v(1))^m / (m!)^2.
  const int N1 = 5, N2 = 4;
  std::vector<double> u{0, 1.5, -0.5, 2.0, 0.25, 1.0}, v{0, -1.0, 0.5, 3.0, 2.0};
  std::vector<double> X;
  for (int i = 0; i <= N1; ++i)
    for (int j = 0; j <= N2; ++j) X.push_back(u[i] * v[j]);
  Engine eng(X.data(), {N1 + 1, N2 + 1}, 1);
  const double uv = u.back() * v.back();

  std::vector<std::vector<int>> perms3 = {{0, 1, 2}, {2, 0, 1}, {1, 2, 0}, {2, 1, 0}};
  for (auto& pi : perms3) {
    Config c;
    c.d = 2;
    for (int a = 0; a < 3; ++a) c.pos.push_back({a, pi[a]});
    c.channel = {0, 0, 0};
    expect_close(eng.coordinate(c), std::pow(uv, 3) / (factorial(3) * factorial(3)), "product map, m=3");
  }
  {
    Config c;  // 2413
    c.d = 2;
    std::vector<int> pi{1, 3, 0, 2};
    for (int a = 0; a < 4; ++a) c.pos.push_back({a, pi[a]});
    c.channel = {0, 0, 0, 0};
    expect_close(eng.coordinate(c), std::pow(uv, 4) / (factorial(4) * factorial(4)), "product map, 2413");
  }
  {
    Config c;  // boundary-boundary-interior: vanishes for product maps with zero edges
    c.d = 2;
    c.pos = {{0, -1}, {-1, 0}, {1, 1}};
    c.channel = {0, 0, 0};
    expect_close(eng.coordinate(c), 0.0, "product map, partial matching vanishes");
  }

  // d = 1: a single segment with increment w has word integrals w^k / k!.
  std::vector<double> P{0.0, 2.0};
  Engine e1(P.data(), {2}, 1);
  for (int k = 1; k <= 5; ++k) {
    Config c;
    c.d = 1;
    for (int a = 0; a < k; ++a) c.pos.push_back({a});
    c.channel.assign(k, 0);
    expect_close(e1.coordinate(c), std::pow(2.0, k) / factorial(k), "segment word");
  }

  // d = 3: X = x y z on a 3x2x2 grid; the perfect matching of degree one is X(1,1,1) - X(0,...).
  std::vector<double> Y;
  for (int i = 0; i <= 3; ++i)
    for (int j = 0; j <= 2; ++j)
      for (int k = 0; k <= 2; ++k) Y.push_back((i / 3.0) * (j / 2.0) * (k / 2.0));
  Engine e3(Y.data(), {4, 3, 3}, 1);
  Config c3;
  c3.d = 3;
  c3.pos = {{0, 0, 0}};
  c3.channel = {0};
  expect_close(e3.coordinate(c3), 1.0, "d=3 degree one");
  c3.pos = {{0, 0, 0}, {1, 1, 1}};
  c3.channel = {0, 0};
  expect_close(e3.coordinate(c3), 1.0 / 8.0, "d=3 perfect, degree two");

  std::printf("%s\n", failures ? "FAILURES" : "all passed");
  return failures ? 1 : 0;
}
