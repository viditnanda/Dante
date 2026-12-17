// Standalone checks of the C++ core against closed forms (no Python needed).
// SPDX-License-Identifier: MIT
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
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

  // Compiled programs against the reference executor: random data, every
  // configuration of degree <= 3 in d = 2 and degree <= 2 in d = 3, all block networks.
  {
    unsigned seed = 12345;
    auto rnd = [&] { seed = seed * 1103515245u + 12345u; return ((seed >> 8) % 2001) / 1000.0 - 1.0; };
    for (int d : {2, 3}) {
      std::vector<Index> vs(d, d == 2 ? 6 : 4);
      vs[0] += 1;  // non-square, to catch transposition slips
      Index total = 2;
      for (Index v : vs) total *= v;
      std::vector<double> Z(static_cast<std::size_t>(total));
      for (auto& z : Z) z = rnd();
      Faces faces(Z.data(), vs, 2);
      std::vector<Index> N;
      for (Index v : vs) N.push_back(v - 1);
      // enumerate configurations by brute force over small position tuples
      int checked = 0, bad = 0;
      const int kmax = d == 2 ? 3 : 2;
      for (int k = 1; k <= kmax; ++k) {
        int per = 1;
        for (int c = 0; c < d; ++c) per *= (k + 1);
        long combos = 1;
        for (int a = 0; a < k; ++a) combos *= per;
        for (long code = 0; code < combos; ++code) {
          Config c;
          c.d = d;
          long r = code;
          for (int a = 0; a < k; ++a) {
            std::vector<int> p(d);
            for (int cc = 0; cc < d; ++cc) { p[cc] = static_cast<int>(r % (k + 1)) - 1; r /= (k + 1); }
            c.pos.push_back(p);
          }
          c.channel.assign(k, 0);
          for (int a = 0; a < k; ++a) c.channel[a] = a % 2;
          try { c.validate(2); } catch (...) { continue; }
          PlannerOptions bo; bo.weak_ties = false;
          Plan plan = make_plan(c, N, bo);
          for (const auto& part : plan.parts) {
            double a = execute(part, faces, &c.channel), b = execute_reference(part, faces, &c.channel);
            ++checked;
            if (std::fabs(a - b) > 1e-12 * std::max(1.0, std::fabs(b))) ++bad;
          }
        }
      }
      if (d == 2) {  // all 24 perfect matchings of degree four: four-cycle kernel, both orientations
        std::vector<int> pi{0, 1, 2, 3};
        int fcs = 0;
        do {
          for (int flip = 0; flip < 2; ++flip) {
            Config c;
            c.d = 2;
            for (int a = 0; a < 4; ++a) c.pos.push_back(flip ? std::vector<int>{pi[a], a} : std::vector<int>{a, pi[a]});
            c.channel = {0, 1, 1, 0};
            PlannerOptions bo; bo.weak_ties = false;
          Plan plan = make_plan(c, N, bo);
            for (const auto& part : plan.parts) {
              fcs += part.four_cycle;
              double a = execute(part, faces, &c.channel), b = execute_reference(part, faces, &c.channel);
              ++checked;
              if (std::fabs(a - b) > 1e-12 * std::max(1.0, std::fabs(b))) ++bad;
            }
          }
        } while (std::next_permutation(pi.begin(), pi.end()));
        if (fcs == 0) { std::printf("FAIL four-cycle kernel never planned\n"); ++bad; }
      }
      std::printf("%s compiled vs reference, d=%d: %d networks, %d mismatches\n", bad ? "FAIL" : "ok  ", d, checked, bad);
      failures += bad;
    }
  }

  // Weak networks with polynomial ties against the weighted sum of block
  // networks, on random data: every configuration of degree <= 4 in d = 2
  // (non-square grid), degree <= 3 in d = 3 and degree <= 2 in d = 4.
  {
    unsigned seed = 999;
    auto rnd = [&] { seed = seed * 1103515245u + 12345u; return ((seed >> 8) % 2001) / 1000.0 - 1.0; };
    for (int d : {1, 2, 3, 4}) {
      std::vector<Index> vs(d, d <= 2 ? 5 : 3);
      vs[0] += 1;
      Index total = 2;
      for (Index v : vs) total *= v;
      std::vector<double> Z(static_cast<std::size_t>(total));
      for (auto& z : Z) z = rnd();
      Faces faces(Z.data(), vs, 2);
      std::vector<Index> N;
      for (Index v : vs) N.push_back(v - 1);
      PlannerOptions weak_opt, block_opt;
      weak_opt.weak_min_networks = 1;
      block_opt.weak_ties = false;
      const int kmax = d == 1 ? 5 : d == 2 ? 4 : d == 3 ? 3 : 2;
      int checked = 0, bad = 0, weak_used = 0;
      for (int k = 1; k <= kmax; ++k) {
        long per = 1;
        for (int c = 0; c < d; ++c) per *= (k + 1);
        long combos = 1;
        for (int a = 0; a < k; ++a) combos *= per;
        for (long code = 0; code < combos; ++code) {
          Config c;
          c.d = d;
          long r = code;
          for (int a = 0; a < k; ++a) {
            std::vector<int> p(d);
            for (int cc = 0; cc < d; ++cc) { p[cc] = static_cast<int>(r % (k + 1)) - 1; r /= (k + 1); }
            c.pos.push_back(p);
          }
          c.channel.assign(k, 0);
          for (int a = 0; a < k; ++a) c.channel[a] = (a * 7 + k) % 2;
          try { c.validate(2); } catch (...) { continue; }
          Plan pw = make_plan(c, N, weak_opt), pb = make_plan(c, N, block_opt);
          weak_used += pw.weak != nullptr;
          double a = execute(pw, faces, &c.channel), b = execute(pb, faces, &c.channel);
          ++checked;
          if (std::fabs(a - b) > 1e-11 * std::max(1.0, std::fabs(b))) {
            if (bad < 3) std::printf("  mismatch d=%d k=%d: weak %.15g block %.15g\n", d, k, a, b);
            ++bad;
          }
        }
      }
      std::printf("%s weak vs block networks, d=%d: %d configurations (%d weak), %d mismatches\n", bad ? "FAIL" : "ok  ", d,
                  checked, weak_used, bad);
      failures += bad;
    }
  }

  // Colour-batched evaluation against one colouring at a time, for both tie
  // strategies: every uncoloured configuration of small degree, three channels.
  {
    unsigned seed = 4242;
    auto rnd = [&] { seed = seed * 1103515245u + 12345u; return ((seed >> 8) % 2001) / 1000.0 - 1.0; };
    for (int d : {1, 2, 3}) {
      std::vector<Index> vs(d, d == 1 ? 6 : d == 2 ? 4 : 3);
      vs[0] += 1;
      const int nch = 3;
      Index total = nch;
      for (Index v : vs) total *= v;
      std::vector<double> Z(static_cast<std::size_t>(total));
      for (auto& z : Z) z = rnd();
      Faces faces(Z.data(), vs, nch);
      std::vector<Index> N;
      for (Index v : vs) N.push_back(v - 1);
      const int kmax = d == 1 ? 5 : d == 2 ? 4 : 2;
      int checked = 0, bad = 0, unavailable = 0;
      for (bool weak : {true, false}) {
        PlannerOptions opt;
        opt.weak_ties = weak;
        opt.weak_min_networks = 1;
        for (int k = 1; k <= kmax; ++k) {
          long per = 1;
          for (int c = 0; c < d; ++c) per *= (k + 1);
          long combos = 1;
          for (int a = 0; a < k; ++a) combos *= per;
          for (long code = 0; code < combos; ++code) {
            Config c;
            c.d = d;
            long r = code;
            for (int a = 0; a < k; ++a) {
              std::vector<int> p(d);
              for (int cc = 0; cc < d; ++cc) { p[cc] = static_cast<int>(r % (k + 1)) - 1; r /= (k + 1); }
              c.pos.push_back(p);
            }
            c.channel.assign(k, 0);
            try { c.validate(nch); } catch (...) { continue; }
            auto bp = PlanCache::global().batch(c, N, nch, opt);
            if (!bp->ok) { ++unavailable; continue; }
            std::vector<double> all(static_cast<std::size_t>(bp->out_size));
            execute_batched(*bp, faces, all.data());
            auto plan = PlanCache::global().get(c, N, opt);
            for (Index o = 0; o < bp->out_size; ++o) {
              Index t = o;
              for (int a = k - 1; a >= 0; --a) { c.channel[a] = static_cast<int>(t % nch); t /= nch; }
              const double want = execute(*plan, faces, &c.channel);
              ++checked;
              if (std::fabs(all[o] - want) > 1e-11 * std::max(1.0, std::fabs(want))) {
                if (bad < 3) std::printf("  mismatch d=%d k=%d o=%lld: %.15g vs %.15g\n", d, k, (long long)o, all[o], want);
                ++bad;
              }
            }
          }
        }
      }
      std::printf("%s colour-batched vs single, d=%d: %d values, %d mismatches (%d shapes without a batch plan)\n",
                  bad ? "FAIL" : "ok  ", d, checked, bad, unavailable);
      failures += bad;
    }
  }

  // Threads: evaluate_many gives bitwise identical results on 1 and 8 threads,
  // over batches and single inputs, with colour batching, the four-cycle and Chen.
  {
    unsigned seed = 31337;
    auto rnd = [&] { seed = seed * 1103515245u + 12345u; return ((seed >> 8) % 2001) / 1000.0 - 1.0; };
    struct Case { int d; Index side; int n; int kmax; std::size_t B; };
    int bad = 0, values = 0;
    for (Case cs : {Case{2, 7, 2, 4, 1}, Case{2, 6, 2, 3, 5}, Case{3, 4, 2, 2, 3}, Case{1, 40, 3, 4, 4}, Case{1, 40, 1, 3, 1}}) {
      std::vector<Index> vs(cs.d, cs.side + 1);
      std::size_t slice = cs.n;
      for (Index v : vs) slice *= v;
      std::vector<double> Z(slice * cs.B);
      for (auto& z : Z) z = rnd();
      std::vector<Config> cfgs;
      for (int k = 0; k <= cs.kmax; ++k) {
        long per = 1;
        for (int c = 0; c < cs.d; ++c) per *= (k + 1);
        long combos = 1;
        for (int a = 0; a < k; ++a) combos *= per;
        for (long code = 0; code < combos; ++code) {
          Config c;
          c.d = cs.d;
          long r = code;
          for (int a = 0; a < k; ++a) {
            std::vector<int> p(cs.d);
            for (int cc = 0; cc < cs.d; ++cc) { p[cc] = static_cast<int>(r % (k + 1)) - 1; r /= (k + 1); }
            c.pos.push_back(p);
          }
          for (long col = 0, tot = 1; col < tot; ++col) {  // every colouring
            if (col == 0) for (int a = 0; a < k; ++a) tot *= cs.n;
            c.channel.assign(k, 0);
            long t = col;
            for (int a = 0; a < k; ++a) { c.channel[a] = static_cast<int>(t % cs.n); t /= cs.n; }
            try { c.validate(cs.n); } catch (...) { break; }
            cfgs.push_back(c);
          }
        }
      }
      std::vector<double> o1(cfgs.size() * cs.B), o8(cfgs.size() * cs.B);
      auto c1 = cfgs, c8 = cfgs;
      evaluate_many(Z.data(), cs.B, vs, cs.n, c1, o1.data(), 1);
      evaluate_many(Z.data(), cs.B, vs, cs.n, c8, o8.data(), 8);
      for (std::size_t i = 0; i < o1.size(); ++i) {
        ++values;
        if (std::memcmp(&o1[i], &o8[i], sizeof(double)) != 0) ++bad;
      }
    }
    std::printf("%s threads: 1 vs 8 threads, %d values, %d not bitwise identical\n", bad ? "FAIL" : "ok  ", values, bad);
    failures += bad;
    // an exception in a worker reaches the caller
    bool thrown = false;
    try {
      parallel_for(100, 4, [](std::size_t i) { if (i == 37) throw std::runtime_error("boom"); });
    } catch (const std::runtime_error&) { thrown = true; }
    std::printf("%s threads: worker exception propagated\n", thrown ? "ok  " : "FAIL");
    failures += !thrown;
  }

  std::printf("%s\n", failures ? "FAILURES" : "all passed");
  return failures ? 1 : 0;
}
