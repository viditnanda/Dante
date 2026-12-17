// SPDX-License-Identifier: MIT
//
// Evaluation of many configurations over one input or a batch of inputs, with
// threads.  Work is split into units: one configuration evaluated on its own,
// one group of colourings of a shape evaluated in a single contraction, or (in
// parameter dimension one) the whole Chen signature.  Planning runs in
// parallel over units; execution runs in parallel over the inputs of a batch
// when there are at least as many inputs as threads, and otherwise over the
// units of each input, largest estimated cost first.  Threads pull work from
// a shared counter, so the schedule is dynamic; every unit writes to its own
// output entries, so results do not depend on the number of threads.
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <exception>
#include <map>
#include <mutex>
#include <thread>

#include "dante/core.hpp"

namespace dante {

int& default_threads() {
  static int t = [] {
    if (const char* e = std::getenv("DANTE_NUM_THREADS")) {
      const int v = std::atoi(e);
      if (v > 0) return v;
    }
    return 0;
  }();
  return t;
}

int resolve_threads(int requested) {
  if (requested <= 0) requested = default_threads();
  if (requested <= 0) requested = static_cast<int>(std::thread::hardware_concurrency());
  return std::max(1, requested);
}

void parallel_for(std::size_t count, int threads, const std::function<void(std::size_t)>& fn) {
  threads = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(std::max(1, threads)), count));
  if (threads <= 1) {
    for (std::size_t i = 0; i < count; ++i) fn(i);
    return;
  }
  std::atomic<std::size_t> next{0};
  std::exception_ptr error;
  std::mutex error_mu;
  auto worker = [&] {
    for (;;) {
      const std::size_t i = next.fetch_add(1, std::memory_order_relaxed);
      if (i >= count) return;
      try {
        fn(i);
      } catch (...) {
        std::lock_guard<std::mutex> g(error_mu);
        if (!error) error = std::current_exception();
        next.store(count, std::memory_order_relaxed);  // stop handing out work
      }
    }
  };
  std::vector<std::thread> pool;
  pool.reserve(threads - 1);
  for (int t = 1; t < threads; ++t) pool.emplace_back(worker);
  worker();
  for (auto& th : pool) th.join();
  if (error) std::rethrow_exception(error);
}

void evaluate_many(const double* X, std::size_t B, const std::vector<Index>& vshape, int n, std::vector<Config>& cfgs,
                   double* out, int threads) {
  const std::size_t m = cfgs.size();
  const int d = static_cast<int>(vshape.size());
  threads = resolve_threads(threads);
  std::size_t slice = static_cast<std::size_t>(n);
  for (auto v : vshape) slice *= static_cast<std::size_t>(v);
  std::vector<Index> N;
  double cells = 1;
  for (auto v : vshape) {
    N.push_back(v - 1);
    cells *= static_cast<double>(std::max<Index>(v - 1, 1));
  }
  for (auto& c : cfgs) {
    if (c.d != d) throw std::invalid_argument("configuration and data have different dimensions");
    c.validate(n);
  }
  const auto& opt = default_planner_options();

  // d = 1: Chen's identity gives every word at once; used when at least a
  // quarter of the words up to the largest requested length are asked for.
  bool use_chen = false;
  int chen_depth = 0;
  Index chen_words = 0;
  std::vector<Index> chen_index(m, -1);
  if (d == 1 && opt.colour_batch) {
    std::size_t asked = 0;
    for (const auto& c : cfgs)
      if (c.degree()) {
        ++asked;
        chen_depth = std::max(chen_depth, c.degree());
      }
    Index lvl = 1;
    for (int k = 1; k <= chen_depth; ++k) chen_words += (lvl *= n);
    if (asked && 4.0 * static_cast<double>(asked) >= static_cast<double>(chen_words) && chen_words <= (Index(1) << 24)) {
      use_chen = true;
      std::vector<Index> off(chen_depth + 1, 0);
      Index sz = 1;
      for (int k = 1; k <= chen_depth; ++k) {
        off[k] = k == 1 ? 0 : off[k - 1] + sz;
        sz *= n;
      }
      for (std::size_t i = 0; i < m; ++i) {
        const int k = cfgs[i].degree();
        if (!k) continue;
        std::vector<int> word(k);
        for (int a = 0; a < k; ++a) word[cfgs[i].pos[a][0]] = cfgs[i].channel[a];
        Index t = 0;
        for (int c : word) t = t * n + c;
        chen_index[i] = off[k] + t;
      }
    }
  }
  if (use_chen) {
    const int t = (B > 1 && cells * static_cast<double>(B) > 2e4) ? threads : 1;
    parallel_for(B, t, [&](std::size_t b) {
      std::vector<double> buf(static_cast<std::size_t>(chen_words));
      chen_signature(X + b * slice, vshape[0], n, chen_depth, buf.data());
      for (std::size_t i = 0; i < m; ++i) out[b * m + i] = cfgs[i].degree() ? buf[chen_index[i]] : 1.0;
    });
    return;
  }

  // Units of work.  A group of colourings of one shape is evaluated in one
  // contraction when it asks for at least a quarter of them and a batch plan
  // exists; otherwise each configuration is its own unit.
  struct Unit {
    std::vector<std::size_t> members;              // configurations served
    std::shared_ptr<const BatchPlan> bp;           // set for colour-batched groups
    std::shared_ptr<const Plan> plan;              // set for single configurations
    double cost = 0;
  };
  std::map<std::vector<int>, std::vector<std::size_t>> groups;
  for (std::size_t i = 0; i < m; ++i)
    if (cfgs[i].degree()) groups[cfgs[i].shape_key()].push_back(i);
  std::vector<std::vector<std::size_t>> group_list;
  for (auto& [key, members] : groups) group_list.push_back(std::move(members));
  std::vector<std::vector<Unit>> made(group_list.size());
  auto batch_wanted = [&](const std::vector<std::size_t>& members) {
    const int k = cfgs[members[0]].degree();
    double total = 1;
    for (int a = 0; a < k; ++a) total *= n;
    return opt.colour_batch && n > 1 && 4.0 * static_cast<double>(members.size()) >= total && total <= double(1 << 22);
  };
  auto make_units = [&](std::size_t gi) {
    const auto& members = group_list[gi];
    const auto& c0 = cfgs[members[0]];
    auto plan = PlanCache::global().get(c0, N, opt);  // shared by all colourings of the shape
    if (batch_wanted(members)) {
      auto bp = PlanCache::global().batch(c0, N, n, opt);
      if (bp && bp->ok) {
        Unit u;
        u.members = members;
        u.bp = bp;
        u.cost = plan->cost * static_cast<double>(bp->out_size);
        made[gi].push_back(std::move(u));
        return;
      }
    }
    for (std::size_t i : members) {
      Unit u;
      u.members = {i};
      u.plan = plan;
      u.cost = plan->cost;
      made[gi].push_back(std::move(u));
    }
  };
  // Shapes already planned are set up right away; planning the others is
  // spread over the threads.
  std::vector<std::size_t> todo;
  for (std::size_t gi = 0; gi < group_list.size(); ++gi) {
    const auto& c0 = cfgs[group_list[gi][0]];
    const bool cached = PlanCache::global().find(c0, N, opt) &&
                        (!batch_wanted(group_list[gi]) || PlanCache::global().find_batch(c0, N, n, opt));
    if (cached) make_units(gi);
    else todo.push_back(gi);
  }
  parallel_for(todo.size(), todo.size() > 1 ? threads : 1, [&](std::size_t t) { make_units(todo[t]); });
  std::vector<Unit> units;
  for (auto& v : made)
    for (auto& u : v) units.push_back(std::move(u));
  std::stable_sort(units.begin(), units.end(), [](const Unit& a, const Unit& b) { return a.cost > b.cost; });

  for (std::size_t b = 0; b < B; ++b)
    for (std::size_t i = 0; i < m; ++i)
      if (!cfgs[i].degree()) out[b * m + i] = 1.0;

  auto run_unit = [&](const Unit& u, const Faces& faces, std::size_t b, std::vector<double>& buf) {
    if (u.bp) {
      buf.resize(static_cast<std::size_t>(u.bp->out_size));
      execute_batched(*u.bp, faces, buf.data());
      for (std::size_t i : u.members) {
        Index o = 0;
        for (int c : cfgs[i].channel) o = o * n + c;
        out[b * m + i] = buf[static_cast<std::size_t>(o)];
      }
    } else {
      const std::size_t i = u.members[0];
      out[b * m + i] = execute(*u.plan, faces, &cfgs[i].channel);
    }
  };
  // Below this much estimated work a call stays on one thread.
  double work = 0;
  for (const auto& u : units) work += u.cost;
  work *= static_cast<double>(B);
  const bool worth = threads > 1 && work > 2e5;
  if (worth && B >= static_cast<std::size_t>(threads)) {
    parallel_for(B, threads, [&](std::size_t b) {
      Faces faces(X + b * slice, vshape, n);
      std::vector<double> buf;
      for (const auto& u : units) run_unit(u, faces, b, buf);
    });
    return;
  }
  for (std::size_t b = 0; b < B; ++b) {
    Faces faces(X + b * slice, vshape, n);
    parallel_for(units.size(), worth ? threads : 1, [&](std::size_t ui) {
      thread_local std::vector<double> buf;
      run_unit(units[ui], faces, b, buf);
    });
  }
}

}  // namespace dante
