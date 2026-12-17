// SPDX-License-Identifier: MIT
//
// Choosing elimination orders.  The planner simulates the executor on
// variable scopes only (bitmasks), so a plan depends on the configuration and
// the grid shape but not on the data.  Small networks are planned by an
// exhaustive memoised search; larger ones greedily.
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>

#include "dante/core.hpp"
#include "program.hpp"
#include "weak.hpp"

namespace dante {

namespace {

using Mask = std::uint64_t;

struct Sym {
  std::vector<Mask> scopes;                 // normalised: no duplicates, no scope inside another
  std::vector<std::pair<int, int>> edges;   // sorted
};

struct Step {
  Mask V = 0, out = 0;
  int lo = -1, hi = -1;
};

double size_of(Mask m, const std::vector<Index>& sz) {
  double s = 1;
  while (m) {
    int v = std::countr_zero(m);
    s *= static_cast<double>(sz[v]);
    m &= m - 1;
  }
  return s;
}

void normalise(Sym& s) {
  std::sort(s.scopes.begin(), s.scopes.end());
  s.scopes.erase(std::unique(s.scopes.begin(), s.scopes.end()), s.scopes.end());
  std::vector<Mask> kept;
  for (Mask a : s.scopes) {
    bool inside = false;
    for (Mask b : s.scopes)
      if (a != b && (a & b) == a) { inside = true; break; }
    if (!inside && a) kept.push_back(a);
  }
  s.scopes.swap(kept);
  std::sort(s.edges.begin(), s.edges.end());
}

Step analyse(const Sym& s, int x) {
  Step st;
  const Mask bx = Mask(1) << x;
  for (Mask m : s.scopes)
    if (m & bx) st.V |= m;
  st.V |= bx;
  for (auto [a, b] : s.edges) {
    if (b == x) st.lo = a;
    if (a == x) st.hi = b;
  }
  st.out = st.V & ~bx;
  if (st.lo >= 0 && !(st.V >> st.lo & 1)) st.out |= Mask(1) << st.lo;
  if (st.hi >= 0 && !(st.V >> st.hi & 1)) st.out |= Mask(1) << st.hi;
  return st;
}

Sym apply(const Sym& s, int x, const Step& st) {
  Sym t;
  const Mask bx = Mask(1) << x;
  for (Mask m : s.scopes)
    if (!(m & bx)) t.scopes.push_back(m);
  if (st.out) t.scopes.push_back(st.out);
  for (auto [a, b] : s.edges)
    if (a != x && b != x) t.edges.emplace_back(a, b);
  if (st.lo >= 0 && st.hi >= 0) t.edges.emplace_back(st.lo, st.hi);
  normalise(t);
  return t;
}

Mask alive_of(const Sym& s) {
  Mask m = 0;
  for (Mask a : s.scopes) m |= a;
  return m;
}

double step_cost(const Step& st, const std::vector<Index>& sz) { return size_of(st.V, sz) + size_of(st.out, sz); }

// Is the state an ordered four-cycle: levels x < y in one direction, u < v in
// another, and exactly the four cross pairs as factor scopes?
bool four_cycle_of(const Sym& s, const std::vector<int>& dir, int fc[4]) {
  const Mask alive = alive_of(s);
  if (std::popcount(alive) != 4 || s.scopes.size() != 4 || s.edges.size() != 2) return false;
  auto [x, y] = s.edges[0];
  auto [u, v] = s.edges[1];
  if (dir[x] != dir[y] || dir[u] != dir[v] || dir[x] == dir[u]) return false;
  const Mask bx = Mask(1) << x, by = Mask(1) << y, bu = Mask(1) << u, bv = Mask(1) << v;
  if ((bx | by | bu | bv) != alive) return false;
  std::vector<Mask> want{bx | bu, bx | bv, by | bu, by | bv};
  std::sort(want.begin(), want.end());
  if (want != s.scopes) return false;
  fc[0] = x; fc[1] = y; fc[2] = u; fc[3] = v;
  return true;
}

double four_cycle_cost(const int fc[4], const std::vector<Index>& sz) {
  const double a = static_cast<double>(sz[fc[0]]), b = static_cast<double>(sz[fc[2]]);
  return 4 * a * b + a * b * std::min(a, b);
}

struct Search {
  const std::vector<Index>& sz;
  const std::vector<int>& dir;
  std::map<std::vector<Mask>, std::pair<double, int>> memo;

  static std::vector<Mask> key(const Sym& s) {
    std::vector<Mask> k = s.scopes;
    k.push_back(~Mask(0));
    for (auto [a, b] : s.edges) k.push_back(Mask(a) << 32 | Mask(b));
    return k;
  }

  double best(const Sym& s) {
    Mask alive = alive_of(s);
    if (!alive) return 0;
    auto k = key(s);
    if (auto it = memo.find(k); it != memo.end()) return it->second.first;
    double bestc = std::numeric_limits<double>::infinity();
    int bestx = -1;
    int fc[4];
    if (four_cycle_of(s, dir, fc)) {
      bestc = four_cycle_cost(fc, sz);
      bestx = -2;
    }
    for (Mask m = alive; m; m &= m - 1) {
      int x = std::countr_zero(m);
      Step st = analyse(s, x);
      double c = step_cost(st, sz);
      if (c >= bestc) continue;
      c += best(apply(s, x, st));
      if (c < bestc) { bestc = c; bestx = x; }
    }
    memo[k] = {bestc, bestx};
    return bestc;
  }
};

Sym initial(const Network& net) {
  Sym s;
  for (const auto& f : net.factors) {
    Mask m = 0;
    for (int v : f.vars) m |= Mask(1) << v;
    s.scopes.push_back(m);
  }
  s.edges = net.edges;
  normalise(s);
  return s;
}

}  // namespace

NetworkPlan plan_network(const Network& net, const PlannerOptions& opt) {
  if (net.num_vars() > 64) throw std::invalid_argument("networks with more than 64 levels are not supported");
  NetworkPlan p;
  p.net = net;
  Sym s = initial(net);
  const auto& sz = net.var_size;
  if (net.num_vars() <= opt.exhaustive_max_vars) {
    Search search{sz, net.var_dir, {}};
    search.best(s);
    while (alive_of(s)) {
      int x = search.memo.at(Search::key(s)).second;
      if (x == -2) {
        p.four_cycle = four_cycle_of(s, net.var_dir, p.fc);
        break;
      }
      p.order.push_back(x);
      s = apply(s, x, analyse(s, x));
    }
  } else {
    while (Mask alive = alive_of(s)) {
      if (four_cycle_of(s, net.var_dir, p.fc)) {
        p.four_cycle = true;
        break;
      }
      int bx = -1;
      double bc = std::numeric_limits<double>::infinity();
      for (Mask m = alive; m; m &= m - 1) {
        int x = std::countr_zero(m);
        double c = step_cost(analyse(s, x), sz);
        if (c < bc) { bc = c; bx = x; }
      }
      p.order.push_back(bx);
      s = apply(s, bx, analyse(s, bx));
    }
  }
  // replay for cost and exponent
  s = initial(net);
  for (int x : p.order) {
    Step st = analyse(s, x);
    p.cost += step_cost(st, sz);
    p.exponent = std::max({p.exponent, std::popcount(st.V), std::popcount(st.out)});
    s = apply(s, x, st);
  }
  if (p.four_cycle) {
    p.cost += four_cycle_cost(p.fc, sz);
    p.exponent = std::max(p.exponent, 3);
  }
  return p;
}

double block_network_count(const Config& cfg) {
  double c = 1;
  for (int L : cfg.lengths())
    if (L > 1) c *= std::ldexp(1.0, L - 1);
  return c;
}

Plan make_plan(const Config& cfg, const std::vector<Index>& N, const PlannerOptions& opt) {
  cfg.validate();
  Plan plan;
  if (opt.weak_ties && block_network_count(cfg) >= opt.weak_min_networks) {
    NetworkPlan wp = plan_network(split_network(cfg, N), opt);
    try {
      plan.weak = std::make_shared<const WeakProgram>(compile_weak(wp.net, wp.order, wp.four_cycle ? wp.fc : nullptr));
      plan.cost = wp.cost;
      plan.exponent = wp.exponent;
      plan.weak_plan = std::move(wp);
      return plan;
    } catch (const WeakFourCycleUnsupported&) {
      plan.weak.reset();
    }
  }
  for (auto& net : block_networks(cfg, N)) {
    plan.parts.push_back(plan_network(net, opt));
    plan.parts.back().program = std::make_shared<const Program>(compile(plan.parts.back()));
    plan.cost += plan.parts.back().cost;
    plan.exponent = std::max(plan.exponent, plan.parts.back().exponent);
  }
  return plan;
}

namespace {

// Structure of a network as far as planning is concerned: sizes, directions,
// order edges and factor scopes (not channels, masks or weights).
std::vector<Index> network_key(const Network& net, const PlannerOptions& opt) {
  std::vector<Index> k{opt.exhaustive_max_vars, opt.weak_ties, opt.weak_min_networks, net.num_vars()};
  for (int v = 0; v < net.num_vars(); ++v) {
    k.push_back(net.var_dir[v]);
    k.push_back(net.var_size[v]);
  }
  k.push_back(-1);
  for (auto [a, b] : net.edges) {
    k.push_back(a);
    k.push_back(b);
  }
  k.push_back(-2);
  for (const auto& f : net.factors) {
    Index m = 0;
    for (int v : f.vars) m |= Index(1) << v;
    k.push_back(m);
  }
  return k;
}

}  // namespace

PlanCache& PlanCache::global() {
  static PlanCache cache;
  return cache;
}

NetworkPlan PlanCache::plan_network_memo(const Network& net, const PlannerOptions& opt) {
  auto k = network_key(net, opt);
  {
    std::lock_guard<std::mutex> g(mu_);
    if (auto it = networks_.find(k); it != networks_.end()) {
      NetworkPlan p;
      p.net = net;
      p.order = it->second.order;
      p.four_cycle = it->second.four_cycle;
      std::copy(it->second.fc, it->second.fc + 4, p.fc);
      p.cost = it->second.cost;
      p.exponent = it->second.exponent;
      p.program = it->second.program;
      return p;
    }
  }
  NetworkPlan p = plan_network(net, opt);
  p.program = std::make_shared<const Program>(compile(p));
  Memo m;
  m.order = p.order;
  m.four_cycle = p.four_cycle;
  std::copy(p.fc, p.fc + 4, m.fc);
  m.cost = p.cost;
  m.exponent = p.exponent;
  m.program = p.program;
  std::lock_guard<std::mutex> g(mu_);
  networks_.emplace(std::move(k), std::move(m));
  return p;
}

std::shared_ptr<const Plan> PlanCache::get(const Config& cfg, const std::vector<Index>& N, const PlannerOptions& opt) {
  auto k = std::make_pair(cfg.shape_key(), N);
  k.first.push_back(opt.exhaustive_max_vars);
  k.first.push_back(opt.weak_ties);
  k.first.push_back(opt.weak_min_networks);
  {
    std::lock_guard<std::mutex> g(mu_);
    if (auto it = plans_.find(k); it != plans_.end()) return it->second;
  }
  cfg.validate();
  auto plan = std::make_shared<Plan>();
  if (opt.weak_ties && block_network_count(cfg) >= opt.weak_min_networks) {
    Network net = split_network(cfg, N);
    NetworkPlan wp = plan_network_memo(net, opt);
    auto wk = network_key(net, opt);
    std::shared_ptr<const WeakProgram> prog;
    bool known = false;
    {
      std::lock_guard<std::mutex> g(mu_);
      if (auto it = weak_.find(wk); it != weak_.end()) {
        prog = it->second;
        known = true;
      }
    }
    if (!known) {
      try {
        prog = std::make_shared<const WeakProgram>(compile_weak(net, wp.order, wp.four_cycle ? wp.fc : nullptr));
      } catch (const WeakFourCycleUnsupported&) {
        prog = nullptr;  // remembered: use block networks for this structure
      }
      std::lock_guard<std::mutex> g(mu_);
      weak_.emplace(wk, prog);
    }
    if (prog) {
      plan->weak = prog;
      plan->cost = wp.cost;
      plan->exponent = wp.exponent;
      plan->weak_plan = std::move(wp);
      std::lock_guard<std::mutex> g(mu_);
      return plans_.emplace(std::move(k), std::move(plan)).first->second;
    }
  }
  for (auto& net : block_networks(cfg, N)) {
    plan->parts.push_back(plan_network_memo(net, opt));
    plan->cost += plan->parts.back().cost;
    plan->exponent = std::max(plan->exponent, plan->parts.back().exponent);
  }
  std::lock_guard<std::mutex> g(mu_);
  return plans_.emplace(std::move(k), std::move(plan)).first->second;
}

std::shared_ptr<const BatchPlan> PlanCache::batch(const Config& cfg, const std::vector<Index>& N, int n,
                                                  const PlannerOptions& opt) {
  auto k = std::make_pair(cfg.shape_key(), N);
  k.first.insert(k.first.end(), {opt.exhaustive_max_vars, opt.weak_ties, opt.weak_min_networks, n,
                                 static_cast<int>(opt.batch_max_doubles / 1024)});
  {
    std::lock_guard<std::mutex> g(mu_);
    if (auto it = batches_.find(k); it != batches_.end()) return it->second;
  }
  auto plan = get(cfg, N, opt);
  auto bp = std::make_shared<BatchPlan>();
  bp->k = cfg.degree();
  bp->n = n;
  bp->out_size = 1;
  for (int a = 0; a < bp->k; ++a) bp->out_size *= n;
  bp->ok = true;
  if (plan->weak && plan->weak_plan.four_cycle) {
    bp->ok = false;  // the four-cycle finish does not take channel axes
  } else if (plan->weak) {
    bp->weak_net = with_channel_axes(plan->weak_plan.net, n);
    auto prog = std::make_shared<const WeakProgram>(compile_weak(bp->weak_net, plan->weak_plan.order));
    bp->peak = prog->peak;
    bp->weak = std::move(prog);
  } else {
    for (const auto& part : plan->parts) {
      if (part.four_cycle) {
        bp->ok = false;
        break;
      }
      bp->nets.push_back(with_channel_axes(part.net, n));
      auto prog = std::make_shared<const Program>(compile(part, &bp->nets.back()));
      bp->peak = std::max(bp->peak, prog->peak);
      bp->strict.push_back(std::move(prog));
    }
  }
  if (bp->peak > opt.batch_max_doubles) bp->ok = false;
  if (!bp->ok) {  // keep only the verdict
    bp->weak.reset();
    bp->strict.clear();
    bp->nets.clear();
  }
  std::lock_guard<std::mutex> g(mu_);
  return batches_.emplace(std::move(k), std::move(bp)).first->second;
}

namespace {
std::pair<std::vector<int>, std::vector<Index>> plan_key(const Config& cfg, const std::vector<Index>& N,
                                                         const PlannerOptions& opt) {
  auto k = std::make_pair(cfg.shape_key(), N);
  k.first.push_back(opt.exhaustive_max_vars);
  k.first.push_back(opt.weak_ties);
  k.first.push_back(opt.weak_min_networks);
  return k;
}
std::pair<std::vector<int>, std::vector<Index>> batch_key(const Config& cfg, const std::vector<Index>& N, int n,
                                                          const PlannerOptions& opt) {
  auto k = std::make_pair(cfg.shape_key(), N);
  k.first.insert(k.first.end(), {opt.exhaustive_max_vars, opt.weak_ties, opt.weak_min_networks, n,
                                 static_cast<int>(opt.batch_max_doubles / 1024)});
  return k;
}
}  // namespace

std::shared_ptr<const Plan> PlanCache::find(const Config& cfg, const std::vector<Index>& N, const PlannerOptions& opt) const {
  auto k = plan_key(cfg, N, opt);
  std::lock_guard<std::mutex> g(mu_);
  auto it = plans_.find(k);
  return it == plans_.end() ? nullptr : it->second;
}

std::shared_ptr<const BatchPlan> PlanCache::find_batch(const Config& cfg, const std::vector<Index>& N, int n,
                                                       const PlannerOptions& opt) const {
  auto k = batch_key(cfg, N, n, opt);
  std::lock_guard<std::mutex> g(mu_);
  auto it = batches_.find(k);
  return it == batches_.end() ? nullptr : it->second;
}

std::size_t PlanCache::size() const {
  std::lock_guard<std::mutex> g(mu_);
  return plans_.size();
}

std::size_t PlanCache::network_size() const {
  std::lock_guard<std::mutex> g(mu_);
  return networks_.size();
}

void PlanCache::clear() {
  std::lock_guard<std::mutex> g(mu_);
  plans_.clear();
  networks_.clear();
  weak_.clear();
  batches_.clear();
}

PlannerOptions& default_planner_options() {
  static PlannerOptions opt;
  return opt;
}

std::string Plan::describe() const {
  std::ostringstream os;
  if (weak) {
    os << "block networks: 1\n"
       << "cost exponent: " << exponent << "  (largest working set has " << exponent << " grid axes)\n"
       << "estimated work: " << cost << " multiply-adds (before polynomial factors)\n"
       << "ties: one weak network with polynomial ties\n  " << weak_plan.net.num_vars() << " levels, order:";
    for (int x : weak_plan.order) os << " L" << x << "(dir " << weak_plan.net.var_dir[x] << ")";
    if (weak_plan.four_cycle)
      os << " then weak four-cycle on L" << weak_plan.fc[0] << "<L" << weak_plan.fc[1] << ", L" << weak_plan.fc[2] << "<L"
         << weak_plan.fc[3];
    os << "\n";
    return os.str();
  }
  os << "block networks: " << parts.size() << "\n"
     << "cost exponent: " << exponent << "  (largest working set has " << exponent << " grid axes)\n"
     << "estimated work: " << cost << " multiply-adds\n";
  int fc = 0;
  for (const auto& p : parts) fc += p.four_cycle;
  if (fc) os << "four-cycle kernel used in " << fc << " of " << parts.size() << " networks\n";
  int shown = 0;
  for (const auto& p : parts) {
    if (shown++ == 3) {
      os << "  ...\n";
      break;
    }
    os << "  network with " << p.net.num_vars() << " levels, weight " << p.net.weight << ", order:";
    for (int x : p.order) os << " L" << x << "(dir " << p.net.var_dir[x] << ")";
    if (p.four_cycle)
      os << " then four-cycle kernel on L" << p.fc[0] << "<L" << p.fc[1] << ", L" << p.fc[2] << "<L" << p.fc[3];
    os << ", exponent " << p.exponent << "\n";
  }
  return os.str();
}

Engine::Engine(const double* data, const std::vector<Index>& vertex_shape, int n_channels, PlannerOptions opt)
    : faces_(data, vertex_shape, n_channels), opt_(opt) {}

std::shared_ptr<const Plan> Engine::plan(const Config& cfg) {
  cfg.validate(faces_.n());
  if (cfg.d != faces_.d()) throw std::invalid_argument("configuration and data have different dimensions");
  return PlanCache::global().get(cfg, faces_.N(), opt_);
}

double Engine::coordinate(const Config& cfg) {
  if (cfg.degree() == 0) return 1.0;
  return execute(*plan(cfg), faces_, &cfg.channel);
}

}  // namespace dante
