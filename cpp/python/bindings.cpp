// SPDX-License-Identifier: MIT
#include <map>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "dante/core.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using Array = nb::ndarray<const double, nb::c_contig, nb::device::cpu>;
using Positions = std::vector<std::vector<int>>;

dante::Config make_config(int d, const Positions& pos, const std::vector<int>& channel) {
  dante::Config c;
  c.d = d;
  c.pos = pos;
  c.channel = channel;
  return c;
}

struct PyEngine {
  dante::Engine engine;
  int d;

  static dante::Engine build(const Array& X) {
    if (X.ndim() < 2) throw std::invalid_argument("expected grid axes followed by one channel axis");
    std::vector<dante::Index> shape;
    for (std::size_t j = 0; j + 1 < X.ndim(); ++j) shape.push_back(static_cast<dante::Index>(X.shape(j)));
    return dante::Engine(X.data(), shape, static_cast<int>(X.shape(X.ndim() - 1)), dante::default_planner_options());
  }
  explicit PyEngine(const Array& X) : engine(build(X)), d(static_cast<int>(X.ndim()) - 1) {}

  double coordinate(const Positions& pos, const std::vector<int>& ch) {
    return engine.coordinate(make_config(d, pos, ch));
  }

  nb::ndarray<nb::numpy, double> coordinates(const std::vector<Positions>& pos, const std::vector<std::vector<int>>& ch) {
    if (pos.size() != ch.size()) throw std::invalid_argument("positions and channels differ in length");
    auto* out = new double[pos.size()];
    {
      nb::gil_scoped_release release;
      for (std::size_t i = 0; i < pos.size(); ++i) out[i] = engine.coordinate(make_config(d, pos[i], ch[i]));
    }
    nb::capsule owner(out, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    return nb::ndarray<nb::numpy, double>(out, {pos.size()}, owner);
  }

  std::string explain(const Positions& pos, const std::vector<int>& ch) {
    return engine.plan(make_config(d, pos, ch))->describe();
  }

  std::vector<dante::Index> grid() const { return engine.faces().N(); }
};

nb::ndarray<nb::numpy, double> evaluate_configs(const Array& X, std::vector<dante::Config> cfgs, bool batch);

// Many configurations over one input (batch = false) or over each slice of the
// leading axis (batch = true).  Plans are fetched once; the GIL is released.
nb::ndarray<nb::numpy, double> evaluate(const Array& X, const std::vector<Positions>& pos,
                                        const std::vector<std::vector<int>>& ch, bool batch) {
  if (pos.size() != ch.size()) throw std::invalid_argument("positions and channels differ in length");
  const std::size_t lead = batch ? 1 : 0;
  if (X.ndim() < lead + 2) throw std::invalid_argument("expected grid axes followed by one channel axis");
  const int d = static_cast<int>(X.ndim() - lead) - 1;
  std::vector<dante::Config> cfgs;
  cfgs.reserve(pos.size());
  for (std::size_t i = 0; i < pos.size(); ++i) cfgs.push_back(make_config(d, pos[i], ch[i]));
  return evaluate_configs(X, std::move(cfgs), batch);
}

// The same, with configurations packed as int32: for each, k, then k*d positions, then k channels.
using Packed = nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
nb::ndarray<nb::numpy, double> evaluate_packed(const Array& X, const Packed& packed, std::size_t count, bool batch) {
  const std::size_t lead = batch ? 1 : 0;
  if (X.ndim() < lead + 2) throw std::invalid_argument("expected grid axes followed by one channel axis");
  const int d = static_cast<int>(X.ndim() - lead) - 1;
  std::vector<dante::Config> cfgs(count);
  const std::int32_t* q = packed.data();
  const std::int32_t* end = q + packed.shape(0);
  for (std::size_t i = 0; i < count; ++i) {
    if (q >= end) throw std::invalid_argument("packed configurations too short");
    const int k = *q++;
    if (q + static_cast<std::ptrdiff_t>(k) * (d + 1) > end) throw std::invalid_argument("packed configurations too short");
    cfgs[i].d = d;
    cfgs[i].pos.assign(k, std::vector<int>(d));
    for (int a = 0; a < k; ++a)
      for (int c = 0; c < d; ++c) cfgs[i].pos[a][c] = *q++;
    cfgs[i].channel.assign(q, q + k);
    q += k;
  }
  return evaluate_configs(X, std::move(cfgs), batch);
}

nb::ndarray<nb::numpy, double> evaluate_configs(const Array& X, std::vector<dante::Config> cfgs, bool batch) {
  const std::size_t m = cfgs.size();
  const std::size_t lead = batch ? 1 : 0;
  if (X.ndim() < lead + 2) throw std::invalid_argument("expected grid axes followed by one channel axis");
  const std::size_t B = batch ? X.shape(0) : 1;
  const int d = static_cast<int>(X.ndim() - lead) - 1;
  std::vector<dante::Index> vshape;
  for (std::size_t j = lead; j + 1 < X.ndim(); ++j) vshape.push_back(static_cast<dante::Index>(X.shape(j)));
  const int n = static_cast<int>(X.shape(X.ndim() - 1));
  std::size_t slice = static_cast<std::size_t>(n);
  for (auto v : vshape) slice *= static_cast<std::size_t>(v);
  auto* out = new double[B * m];
  nb::capsule owner(out, [](void* p) noexcept { delete[] static_cast<double*>(p); });
  {
    nb::gil_scoped_release release;
    std::vector<std::shared_ptr<const dante::Plan>> plans;
    std::vector<dante::Index> N;
    for (auto v : vshape) N.push_back(v - 1);
    for (auto& c : cfgs) c.validate(n);
    plans.assign(m, nullptr);  // fetched below, only for configurations evaluated one at a time
    const auto& opt = dante::default_planner_options();
    // d = 1: Chen's identity gives every word at once; use it when at least a
    // quarter of the words up to the largest requested length are asked for.
    bool use_chen = false;
    int chen_depth = 0;
    std::vector<dante::Index> chen_index(m, -1);
    if (d == 1 && opt.colour_batch) {
      std::size_t asked = 0;
      for (std::size_t i = 0; i < m; ++i)
        if (cfgs[i].degree()) {
          ++asked;
          chen_depth = std::max(chen_depth, cfgs[i].degree());
        }
      double words = 0, lvl = 1;
      for (int k = 1; k <= chen_depth; ++k) words += (lvl *= n);
      if (asked && 4.0 * static_cast<double>(asked) >= words && words <= double(1 << 24)) {
        use_chen = true;
        std::vector<dante::Index> off(chen_depth + 1, 0);
        dante::Index sz = 1;
        for (int k = 1; k <= chen_depth; ++k) {
          off[k] = k == 1 ? 0 : off[k - 1] + sz;
          sz *= n;
        }
        for (std::size_t i = 0; i < m; ++i) {
          const int k = cfgs[i].degree();
          if (!k) continue;
          std::vector<int> word(k);
          for (int a = 0; a < k; ++a) word[cfgs[i].pos[a][0]] = cfgs[i].channel[a];
          dante::Index t = 0;
          for (int c : word) t = t * n + c;
          chen_index[i] = off[k] + t;
        }
      }
    }
    // Group the requested configurations by uncoloured shape.  A group is
    // evaluated colour-batched (all n^k colourings in one contraction) when it
    // asks for at least a quarter of them and a batch plan is available.
    std::map<std::vector<int>, std::vector<std::size_t>> groups;
    for (std::size_t i = 0; i < m; ++i)
      if (cfgs[i].degree()) groups[cfgs[i].shape_key()].push_back(i);
    struct Group {
      std::shared_ptr<const dante::BatchPlan> bp;
      std::vector<std::size_t> members;
    };
    std::vector<Group> batched;
    std::vector<char> single(m, 0);
    for (auto& [key, members] : groups) {
      if (use_chen) break;
      const int k = cfgs[members[0]].degree();
      double total = 1;
      for (int a = 0; a < k; ++a) total *= n;
      std::shared_ptr<const dante::BatchPlan> bp;
      if (opt.colour_batch && n > 1 && 4.0 * static_cast<double>(members.size()) >= total && total <= double(1 << 22))
        bp = dante::PlanCache::global().batch(cfgs[members[0]], N, n, opt);
      if (bp && bp->ok)
        batched.push_back({bp, members});
      else
        for (std::size_t i : members) single[i] = 1;
    }
    for (std::size_t i = 0; i < m; ++i)
      if (single[i]) plans[i] = dante::PlanCache::global().get(cfgs[i], N, opt);
    std::vector<double> buf;
    for (std::size_t b = 0; b < B; ++b) {
      if (use_chen) {
        dante::Index words = 0, lvl = 1;
        for (int k = 1; k <= chen_depth; ++k) words += (lvl *= n);
        buf.resize(static_cast<std::size_t>(words));
        dante::chen_signature(X.data() + b * slice, vshape[0], n, chen_depth, buf.data());
        for (std::size_t i = 0; i < m; ++i) out[b * m + i] = cfgs[i].degree() ? buf[chen_index[i]] : 1.0;
        continue;
      }
      dante::Faces faces(X.data() + b * slice, vshape, n);
      for (std::size_t i = 0; i < m; ++i) {
        if (!cfgs[i].degree()) out[b * m + i] = 1.0;
        else if (single[i]) out[b * m + i] = dante::execute(*plans[i], faces, &cfgs[i].channel);
      }
      for (const auto& g : batched) {
        buf.resize(static_cast<std::size_t>(g.bp->out_size));
        dante::execute_batched(*g.bp, faces, buf.data());
        for (std::size_t i : g.members) {
          dante::Index o = 0;
          for (int c : cfgs[i].channel) o = o * n + c;
          out[b * m + i] = buf[static_cast<std::size_t>(o)];
        }
      }
    }
  }
  if (batch) return nb::ndarray<nb::numpy, double>(out, {B, m}, owner);
  return nb::ndarray<nb::numpy, double>(out, {m}, owner);
}

}  // namespace

NB_MODULE(_core, m) {
  m.doc() = "Dante compiled core: planned contraction of corner-face integrals";
  nb::class_<PyEngine>(m, "Engine")
      .def(nb::init<const Array&>(), "X"_a, "Face arrays of the multilinear interpolant of vertex data X.")
      .def("coordinate", &PyEngine::coordinate, "positions"_a, "channels"_a)
      .def("coordinates", &PyEngine::coordinates, "positions"_a, "channels"_a)
      .def("explain", &PyEngine::explain, "positions"_a, "channels"_a)
      .def_prop_ro("grid", &PyEngine::grid)
      .def_ro("d", &PyEngine::d);

  m.def("evaluate", &evaluate, "X"_a, "positions"_a, "channels"_a, "batch"_a,
        "Coordinates of many configurations, over one input or a batch along the leading axis.");
  m.def("evaluate_packed", &evaluate_packed, "X"_a, "packed"_a, "count"_a, "batch"_a,
        "As evaluate, with the configurations packed as int32 (k, positions, channels per configuration).");
  m.def("chen_signature", [](const Array& P, int depth) {
    if (P.ndim() != 2) throw std::invalid_argument("expected an array of shape (points, n)");
    const int n = static_cast<int>(P.shape(1));
    dante::Index words = 0, lvl = 1;
    for (int k = 1; k <= depth; ++k) words += (lvl *= n);
    auto* out = new double[words];
    nb::capsule owner(out, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    {
      nb::gil_scoped_release release;
      dante::chen_signature(P.data(), static_cast<dante::Index>(P.shape(0)), n, depth, out);
    }
    return nb::ndarray<nb::numpy, double>(out, {static_cast<std::size_t>(words)}, owner);
  }, "P"_a, "depth"_a, "Path signature of the piecewise-linear path through the rows of P, levels 1..depth.");
  m.def("plan_cache_info", [] {
    auto& c = dante::PlanCache::global();
    return nb::make_tuple(c.size(), c.network_size());
  }, "(cached configuration plans, memoised network plans)");
  m.def("clear_plan_cache", [] { dante::PlanCache::global().clear(); });
  m.def("set_colour_batch", [](bool on) { dante::default_planner_options().colour_batch = on; },
        "Evaluate all colourings of a shape in one contraction when enough of them are requested (default on).");
  m.def("set_weak_ties", [](bool on, int min_networks) {
          dante::default_planner_options().weak_ties = on;
          dante::default_planner_options().weak_min_networks = min_networks;
        }, "on"_a, "min_networks"_a = 16,
        "Use one weak network with polynomial ties (default) or the weighted sum of strict block networks.");

  m.def(
      "plan_summary",
      [](int d, const Positions& pos, const std::vector<int>& ch, const std::vector<dante::Index>& N) {
        auto p = *dante::PlanCache::global().get(make_config(d, pos, ch), N, dante::default_planner_options());
        return nb::make_tuple(p.exponent, p.cost, static_cast<int>(p.parts.size()));
      },
      "d"_a, "positions"_a, "channels"_a, "N"_a, "(exponent, estimated work, number of block networks)");
}
