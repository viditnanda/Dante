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
  std::vector<dante::Index> vshape;
  for (std::size_t j = lead; j + 1 < X.ndim(); ++j) vshape.push_back(static_cast<dante::Index>(X.shape(j)));
  const int n = static_cast<int>(X.shape(X.ndim() - 1));
  auto* out = new double[B * m];
  nb::capsule owner(out, [](void* p) noexcept { delete[] static_cast<double*>(p); });
  {
    nb::gil_scoped_release release;
    dante::evaluate_many(X.data(), B, vshape, n, cfgs, out);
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
  m.def("set_threads", [](int t) { dante::default_threads() = t > 0 ? t : 0; }, "t"_a,
        "Number of threads for evaluation (0: all hardware threads, or DANTE_NUM_THREADS if set).");
  m.def("get_threads", [] { return dante::resolve_threads(0); }, "Number of threads evaluation will use.");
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
