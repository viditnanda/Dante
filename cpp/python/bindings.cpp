// SPDX-License-Identifier: MIT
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

// Many configurations over one input (batch = false) or over each slice of the
// leading axis (batch = true).  Plans are fetched once; the GIL is released.
nb::ndarray<nb::numpy, double> evaluate(const Array& X, const std::vector<Positions>& pos,
                                        const std::vector<std::vector<int>>& ch, bool batch) {
  if (pos.size() != ch.size()) throw std::invalid_argument("positions and channels differ in length");
  const std::size_t lead = batch ? 1 : 0;
  if (X.ndim() < lead + 2) throw std::invalid_argument("expected grid axes followed by one channel axis");
  const std::size_t B = batch ? X.shape(0) : 1;
  const int d = static_cast<int>(X.ndim() - lead) - 1;
  std::vector<dante::Index> vshape;
  for (std::size_t j = lead; j + 1 < X.ndim(); ++j) vshape.push_back(static_cast<dante::Index>(X.shape(j)));
  const int n = static_cast<int>(X.shape(X.ndim() - 1));
  std::size_t slice = static_cast<std::size_t>(n);
  for (auto v : vshape) slice *= static_cast<std::size_t>(v);
  const std::size_t m = pos.size();
  auto* out = new double[B * m];
  nb::capsule owner(out, [](void* p) noexcept { delete[] static_cast<double*>(p); });
  {
    nb::gil_scoped_release release;
    std::vector<dante::Config> cfgs;
    std::vector<std::shared_ptr<const dante::Plan>> plans;
    std::vector<dante::Index> N;
    for (auto v : vshape) N.push_back(v - 1);
    for (std::size_t i = 0; i < m; ++i) {
      cfgs.push_back(make_config(d, pos[i], ch[i]));
      cfgs.back().validate(n);
      plans.push_back(cfgs.back().degree() ? dante::PlanCache::global().get(cfgs.back(), N, dante::default_planner_options()) : nullptr);
    }
    for (std::size_t b = 0; b < B; ++b) {
      dante::Faces faces(X.data() + b * slice, vshape, n);
      for (std::size_t i = 0; i < m; ++i)
        out[b * m + i] = plans[i] ? dante::execute(*plans[i], faces, &cfgs[i].channel) : 1.0;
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
  m.def("plan_cache_info", [] {
    auto& c = dante::PlanCache::global();
    return nb::make_tuple(c.size(), c.network_size());
  }, "(cached configuration plans, memoised network plans)");
  m.def("clear_plan_cache", [] { dante::PlanCache::global().clear(); });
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
