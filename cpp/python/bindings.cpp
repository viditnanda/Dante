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
    return dante::Engine(X.data(), shape, static_cast<int>(X.shape(X.ndim() - 1)));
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

  m.def(
      "plan_summary",
      [](int d, const Positions& pos, const std::vector<int>& ch, const std::vector<dante::Index>& N) {
        auto p = dante::make_plan(make_config(d, pos, ch), N);
        return nb::make_tuple(p.exponent, p.cost, static_cast<int>(p.parts.size()));
      },
      "d"_a, "positions"_a, "channels"_a, "N"_a, "(exponent, estimated work, number of block networks)");
}
