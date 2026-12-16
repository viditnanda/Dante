// SPDX-License-Identifier: MIT
#include <stdexcept>

#include "dante/core.hpp"

namespace dante {

namespace {

// Forward difference along one axis of a row-major array, in place.
void diff_axis(std::vector<double>& a, std::vector<Index>& shape, int axis) {
  Index outer = 1, inner = 1;
  for (int j = 0; j < axis; ++j) outer *= shape[j];
  for (std::size_t j = axis + 1; j < shape.size(); ++j) inner *= shape[j];
  const Index len = shape[axis];
  if (len == 0) return;
  std::vector<double> out(static_cast<std::size_t>(outer * (len - 1) * inner));
  for (Index o = 0; o < outer; ++o)
    for (Index l = 0; l + 1 < len; ++l) {
      const double* lo = a.data() + (o * len + l) * inner;
      const double* hi = lo + inner;
      double* dst = out.data() + (o * (len - 1) + l) * inner;
      for (Index i = 0; i < inner; ++i) dst[i] = hi[i] - lo[i];
    }
  a.swap(out);
  shape[axis] = len - 1;
}

}  // namespace

Faces::Faces(const double* data, const std::vector<Index>& vshape, int n_channels)
    : d_(static_cast<int>(vshape.size())), n_(n_channels) {
  if (d_ < 1 || d_ > 16) throw std::invalid_argument("dimension must be between 1 and 16");
  if (n_ < 1) throw std::invalid_argument("at least one channel");
  for (Index s : vshape) {
    if (s < 1) throw std::invalid_argument("each grid axis needs at least one vertex");
    N_.push_back(s - 1);
  }
  // row-major strides of the vertex array (grid axes, then channel)
  std::vector<Index> stride(d_ + 1);
  stride[d_] = 1;
  for (int c = d_ - 1; c >= 0; --c) stride[c] = stride[c + 1] * (c + 1 == d_ ? n_ : vshape[c + 1]);

  faces_.assign(std::size_t(1) << d_, {});
  for (unsigned mask = 1; mask < (1u << d_); ++mask) {
    std::vector<int> dims;
    for (int c = 0; c < d_; ++c)
      if (mask & (1u << c)) dims.push_back(c);
    const int r = static_cast<int>(dims.size());
    std::vector<Index> shape(r);
    Index total = 1;
    for (int j = 0; j < r; ++j) total *= (shape[j] = vshape[dims[j]]);
    faces_[mask].resize(n_);
    for (int ch = 0; ch < n_; ++ch) {
      std::vector<double> a(static_cast<std::size_t>(total));
      std::vector<Index> idx(r, 0);
      for (Index t = 0; t < total; ++t) {
        Index off = ch;
        for (int j = 0; j < r; ++j) off += idx[j] * stride[dims[j]];
        a[t] = data[off];
        for (int j = r - 1; j >= 0; --j) {
          if (++idx[j] < shape[j]) break;
          idx[j] = 0;
        }
      }
      std::vector<Index> sh = shape;
      for (int j = 0; j < r; ++j) diff_axis(a, sh, j);
      faces_[mask][ch] = std::make_shared<const std::vector<double>>(std::move(a));
    }
  }
  stacked_.assign(std::size_t(1) << d_, nullptr);
  for (unsigned mask = 1; mask < (1u << d_); ++mask) {
    const Index m = static_cast<Index>(faces_[mask][0]->size());
    std::vector<double> st(static_cast<std::size_t>(m * n_));
    for (int ch = 0; ch < n_; ++ch) {
      const auto& a = *faces_[mask][ch];
      for (Index t = 0; t < m; ++t) st[t * n_ + ch] = a[t];
    }
    stacked_[mask] = std::make_shared<const std::vector<double>>(std::move(st));
  }
}

Index Tensor::size() const {
  Index s = 1;
  for (Index x : shape) s *= x;
  return s;
}

}  // namespace dante
