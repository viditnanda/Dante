// SPDX-License-Identifier: MIT
#include <algorithm>
#include <stdexcept>
#include <string>

#include "dante/core.hpp"

namespace dante {

std::vector<int> Config::lengths() const {
  std::vector<int> L(d, 0);
  for (const auto& p : pos)
    for (int c = 0; c < d; ++c)
      if (p[c] >= 0) ++L[c];
  return L;
}

unsigned Config::active_mask(int a) const {
  unsigned m = 0;
  for (int c = 0; c < d; ++c)
    if (pos[a][c] >= 0) m |= 1u << c;
  return m;
}

void Config::validate(int n_channels) const {
  if (d < 1 || d > 16) throw std::invalid_argument("dimension must be between 1 and 16");
  if (channel.size() != pos.size()) throw std::invalid_argument("one channel per point");
  for (std::size_t a = 0; a < pos.size(); ++a) {
    if (static_cast<int>(pos[a].size()) != d) throw std::invalid_argument("position tuple of wrong length");
    if (active_mask(static_cast<int>(a)) == 0) throw std::invalid_argument("every point must be active somewhere");
    if (channel[a] < 0 || (n_channels >= 0 && channel[a] >= n_channels))
      throw std::invalid_argument("channel " + std::to_string(channel[a]) + " out of range");
  }
  for (int c = 0; c < d; ++c) {
    std::vector<int> occ;
    for (const auto& p : pos)
      if (p[c] >= 0) occ.push_back(p[c]);
    std::sort(occ.begin(), occ.end());
    for (std::size_t j = 0; j < occ.size(); ++j)
      if (occ[j] != static_cast<int>(j))
        throw std::invalid_argument("positions in direction " + std::to_string(c) + " must be 0..p-1 without repetition");
  }
}

std::vector<int> Config::key() const {
  std::vector<int> k{d, degree()};
  for (std::size_t a = 0; a < pos.size(); ++a) {
    k.insert(k.end(), pos[a].begin(), pos[a].end());
    k.push_back(channel[a]);
  }
  return k;
}

std::vector<int> Config::shape_key() const {
  std::vector<int> k{d, degree()};
  for (const auto& p : pos) k.insert(k.end(), p.begin(), p.end());
  return k;
}

}  // namespace dante
