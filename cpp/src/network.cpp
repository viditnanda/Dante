// SPDX-License-Identifier: MIT
//
// Weak orders to strict networks.  In each direction, consecutive levels of
// the word are grouped into blocks that share a grid index; distinct blocks
// are strictly ordered, and a block of size b contributes 1/b!.  Summing
// over all groupings recovers the exact grid formula.
#include <stdexcept>

#include "dante/core.hpp"

namespace dante {

std::vector<Network> block_networks(const Config& cfg, const std::vector<Index>& N) {
  const int d = cfg.d;
  if (static_cast<int>(N.size()) != d) throw std::invalid_argument("grid dimension does not match configuration");
  const std::vector<int> L = cfg.lengths();
  // number of groupings in direction c: 2^(p_c - 1)  (one when p_c = 0)
  std::vector<unsigned> ncuts(d);
  for (int c = 0; c < d; ++c) ncuts[c] = L[c] > 0 ? (1u << (L[c] - 1)) : 1u;

  std::vector<Network> out;
  std::vector<unsigned> cut(d, 0);
  while (true) {
    Network net;
    std::vector<std::vector<int>> var_of_level(d);
    double weight = 1.0;
    for (int c = 0; c < d; ++c) {
      int block_start = static_cast<int>(net.var_dir.size());
      int size = 0;
      for (int j = 0; j < L[c]; ++j) {
        if (j > 0 && (cut[c] >> (j - 1) & 1u)) {
          for (int t = 2; t <= size; ++t) weight /= t;
          size = 0;
        }
        if (size == 0) {
          if (static_cast<int>(net.var_dir.size()) > block_start) {
            int prev = static_cast<int>(net.var_dir.size()) - 1;
            net.edges.emplace_back(prev, prev + 1);
          }
          net.var_dir.push_back(c);
          net.var_size.push_back(N[c]);
        }
        ++size;
        var_of_level[c].push_back(static_cast<int>(net.var_dir.size()) - 1);
      }
      for (int t = 2; t <= size; ++t) weight /= t;
    }
    net.weight = weight;
    for (int a = 0; a < cfg.degree(); ++a) {
      Network::Factor f;
      f.mask = cfg.active_mask(a);
      f.channel = cfg.channel[a];
      for (int c = 0; c < d; ++c)
        if (cfg.pos[a][c] >= 0) f.vars.push_back(var_of_level[c][cfg.pos[a][c]]);
      net.factors.push_back(std::move(f));
    }
    out.push_back(std::move(net));
    int c = 0;
    for (; c < d; ++c) {
      if (++cut[c] < ncuts[c]) break;
      cut[c] = 0;
    }
    if (c == d) break;
  }
  return out;
}

Network split_network(const Config& cfg, const std::vector<Index>& N) {
  const int d = cfg.d;
  if (static_cast<int>(N.size()) != d) throw std::invalid_argument("grid dimension does not match configuration");
  const std::vector<int> L = cfg.lengths();
  Network net;
  std::vector<std::vector<int>> var_of_level(d);
  for (int c = 0; c < d; ++c)
    for (int j = 0; j < L[c]; ++j) {
      if (j > 0) net.edges.emplace_back(static_cast<int>(net.var_dir.size()) - 1, static_cast<int>(net.var_dir.size()));
      var_of_level[c].push_back(static_cast<int>(net.var_dir.size()));
      net.var_dir.push_back(c);
      net.var_size.push_back(N[c]);
    }
  for (int a = 0; a < cfg.degree(); ++a) {
    Network::Factor f;
    f.mask = cfg.active_mask(a);
    f.channel = cfg.channel[a];
    for (int c = 0; c < d; ++c)
      if (cfg.pos[a][c] >= 0) f.vars.push_back(var_of_level[c][cfg.pos[a][c]]);
    net.factors.push_back(std::move(f));
  }
  return net;
}

Network with_channel_axes(const Network& net, int n) {
  Network out = net;
  for (auto& f : out.factors) {
    f.vars.push_back(out.num_vars());
    out.var_dir.push_back(-1);
    out.var_size.push_back(n);
  }
  return out;
}

}  // namespace dante
