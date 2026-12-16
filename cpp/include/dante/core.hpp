// Dante: iterated cubical integrals of grid data on cubes of every dimension.
//
// Core data structures.  A configuration is k points, each with a position in
// every direction (-1 when absent) and a channel.  Grid data are vertex
// values of shape (N_1+1, ..., N_d+1, n), row-major, channel last; they are
// turned once into face (corner-field) arrays, which are the only data the
// contraction kernels read.
//
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace dante {

using Index = std::int64_t;
using Buffer = std::shared_ptr<const std::vector<double>>;

// ---------------------------------------------------------------- configurations

struct Config {
  int d = 0;
  std::vector<std::vector<int>> pos;  // pos[a][c] = position of point a in direction c, or -1
  std::vector<int> channel;           // channel[a]

  int degree() const { return static_cast<int>(pos.size()); }
  std::vector<int> lengths() const;   // p_c = number of points active in direction c
  unsigned active_mask(int a) const;  // bitmask of directions in which point a is active
  void validate(int n_channels = -1) const;  // throws std::invalid_argument
  std::vector<int> key() const;       // flat encoding (assumes canonical point order)
};

// ---------------------------------------------------------------- face arrays

class Faces {
 public:
  // data: row-major vertex values of shape (N_1+1, ..., N_d+1, n).
  Faces(const double* data, const std::vector<Index>& vertex_shape, int n_channels);

  int d() const { return d_; }
  int n() const { return n_; }
  const std::vector<Index>& N() const { return N_; }  // numbers of intervals

  // Corner field of the face spanned by the directions in `mask`, for one
  // channel: row-major over the directions of the mask in increasing order,
  // entry = mixed |S|-fold difference of the vertex values over the box.
  const Buffer& get(unsigned mask, int channel) const { return faces_[mask][channel]; }

 private:
  int d_, n_;
  std::vector<Index> N_;
  std::vector<std::vector<Buffer>> faces_;  // [mask][channel]
};

// ---------------------------------------------------------------- tensors

struct Tensor {
  std::vector<int> vars;    // variable ids, one per axis
  std::vector<Index> shape;
  Buffer data;
  Index size() const;
};

// ---------------------------------------------------------------- networks

// A strict contraction network: variables are grid levels, factors are
// arrays over sets of variables, and edges (lo, hi) are strict order
// constraints lo < hi between consecutive levels of one direction.
struct Network {
  struct Factor {
    std::vector<int> vars;  // axes of the face array, in increasing direction order
    unsigned mask;          // which face array
    int channel;
  };
  std::vector<int> var_dir;
  std::vector<Index> var_size;
  std::vector<Factor> factors;
  std::vector<std::pair<int, int>> edges;
  double weight = 1.0;    // product of 1/b! over the blocks
  int num_vars() const { return static_cast<int>(var_dir.size()); }
};

// The weak-order sum of a configuration as a weighted sum of strict networks,
// one for each way of grouping consecutive levels of each word into blocks
// of equal grid index.
std::vector<Network> block_networks(const Config& cfg, const std::vector<Index>& N);

// ---------------------------------------------------------------- planning

struct NetworkPlan {
  Network net;
  std::vector<int> order;  // elimination order of the variables
  // When set, the levels left after `order` form an ordered four-cycle
  // x < y (one direction), u < v (another) with factors on the four cross
  // pairs; it is finished by the streaming four-cycle kernel.
  bool four_cycle = false;
  int fc[4] = {-1, -1, -1, -1};  // x, y, u, v
  double cost = 0;         // estimated floating-point work
  int exponent = 0;        // largest number of grid axes touched by one step
};

struct Plan {
  std::vector<NetworkPlan> parts;
  double cost = 0;
  int exponent = 0;
  std::string describe() const;
};

struct PlannerOptions {
  int exhaustive_max_vars = 11;  // exhaustive search below this size, greedy above
};

NetworkPlan plan_network(const Network& net, const PlannerOptions& opt = {});
Plan make_plan(const Config& cfg, const std::vector<Index>& N, const PlannerOptions& opt = {});

// ---------------------------------------------------------------- execution

double execute(const NetworkPlan& plan, const Faces& faces);
double execute(const Plan& plan, const Faces& faces);

// An engine owns the face arrays of one input and caches plans by
// configuration.
class Engine {
 public:
  Engine(const double* data, const std::vector<Index>& vertex_shape, int n_channels, PlannerOptions opt = {});
  const Faces& faces() const { return faces_; }
  std::shared_ptr<const Plan> plan(const Config& cfg);
  double coordinate(const Config& cfg);

 private:
  Faces faces_;
  PlannerOptions opt_;
  std::map<std::vector<int>, std::shared_ptr<const Plan>> cache_;
  std::mutex mu_;
};

}  // namespace dante
