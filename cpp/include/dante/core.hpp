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
#include <functional>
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
  std::vector<int> shape_key() const; // as key(), without channels: plans depend only on this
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
  // All channels of a face at once: row-major over the directions of the
  // mask, then the channel (fastest).
  const Buffer& stacked(unsigned mask) const { return stacked_[mask]; }

 private:
  int d_, n_;
  std::vector<Index> N_;
  std::vector<std::vector<Buffer>> faces_;  // [mask][channel]
  std::vector<Buffer> stacked_;             // [mask]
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

// One variable per level of every word, with order edges between consecutive
// levels (weight 1).  Read strictly it is the finest block network; read
// weakly (lexicographic in cell index and in-cell position) it is the whole
// weak-order sum, see cpp/src/weak.hpp.
Network split_network(const Config& cfg, const std::vector<Index>& N);

// The same network with one extra variable per point (direction -1, size n):
// its channel.  Channel variables are never eliminated, so contracting the
// network yields every colouring of the configuration at once.
Network with_channel_axes(const Network& net, int n);

// ---------------------------------------------------------------- planning

struct Program;      // a strict network plan compiled for execution (cpp/src/program.hpp)
struct WeakProgram;  // a weak network compiled for execution (cpp/src/weak.hpp)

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
  std::shared_ptr<const Program> program;  // set by make_plan and the plan cache
};

struct Plan {
  // Either a single weak network with polynomial ties (weak != nullptr), or a
  // weighted sum of strict block networks (parts).
  std::shared_ptr<const WeakProgram> weak;
  NetworkPlan weak_plan;
  std::vector<NetworkPlan> parts;
  double cost = 0;
  int exponent = 0;
  std::string describe() const;
};

struct PlannerOptions {
  double batch_max_doubles = double(1 << 25);  // memory cap for colour-batched intermediates
  bool colour_batch = true;                    // used by the Python entry point
  int exhaustive_max_vars = 11;  // exhaustive search below this size, greedy above
  bool weak_ties = true;         // one weak network with polynomial ties where possible
  int weak_min_networks = 16;    // ... when the block-network formula would need at least this many networks
};

// Default options used by the Python bindings (settable for testing and benchmarks).
PlannerOptions& default_planner_options();

NetworkPlan plan_network(const Network& net, const PlannerOptions& opt = {});
double block_network_count(const Config& cfg);  // prod over directions of 2^(p_c - 1)
Plan make_plan(const Config& cfg, const std::vector<Index>& N, const PlannerOptions& opt = {});

// ---------------------------------------------------------------- execution

// Execution uses the channels stored in the plan's factors, or, when given,
// channels[a] for the factor of point a (plans are shared across colourings).
double execute(const NetworkPlan& plan, const Faces& faces, const std::vector<int>* channels = nullptr);
// The uncompiled executor, kept as an independent check of the compiled one.
double execute_reference(const NetworkPlan& plan, const Faces& faces, const std::vector<int>* channels = nullptr);
double execute(const Plan& plan, const Faces& faces, const std::vector<int>* channels = nullptr);

// ---------------------------------------------------------------- threads

// Default number of threads: DANTE_NUM_THREADS if set, else 0, meaning all
// hardware threads.  resolve_threads turns a request (<= 0: the default)
// into a positive count.
int& default_threads();
int resolve_threads(int requested);
// fn(0), ..., fn(count - 1) on up to `threads` threads, dynamically scheduled;
// the first exception thrown is rethrown after all threads have joined.
void parallel_for(std::size_t count, int threads, const std::function<void(std::size_t)>& fn);

// Coordinates of many configurations over B inputs stored consecutively at X
// (each of vertex shape vshape with n channels, channel fastest):
// out[b * cfgs.size() + i].  Uses colour batching, the Chen path in d = 1 and
// threads as described in cpp/src/evaluate.cpp; results do not depend on the
// number of threads.
void evaluate_many(const double* X, std::size_t B, const std::vector<Index>& vshape, int n, std::vector<Config>& cfgs,
                   double* out, int threads = 0);

// Parameter dimension one: every word of length 1..depth of the piecewise
// linear path through the rows of X (points x n, row-major), by Chen's
// identity.  out has n + n^2 + ... + n^depth entries, level by level, each
// level row-major with the first letter slowest.
void chen_signature(const double* X, Index points, int n, int depth, double* out);

// Every colouring of one uncoloured configuration at once (channel axes).
// Unavailable (ok = false) when a part needs the four-cycle kernel or the
// largest intermediate would exceed the memory cap.
struct BatchPlan {
  bool ok = false;
  int k = 0, n = 0;
  Index out_size = 0;                 // n^k, row-major over the points' channels
  double peak = 0;                    // largest intermediate, in doubles
  std::shared_ptr<const WeakProgram> weak;
  Network weak_net;
  std::vector<std::shared_ptr<const Program>> strict;
  std::vector<Network> nets;
};
// out[0 .. n^k) receives the coordinates of all colourings.
void execute_batched(const BatchPlan& bp, const Faces& faces, double* out);

// Process-wide, thread-safe cache of plans keyed by the uncoloured
// configuration and the grid shape.  Planning a network is also memoised on
// its structure, since many networks recur across configurations.
class PlanCache {
 public:
  static PlanCache& global();
  std::shared_ptr<const Plan> get(const Config& cfg, const std::vector<Index>& N, const PlannerOptions& opt = {});
  std::shared_ptr<const BatchPlan> batch(const Config& cfg, const std::vector<Index>& N, int n,
                                         const PlannerOptions& opt = {});
  // Lookups that never plan (nullptr when not cached yet).
  std::shared_ptr<const Plan> find(const Config& cfg, const std::vector<Index>& N, const PlannerOptions& opt = {}) const;
  std::shared_ptr<const BatchPlan> find_batch(const Config& cfg, const std::vector<Index>& N, int n,
                                              const PlannerOptions& opt = {}) const;
  std::size_t size() const;           // number of cached configuration plans
  std::size_t network_size() const;   // number of memoised network plans
  void clear();

 private:
  struct Memo {
    std::vector<int> order;
    bool four_cycle = false;
    int fc[4] = {-1, -1, -1, -1};
    double cost = 0;
    int exponent = 0;
    std::shared_ptr<const Program> program;
  };
  NetworkPlan plan_network_memo(const Network& net, const PlannerOptions& opt);
  mutable std::mutex mu_;
  std::map<std::pair<std::vector<int>, std::vector<Index>>, std::shared_ptr<const Plan>> plans_;
  std::map<std::vector<Index>, Memo> networks_;
  std::map<std::vector<Index>, std::shared_ptr<const WeakProgram>> weak_;
  std::map<std::pair<std::vector<int>, std::vector<Index>>, std::shared_ptr<const BatchPlan>> batches_;
};

// An engine owns the face arrays of one input; plans come from the global cache.
class Engine {
 public:
  Engine(const double* data, const std::vector<Index>& vertex_shape, int n_channels, PlannerOptions opt = {});
  const Faces& faces() const { return faces_; }
  std::shared_ptr<const Plan> plan(const Config& cfg);
  double coordinate(const Config& cfg);

 private:
  Faces faces_;
  PlannerOptions opt_;
};

}  // namespace dante
