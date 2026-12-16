// SPDX-License-Identifier: MIT
//
// Execution of an elimination plan.  Eliminating a variable x multiplies the
// factors that contain it (broadcast onto their joint variables, with x as the
// contiguous last axis), enforces order constraints with neighbours already
// present, and then sums x out.  An order neighbour that occurs in none of
// these factors is never materialised as a mask: summing x below (or above)
// it is a cumulative sum, which keeps the cost at the size of the product.
#include <algorithm>
#include <stdexcept>

#include "dante/core.hpp"
#include "program.hpp"
#include "weak.hpp"

namespace dante {

namespace {

Tensor face_tensor(const Network& net, const Network::Factor& f, int channel, const Faces& faces) {
  Tensor t;
  t.vars = f.vars;
  for (int v : f.vars) t.shape.push_back(net.var_size[v]);
  t.data = faces.get(f.mask, channel);
  return t;
}

std::vector<Index> row_major_strides(const std::vector<Index>& shape) {
  std::vector<Index> s(shape.size());
  Index acc = 1;
  for (int j = static_cast<int>(shape.size()) - 1; j >= 0; --j) {
    s[j] = acc;
    acc *= shape[j];
  }
  return s;
}

// Pointwise product of the factors, broadcast onto out_vars (a superset of
// every factor's variables).
std::vector<double> broadcast_product(const std::vector<const Tensor*>& fs, const std::vector<int>& out_vars,
                                      const std::vector<Index>& shape) {
  const int r = static_cast<int>(out_vars.size());
  Index total = 1;
  for (Index s : shape) total *= s;
  std::vector<double> out(static_cast<std::size_t>(total), 1.0);
  if (total == 0) return out;
  const int F = static_cast<int>(fs.size());
  std::vector<std::vector<Index>> st(F, std::vector<Index>(r, 0));
  for (int f = 0; f < F; ++f) {
    const auto fstr = row_major_strides(fs[f]->shape);
    for (std::size_t j = 0; j < fs[f]->vars.size(); ++j) {
      auto it = std::find(out_vars.begin(), out_vars.end(), fs[f]->vars[j]);
      st[f][it - out_vars.begin()] = fstr[j];
    }
  }
  const Index inner = shape[r - 1];
  const Index outer = total / inner;
  std::vector<Index> idx(r, 0), off(F, 0);
  for (Index o = 0; o < outer; ++o) {
    double* dst = out.data() + o * inner;
    for (int f = 0; f < F; ++f) {
      const double* src = fs[f]->data->data() + off[f];
      const Index s = st[f][r - 1];
      if (s == 1) {
        for (Index j = 0; j < inner; ++j) dst[j] *= src[j];
      } else if (s == 0) {
        const double v = *src;
        for (Index j = 0; j < inner; ++j) dst[j] *= v;
      } else {
        for (Index j = 0; j < inner; ++j) dst[j] *= src[j * s];
      }
    }
    for (int ax = r - 2; ax >= 0; --ax) {
      ++idx[ax];
      for (int f = 0; f < F; ++f) off[f] += st[f][ax];
      if (idx[ax] < shape[ax]) break;
      for (int f = 0; f < F; ++f) off[f] -= st[f][ax] * shape[ax];
      idx[ax] = 0;
    }
  }
  return out;
}

// Zero the entries where !(index on axis a < index on axis b).  One of the two
// axes is always the last (contiguous) one, so each row is a prefix or suffix.
void mask_less(std::vector<double>& P, const std::vector<Index>& shape, int a, int b) {
  const int r = static_cast<int>(shape.size());
  const auto st = row_major_strides(shape);
  const Index n = shape[r - 1];
  if (n == 0) return;
  const Index rows = static_cast<Index>(P.size()) / n;
  const int other = (a == r - 1) ? b : a;
  for (Index q = 0; q < rows; ++q) {
    const Index io = (q * n / st[other]) % shape[other];
    double* row = P.data() + q * n;
    if (b == r - 1) {  // keep io < j
      for (Index j = 0; j <= std::min(io, n - 1); ++j) row[j] = 0.0;
    } else {           // keep j < io
      for (Index j = io; j < n; ++j) row[j] = 0.0;
    }
  }
}

// sum over x<y, u<v of A[x,u] C[x,v] D[y,u] B[y,v], streaming over pairs
// (x, y) with O(1) extra memory: for fixed (x, y), a running prefix over the
// second direction supplies the constraint u < v.
double ordered_four_cycle(const std::vector<double>& A, const std::vector<double>& C, const std::vector<double>& D,
                          const std::vector<double>& B, Index na, Index nb) {
  double total = 0;
  for (Index x = 0; x < na; ++x) {
    const double* ax = A.data() + x * nb;
    const double* cx = C.data() + x * nb;
    for (Index y = x + 1; y < na; ++y) {
      const double* dy = D.data() + y * nb;
      const double* by = B.data() + y * nb;
      double acc = 0, s = 0;
      for (Index v = 0; v < nb; ++v) {
        s += acc * cx[v] * by[v];
        acc += ax[v] * dy[v];
      }
      total += s;
    }
  }
  return total;
}

std::vector<double> transpose(const std::vector<double>& M, Index r, Index c) {
  std::vector<double> T(M.size());
  for (Index i = 0; i < r; ++i)
    for (Index j = 0; j < c; ++j) T[j * r + i] = M[i * c + j];
  return T;
}

double four_cycle_step(const NetworkPlan& plan, std::vector<Tensor>& factors) {
  const auto& sz = plan.net.var_size;
  const int x = plan.fc[0], y = plan.fc[1], u = plan.fc[2], v = plan.fc[3];
  const Index na = sz[x], nb = sz[u];
  // the four cross-pair matrices, rows indexed by {x,y}, columns by {u,v}
  const int rowv[4] = {x, x, y, y}, colv[4] = {u, v, u, v};
  std::vector<std::vector<double>> M(4, std::vector<double>(static_cast<std::size_t>(na * nb), 1.0));
  double scalar = 1;
  for (const Tensor& t : factors) {
    if (t.vars.empty()) {
      scalar *= (*t.data)[0];
      continue;
    }
    int target = -1;
    for (int i = 0; i < 4 && target < 0; ++i) {
      bool ok = true;
      for (int w : t.vars) ok = ok && (w == rowv[i] || w == colv[i]);
      if (ok) target = i;
    }
    if (target < 0) throw std::logic_error("factor does not fit the four-cycle");
    std::vector<int> mats{rowv[target], colv[target]};
    std::vector<Index> shp{na, nb};
    std::vector<const Tensor*> one{&t};
    std::vector<double> E = broadcast_product(one, mats, shp);
    auto& Mt = M[target];
    for (std::size_t q = 0; q < Mt.size(); ++q) Mt[q] *= E[q];
  }
  // stream over pairs in the shorter direction
  if (na <= nb) return scalar * ordered_four_cycle(M[0], M[1], M[2], M[3], na, nb);
  return scalar * ordered_four_cycle(transpose(M[0], na, nb), transpose(M[2], na, nb), transpose(M[1], na, nb),
                                     transpose(M[3], na, nb), nb, na);
}

void eliminate(int x, std::vector<Tensor>& factors, std::vector<std::pair<int, int>>& edges,
               const std::vector<Index>& var_size) {
  std::vector<Tensor> keep;
  std::vector<const Tensor*> with;
  std::vector<Tensor> owned;
  owned.reserve(factors.size());
  for (auto& t : factors) {
    if (std::find(t.vars.begin(), t.vars.end(), x) != t.vars.end())
      owned.push_back(std::move(t));
    else
      keep.push_back(std::move(t));
  }
  for (auto& t : owned) with.push_back(&t);

  std::vector<int> V;
  for (const Tensor* t : with)
    for (int v : t->vars)
      if (v != x && std::find(V.begin(), V.end(), v) == V.end()) V.push_back(v);
  V.push_back(x);
  std::vector<Index> shape;
  for (int v : V) shape.push_back(var_size[v]);

  int lo = -1, hi = -1;
  for (auto [a, b] : edges) {
    if (b == x) lo = a;
    if (a == x) hi = b;
  }
  auto axis_of = [&](int v) {
    auto it = std::find(V.begin(), V.end(), v);
    return it == V.end() ? -1 : static_cast<int>(it - V.begin());
  };
  const int r = static_cast<int>(V.size());
  std::vector<double> P = broadcast_product(with, V, shape);
  const int lo_ax = lo >= 0 ? axis_of(lo) : -1;
  const int hi_ax = hi >= 0 ? axis_of(hi) : -1;
  if (lo_ax >= 0) mask_less(P, shape, lo_ax, r - 1);
  if (hi_ax >= 0) mask_less(P, shape, r - 1, hi_ax);
  const bool lo_out = lo >= 0 && lo_ax < 0;
  const bool hi_out = hi >= 0 && hi_ax < 0;

  const Index n = shape[r - 1];
  const Index rows = n == 0 ? 0 : static_cast<Index>(P.size()) / n;
  Tensor G;
  G.vars.assign(V.begin(), V.end() - 1);
  G.shape.assign(shape.begin(), shape.end() - 1);
  std::vector<double> out;
  if (!lo_out && !hi_out) {
    out.assign(static_cast<std::size_t>(rows), 0.0);
    for (Index q = 0; q < rows; ++q) {
      double s = 0;
      const double* p = P.data() + q * n;
      for (Index j = 0; j < n; ++j) s += p[j];
      out[q] = s;
    }
  } else if (hi_out && !lo_out) {  // G(..., y) = sum_{x < y}
    out.assign(static_cast<std::size_t>(rows * n), 0.0);
    for (Index q = 0; q < rows; ++q) {
      const double* p = P.data() + q * n;
      double* g = out.data() + q * n;
      double s = 0;
      for (Index j = 0; j < n; ++j) {
        g[j] = s;
        s += p[j];
      }
    }
    G.vars.push_back(hi);
    G.shape.push_back(n);
  } else if (lo_out && !hi_out) {  // G(..., y) = sum_{x > y}
    out.assign(static_cast<std::size_t>(rows * n), 0.0);
    for (Index q = 0; q < rows; ++q) {
      const double* p = P.data() + q * n;
      double* g = out.data() + q * n;
      double s = 0;
      for (Index j = n - 1; j >= 0; --j) {
        g[j] = s;
        s += p[j];
      }
    }
    G.vars.push_back(lo);
    G.shape.push_back(n);
  } else {  // G(..., l, h) = sum_{l < x < h} = E[h] - I[l]
    out.assign(static_cast<std::size_t>(rows * n * n), 0.0);
    std::vector<double> E(n), I(n);
    for (Index q = 0; q < rows; ++q) {
      const double* p = P.data() + q * n;
      double s = 0;
      for (Index j = 0; j < n; ++j) {
        E[j] = s;
        s += p[j];
        I[j] = s;
      }
      double* g = out.data() + q * n * n;
      for (Index l = 0; l < n; ++l)
        for (Index h = 0; h < n; ++h) g[l * n + h] = E[h] - I[l];
    }
    G.vars.push_back(lo);
    G.vars.push_back(hi);
    G.shape.push_back(n);
    G.shape.push_back(n);
  }
  G.data = std::make_shared<const std::vector<double>>(std::move(out));
  keep.push_back(std::move(G));
  factors.swap(keep);

  std::vector<std::pair<int, int>> e2;
  for (auto [a, b] : edges)
    if (a != x && b != x) e2.emplace_back(a, b);
  if (lo >= 0 && hi >= 0) e2.emplace_back(lo, hi);
  edges.swap(e2);
}

}  // namespace

double execute(const NetworkPlan& plan, const Faces& faces, const std::vector<int>* channels) {
  if (!plan.program) return execute_reference(plan, faces, channels);
  for (int v = 0; v < plan.net.num_vars(); ++v)
    if (plan.net.var_size[v] == 0) return 0.0;
  if (channels && channels->size() != plan.net.factors.size()) throw std::invalid_argument("one channel per point");
  return run(*plan.program, plan.net, faces, channels);
}

double execute_reference(const NetworkPlan& plan, const Faces& faces, const std::vector<int>* channels) {
  const Network& net = plan.net;
  for (int v = 0; v < net.num_vars(); ++v)
    if (net.var_size[v] == 0) return 0.0;
  if (channels && channels->size() != net.factors.size()) throw std::invalid_argument("one channel per point");
  std::vector<Tensor> factors;
  for (std::size_t a = 0; a < net.factors.size(); ++a) {
    const auto& f = net.factors[a];
    const int ch = channels ? (*channels)[a] : f.channel;
    if (ch < 0 || ch >= faces.n()) throw std::invalid_argument("channel out of range");
    factors.push_back(face_tensor(net, f, ch, faces));
  }
  std::vector<std::pair<int, int>> edges = net.edges;
  for (int x : plan.order) eliminate(x, factors, edges, net.var_size);
  if (plan.four_cycle) return net.weight * four_cycle_step(plan, factors);
  double r = net.weight;
  for (const auto& t : factors) {
    if (!t.vars.empty()) throw std::logic_error("plan left a variable uneliminated");
    r *= (*t.data)[0];
  }
  return r;
}

void execute_batched(const BatchPlan& bp, const Faces& faces, double* out) {
  if (!bp.ok) throw std::logic_error("batch plan unavailable");
  std::fill(out, out + bp.out_size, 0.0);
  const Network& any = bp.weak ? bp.weak_net : bp.nets.front();
  for (int v = 0; v < any.num_vars(); ++v)
    if (any.var_dir[v] >= 0 && any.var_size[v] == 0) return;
  if (bp.weak) {
    run_weak_batched(*bp.weak, bp.weak_net, faces, out);
    return;
  }
  for (std::size_t i = 0; i < bp.strict.size(); ++i) run_batched(*bp.strict[i], bp.nets[i], faces, out);
}

double execute(const Plan& plan, const Faces& faces, const std::vector<int>* channels) {
  if (plan.weak) {
    const Network& net = plan.weak_plan.net;
    for (int v = 0; v < net.num_vars(); ++v)
      if (net.var_size[v] == 0) return 0.0;
    if (channels && channels->size() != net.factors.size()) throw std::invalid_argument("one channel per point");
    return run_weak(*plan.weak, net, faces, channels);
  }
  double s = 0;
  for (const auto& p : plan.parts) s += execute(p, faces, channels);
  return s;
}

}  // namespace dante
