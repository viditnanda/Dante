// SPDX-License-Identifier: MIT
//
// Compilation and execution of network plans.  `compile` replays the
// elimination order symbolically (variables and shapes only) and records, for
// each step, where its operands live and how they broadcast; `run` then only
// moves numbers.  Scratch buffers are thread-local and keep their capacity
// between calls, so steady-state execution allocates nothing.
#include "program.hpp"

#include <algorithm>
#include <stdexcept>

namespace dante {

namespace {

std::vector<Index> row_major(const std::vector<Index>& shape) {
  std::vector<Index> s(shape.size());
  Index acc = 1;
  for (int j = static_cast<int>(shape.size()) - 1; j >= 0; --j) {
    s[j] = acc;
    acc *= shape[j];
  }
  return s;
}

struct SlotInfo {
  std::vector<int> vars;
  std::vector<Index> shape;
};

std::vector<Index> strides_onto(const SlotInfo& s, const std::vector<int>& axes) {
  const auto own = row_major(s.shape);
  std::vector<Index> st(axes.size(), 0);
  for (std::size_t j = 0; j < s.vars.size(); ++j) {
    auto it = std::find(axes.begin(), axes.end(), s.vars[j]);
    if (it == axes.end()) throw std::logic_error("operand variable missing from step");
    st[it - axes.begin()] = own[j];
  }
  return st;
}

// sum over x<y, u<v of A[x,u] C[x,v] D[y,u] B[y,v]  (matrices na x nb, row-major)
double ordered_four_cycle(const double* A, const double* C, const double* D, const double* B, Index na, Index nb) {
  double total = 0;
  for (Index x = 0; x < na; ++x) {
    const double* ax = A + x * nb;
    const double* cx = C + x * nb;
    for (Index y = x + 1; y < na; ++y) {
      const double* dy = D + y * nb;
      const double* by = B + y * nb;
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

struct Scratch {
  std::vector<std::vector<double>> slots;
  std::vector<const double*> ptr;
  std::vector<double> P, E, I;
  std::vector<Index> idx, off;
  std::vector<double> M[4], T[4];
};

Scratch& scratch() {
  thread_local Scratch s;
  return s;
}

}  // namespace

Program compile(const NetworkPlan& plan, const Network* override_net) {
  const Network& net = override_net ? *override_net : plan.net;
  Program prog;
  for (int v = 0; v < net.num_vars(); ++v)
    if (net.var_dir[v] < 0) prog.batched = true;
  std::vector<SlotInfo> info;
  std::vector<int> live;
  for (const auto& f : net.factors) {
    SlotInfo s;
    s.vars = f.vars;
    for (int v : f.vars) s.shape.push_back(net.var_size[v]);
    live.push_back(static_cast<int>(info.size()));
    info.push_back(std::move(s));
  }
  prog.n_faces = static_cast<int>(info.size());
  auto edges = net.edges;

  for (int x : plan.order) {
    Program::Step st;
    std::vector<int> with, keep;
    for (int sl : live)
      (std::find(info[sl].vars.begin(), info[sl].vars.end(), x) != info[sl].vars.end() ? with : keep).push_back(sl);
    std::vector<int> V;
    for (int sl : with)
      for (int v : info[sl].vars)
        if (v != x && std::find(V.begin(), V.end(), v) == V.end()) V.push_back(v);
    V.push_back(x);
    for (int v : V) st.shape.push_back(net.var_size[v]);
    st.vstride = row_major(st.shape);
    for (int sl : with) st.in.push_back({sl, strides_onto(info[sl], V)});
    int lo = -1, hi = -1;
    for (auto [a, b] : edges) {
      if (b == x) lo = a;
      if (a == x) hi = b;
    }
    auto axis_of = [&](int v) {
      auto it = std::find(V.begin(), V.end(), v);
      return it == V.end() ? -1 : static_cast<int>(it - V.begin());
    };
    st.lo_ax = lo >= 0 ? axis_of(lo) : -1;
    st.hi_ax = hi >= 0 ? axis_of(hi) : -1;
    const bool lo_out = lo >= 0 && st.lo_ax < 0, hi_out = hi >= 0 && st.hi_ax < 0;
    st.mode = lo_out && hi_out ? 3 : hi_out ? 1 : lo_out ? 2 : 0;
    st.total = 1;
    for (Index s : st.shape) st.total *= s;
    st.n = st.shape.back();
    st.rows = st.n == 0 ? 0 : st.total / st.n;

    SlotInfo out;
    out.vars.assign(V.begin(), V.end() - 1);
    out.shape.assign(st.shape.begin(), st.shape.end() - 1);
    if (st.mode == 1 || st.mode == 3) {
      if (st.mode == 3) {
        out.vars.push_back(lo);
        out.shape.push_back(st.n);
      }
      out.vars.push_back(hi);
      out.shape.push_back(st.n);
    } else if (st.mode == 2) {
      out.vars.push_back(lo);
      out.shape.push_back(st.n);
    }
    st.out_size = 1;
    for (Index s : out.shape) st.out_size *= s;
    st.out_slot = static_cast<int>(info.size());
    prog.peak = std::max({prog.peak, static_cast<double>(st.total), static_cast<double>(st.out_size)});
    info.push_back(std::move(out));
    keep.push_back(st.out_slot);
    live.swap(keep);
    prog.steps.push_back(std::move(st));

    std::vector<std::pair<int, int>> e2;
    for (auto [a, b] : edges)
      if (a != x && b != x) e2.emplace_back(a, b);
    if (lo >= 0 && hi >= 0) e2.emplace_back(lo, hi);
    edges.swap(e2);
  }
  prog.n_slots = static_cast<int>(info.size());

  if (plan.four_cycle && prog.batched) throw std::logic_error("the four-cycle kernel does not take channel axes");
  if (plan.four_cycle) {
    prog.four_cycle = true;
    const int x = plan.fc[0], y = plan.fc[1], u = plan.fc[2], v = plan.fc[3];
    prog.na = net.var_size[x];
    prog.nb = net.var_size[u];
    const int rowv[4] = {x, x, y, y}, colv[4] = {u, v, u, v};
    for (int sl : live) {
      if (info[sl].vars.empty()) {
        prog.scalars.push_back(sl);
        continue;
      }
      int target = -1;
      for (int i = 0; i < 4 && target < 0; ++i) {
        bool ok = true;
        for (int w : info[sl].vars) ok = ok && (w == rowv[i] || w == colv[i]);
        if (ok) target = i;
      }
      if (target < 0) throw std::logic_error("factor does not fit the four-cycle");
      const auto own = row_major(info[sl].shape);
      Index rs = 0, cs = 0;
      for (std::size_t j = 0; j < info[sl].vars.size(); ++j) {
        if (info[sl].vars[j] == rowv[target]) rs = own[j];
        if (info[sl].vars[j] == colv[target]) cs = own[j];
      }
      prog.cycle.push_back({sl, target, rs, cs});
    }
  } else {
    std::vector<int> out_vars;
    for (int v = 0; v < net.num_vars(); ++v)
      if (net.var_dir[v] < 0) {
        out_vars.push_back(v);
        prog.out_shape.push_back(net.var_size[v]);
        prog.out_size *= net.var_size[v];
      }
    for (int sl : live) {
      if (info[sl].vars.empty()) {
        prog.scalars.push_back(sl);
        continue;
      }
      for (int v : info[sl].vars)
        if (net.var_dir[v] >= 0) throw std::logic_error("plan left a variable uneliminated");
      prog.combine.push_back({sl, strides_onto(info[sl], out_vars)});
    }
  }
  return prog;
}

namespace {

void bind_faces(const Program& prog, const Network& net, const Faces& faces, const std::vector<int>* channels, Scratch& S) {
  if (static_cast<int>(S.slots.size()) < prog.n_slots) S.slots.resize(prog.n_slots);
  S.ptr.assign(prog.n_slots, nullptr);
  for (int a = 0; a < prog.n_faces; ++a) {
    const auto& f = net.factors[a];
    if (prog.batched) {
      S.ptr[a] = faces.stacked(f.mask)->data();
      continue;
    }
    const int ch = channels ? (*channels)[a] : f.channel;
    if (ch < 0 || ch >= faces.n()) throw std::invalid_argument("channel out of range");
    S.ptr[a] = faces.get(f.mask, ch)->data();
  }
}

void run_steps(const Program& prog, Scratch& S) {
  for (const auto& st : prog.steps) {
    const int r = static_cast<int>(st.shape.size());
    const int F = static_cast<int>(st.in.size());
    std::vector<double>& P = S.P;
    P.assign(static_cast<std::size_t>(st.total), 1.0);
    // broadcast product, row by row along the last axis
    S.idx.assign(r, 0);
    S.off.assign(F, 0);
    const Index n = st.n;
    for (Index o = 0; o < st.rows; ++o) {
      double* dst = P.data() + o * n;
      for (int f = 0; f < F; ++f) {
        const double* src = S.ptr[st.in[f].slot] + S.off[f];
        const Index s = st.in[f].stride[r - 1];
        if (s == 1) {
          for (Index j = 0; j < n; ++j) dst[j] *= src[j];
        } else if (s == 0) {
          const double v = *src;
          for (Index j = 0; j < n; ++j) dst[j] *= v;
        } else {
          for (Index j = 0; j < n; ++j) dst[j] *= src[j * s];
        }
      }
      for (int ax = r - 2; ax >= 0; --ax) {
        ++S.idx[ax];
        for (int f = 0; f < F; ++f) S.off[f] += st.in[f].stride[ax];
        if (S.idx[ax] < st.shape[ax]) break;
        for (int f = 0; f < F; ++f) S.off[f] -= st.in[f].stride[ax] * st.shape[ax];
        S.idx[ax] = 0;
      }
    }
    // order masks against neighbours that are axes of the product
    if (st.lo_ax >= 0 && n > 0) {  // keep lo < x
      for (Index q = 0; q < st.rows; ++q) {
        const Index io = (q * n / st.vstride[st.lo_ax]) % st.shape[st.lo_ax];
        double* row = P.data() + q * n;
        for (Index j = 0; j <= std::min(io, n - 1); ++j) row[j] = 0.0;
      }
    }
    if (st.hi_ax >= 0 && n > 0) {  // keep x < hi
      for (Index q = 0; q < st.rows; ++q) {
        const Index io = (q * n / st.vstride[st.hi_ax]) % st.shape[st.hi_ax];
        double* row = P.data() + q * n;
        for (Index j = io; j < n; ++j) row[j] = 0.0;
      }
    }
    // sum out the last axis
    std::vector<double>& out = S.slots[st.out_slot];
    out.resize(static_cast<std::size_t>(st.out_size));
    if (st.mode == 0) {
      for (Index q = 0; q < st.rows; ++q) {
        const double* p = P.data() + q * n;
        double s = 0;
        for (Index j = 0; j < n; ++j) s += p[j];
        out[q] = s;
      }
    } else if (st.mode == 1) {
      for (Index q = 0; q < st.rows; ++q) {
        const double* p = P.data() + q * n;
        double* g = out.data() + q * n;
        double s = 0;
        for (Index j = 0; j < n; ++j) {
          g[j] = s;
          s += p[j];
        }
      }
    } else if (st.mode == 2) {
      for (Index q = 0; q < st.rows; ++q) {
        const double* p = P.data() + q * n;
        double* g = out.data() + q * n;
        double s = 0;
        for (Index j = n - 1; j >= 0; --j) {
          g[j] = s;
          s += p[j];
        }
      }
    } else {
      S.E.resize(n);
      S.I.resize(n);
      for (Index q = 0; q < st.rows; ++q) {
        const double* p = P.data() + q * n;
        double s = 0;
        for (Index j = 0; j < n; ++j) {
          S.E[j] = s;
          s += p[j];
          S.I[j] = s;
        }
        double* g = out.data() + q * n * n;
        for (Index l = 0; l < n; ++l)
          for (Index h = 0; h < n; ++h) g[l * n + h] = S.E[h] - S.I[l];
      }
    }
    S.ptr[st.out_slot] = out.data();
  }

}

}  // namespace

void run_batched(const Program& prog, const Network& net, const Faces& faces, double* out) {
  if (!prog.batched) throw std::logic_error("not a batched program");
  Scratch& S = scratch();
  bind_faces(prog, net, faces, nullptr, S);
  run_steps(prog, S);
  double r = net.weight;
  for (int sl : prog.scalars) r *= *S.ptr[sl];
  const int k = static_cast<int>(prog.out_shape.size());
  const int C = static_cast<int>(prog.combine.size());
  S.idx.assign(k, 0);
  S.off.assign(C, 0);
  for (Index o = 0; o < prog.out_size; ++o) {
    double v = r;
    for (int c = 0; c < C; ++c) v *= S.ptr[prog.combine[c].slot][S.off[c]];
    out[o] += v;
    for (int ax = k - 1; ax >= 0; --ax) {
      ++S.idx[ax];
      for (int c = 0; c < C; ++c) S.off[c] += prog.combine[c].stride[ax];
      if (S.idx[ax] < prog.out_shape[ax]) break;
      for (int c = 0; c < C; ++c) S.off[c] -= prog.combine[c].stride[ax] * prog.out_shape[ax];
      S.idx[ax] = 0;
    }
  }
}

double run(const Program& prog, const Network& net, const Faces& faces, const std::vector<int>* channels) {
  Scratch& S = scratch();
  bind_faces(prog, net, faces, channels, S);
  run_steps(prog, S);
  double r = net.weight;
  for (int sl : prog.scalars) r *= *S.ptr[sl];
  if (!prog.four_cycle) return r;

  const Index na = prog.na, nb = prog.nb;
  if (na == 0 || nb == 0) return 0.0;
  for (auto& M : S.M) M.assign(static_cast<std::size_t>(na * nb), 1.0);
  for (const auto& c : prog.cycle) {
    const double* src = S.ptr[c.slot];
    double* M = S.M[c.target].data();
    for (Index i = 0; i < na; ++i)
      for (Index j = 0; j < nb; ++j) M[i * nb + j] *= src[i * c.rs + j * c.cs];
  }
  if (na <= nb) return r * ordered_four_cycle(S.M[0].data(), S.M[1].data(), S.M[2].data(), S.M[3].data(), na, nb);
  const int perm[4] = {0, 2, 1, 3};  // transposing swaps the roles of the two middle matrices
  for (int t = 0; t < 4; ++t) {
    const auto& M = S.M[perm[t]];
    auto& T = S.T[t];
    T.resize(M.size());
    for (Index i = 0; i < na; ++i)
      for (Index j = 0; j < nb; ++j) T[j * na + i] = M[i * nb + j];
  }
  return r * ordered_four_cycle(S.T[0].data(), S.T[1].data(), S.T[2].data(), S.T[3].data(), nb, na);
}

}  // namespace dante
