// SPDX-License-Identifier: MIT
//
// Compilation and execution of weak networks (see weak.hpp).
//
// Eliminating a level x with lower neighbour lo and upper neighbour hi (when
// they exist) produces, for fixed values of the remaining grid indices,
//
//   G(jl, jh) = [jl < jh] ( sum_{jl < j < jh} I(j) + A(jl) + B(jh) ) + [jl == jh] C(jl)
//
// where, for the product p of the operands at cell j of x,
//   I = int_0^1 p du_x,  A = int_{u_lo}^1 p du_x,  B = int_0^{u_hi} p du_x,  C = int_{u_lo}^{u_hi} p du_x.
// Without lo (hi) the range is unbounded below (above) and A, C (B, C) drop
// out.  Each of I, A, B, C is a fixed sparse linear map on coefficients,
// computed here once: u_x^r integrates to 1/(r+1) or shifts the exponent of
// u_lo or u_hi by r+1.  The new order edge lo < hi carries the remaining
// lexicographic constraint, including u_lo < u_hi when jl == jh.
#include "weak.hpp"

#include "fourcycle.hpp"

#include <algorithm>
#include <map>
#include <stdexcept>

namespace dante {

namespace {

struct Info {
  std::vector<int> g;        // grid variables
  std::vector<Index> gs;     // their sizes
  std::vector<int> p;        // polynomial variables, increasing
  std::vector<int> deg;      // their degrees
  Index K() const {
    Index k = 1;
    for (int e : deg) k *= e + 1;
    return k;
  }
};

std::vector<Index> row_major(const std::vector<Index>& shape) {
  std::vector<Index> s(shape.size());
  Index acc = 1;
  for (int j = static_cast<int>(shape.size()) - 1; j >= 0; --j) {
    s[j] = acc;
    acc *= shape[j];
  }
  return s;
}

std::vector<Index> radix_strides(const std::vector<int>& deg) {
  std::vector<Index> s(deg.size());
  Index acc = 1;
  for (int j = static_cast<int>(deg.size()) - 1; j >= 0; --j) {
    s[j] = acc;
    acc *= deg[j] + 1;
  }
  return s;
}

std::map<int, int> decode(Index i, const std::vector<int>& vars, const std::vector<int>& deg) {
  std::map<int, int> e;
  for (int j = static_cast<int>(vars.size()) - 1; j >= 0; --j) {
    e[vars[j]] = static_cast<int>(i % (deg[j] + 1));
    i /= deg[j] + 1;
  }
  return e;
}

Index encode(const std::map<int, int>& e, const std::vector<int>& vars, const std::vector<int>& deg) {
  Index i = 0;
  for (std::size_t j = 0; j < vars.size(); ++j) {
    auto it = e.find(vars[j]);
    const int ej = it == e.end() ? 0 : it->second;
    if (ej > deg[j]) throw std::logic_error("polynomial degree overflow");
    i = i * (deg[j] + 1) + ej;
  }
  for (auto [v, ev] : e)
    if (ev && std::find(vars.begin(), vars.end(), v) == vars.end()) throw std::logic_error("lost polynomial variable");
  return i;
}

struct Scratch {
  std::vector<std::vector<double>> slots;
  std::vector<const double*> ptr;
  std::vector<double> P, cur, nxt, I, A, B, C, S;
  std::vector<Index> idx, off;
};

Scratch& scratch() {
  thread_local Scratch s;
  return s;
}

}  // namespace

WeakProgram compile_weak(const Network& net, const std::vector<int>& order, const int* fc) {
  WeakProgram prog;
  int grid_vars = 0;
  for (int v = 0; v < net.num_vars(); ++v) {
    if (net.var_dir[v] < 0) prog.batched = true;
    else ++grid_vars;
  }
  std::vector<Info> info;
  std::vector<int> live;
  for (const auto& f : net.factors) {
    Info s;
    s.g = f.vars;
    for (int v : f.vars) s.gs.push_back(net.var_size[v]);
    live.push_back(static_cast<int>(info.size()));
    info.push_back(std::move(s));
  }
  prog.n_faces = static_cast<int>(info.size());
  auto edges = net.edges;
  if (static_cast<int>(order.size()) != grid_vars - (fc ? 4 : 0))
    throw std::logic_error("weak program needs a full elimination order");

  for (int x : order) {
    WeakProgram::Step st;
    std::vector<int> with, keep;
    for (int sl : live)
      (std::find(info[sl].g.begin(), info[sl].g.end(), x) != info[sl].g.end() ? with : keep).push_back(sl);
    std::vector<int> R;
    for (int sl : with)
      for (int v : info[sl].g)
        if (v != x && std::find(R.begin(), R.end(), v) == R.end()) R.push_back(v);
    std::vector<int> G = R;
    G.push_back(x);
    for (int v : G) st.shape.push_back(net.var_size[v]);
    std::vector<Index> rshape(st.shape.begin(), st.shape.end() - 1);
    st.rstride = row_major(rshape);
    st.n = st.shape.back();
    st.rows = 1;
    for (Index s : rshape) st.rows *= s;

    // polynomial layout of the product: degrees add over operands
    std::map<int, int> pdeg;
    for (int sl : with)
      for (std::size_t q = 0; q < info[sl].p.size(); ++q) pdeg[info[sl].p[q]] += info[sl].deg[q];
    std::vector<int> pP, dP;
    for (auto [v, e] : pdeg) {
      pP.push_back(v);
      dP.push_back(e);
    }
    const auto Pstr = radix_strides(dP);
    st.Kp = 1;
    for (int e : dP) st.Kp *= e + 1;

    std::vector<int> plain, poly;
    for (int sl : with) (info[sl].p.empty() ? plain : poly).push_back(sl);
    st.n_plain = static_cast<int>(plain.size());
    for (int sl : plain) poly.insert(poly.begin(), sl);  // plain operands first
    for (int sl : poly) {
      WeakProgram::Operand op;
      op.slot = sl;
      op.K = info[sl].K();
      const auto own = row_major(info[sl].gs);
      op.stride.assign(G.size(), 0);
      for (std::size_t j = 0; j < info[sl].g.size(); ++j)
        op.stride[std::find(G.begin(), G.end(), info[sl].g[j]) - G.begin()] = own[j];
      for (Index i = 0; i < op.K; ++i) {
        auto e = decode(i, info[sl].p, info[sl].deg);
        Index o = 0;
        for (auto [v, ev] : e) o += ev * Pstr[std::find(pP.begin(), pP.end(), v) - pP.begin()];
        op.poff.push_back(o);
      }
      st.in.push_back(std::move(op));
    }

    int lo = -1, hi = -1;
    for (auto [a, b] : edges) {
      if (b == x) lo = a;
      if (a == x) hi = b;
    }
    auto axis_of = [&](int v) {
      auto it = std::find(R.begin(), R.end(), v);
      return it == R.end() ? -1 : static_cast<int>(it - R.begin());
    };
    if (lo >= 0) {
      st.lo_ax = axis_of(lo);
      st.lo_mode = st.lo_ax >= 0 ? 1 : 2;
    }
    if (hi >= 0) {
      st.hi_ax = axis_of(hi);
      st.hi_mode = st.hi_ax >= 0 ? 1 : 2;
    }

    // output polynomial layout
    const int dx = pdeg.count(x) ? pdeg[x] : 0;
    std::map<int, int> odeg;
    for (auto [v, e] : pdeg)
      if (v != x) odeg[v] = e;
    if (lo >= 0) odeg[lo] = (pdeg.count(lo) ? pdeg[lo] : 0) + dx + 1;
    if (hi >= 0) odeg[hi] = (pdeg.count(hi) ? pdeg[hi] : 0) + dx + 1;
    Info out;
    for (auto [v, e] : odeg) {
      out.p.push_back(v);
      out.deg.push_back(e);
    }
    st.Ko = out.K();

    // coefficient maps
    for (Index i = 0; i < st.Kp; ++i) {
      auto e = decode(i, pP, dP);
      const int ex = e.count(x) ? e[x] : 0;
      e.erase(x);
      const double c = 1.0 / (ex + 1);
      const Index base = encode(e, out.p, out.deg);
      Index lo_shift = -1, hi_shift = -1;
      if (lo >= 0) {
        auto el = e;
        el[lo] += ex + 1;
        lo_shift = encode(el, out.p, out.deg);
      }
      if (hi >= 0) {
        auto eh = e;
        eh[hi] += ex + 1;
        hi_shift = encode(eh, out.p, out.deg);
      }
      st.I.push_back({i, base, c});
      if (lo >= 0) {
        st.A.push_back({i, base, c});
        st.A.push_back({i, lo_shift, -c});
      }
      if (hi >= 0) st.B.push_back({i, hi_shift, c});
      if (lo >= 0 && hi >= 0) {
        st.C.push_back({i, hi_shift, c});
        st.C.push_back({i, lo_shift, -c});
      }
    }

    out.g = R;
    out.gs = rshape;
    if (st.lo_mode == 2) {
      out.g.push_back(lo);
      out.gs.push_back(st.n);
    }
    if (st.hi_mode == 2) {
      out.g.push_back(hi);
      out.gs.push_back(st.n);
    }
    st.out_grid = 1;
    for (Index s : out.gs) st.out_grid *= s;
    st.out_slot = static_cast<int>(info.size());
    prog.peak = std::max({prog.peak, static_cast<double>(st.rows * st.n * st.Kp), static_cast<double>(st.out_grid * st.Ko)});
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
  if (fc) {
    if (prog.batched) throw WeakFourCycleUnsupported("the weak four-cycle finish does not take channel axes");
    prog.four_cycle = true;
    const int x = fc[0], y = fc[1], u = fc[2], v = fc[3];
    prog.na = net.var_size[x];
    prog.nb = net.var_size[u];
    const int rowv[4] = {x, x, y, y}, colv[4] = {u, v, u, v};
    std::vector<std::map<int, int>> slot_exps;
    for (int sl : live) {
      if (info[sl].g.empty() && info[sl].K() == 1) {
        prog.scalars.push_back(sl);
        continue;
      }
      int target = -1;
      for (int i = 0; i < 4 && target < 0; ++i) {
        bool ok = true;
        for (int w : info[sl].g) ok = ok && (w == rowv[i] || w == colv[i]);
        for (int w : info[sl].p) ok = ok && (w == rowv[i] || w == colv[i]);
        if (ok) target = i;
      }
      if (target < 0) throw std::logic_error("slot does not fit the four-cycle");
      WeakProgram::CoreSlot c;
      c.slot = sl;
      c.target = target;
      c.K = info[sl].K();
      const auto own = row_major(info[sl].gs);
      c.rs = c.cs = 0;
      for (std::size_t j = 0; j < info[sl].g.size(); ++j) {
        if (info[sl].g[j] == rowv[target]) c.rs = own[j];
        if (info[sl].g[j] == colv[target]) c.cs = own[j];
      }
      for (std::size_t q = 0; q < info[sl].p.size(); ++q) {
        if (info[sl].p[q] == rowv[target]) prog.dr[target] += info[sl].deg[q];
        if (info[sl].p[q] == colv[target]) prog.dc[target] += info[sl].deg[q];
      }
      prog.core.push_back(std::move(c));
    }
    for (auto& c : prog.core) {
      const auto& in = info[c.slot];
      for (Index i = 0; i < c.K; ++i) {
        auto e = decode(i, in.p, in.deg);
        const int a = e.count(rowv[c.target]) ? e[rowv[c.target]] : 0;
        const int b = e.count(colv[c.target]) ? e[colv[c.target]] : 0;
        c.pmap.push_back(static_cast<Index>(a) * (prog.dc[c.target] + 1) + b);
      }
    }
    // the strict part factors only if each level's position polynomial sits in one matrix
    if ((prog.dr[0] && prog.dr[1]) || (prog.dr[2] && prog.dr[3]) || (prog.dc[0] && prog.dc[2]) || (prog.dc[1] && prog.dc[3]))
      throw WeakFourCycleUnsupported("a core level's position polynomial sits in two matrices");
    return prog;
  }
  std::vector<int> out_vars;
  for (int v = 0; v < net.num_vars(); ++v)
    if (net.var_dir[v] < 0) {
      out_vars.push_back(v);
      prog.out_shape.push_back(net.var_size[v]);
      prog.out_size *= net.var_size[v];
    }
  for (int sl : live) {
    if (info[sl].K() != 1) throw std::logic_error("weak program left a polynomial variable");
    if (info[sl].g.empty()) {
      prog.scalars.push_back(sl);
      continue;
    }
    WeakProgram::Combine c{sl, std::vector<Index>(out_vars.size(), 0)};
    const auto own = row_major(info[sl].gs);
    for (std::size_t j = 0; j < info[sl].g.size(); ++j) {
      auto it = std::find(out_vars.begin(), out_vars.end(), info[sl].g[j]);
      if (it == out_vars.end()) throw std::logic_error("weak program left a variable uneliminated");
      c.stride[it - out_vars.begin()] = own[j];
    }
    prog.combine.push_back(std::move(c));
  }
  return prog;
}

namespace {

// dst[t.dst] += t.c * src[t.src]
inline void apply(const std::vector<WeakProgram::Term>& terms, const double* src, double* dst) {
  for (const auto& t : terms) dst[t.dst] += t.c * src[t.src];
}

}  // namespace

namespace {

void bind_faces_weak(const WeakProgram& prog, const Network& net, const Faces& faces, const std::vector<int>* channels,
                     Scratch& S) {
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

void run_weak_steps(const WeakProgram& prog, Scratch& S) {
  for (const auto& st : prog.steps) {
    const int F = static_cast<int>(st.in.size());
    const int rr = static_cast<int>(st.shape.size()) - 1;  // number of rest axes
    const Index n = st.n, Kp = st.Kp, Ko = st.Ko;
    const bool lo = st.lo_mode != 0, hi = st.hi_mode != 0;
    const Index ext = (st.lo_mode == 2 ? n : 1) * (st.hi_mode == 2 ? n : 1);
    std::vector<double>& out = S.slots[st.out_slot];
    out.assign(static_cast<std::size_t>(st.out_grid * Ko), 0.0);
    S.P.resize(static_cast<std::size_t>(n * Kp));
    S.S.resize(static_cast<std::size_t>((n + 1) * Kp));  // prefix sums of the products, Q[j] = sum_{j' < j} p_j'
    S.cur.resize(static_cast<std::size_t>(Kp));
    S.nxt.resize(static_cast<std::size_t>(Kp));
    S.I.resize(static_cast<std::size_t>((n + 1) * Ko));  // U[b] = I(Q[b]) + B(p_b)
    S.A.resize(static_cast<std::size_t>(n * Ko));        // V[a] = A(p_a) - I(Q[a+1])
    S.C.resize(static_cast<std::size_t>(Ko));
    S.idx.assign(rr, 0);
    S.off.assign(F, 0);
    const bool single_poly = F - st.n_plain == 1;

    for (Index r = 0; r < st.rows; ++r) {
      // products p_j of the operands at every cell j of x
      for (Index j = 0; j < n; ++j) {
        double s = 1.0;
        for (int f = 0; f < st.n_plain; ++f) s *= S.ptr[st.in[f].slot][S.off[f] + j * st.in[f].stride[rr]];
        double* p = S.P.data() + j * Kp;
        if (st.n_plain == F) {
          p[0] = s;
        } else if (single_poly) {
          const auto& op = st.in[F - 1];
          const double* src = S.ptr[op.slot] + (S.off[F - 1] + j * op.stride[rr]) * op.K;
          if (op.K == Kp) {
            for (Index i = 0; i < Kp; ++i) p[i] = s * src[i];
          } else {
            std::fill(p, p + Kp, 0.0);
            for (Index i = 0; i < op.K; ++i) p[op.poff[i]] = s * src[i];
          }
        } else {
          std::fill(S.cur.begin(), S.cur.end(), 0.0);
          S.cur[0] = s;
          for (int f = st.n_plain; f < F; ++f) {
            const auto& op = st.in[f];
            const double* src = S.ptr[op.slot] + (S.off[f] + j * op.stride[rr]) * op.K;
            std::fill(S.nxt.begin(), S.nxt.end(), 0.0);
            for (Index t = 0; t < Kp; ++t) {
              const double ct = S.cur[t];
              if (ct == 0.0) continue;
              for (Index i = 0; i < op.K; ++i) S.nxt[t + op.poff[i]] += ct * src[i];
            }
            S.cur.swap(S.nxt);
          }
          std::copy(S.cur.begin(), S.cur.end(), p);
        }
      }
      const Index jl = st.lo_mode == 1 ? (r / st.rstride[st.lo_ax]) % st.shape[st.lo_ax] : -1;
      const Index jh = st.hi_mode == 1 ? (r / st.rstride[st.hi_ax]) % st.shape[st.hi_ax] : -1;
      double* g0 = out.data() + r * ext * Ko;
      const double* P = S.P.data();

      if (!lo && !hi) {  // sum over all cells, then integrate once
        std::fill(S.cur.begin(), S.cur.end(), 0.0);
        for (Index j = 0; j < n; ++j)
          for (Index i = 0; i < Kp; ++i) S.cur[i] += P[j * Kp + i];
        apply(st.I, S.cur.data(), g0);
      } else if (st.lo_mode != 2 && st.hi_mode != 2) {  // every neighbour present: one output per row
        if (lo && hi && jl > jh) {
        } else if (lo && hi && jl == jh) {
          apply(st.C, P + jl * Kp, g0);
        } else {
          const Index a = lo ? jl + 1 : 0, b = hi ? jh : n;
          std::fill(S.cur.begin(), S.cur.end(), 0.0);
          for (Index j = a; j < b; ++j)
            for (Index i = 0; i < Kp; ++i) S.cur[i] += P[j * Kp + i];
          apply(st.I, S.cur.data(), g0);
          if (lo) apply(st.A, P + jl * Kp, g0);
          if (hi) apply(st.B, P + jh * Kp, g0);
        }
      } else {
        // prefix sums Q, then U[b] = I(Q[b]) + B(p_b) and V[a] = A(p_a) - I(Q[a+1])
        double* Q = S.S.data();
        std::fill(Q, Q + Kp, 0.0);
        for (Index j = 0; j < n; ++j)
          for (Index i = 0; i < Kp; ++i) Q[(j + 1) * Kp + i] = Q[j * Kp + i] + P[j * Kp + i];
        double* U = S.I.data();
        double* V = S.A.data();
        std::fill(U, U + (n + 1) * Ko, 0.0);
        for (Index b = 0; b <= n; ++b) apply(st.I, Q + b * Kp, U + b * Ko);  // I(Q[b])
        if (lo) {
          std::fill(V, V + n * Ko, 0.0);
          for (Index a = 0; a < n; ++a) {
            apply(st.A, P + a * Kp, V + a * Ko);
            for (Index k = 0; k < Ko; ++k) V[a * Ko + k] -= U[(a + 1) * Ko + k];
          }
        }
        // from here U[b] includes B(p_b) for b < n
        if (hi)
          for (Index b = 0; b < n; ++b) apply(st.B, P + b * Kp, U + b * Ko);
        if (!hi) {  // lo is a new axis: G(a) = I(Q[n]) + V[a]
          for (Index a = 0; a < n; ++a)
            for (Index k = 0; k < Ko; ++k) g0[a * Ko + k] = U[n * Ko + k] + V[a * Ko + k];
        } else if (!lo) {  // hi is a new axis: G(b) = U[b]
          std::copy(U, U + n * Ko, g0);
        } else {
          auto cell = [&](Index a, Index b, double* g) {
            if (a < b) {
              for (Index k = 0; k < Ko; ++k) g[k] = U[b * Ko + k] + V[a * Ko + k];
            } else if (a == b) {
              apply(st.C, P + a * Kp, g);
            }
          };
          if (st.lo_mode == 2 && st.hi_mode == 2) {
            for (Index a = 0; a < n; ++a)
              for (Index b = 0; b < n; ++b) cell(a, b, g0 + (a * n + b) * Ko);
          } else if (st.lo_mode == 2) {
            for (Index a = 0; a < n; ++a) cell(a, jh, g0 + a * Ko);
          } else {
            for (Index b = 0; b < n; ++b) cell(jl, b, g0 + b * Ko);
          }
        }
      }
      // next row of the rest axes
      for (int ax = rr - 1; ax >= 0; --ax) {
        ++S.idx[ax];
        for (int f = 0; f < F; ++f) S.off[f] += st.in[f].stride[ax];
        if (S.idx[ax] < st.shape[ax]) break;
        for (int f = 0; f < F; ++f) S.off[f] -= st.in[f].stride[ax] * st.shape[ax];
        S.idx[ax] = 0;
      }
    }
    S.ptr[st.out_slot] = out.data();
  }
}

}  // namespace

void run_weak_batched(const WeakProgram& prog, const Network& net, const Faces& faces, double* out) {
  if (!prog.batched) throw std::logic_error("not a batched program");
  Scratch& S = scratch();
  bind_faces_weak(prog, net, faces, nullptr, S);
  run_weak_steps(prog, S);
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

namespace {

// int_0^1 int_0^{q} p^m q^n dp dq: the lower position to the power m, the upper to n
inline double tri(int m, int n) { return 1.0 / ((m + 1.0) * (m + n + 2.0)); }

// The weak four-cycle: sum over (j_x, p_x) < (j_y, p_y) and (j_u, p_u) < (j_v, p_v),
// split into strict / equal cell indices in each direction.
double four_cycle_finish(const WeakProgram& prog, Scratch& S) {
  const Index na = prog.na, nb = prog.nb;
  if (na == 0 || nb == 0) return 0.0;
  int K[4];
  std::vector<double> M[4];
  for (int t = 0; t < 4; ++t) {
    K[t] = (prog.dr[t] + 1) * (prog.dc[t] + 1);
    M[t].assign(static_cast<std::size_t>(na * nb * K[t]), 0.0);
    for (Index c = 0; c < na * nb; ++c) M[t][c * K[t]] = 1.0;
  }
  std::vector<double> tmp;
  for (const auto& c : prog.core) {
    const double* src = S.ptr[c.slot];
    const int Kt = K[c.target];
    double* Mt = M[c.target].data();
    tmp.resize(Kt);
    for (Index i = 0; i < na; ++i)
      for (Index j = 0; j < nb; ++j) {
        const double* sp = src + (i * c.rs + j * c.cs) * c.K;
        double* mp = Mt + (i * nb + j) * Kt;
        std::fill(tmp.begin(), tmp.end(), 0.0);
        for (int t = 0; t < Kt; ++t) {
          if (mp[t] == 0.0) continue;
          for (Index q = 0; q < c.K; ++q) tmp[t + c.pmap[q]] += mp[t] * sp[q];
        }
        std::copy(tmp.begin(), tmp.end(), mp);
      }
  }
  auto at = [&](int t, Index i, Index j) { return M[t].data() + (i * nb + j) * K[t]; };
  auto R = [&](int t) { return prog.dr[t] + 1; };
  auto Cn = [&](int t) { return prog.dc[t] + 1; };

  // (1) j_x < j_y and j_u < j_v: positions are free; integrate each matrix
  double T = 0;
  {
    std::vector<double> P[4];
    for (int t = 0; t < 4; ++t) {
      P[t].resize(static_cast<std::size_t>(na * nb));
      for (Index c = 0; c < na * nb; ++c) {
        const double* m = M[t].data() + c * K[t];
        double s = 0;
        for (int a = 0; a < R(t); ++a)
          for (int b = 0; b < Cn(t); ++b) s += m[a * Cn(t) + b] / ((a + 1.0) * (b + 1.0));
        P[t][c] = s;
      }
    }
    T += ordered_four_cycle(P[0].data(), P[1].data(), P[2].data(), P[3].data(), na, nb);
  }
  // (2) j_x = j_y, j_u < j_v: per row x, E(u) = int A D dp_u in (p_x, p_y), F(v) = int C B dp_v
  {
    const int ea = R(0), ec = R(2), fa = R(1), fc = R(3);
    std::vector<double> PE(ea * ec), E(ea * ec), F(fa * fc);
    for (Index x = 0; x < na; ++x) {
      std::fill(PE.begin(), PE.end(), 0.0);
      for (Index w = 0; w < nb; ++w) {
        // F(w) paired with the prefix PE = sum_{u < w} E(u)
        std::fill(F.begin(), F.end(), 0.0);
        const double* Cm = at(1, x, w);
        const double* Bm = at(3, x, w);
        for (int a = 0; a < fa; ++a)
          for (int b = 0; b < Cn(1); ++b)
            for (int c = 0; c < fc; ++c)
              for (int e = 0; e < Cn(3); ++e) F[a * fc + c] += Cm[a * Cn(1) + b] * Bm[c * Cn(3) + e] / (b + e + 1.0);
        for (int a = 0; a < ea; ++a)
          for (int c = 0; c < ec; ++c) {
            const double pe = PE[a * ec + c];
            if (pe == 0.0) continue;
            for (int a2 = 0; a2 < fa; ++a2)
              for (int c2 = 0; c2 < fc; ++c2) T += pe * F[a2 * fc + c2] * tri(a + a2, c + c2);
          }
        std::fill(E.begin(), E.end(), 0.0);
        const double* Am = at(0, x, w);
        const double* Dm = at(2, x, w);
        for (int a = 0; a < ea; ++a)
          for (int b = 0; b < Cn(0); ++b)
            for (int c = 0; c < ec; ++c)
              for (int e = 0; e < Cn(2); ++e) E[a * ec + c] += Am[a * Cn(0) + b] * Dm[c * Cn(2) + e] / (b + e + 1.0);
        for (std::size_t q = 0; q < E.size(); ++q) PE[q] += E[q];
      }
    }
  }
  // (3) j_x < j_y, j_u = j_v: per column u, E'(x) = int A C dp_x in (p_u, p_v), F'(y) = int D B dp_y
  {
    const int eb = Cn(0), ee = Cn(1), fb = Cn(2), fe = Cn(3);
    std::vector<double> PE(eb * ee), E(eb * ee), F(fb * fe);
    for (Index u = 0; u < nb; ++u) {
      std::fill(PE.begin(), PE.end(), 0.0);
      for (Index w = 0; w < na; ++w) {
        std::fill(F.begin(), F.end(), 0.0);
        const double* Dm = at(2, w, u);
        const double* Bm = at(3, w, u);
        for (int a = 0; a < R(2); ++a)
          for (int b = 0; b < fb; ++b)
            for (int c = 0; c < R(3); ++c)
              for (int e = 0; e < fe; ++e) F[b * fe + e] += Dm[a * Cn(2) + b] * Bm[c * Cn(3) + e] / (a + c + 1.0);
        for (int b = 0; b < eb; ++b)
          for (int e = 0; e < ee; ++e) {
            const double pe = PE[b * ee + e];
            if (pe == 0.0) continue;
            for (int b2 = 0; b2 < fb; ++b2)
              for (int e2 = 0; e2 < fe; ++e2) T += pe * F[b2 * fe + e2] * tri(b + b2, e + e2);
          }
        std::fill(E.begin(), E.end(), 0.0);
        const double* Am = at(0, w, u);
        const double* Cm = at(1, w, u);
        for (int a = 0; a < R(0); ++a)
          for (int b = 0; b < eb; ++b)
            for (int c = 0; c < R(1); ++c)
              for (int e = 0; e < ee; ++e) E[b * ee + e] += Am[a * Cn(0) + b] * Cm[c * Cn(1) + e] / (a + c + 1.0);
        for (std::size_t q = 0; q < E.size(); ++q) PE[q] += E[q];
      }
    }
  }
  // (4) j_x = j_y and j_u = j_v: one cell, two triangle integrals
  {
    for (Index i = 0; i < na; ++i)
      for (Index j = 0; j < nb; ++j) {
        const double *Am = at(0, i, j), *Cm = at(1, i, j), *Dm = at(2, i, j), *Bm = at(3, i, j);
        for (int a1 = 0; a1 < R(0); ++a1)
          for (int b1 = 0; b1 < Cn(0); ++b1) {
            const double av = Am[a1 * Cn(0) + b1];
            if (av == 0.0) continue;
            for (int a2 = 0; a2 < R(1); ++a2)
              for (int e2 = 0; e2 < Cn(1); ++e2) {
                const double cv = av * Cm[a2 * Cn(1) + e2];
                if (cv == 0.0) continue;
                for (int c3 = 0; c3 < R(2); ++c3)
                  for (int b3 = 0; b3 < Cn(2); ++b3) {
                    const double dv = cv * Dm[c3 * Cn(2) + b3];
                    if (dv == 0.0) continue;
                    for (int c4 = 0; c4 < R(3); ++c4)
                      for (int e4 = 0; e4 < Cn(3); ++e4)
                        T += dv * Bm[c4 * Cn(3) + e4] * tri(a1 + a2, c3 + c4) * tri(b1 + b3, e2 + e4);
                  }
              }
          }
      }
  }
  return T;
}

}  // namespace

double run_weak(const WeakProgram& prog, const Network& net, const Faces& faces, const std::vector<int>* channels) {
  Scratch& S = scratch();
  bind_faces_weak(prog, net, faces, channels, S);
  run_weak_steps(prog, S);
  if (prog.four_cycle) {
    double r = net.weight;
    for (int sl : prog.scalars) r *= *S.ptr[sl];
    return r * four_cycle_finish(prog, S);
  }
  double r = net.weight;
  for (int sl : prog.scalars) r *= *S.ptr[sl];
  return r;
}

}  // namespace dante
