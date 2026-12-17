// SPDX-License-Identifier: MIT
//
// One weak network per configuration.  A point's coordinate along an axis is
// (j, u): the cell index j and the position u in [0, 1) inside the cell.
// Consecutive levels of an axis word are ordered lexicographically, so equal
// cell indices are allowed and resolved by the u's.  Every integrand is
// constant on cells, hence integrating out a level's u leaves a polynomial in
// the u's of its order neighbours; tensors therefore carry, after their grid
// axes, a small block of polynomial coefficients.  The 1/b! weights of the
// block-network formula appear automatically, and the 2^(sum of (p_c - 1))
// strict networks are replaced by a single one.
#pragma once

#include <stdexcept>
#include <vector>

#include "dante/core.hpp"

namespace dante {

struct WeakProgram {
  struct Operand {
    int slot;
    Index K;                      // number of polynomial coefficients of the operand
    std::vector<Index> stride;    // grid strides onto the step's axes (0 = broadcast)
    std::vector<Index> poff;      // offset in the product's coefficient block, per operand coefficient
  };
  struct Term {
    Index src, dst;
    double c;
  };
  struct Step {
    std::vector<Operand> in;      // operands; those with K == 1 first
    int n_plain = 0;              // number of operands without polynomial coefficients
    std::vector<Index> shape;     // grid axes of the product: rest..., x
    std::vector<Index> rstride;   // row-major strides of the rest axes
    Index rows = 0, n = 0, Kp = 1, Ko = 1;
    int lo_mode = 0, hi_mode = 0; // 0 absent, 1 an axis of the product, 2 a new output axis
    int lo_ax = -1, hi_ax = -1;   // their positions among the rest axes when present
    std::vector<Term> I, A, B, C; // integrals of u_x over [0,1], [u_lo,1], [0,u_hi], [u_lo,u_hi]
    int out_slot = -1;
    Index out_grid = 0;           // grid size of the output
  };

  int n_faces = 0, n_slots = 0;
  std::vector<Step> steps;
  std::vector<int> scalars;
  // Colour-batched programs: channel variables (direction -1) are never
  // eliminated and are multiplied out onto the output tensor at the end.
  bool batched = false;
  struct Combine {
    int slot;
    std::vector<Index> stride;
  };
  std::vector<Combine> combine;
  std::vector<Index> out_shape;
  Index out_size = 1;
  double peak = 0;               // largest intermediate, in doubles

  // Four-cycle finish: the four remaining levels x < y (one direction) and
  // u < v (another) with weak order edges.  Each remaining slot lands in one
  // of the matrices A(x,u), C(x,v), D(y,u), B(y,v) (targets 0..3), with
  // polynomial coefficients in the positions of its row and column level,
  // laid out as [row exponent][column exponent].
  bool four_cycle = false;
  struct CoreSlot {
    int slot;
    int target;
    Index rs, cs;                // grid strides along the row and column level (0 = broadcast)
    Index K;                     // coefficients of the slot
    std::vector<Index> pmap;     // offset in the target layout, per slot coefficient
  };
  std::vector<CoreSlot> core;
  int dr[4] = {0, 0, 0, 0}, dc[4] = {0, 0, 0, 0};  // degrees of each target in its row / column position
  Index na = 0, nb = 0;
};

// Thrown by compile_weak when a four-cycle finish would need the position
// polynomial of one core level in two matrices (the strict part would then not
// factor); the planner falls back to block networks.
struct WeakFourCycleUnsupported : std::domain_error {
  using std::domain_error::domain_error;
};

// `order` eliminates every level of the network, or every level but the four
// of `fc` = {x, y, u, v}, which are then summed by the weak four-cycle finish.
WeakProgram compile_weak(const Network& net, const std::vector<int>& order, const int* fc = nullptr);
double run_weak(const WeakProgram& prog, const Network& net, const Faces& faces, const std::vector<int>* channels);
void run_weak_batched(const WeakProgram& prog, const Network& net, const Faces& faces, double* out);

}  // namespace dante
