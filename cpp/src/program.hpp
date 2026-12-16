// SPDX-License-Identifier: MIT
//
// A network plan compiled for one grid shape: every elimination step with its
// operand slots, broadcast strides, order masks and output layout worked out
// in advance, so that execution is a sequence of tight loops over buffers
// that are reused from call to call.
#pragma once

#include <vector>

#include "dante/core.hpp"

namespace dante {

struct Program {
  struct Operand {
    int slot;
    std::vector<Index> stride;  // stride of the operand along each axis of the step (0 = broadcast)
  };
  struct Step {
    std::vector<Operand> in;
    std::vector<Index> shape;   // axes of the product; the eliminated level is last
    std::vector<Index> vstride; // row-major strides of `shape`
    int lo_ax = -1, hi_ax = -1; // order neighbours present among the axes (masked)
    int mode = 0;               // 0: total sum, 1: prefix (upper neighbour kept), 2: suffix, 3: interval
    int out_slot = -1;
    Index rows = 0, n = 0, total = 0, out_size = 0;
  };
  struct CycleOperand {
    int slot;
    int target;                 // which of the four cross matrices
    Index rs, cs;               // strides along the row and column level (0 = broadcast)
  };

  int n_faces = 0, n_slots = 0;
  std::vector<Step> steps;
  std::vector<int> scalars;     // slots left as scalars at the end
  bool four_cycle = false;
  std::vector<CycleOperand> cycle;
  Index na = 0, nb = 0;
};

Program compile(const NetworkPlan& plan);
double run(const Program& prog, const Network& net, const Faces& faces, const std::vector<int>* channels);

}  // namespace dante
