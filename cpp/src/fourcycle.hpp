// SPDX-License-Identifier: MIT
#pragma once

#include "dante/core.hpp"

namespace dante {

// sum over x < y and u < v of A[x,u] C[x,v] D[y,u] B[y,v], for na x nb
// row-major matrices.  Classical cubic work, streamed over v with the inner
// loop running over a block of y (vectorisable); an AVX2 clone is selected at
// run time where the toolchain supports function multiversioning.
double ordered_four_cycle(const double* A, const double* C, const double* D, const double* B, Index na, Index nb);

}  // namespace dante
