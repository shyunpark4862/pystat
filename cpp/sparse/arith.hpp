// SPDX-License-Identifier: MIT
/**
 * @file
 * The patterns of element-wise operations on sparse matrices (docs/design/sparse.md section 3):
 * union and intersection of two patterns, and dense values gathered at the stored positions.
 */

#pragma once

#include <optional>

#include "array/elementwise.hpp"
#include "array/ndarray.hpp"
#include "sparse/matrix.hpp"

namespace pyst::sparse {

/** The matrix with the pattern of `a` and the given values (one per stored entry). */
SparseMatrix with_values(const SparseMatrix& a, const NDArray& values);

/**
 * The union (or, for `intersect`, the intersection) of the patterns of a and b, which have one
 * shape and one format, and the values of each on it: an entry not stored in one of them is
 * zero there.
 */
void align(const SparseMatrix& a, const SparseMatrix& b, bool intersect, SparseMatrix& pattern,
           NDArray& va, NDArray& vb);

/**
 * a op b for two float32 or float64 matrices of one dtype, shape and format and op Add,
 * Subtract or Multiply, merged and computed in one pass: the result of the operation on the
 * values that align gives. Nothing for other dtypes and operations.
 */
std::optional<SparseMatrix> fused_binary(const SparseMatrix& a, const SparseMatrix& b, Binary op);

/**
 * The values of x (broadcasting to a's shape) at the stored positions of a, in storage order;
 * `function` names the operation in messages.
 */
NDArray gather(const SparseMatrix& a, const NDArray& x, const char* function = "sparse");

/** True when every element of x is zero (False for bool). */
bool all_zero(const NDArray& x);

} // namespace pyst::sparse
