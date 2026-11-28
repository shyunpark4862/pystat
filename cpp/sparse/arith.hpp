// SPDX-License-Identifier: MIT
/**
 * @file
 * The patterns of element-wise operations on sparse matrices (docs/design/sparse.md section 3):
 * union and intersection of two patterns, and dense values gathered at the stored positions.
 */

#pragma once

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
 * The values of x (broadcasting to a's shape) at the stored positions of a, in storage order;
 * `function` names the operation in messages.
 */
NDArray gather(const SparseMatrix& a, const NDArray& x, const char* function = "sparse");

/** True when every element of x is zero (False for bool). */
bool all_zero(const NDArray& x);

} // namespace pyst::sparse
