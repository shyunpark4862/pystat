// SPDX-License-Identifier: MIT
/**
 * @file
 * Products with sparse matrices (docs/design/sparse.md section 6).
 */

#pragma once

#include "array/ndarray.hpp"
#include "sparse/matrix.hpp"

namespace pyst::sparse {

/** a @ x for a dense x of one or two dimensions. */
NDArray times_dense(const SparseMatrix& a, const NDArray& x);

/** x @ a for a dense x of one or two dimensions. */
NDArray dense_times(const NDArray& x, const SparseMatrix& a);

/** a @ b, in a's format. */
SparseMatrix times_sparse(const SparseMatrix& a, const SparseMatrix& b);

} // namespace pyst::sparse
