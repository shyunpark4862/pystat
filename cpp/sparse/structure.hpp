// SPDX-License-Identifier: MIT
/**
 * @file
 * Indexing, stacking, Kronecker and block-diagonal products, triangular parts, diagonals, zero
 * dropping and norms of sparse matrices (docs/design/sparse.md section 5).
 */

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "array/ndarray.hpp"
#include "sparse/matrix.hpp"

namespace pyst::sparse {

/** A selection along one axis: every position (nullopt) or a list of positions in range. */
using Selection = std::optional<std::vector<std::int64_t>>;

/** The submatrix of the selected rows and columns, in a's format. */
SparseMatrix select(const SparseMatrix& a, const Selection& rows, const Selection& cols);

/** The entry (i, j) as a 0-d array (zero when unstored); i and j are in range. */
NDArray entry(const SparseMatrix& a, std::int64_t i, std::int64_t j);

/** The matrices stacked along axis 0 (rows) or 1 (columns), in the first one's format. */
SparseMatrix concat(const std::vector<SparseMatrix>& parts, int axis);

/** The Kronecker product, in a's format. */
SparseMatrix kron(const SparseMatrix& a, const SparseMatrix& b);

/** The block-diagonal matrix, in the first block's format. */
SparseMatrix block_diag(const std::vector<SparseMatrix>& blocks);

/** The entries with j - i <= k (lower) or j - i >= k (upper). */
SparseMatrix triangle(const SparseMatrix& a, std::int64_t k, bool lower);

/** Diagonal k as a dense one-dimensional array. */
NDArray diagonal(const SparseMatrix& a, std::int64_t k);

/** The matrix without stored entries of magnitude at most tol. */
SparseMatrix drop_zeros(const SparseMatrix& a, double tol);

/** The vector p-norm of all entries (axis none), of each row (axis 1) or each column (axis 0). */
NDArray vector_norm(const SparseMatrix& a, double ord, std::optional<int> axis);

/** The Frobenius norm, or the induced 1-norm (ord 1) or inf-norm (ord inf). */
double matrix_norm(const SparseMatrix& a, double ord, bool frobenius);

} // namespace pyst::sparse
