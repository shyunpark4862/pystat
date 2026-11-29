// SPDX-License-Identifier: MIT
/**
 * @file
 * One-shot sparse solves under the dense names (docs/design/sparse.md section 8): solve,
 * least_squares and logdet factor internally; triangular solves read one triangle directly.
 */

#pragma once

#include "array/ndarray.hpp"
#include "linalg/linalg.hpp"
#include "sparse/matrix.hpp"

namespace pyst::sparse {

/** a x = b (or a^H x = b, a^T x = b for real a) for a sparse square a and a dense b of one or
 * two dimensions. */
NDArray solve(const SparseMatrix& a, const NDArray& b, linalg::Structure structure, bool transpose,
              bool unit_diagonal);

/** The least-squares (tall) or minimum-norm (wide) solution of a x = b, by sparse QR. */
NDArray least_squares(const SparseMatrix& a, const NDArray& b);

/** sign and log|det(a)| by sparse LU. */
void logdet(const SparseMatrix& a, NDArray& sign, NDArray& logabsdet);

} // namespace pyst::sparse
