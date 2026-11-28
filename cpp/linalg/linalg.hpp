// SPDX-License-Identifier: MIT
/**
 * @file
 * Dense linear algebra on stacks of matrices (docs/design/linalg.md). Every function works on the
 * last two axes and broadcasts over the leading ones; errors name the failing matrix of a batch.
 */

#pragma once

#include <cstdint>
#include <limits>
#include <string>

#include "array/ndarray.hpp"

namespace pyst::linalg {

/** The structure argument of solve and inv. */
enum class Structure { General, Symmetric, Hermitian, PositiveDefinite, Lower, Upper };

/** Parse a structure name; ValueError for an unknown one. */
Structure parse_structure(const std::string& name, const char* function);

/** Reciprocal condition numbers seen in one call, for ConditioningWarning. */
struct Conditioning {
    std::int64_t nearly_singular = 0;
    std::int64_t total = 0;
    double smallest = std::numeric_limits<double>::infinity();
};

NDArray solve(const NDArray& a, const NDArray& b, Structure structure, bool transpose,
              bool unit_diagonal, Conditioning& conditioning);

NDArray inv(const NDArray& a, Structure structure, Conditioning& conditioning);

/** Determinant, shape `a.shape[:-2]`. */
NDArray det(const NDArray& a);

/** Sign (unit modulus for complex input, 0 when singular) and log |det|. */
void logdet(const NDArray& a, NDArray& sign, NDArray& logabsdet);

/** LU with partial pivoting, a[perm] = l @ u; with `packed`, `l` holds both factors and `u` is
 * left empty. */
void lu(const NDArray& a, bool packed, NDArray& l, NDArray& u, NDArray& perm);

NDArray lu_solve(const NDArray& lu, const NDArray& perm, const NDArray& b, bool transpose);

/** Cholesky factor, lower (a = c cᴴ) or upper (a = cᴴ c). */
NDArray cholesky(const NDArray& a, bool upper);

/** Pivoted Cholesky of a positive semidefinite matrix: a[perm][:, perm] = c cᴴ. */
void cholesky_pivoted(const NDArray& a, bool upper, NDArray& c, NDArray& perm, NDArray& rank);

NDArray cholesky_solve(const NDArray& c, const NDArray& b, bool upper);

/** Sum of the diagonal with the given offset over the last two axes. */
NDArray trace(const NDArray& a, std::int64_t offset);

} // namespace pyst::linalg
