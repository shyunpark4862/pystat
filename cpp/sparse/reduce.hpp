// SPDX-License-Identifier: MIT
/**
 * @file
 * Reductions of sparse matrices over rows, columns or the whole matrix
 * (docs/design/sparse.md section 4).
 */

#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "array/reduce.hpp"
#include "sparse/matrix.hpp"

namespace pyst::sparse {

/**
 * Reduce `a` over all entries (no axis), within each row (axis 1) or within each column (axis
 * 0); implicit zeros take part as values. The dtypes, nan policies and errors are those of the
 * dense reduction.
 */
NDArray reduce(const SparseMatrix& a, Reduce op, std::optional<int> axis, bool keepdims,
               NanPolicy nan, std::int64_t ddof, const std::string& name);

} // namespace pyst::sparse
