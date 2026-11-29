// SPDX-License-Identifier: MIT
/**
 * @file
 * Matrix products: the `@` operator and einsum.
 */

#pragma once

#include <string>
#include <vector>

#include "array/ndarray.hpp"

namespace pyst {

/**
 * The matrix product of the last two axes, broadcasting over leading axes. A one-dimensional
 * operand is a vector: on the left a row, on the right a column, and its axis is dropped from the
 * result.
 *
 * @throws ValueError when the inner extents differ or the batch axes do not broadcast.
 */
NDArray matmul(const NDArray& a, const NDArray& b);

/**
 * Sum of products over the indices that `subscripts` contracts, as in "ij,jk->ik". A term's
 * "..." stands for the axes its letters do not name; these broadcast across operands, aligned at
 * the right, and the output's "..." places them. Without "->" the output is the broadcast axes,
 * then the indices that occur once, in alphabetical order.
 */
NDArray einsum(const std::string& subscripts, const std::vector<NDArray>& operands);

} // namespace pyst
