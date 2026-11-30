// SPDX-License-Identifier: MIT
/**
 * @file
 * Sample quantiles by the nine definitions of Hyndman and Fan (Sample Quantiles in Statistical
 * Packages, The American Statistician 50(4), 1996), with weights for the inverted cdf.
 */

#pragma once

#include <span>
#include <string_view>

#include "array/elementwise.hpp"
#include "array/ndarray.hpp"

namespace pyst {

/**
 * The Hyndman-Fan definition (1 to 9) of a quantile method name.
 *
 * @throws ValueError naming `function` for an unknown name.
 */
int quantile_method(std::string_view method, const char* function);

/**
 * Sample quantiles of the real array `x` at the probabilities `ps` by definition `type`, over the
 * distinct `axes`, as float64. The result has the shape `q_shape` followed by the kept axes (with
 * extent 1 in place of each reduced axis when `keepdims`). With `weights` (definition 1 only, of
 * x's shape) the quantile is the smallest value whose cumulative weight reaches p times the total.
 * A row with nan gives nan under NanPolicy::Propagate; nan is skipped under Omit, and an empty
 * row gives nan. With `out` the result is written into it (any memory, also an input's) and out
 * is returned; out is left untouched when an error is raised.
 *
 * @pre `x` is real, every p is in [0, 1], and `weights` fits as described.
 * @throws ValueError naming `function` when the reduced axes are empty, when a row holds nan
 *         under NanPolicy::Raise, or when `out` does not have the result's shape and dtype.
 */
NDArray quantile(const NDArray& x, std::span<const double> ps, const Shape& q_shape,
                 std::span<const int> axes, int type, const NDArray* weights, bool keepdims,
                 NanPolicy nan, const NDArray* out, const char* function);

} // namespace pyst
