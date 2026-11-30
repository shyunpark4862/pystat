// SPDX-License-Identifier: MIT
/**
 * @file
 * Counting: occurrences of non-negative integers and histograms of points in bins.
 */

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "array/ndarray.hpp"

namespace pyst {

/**
 * Occurrences of each value of the one-dimensional integer array `x` in `length` bins, or with
 * `grow` in at least max(x) + 1; with `weights` of shape (n,) or (n, k), the float64 sums of the
 * weights (or rows of weights) per value instead.
 *
 * @throws ValueError naming bincount when a value is negative, or not below `length` without
 *         `grow`.
 */
NDArray bincount(const NDArray& x, const NDArray* weights, std::int64_t length, bool grow);

/**
 * The count + 1 edges of equal-width bins over [range[0], range[1]], or without `range` over the
 * smallest and largest values of `column` (float64, contiguous) that are not nan; a range of one
 * value is widened by 0.5 on each side.
 *
 * @throws ValueError naming histogram when the span is not finite.
 */
std::vector<double> histogram_edges(const NDArray& column, std::int64_t count, const double* range);

/** The bin-width rules of histogram. */
enum class BinRule {
    Sturges,          ///< h = span / (log2(n) + 1) (Sturges, JASA 21, 1926).
    Scott,            ///< h = (24 sqrt(pi) / n)^(1/3) s (Scott, Biometrika 66(3), 1979).
    FreedmanDiaconis, ///< h = 2 IQR n^(-1/3) (Freedman and Diaconis, Z. Wahrsch. 57, 1981).
};

/**
 * The edges of equal-width bins over `range`, or over the data as for histogram_edges, whose
 * width `rule` estimates from the n values of `column` that are not nan (and inside range when
 * it is given): span the largest minus the smallest of them, s their standard deviation with
 * divisor n, IQR the difference of their quartiles by linear interpolation (Hyndman-Fan
 * definition 7). The count is ceil((high - low) / h) bins, or one bin when h is 0 or no value
 * is left. Serial apart from the deterministic reductions, so the same at every thread count.
 *
 * @throws ValueError naming histogram when the span is not finite, or when the count is too
 *         large for the span to hold distinct float64 edges.
 */
std::vector<double> histogram_rule_edges(const NDArray& column, BinRule rule, const double* range);

/**
 * The counts of the n points whose coordinates are the float64 contiguous `columns` in the cells
 * that `edges` (increasing, one list per coordinate) bound, int64 without weights or density.
 * Bins are [a, b) except the last, which includes its right edge; points outside or with nan are
 * not counted. `weights` (n values or null) replace the count 1 of each point, and `density`
 * divides by the total and by each cell's volume.
 */
NDArray histogram(std::span<const NDArray> columns, const std::vector<std::vector<double>>& edges,
                  const double* weights, bool density);

} // namespace pyst
