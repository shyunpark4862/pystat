// SPDX-License-Identifier: MIT
/**
 * @file
 * Reductions and cumulative operations over chosen axes.
 *
 * Sums are pairwise within fixed-size chunks, and chunk results are combined pairwise in index
 * order; the evaluation order depends only on the values and the shape, so results depend neither
 * on the thread count nor on the memory layout (conventions section 8; reduce_engine.hpp).
 */

#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "array/elementwise.hpp"
#include "array/ndarray.hpp"

namespace pyst {

/** Reductions that collapse the chosen axes. */
enum class Reduce { Sum, Prod, Min, Max, ArgMin, ArgMax, Any, All, Mean, Var, Std, LogSumExp };

/** Running operations along one axis. */
enum class Scan { CumSum, CumProd, CumMax, CumMin };

/** Options shared by the reductions. */
struct ReduceOptions {
    std::vector<int> axes; ///< Distinct, non-negative, sorted; empty means every axis.
    bool keepdims = false;
    NanPolicy nan = NanPolicy::Propagate;
    std::int64_t ddof = 0;            ///< Var and Std only.
    const NDArray* weights = nullptr; ///< Mean, Var, Std and LogSumExp only; broadcast to x.
    const NDArray* out = nullptr;
};

/**
 * One axis of an array of `ndim` axes: negative values count from the end.
 *
 * @throws ValueError naming `function` and `parameter` when it is out of range.
 */
int normalize_axis(std::int64_t axis, int ndim, const char* function,
                   const char* parameter = "axis");

/**
 * Validate an axis list for an array of `ndim` axes: each read as by normalize_axis, and each
 * named once. Returns the non-negative axes, sorted or, with `sorted` false, in the order given.
 *
 * @throws ValueError naming `function` and `parameter` otherwise.
 */
std::vector<int> normalize_axes(std::span<const std::int64_t> axes, int ndim, const char* function,
                                const char* parameter = "axis", bool sorted = true);

/**
 * Apply reduction `op` to `x` over `options.axes`.
 *
 * @throws ValueError for reductions without an identity on empty input, for nan with
 *         nan="raise", and for Var/Std with no more observations than `ddof`.
 */
NDArray reduce(Reduce op, const NDArray& x, const ReduceOptions& options, const std::string& name);

/**
 * Apply `op` cumulatively along `axis`, or over the flattened array when `axis` is empty.
 */
NDArray scan(Scan op, const NDArray& x, std::optional<int> axis, NanPolicy nan, const NDArray* out,
             const std::string& name);

/**
 * softmax (or log_softmax when `log`) over `axes` (every axis when empty), with the maximum
 * subtracted first so that no exponential overflows.
 */
NDArray softmax(const NDArray& x, const std::vector<int>& axes, bool log);

} // namespace pyst
