// SPDX-License-Identifier: MIT
/**
 * @file
 * Sorting kernels for real dtypes: least-significant-digit radix sorts of keys, unsigned integers
 * whose order is the order of the values (nan last).
 */

#pragma once

#include <cstdint>
#include <vector>

#include "base/dtype.hpp"

namespace pyst {

/** True for the dtypes the radix kernels sort: bool, uint8, int32, int64, float32, float64. */
bool radix_sortable(DType dtype);

/**
 * Sort `n` contiguous values of `dtype` in place: ascending, or descending, with nan last in both
 * directions. Equal values are identical bits except zeros of either sign, whose order among
 * themselves is unspecified but fixed.
 *
 * Large inputs sort in parallel; the result is the same for every thread count, since a sorted
 * sequence of keys is unique.
 */
void sort_values(DType dtype, void* data, std::int64_t n, bool descending);

/**
 * Reorder the `n` indices `index` stably by the values `data[index[i]]`: ascending or descending,
 * nan last, equal values (zeros of either sign alike, every nan alike) keeping the order they
 * have in `index`. With `index` holding 0, ..., n - 1 this is a stable argsort; applied key by key
 * from the last key to the first it is a lexical one.
 */
void argsort_values(DType dtype, const void* data, std::int64_t n, bool descending,
                    std::int64_t* index);

/**
 * Indices 0, ..., n - 1 of the `n` values `data` of a radix-sortable `dtype` arranged so that
 * position k holds the element that a stable ascending sort (nan last, zeros of either sign
 * alike) puts there, every earlier position one that sorts before it and every later one one
 * that sorts after it. The arrangement is a function of the input alone.
 */
void partition_order(DType dtype, const void* data, std::int64_t n, std::int64_t k,
                     std::int64_t* index);

/** The `n` values `data` arranged as partition_order arranges them, written to `out`. */
void partition_values(DType dtype, const void* data, std::int64_t n, std::int64_t k, void* out);

/**
 * The values of the given 0-based ranks, sorted and distinct, among `n` float64 values, in the
 * order of their keys (-0.0 before 0.0), by sampled selection in parallel blocks. Returns false,
 * with `out` unspecified, when a value is nan.
 */
bool order_statistics(const double* data, std::int64_t n, const std::int64_t* ranks,
                      std::int64_t count, double* out);

/** Distinct values of an array, in the order the function that finds them states. */
struct Distinct {
    std::vector<std::int64_t> first_index; ///< Position of the first occurrence of each.
    std::vector<std::int64_t> counts;      ///< Occurrences of each.
    std::vector<std::int64_t> codes;       ///< Per element, the number of its distinct value.
};

/**
 * The distinct values of `n` contiguous values of a radix-sortable `dtype` in order of first
 * appearance, by hashing (zeros of either sign alike, every nan alike); `codes` only when asked.
 */
Distinct distinct_first(DType dtype, const void* data, std::int64_t n, bool codes);

/**
 * Sorted distinct values and their counts of `n` integers (bool, uint8, int32, int64) by counting
 * over their range, as int64 values. Returns false, writing nothing, when the range is much wider
 * than `n`.
 */
bool count_distinct(DType dtype, const void* data, std::int64_t n,
                    std::vector<std::int64_t>& values, std::vector<std::int64_t>& counts);

/**
 * Sorted distinct values of `n` contiguous values of a radix-sortable `dtype` and their counts,
 * by hashing, when they number at most `most`: each value is the first occurrence of its group in
 * input order (zeros of either sign alike, every nan alike, nan last), as unique gives them after
 * a stable sort. `values` receives the values' bytes. Returns false when there are more.
 */
bool few_distinct_values(DType dtype, const void* data, std::int64_t n, std::int64_t most,
                         std::vector<char>& values, std::vector<std::int64_t>& counts);

/**
 * For each of the `n` values `x` of a radix-sortable `dtype`, whether it occurs among the `m`
 * values `values` of the same dtype (zeros of either sign alike, every nan alike).
 */
void isin_values(DType dtype, const void* x, std::int64_t n, const void* values, std::int64_t m,
                 bool* out);

} // namespace pyst
