// SPDX-License-Identifier: MIT
/**
 * @file
 * Sorting kernels for real dtypes: least-significant-digit radix sorts of keys, unsigned integers
 * whose order is the order of the values (nan last).
 */

#pragma once

#include <cstdint>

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

} // namespace pyst
