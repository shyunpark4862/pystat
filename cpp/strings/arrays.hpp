// SPDX-License-Identifier: MIT
/**
 * @file
 * Kernels of the string dtype used by the array core: joining arrays, comparisons, sorting,
 * distinct values and membership.
 */

#pragma once

#include <cstdint>
#include <vector>

#include "array/elementwise.hpp"
#include "array/ndarray.hpp"

namespace pyst::strings {

/**
 * Join string arrays along `axis` into an array of `shape` (checked by the caller). Arrays on
 * one heap share it; otherwise the result adopts the blocks of each input heap that may_adopt()
 * allows and copies the bytes of the others.
 */
NDArray concat_arrays(const std::vector<NDArray>& arrays, std::int64_t axis, const Shape& shape);

/**
 * The comparison `op` (Equal to GreaterEqual) of string arrays `a` and `b`, broadcast to the
 * shape of the bool array `r`, in UTF-8 byte order.
 */
void compare(Binary op, const NDArray& a, const NDArray& b, const NDArray& r);

/** Indices that sort the flattened `x` in ascending order, stable (int64). */
NDArray sort_order(const NDArray& x);

/** The flattened `x` sorted in ascending order; the result shares x's heap. */
NDArray sorted(const NDArray& x);

/**
 * The rank of every string among the distinct strings of `x` (equal strings share a rank), an
 * int64 array of x's shape. Ranks keep order and equality.
 */
NDArray ranks(const NDArray& x);

/**
 * The distinct strings of a flattened array: the first index of each, the code of every element
 * (the position of its string among the distinct ones) and the count of each.
 */
struct Distinct {
    std::vector<std::int64_t> first_index, inverse, counts;
};

/** The distinct strings of `x` in ascending order. */
Distinct sorted_unique(const NDArray& x);

/** The distinct strings of `x` in order of first appearance. */
Distinct first_unique(const NDArray& x);

/** True where an element of `x` occurs in `values` (bool, x's shape). */
NDArray isin(const NDArray& x, const NDArray& values);

} // namespace pyst::strings
