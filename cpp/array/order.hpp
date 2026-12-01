// SPDX-License-Identifier: MIT
/**
 * @file
 * Sorting, searching, distinct values, set operations, membership and hashing of arrays.
 *
 * One ordering serves every function here: values sort ascending (or descending), complex values
 * by real part then imaginary part, strings in UTF-8 byte order, and nan sorts last in both
 * directions. Zeros of either sign are equal, and so are all nan.
 */

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "array/ndarray.hpp"

namespace pyst {

/** A copy of `x` sorted along `axis`. */
NDArray sort(const NDArray& x, int axis, bool descending);

/**
 * The int64 indices that sort `keys` along `axis` by the first key, then by the next among ties.
 * A stable order keeps equal elements in their input order; radix-sortable keys and strings
 * always sort stably.
 *
 * @pre `keys` is not empty and its arrays have one shape.
 */
NDArray argsort(std::span<const NDArray> keys, int axis, bool descending, bool stable);

/**
 * `x` arranged along `axis` with element k in its sorted position, smaller elements before it and
 * larger ones after (or with `indices`, the int64 indices of that arrangement); ties are broken
 * by position, so the arrangement is a function of the input alone.
 *
 * @throws ValueError naming `function` when k is outside the axis.
 */
NDArray partition(const NDArray& x, std::int64_t k, int axis, bool indices, const char* function);

/**
 * The positions at which `values` would be inserted into the one-dimensional sorted array
 * `sorted`: before equal elements, or after them with `right`.
 *
 * @throws ValueError when `sorted` is not one-dimensional; TypeError when strings meet numbers.
 */
NDArray searchsorted(const NDArray& sorted, const NDArray& values, bool right);

/** Distinct values of a flattened array, and what unique was asked to return with them. */
struct Unique {
    NDArray values;
    std::vector<std::int64_t> first_index; ///< Position of the first occurrence of each value.
    std::vector<std::int64_t> inverse;     ///< Per element, the number of its value.
    std::vector<std::int64_t> counts;      ///< Occurrences of each value.
};

/**
 * The distinct values of the flattened `x`, sorted or in order of first appearance, with the
 * first index of each (`positions`), the code of every element (`inverse`) and the counts as
 * asked; fields not asked for may be empty.
 */
Unique unique(const NDArray& x, bool first_order, bool positions, bool inverse, bool counts);

/**
 * The distinct sub-arrays of `x` along `axis` (the slices at each position of the axis), sorted
 * lexically by their elements in C order or in order of first appearance. `values` has the shape
 * of `x` with the axis shortened to their number; `first_index`, `counts` and (with `inverse`)
 * `inverse`, of the axis's length, count positions along the axis.
 *
 * @pre `axis` is a valid axis of `x`.
 */
Unique unique_along(const NDArray& x, int axis, bool first_order, bool inverse);

/** Sorted distinct values that occur in `a` or `b`. @throws TypeError when strings meet numbers. */
NDArray set_union(const NDArray& a, const NDArray& b);

/** The result of set_intersection: the common values and their first index in each input. */
struct Intersection {
    NDArray values;
    std::vector<std::int64_t> a_index, b_index;
};

/**
 * Sorted distinct values that occur in both `a` and `b`; b_index is computed only when `indices`
 * is set. @throws TypeError as set_union.
 */
Intersection set_intersection(const NDArray& a, const NDArray& b, bool indices);

/** Sorted distinct values of `a` that do not occur in `b`. @throws TypeError as set_union. */
NDArray set_difference(const NDArray& a, const NDArray& b);

/** Per element of `x`, whether it occurs in `values`. @throws TypeError as set_union. */
NDArray isin(const NDArray& x, const NDArray& values);

/**
 * A 64-bit hash per row of the one-dimensional `columns` of equal length, as int64: equal rows
 * hash equally, -0.0 like 0.0 and every nan alike. The hash is a fixed function of the values.
 *
 * @pre `columns` is not empty, and its arrays are one-dimensional of one length.
 */
NDArray hash_values(std::span<const NDArray> columns, std::int64_t seed);

} // namespace pyst
