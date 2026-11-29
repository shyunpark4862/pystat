// SPDX-License-Identifier: MIT
/**
 * @file
 * The kernels of the string dtype that the array core calls: joining arrays, comparisons,
 * sorting, distinct values and membership. pyst.strings implements them and registers them when
 * the library loads, so the array core reaches them through this table without depending on the
 * strings module (docs/modules.md orders strings after array).
 */

#pragma once

#include <cstdint>
#include <vector>

#include "array/elementwise.hpp"
#include "array/ndarray.hpp"
#include "array/sort.hpp"

namespace pyst {

/** The string kernels; every entry is set once registration has run. */
struct StringKernels {
    /**
     * Join string arrays along `axis` into an array of `shape` (checked by the caller). Arrays on
     * one heap share it; otherwise the result adopts the blocks of each input heap that may be
     * adopted and copies the bytes of the others.
     */
    NDArray (*concat)(const std::vector<NDArray>& arrays, std::int64_t axis, const Shape& shape);

    /**
     * The comparison `op` (Equal to GreaterEqual) of string arrays `a` and `b`, broadcast to the
     * shape of the bool array `r`, into `r`.
     */
    void (*compare)(Binary op, const NDArray& a, const NDArray& b, const NDArray& r);

    /** Indices that sort the flattened `x` in ascending order, stable (int64). */
    NDArray (*sort_order)(const NDArray& x);

    /** The flattened `x` sorted in ascending order; the result shares x's heap. */
    NDArray (*sorted)(const NDArray& x);

    /**
     * The rank of every string among the distinct strings of `x` (equal strings share a rank),
     * as int64 of x's shape: sorting, searching and distinct values of strings work on the ranks.
     */
    NDArray (*ranks)(const NDArray& x);

    /** The distinct strings of the flattened `x` in sorted order, with codes. */
    Distinct (*sorted_unique)(const NDArray& x);

    /** The distinct strings of the flattened `x` in order of first appearance, with codes. */
    Distinct (*first_unique)(const NDArray& x);

    /** True where an element of `x` occurs in `values` (bool, x's shape). */
    NDArray (*isin)(const NDArray& x, const NDArray& values);
};

/** Register the string kernels; pyst.strings calls it once, while the library loads. */
void register_string_kernels(const StringKernels& kernels);

/** The registered string kernels. */
const StringKernels& string_kernels();

} // namespace pyst
