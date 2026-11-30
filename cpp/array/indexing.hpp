// SPDX-License-Identifier: MIT
/**
 * @file
 * Gather and scatter for integer-array and boolean-mask indexing.
 *
 * The binding layer applies the basic parts of a key (integers, slices, None, ...) and describes
 * the rest as a Selection; the kernels here copy the selected elements in parallel fixed blocks.
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "array/ndarray.hpp"

namespace pyst {

/** One index of a selection: an integer array, or a boolean mask over consecutive axes. */
struct SelectionIndex {
    /** Integer index: C-contiguous int64 values. Mask: C-contiguous bool values. */
    NDArray values;
    bool mask = false;
    /** Integer index: extent of the indexed axis. */
    std::int64_t extent = 0;
    /** Integer index: byte stride of the indexed axis. */
    std::int64_t stride = 0;
    /** Mask: byte strides of the indexed axes, whose extents are the mask's shape. */
    Shape mask_strides;
};

/**
 * The indices of a selection in key order. The first two live inside the object, so the common
 * key of one or two index arrays allocates nothing.
 */
class SelectionIndices {
public:
    std::size_t size() const { return size_; }
    SelectionIndex& operator[](std::size_t k) {
        return k < kInline ? inline_[k] : more_[k - kInline];
    }
    const SelectionIndex& operator[](std::size_t k) const {
        return k < kInline ? inline_[k] : more_[k - kInline];
    }
    void push_back(SelectionIndex&& ix) {
        if (size_ < kInline) {
            inline_[size_] = std::move(ix);
        } else {
            more_.push_back(std::move(ix));
        }
        ++size_;
    }

private:
    static constexpr std::size_t kInline = 2;
    std::array<SelectionIndex, kInline> inline_;
    std::vector<SelectionIndex> more_;
    std::size_t size_ = 0;
};

/** An index value outside its axis: the first one in the order of the result. */
struct IndexFault {
    bool found = false;
    std::int64_t value = 0;
    std::int64_t extent = 0;
};

/**
 * The elements selected by integer arrays and masks.
 *
 * The indices broadcast together to the index shape (a mask contributes its number of True
 * elements, in C order). The result has the outer axes, then the index shape, then the inner
 * axes. Selections are made of byte offsets into one buffer; the binding fills the public fields
 * and then calls index_shape(), gather() or scatter().
 */
class Selection {
public:
    std::int64_t offset = 0; ///< Byte offset of the first element after the basic parts.
    Shape outer_shape;       ///< Full axes in front of the index shape.
    Shape outer_strides;
    SelectionIndices indices; ///< In the order of the key.
    Shape inner_shape;        ///< Full axes after the index shape.
    Shape inner_strides;

    /**
     * The joint shape of the indices; counts the True elements of masks on the first call.
     * @throws ValueError when the index shapes do not broadcast.
     */
    const Shape& index_shape();

    /** Outer axes, index shape and inner axes. */
    Shape result_shape();

    /**
     * Copy the selected elements of the buffer at `base` into `out`, C-contiguous in the order of
     * the result.
     *
     * @return The first index outside its axis; `out` is incomplete when one is found.
     */
    IndexFault gather(const char* base, char* out, std::int64_t itemsize);

    /**
     * Write `value` into the selected elements of the buffer at `base`.
     *
     * @param value   C-contiguous elements in the order of the result, or a single element when
     *                `scalar`; it must not overlap the selected elements.
     * @return The first index outside its axis, in which case nothing is written.
     * @note When an element is selected more than once, the value that comes last in the order
     *       of the result is written, whatever the thread count.
     */
    IndexFault scatter(char* base, const char* value, bool scalar, std::int64_t itemsize);

private:
    void prepare();

    bool prepared_ = false;
    bool shaped_ = false;
    Shape index_shape_;
    std::int64_t index_count_ = 0;
    std::int64_t inner_count_ = 1;
    std::int64_t outer_count_ = 1;
    Shape inner_g_shape_, inner_g_strides_; ///< Inner axes merged where contiguous together.
    Shape outer_g_shape_, outer_g_strides_;
    std::int64_t mask_block_ = 1; ///< Mask elements per block.
    /** Per mask index: True elements before each block, then the total. */
    std::vector<std::vector<std::int64_t>> mask_starts_;
};

/** Mask elements below which select_masked runs on the calling thread, as Selection does. */
inline constexpr std::int64_t kMaskSerial = std::int64_t{1} << 18;

/** The number of True elements among the `n` bool elements at `mask`. */
std::int64_t count_true(const unsigned char* mask, std::int64_t n);

/**
 * Copy the elements of `itemsize` bytes at `src`, `stride` bytes apart, whose element of the `n`
 * at `mask` is True to `out`, contiguous and in order; `count` is their number (count_true).
 * Serial: the direct path of one mask over a short vector.
 */
void select_masked(char* out, const char* src, std::int64_t stride, const unsigned char* mask,
                   std::int64_t n, std::int64_t count, std::int64_t itemsize);

/** The most axes gather_points takes. */
inline constexpr int kPointAxes = 4;

/**
 * out[t] = the element of the array at `base` (byte `strides`, `extents`) at the position
 * (index[0][t], ..., index[axes - 1][t]), for t < count: one int64 index array per axis, all of
 * `count` elements, negative values counting from the end. Blocks of points run in parallel.
 *
 * @return false, writing nothing, when an index lies outside its axis.
 */
bool gather_points(char* out, const char* base, const std::int64_t* strides,
                   const std::int64_t* extents, const std::int64_t* const* index, int axes,
                   std::int64_t count, std::int64_t itemsize);

/**
 * take_along_axis: write into `out`, of the broadcast shape of `a` and `indices` outside `axis`
 * and the extent of `indices` along it, the elements of `a` at the positions `indices` along
 * `axis` and at their own positions along every other axis. Blocks of the result run in
 * parallel.
 *
 * @pre `indices` is int64 with the dimensions of `a` and broadcasts to the shape of `out`.
 * @return The first index outside the axis in the order of the result; `out` is incomplete
 *         when one is found.
 */
IndexFault take_along_axis(const NDArray& a, const NDArray& indices, int axis, const NDArray& out);

/**
 * The multi-indices of the nonzero elements of `x` in row-major order, one int64 array per axis.
 * Blocks of the input count their nonzero elements in parallel; a running sum in block order
 * places each block's indices, which are written without branching on the elements.
 */
std::vector<NDArray> nonzero(const NDArray& x);

/**
 * The elements of `x` (not a string array) along `axis`, element i written `counts[i]` times in
 * a row, or `uniform` times each when `counts` is null. Blocks of consecutive output lines run
 * in parallel.
 *
 * @param counts  Null, or one non-negative count per element along the axis.
 * @param total   The extent of the result along the axis: the sum of the counts.
 */
NDArray repeat(const NDArray& x, int axis, const std::int64_t* counts, std::int64_t uniform,
               std::int64_t total);

/**
 * The coordinates along `shape` of the n flat indices `flat` (row-major), axis d written to
 * coords[d], n int64 values each. Blocks run in parallel.
 *
 * @return The position of the first index outside [0, size of shape), whose coordinates are
 *         unspecified, or -1.
 */
std::int64_t unravel(const std::int64_t* flat, std::int64_t n, const Shape& shape,
                     std::int64_t* const* coords);

} // namespace pyst
