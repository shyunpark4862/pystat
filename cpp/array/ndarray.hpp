// SPDX-License-Identifier: MIT
/**
 * @file
 * The n-dimensional array: a strided view of a buffer.
 */

#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "base/buffer.hpp"
#include "base/dtype.hpp"
#include "base/small_vector.hpp"

namespace pyst {
class StringHeap;
}

namespace pyst {

/** Largest number of dimensions of an array. */
inline constexpr int kMaxDims = 32;

/** Dimensions kept inside a Shape before it moves to the heap. */
inline constexpr std::size_t kInlineDims = 6;

/** Extents or strides of an array, one per axis. */
using Shape = SmallVector<std::int64_t, kInlineDims>;

/**
 * An array: a buffer, a byte offset into it, a dtype, a shape and strides in bytes. Strides may
 * be zero (broadcast) or negative (reversed views). New arrays are C-contiguous.
 */
class NDArray {
public:
    NDArray() = default;

    /**
     * A new C-contiguous array whose contents are unspecified, or zero when `zeroed`; `written`
     * as for Buffer::allocate.
     *
     * @param function  The function named in errors, for shapes that come from the caller.
     * @throws ValueError when the shape has a negative extent, too many dimensions, or more
     *         elements than fit in memory.
     */
    static NDArray allocate(DType dtype, const Shape& shape, bool zeroed = false,
                            bool written = false, const char* function = "array");

    /**
     * A view of the memory of `buffer`.
     *
     * @pre The elements are item-aligned (item_aligned), as those of every array are: importers
     *      copy memory that is not (copy_unaligned), so loops may read any array through typed
     *      pointers.
     */
    static NDArray view_of(BufferRef buffer, std::int64_t offset, DType dtype, Shape shape,
                           Shape strides, bool writeable);

    /**
     * A read-only zero-dimensional array over one element at `data`, owned by the caller (no
     * buffer). It lets a scalar operand enter a kernel without an allocation.
     *
     * @pre `dtype` is numeric, and the element outlives the array and every copy of it; the array
     *      is only passed to kernels, never stored or returned.
     */
    static NDArray borrowed_scalar(void* data, DType dtype);

    DType dtype() const { return dtype_; }
    const Shape& shape() const { return shape_; }
    const Shape& strides() const { return strides_; }
    int ndim() const { return static_cast<int>(shape_.size()); }
    std::int64_t size() const;
    std::int64_t itemsize() const { return info(dtype_).itemsize; }
    bool writeable() const { return writeable_; }
    /** The buffer that owns the elements; none for a borrowed scalar. */
    const BufferRef& buffer() const { return buffer_; }
    std::int64_t offset() const { return offset_; }

    /** Address of the element at index zero. */
    char* data() const { return base_ + offset_; }

    /** True when elements are laid out in row-major order without gaps. */
    bool c_contiguous() const;

    /** A view with the same buffer and new geometry. */
    NDArray with_geometry(std::int64_t offset, Shape shape, Shape strides) const;

    /**
     * A view with the same buffer and geometry except the first axis, which gets `extent` and
     * `stride`, and the byte offset `offset` (a slice along the first axis).
     *
     * @pre ndim() > 0.
     */
    NDArray with_first_axis(std::int64_t offset, std::int64_t extent, std::int64_t stride) const;

    /** A view with the axes in the given order. */
    NDArray transposed(const std::vector<int>& axes) const;

    /** A view with the axes reversed (the `T` property). */
    NDArray reversed_axes() const;

    /**
     * The same elements with a new shape: a view when the layout allows it, otherwise a copy.
     * One extent may be -1 and is then inferred.
     */
    NDArray reshaped(const Shape& shape) const;

    /** A C-contiguous copy. */
    NDArray copy() const;

    /** A read-only view of the same data. */
    NDArray read_only() const;

    /** The heap of a string array (null for other dtypes). */
    const std::shared_ptr<StringHeap>& strings() const { return strings_; }

    /** Make this array use the heap of `other`, whose elements it holds. */
    void share_strings(const NDArray& other) { strings_ = other.strings_; }

private:
    BufferRef buffer_;
    char* base_ = nullptr; ///< Start of the buffer's memory.
    std::int64_t offset_ = 0;
    DType dtype_ = DType::Float64;
    Shape shape_;
    Shape strides_;
    bool writeable_ = true;
    std::shared_ptr<StringHeap> strings_;
};

/** The bytes [first, second) that the elements of `a` occupy; an empty range for no elements. */
std::pair<const char*, const char*> byte_range(const NDArray& a);

/**
 * True when the elements of `a` and `b` may share bytes: their byte ranges intersect. Arrays
 * over the same memory count whatever objects own it (two imports of one external buffer), and
 * interleaved views whose ranges intersect count although no element is shared.
 */
bool may_share_memory(const NDArray& a, const NDArray& b);

/**
 * Check that `a` can be written: an array written in place, or with `out` set an `out=`
 * argument.
 *
 * @throws ValueError naming `function` when `a` is read-only.
 */
void require_writeable(const NDArray& a, const char* function, bool out = false);

/**
 * The array a result is written into: a new one of `shape` and `dtype`, or `out` (an `out=`
 * argument) after checking that it has exactly that shape and dtype and is writeable.
 *
 * @throws ValueError naming `function` when `out` does not qualify.
 */
NDArray prepare_out(const Shape& shape, DType dtype, const NDArray* out, const char* function);

/**
 * The C-contiguous array a kernel fills with a result of `shape` and `dtype`: `out` itself
 * (checked as by prepare_out) when it is C-contiguous, otherwise a new array, which deliver then
 * copies into `out`. Without `out`, a new array.
 *
 * @pre `out` does not share memory with an input that the kernel reads after writing.
 * @throws ValueError naming `function` when `out` does not qualify.
 */
NDArray contiguous_out(const Shape& shape, DType dtype, const NDArray* out, const char* function);

/**
 * `target` holding `result` (same shape and dtype): a copy unless `result` already lives in
 * target's buffer, as it does when a kernel wrote into target directly.
 */
NDArray deliver(const NDArray& result, NDArray target);

/**
 * True when every element at `data` with `shape` and byte `strides` starts at a multiple of
 * `itemsize` (a power of two): the address and the stride of every axis longer than 1 are.
 * Without elements nothing is read, which counts as aligned.
 */
inline bool item_aligned(const char* data, const Shape& shape, const Shape& strides,
                         std::int64_t itemsize) {
    auto bits = reinterpret_cast<std::uintptr_t>(data);
    for (std::size_t d = 0; d < shape.size(); ++d) {
        if (shape[d] == 0) {
            return true;
        }
        bits |= shape[d] > 1 ? static_cast<std::uintptr_t>(strides[d]) : 0;
    }
    return (bits & static_cast<std::uintptr_t>(itemsize - 1)) == 0;
}

/**
 * A new C-contiguous array of `dtype` (numeric) holding the elements at `data` with `shape` and
 * byte `strides`, which need not be item-aligned: elements are copied as bytes.
 */
NDArray copy_unaligned(const char* data, DType dtype, const Shape& shape, const Shape& strides);

/** Number of elements of `shape`; throws ValueError on negative extents or overflow. */
std::int64_t shape_size(const Shape& shape, const char* function);

/** C-contiguous strides of `shape` for elements of `itemsize` bytes. */
Shape contiguous_strides(const Shape& shape, std::int64_t itemsize);

/**
 * The broadcast shape of two shapes.
 *
 * @throws ValueError naming `function` when the shapes do not broadcast.
 */
Shape broadcast_shapes(const Shape& a, const Shape& b, const char* function);

/** Strides that present `array` with shape `target` (zero strides on broadcast axes). */
Shape broadcast_strides(const NDArray& array, const Shape& target);

/**
 * Copy the elements of `source` into `target` (same dtype; `source` broadcast to `target`'s
 * shape). Works for any strides and runs in parallel for large arrays.
 */
void copy_into(const NDArray& source, const NDArray& target);

/**
 * Join arrays along an existing axis. The dtype is the promotion of all inputs; every other
 * extent must agree.
 *
 * @throws ValueError naming `name` for an empty list, differing dimensions or extents, or an
 *         axis out of range.
 */
NDArray concat(std::span<const NDArray> arrays, std::int64_t axis, const char* name);

/** concat of a vector of arrays. */
inline NDArray concat(const std::vector<NDArray>& arrays, std::int64_t axis, const char* name) {
    return concat(std::span<const NDArray>(arrays), axis, name);
}

} // namespace pyst
