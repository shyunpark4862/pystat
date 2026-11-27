// SPDX-License-Identifier: MIT
/**
 * @file
 * The n-dimensional array: a strided view of a buffer.
 */

#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "base/buffer.hpp"
#include "base/dtype.hpp"

namespace pyst {
class StringHeap;
}

namespace pyst {

/** Largest number of dimensions of an array. */
inline constexpr int kMaxDims = 32;

using Shape = std::vector<std::int64_t>;

/**
 * An array: a buffer, a byte offset into it, a dtype, a shape and strides in bytes. Strides may
 * be zero (broadcast) or negative (reversed views). New arrays are C-contiguous.
 */
class NDArray {
public:
    NDArray() = default;

    /**
     * A new C-contiguous array whose contents are unspecified.
     *
     * @throws ValueError when the shape has a negative extent, too many dimensions, or more
     *         elements than fit in memory.
     */
    static NDArray allocate(DType dtype, const Shape& shape, bool zeroed = false);

    /** A view of external memory. */
    static NDArray view_of(std::shared_ptr<Buffer> buffer, std::int64_t offset, DType dtype,
                           Shape shape, Shape strides, bool writeable);

    DType dtype() const { return dtype_; }
    const Shape& shape() const { return shape_; }
    const Shape& strides() const { return strides_; }
    int ndim() const { return static_cast<int>(shape_.size()); }
    std::int64_t size() const;
    std::int64_t itemsize() const { return info(dtype_).itemsize; }
    bool writeable() const { return writeable_; }
    const std::shared_ptr<Buffer>& buffer() const { return buffer_; }
    std::int64_t offset() const { return offset_; }

    /** Address of the element at index zero. */
    char* data() const { return static_cast<char*>(buffer_->data()) + offset_; }

    /** True when elements are laid out in row-major order without gaps. */
    bool c_contiguous() const;

    /** A view with the same buffer and new geometry. */
    NDArray with_geometry(std::int64_t offset, Shape shape, Shape strides) const;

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
    std::shared_ptr<Buffer> buffer_;
    std::int64_t offset_ = 0;
    DType dtype_ = DType::Float64;
    Shape shape_;
    Shape strides_;
    bool writeable_ = true;
    std::shared_ptr<StringHeap> strings_;
};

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
NDArray concat(const std::vector<NDArray>& arrays, std::int64_t axis, const char* name);

} // namespace pyst
