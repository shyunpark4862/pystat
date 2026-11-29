// SPDX-License-Identifier: MIT
/**
 * @file
 * Columns and output arrays of the string kernels.
 */

#include "strings/column.hpp"

#include <string>

#include "base/error.hpp"

namespace pyst::strings {

Column::Column(const NDArray& a) {
    hold_ = a.c_contiguous() ? a : a.copy();
    e_ = reinterpret_cast<const StringElement*>(hold_.data());
    heap_ = hold_.strings().get();
    n_ = hold_.size();
    // Small columns read the heap's directory directly instead.
    if (n_ >= 64) {
        std::vector<std::string_view> blocks = heap_->contents();
        blocks_.reserve(blocks.size());
        for (std::string_view b : blocks) {
            blocks_.push_back(b.data());
        }
    }
}

Column broadcast_column(const NDArray& a, const Shape& shape, std::int64_t n) {
    if (a.size() == 1) {
        Column c(a);
        c.broadcast_to(n);
        return c;
    }
    if (a.shape() == shape) {
        return Column(a);
    }
    return Column(a.with_geometry(a.offset(), shape, broadcast_strides(a, shape)));
}

void string_too_long(const char* name) {
    throw ValueError(std::string(name) +
                     ": a result string would be longer than 4 GiB, the longest a string can be; "
                     "make the inputs or the requested lengths smaller");
}

void check_indexed(std::int64_t n, const char* name) {
    if (n > kMaxIndexed) {
        throw ValueError(std::string(name) + ": string arrays of more than 2^32 - 1 elements are "
                                             "not supported; work on smaller parts and combine "
                                             "the results");
    }
}

NDArray new_strings(const Shape& shape) {
    // An empty array brings a new heap; the elements get memory that is not cleared, since
    // every kernel writes all of them.
    NDArray owner = NDArray::allocate(DType::String, {0});
    std::int64_t n = shape_size(shape, "strings");
    NDArray out = NDArray::view_of(
        Buffer::allocate(static_cast<std::size_t>(n) * sizeof(StringElement), false), 0,
        DType::String, shape, contiguous_strides(shape, sizeof(StringElement)), true);
    out.share_strings(owner);
    return out;
}

bool may_adopt(const StringHeap& heap, std::int64_t n) {
    // Up to four bytes of heap per byte of the output's elements.
    return heap.bytes() <= static_cast<std::size_t>(n) * 4 * sizeof(StringElement);
}

} // namespace pyst::strings
