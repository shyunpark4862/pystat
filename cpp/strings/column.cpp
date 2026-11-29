// SPDX-License-Identifier: MIT
/**
 * @file
 * Columns and output arrays of the string kernels.
 */

#include "strings/column.hpp"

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
