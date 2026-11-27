// SPDX-License-Identifier: MIT
/**
 * @file
 * The string heap.
 */

#include "array/string_heap.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

#include "base/error.hpp"

namespace pyst {

namespace {

constexpr std::size_t kBlockBytes = std::size_t{1} << 20;

} // namespace

StringElement StringHeap::make(std::string_view text) {
    if (text.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw ValueError("string: a string is longer than 4 GiB");
    }
    StringElement e{};
    e.length = static_cast<std::uint32_t>(text.size());
    if (e.length <= kInlineBytes) {
        // The 12 bytes after `length` hold the string itself.
        std::memcpy(reinterpret_cast<char*>(&e) + 4, text.data(), text.size());
        return e;
    }
    std::memcpy(e.prefix, text.data(), 4);
    std::lock_guard<std::mutex> lock(mutex_);
    if (blocks_.empty() || used_ + text.size() > blocks_.back()->size()) {
        blocks_.push_back(Buffer::allocate(std::max(kBlockBytes, text.size()), false));
        used_ = 0;
    }
    if (blocks_.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw ValueError("string: too many string blocks");
    }
    std::memcpy(static_cast<char*>(blocks_.back()->data()) + used_, text.data(), text.size());
    e.buffer = static_cast<std::uint32_t>(blocks_.size() - 1);
    e.offset = static_cast<std::uint32_t>(used_);
    used_ += text.size();
    return e;
}

std::string_view StringHeap::view(const StringElement& e) const {
    if (e.length <= kInlineBytes) {
        return {reinterpret_cast<const char*>(&e) + 4, e.length};
    }
    std::lock_guard<std::mutex> lock(mutex_);
    const char* base = static_cast<const char*>(blocks_[e.buffer]->data());
    return {base + e.offset, e.length};
}

std::uint32_t StringHeap::blocks() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return static_cast<std::uint32_t>(blocks_.size());
}

std::uint32_t StringHeap::adopt(const StringHeap& other) {
    std::scoped_lock lock(mutex_, other.mutex_);
    auto first = static_cast<std::uint32_t>(blocks_.size());
    blocks_.insert(blocks_.end(), other.blocks_.begin(), other.blocks_.end());
    // New strings go to a fresh block, so the adopted blocks stay unchanged.
    used_ = blocks_.empty() ? 0 : blocks_.back()->size();
    return first;
}

std::string_view string_of(const StringElement& e, const StringHeap* heap) {
    if (e.length <= kInlineBytes) {
        return {reinterpret_cast<const char*>(&e) + 4, e.length};
    }
    return heap->view(e);
}

} // namespace pyst
