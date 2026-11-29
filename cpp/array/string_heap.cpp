// SPDX-License-Identifier: MIT
/**
 * @file
 * The string heap.
 */

#include "array/string_heap.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

#include "base/error.hpp"

namespace pyst {

namespace {

constexpr std::size_t kBlockBytes = std::size_t{1} << 20;

/** Start of the published blocks that hold no bytes. */
const char kNoBytes[1] = {};

void check_length(std::size_t bytes) {
    if (bytes > std::numeric_limits<std::uint32_t>::max()) {
        throw ValueError(
            "string: a string is longer than 4 GiB; split the text into shorter strings");
    }
}

/** An element for a string of at most kInlineBytes bytes. */
StringElement inline_element(std::string_view text) {
    StringElement e{};
    e.length = static_cast<std::uint32_t>(text.size());
    // The 12 bytes after `length` hold the string itself.
    std::memcpy(reinterpret_cast<char*>(&e) + 4, text.data(), text.size());
    return e;
}

} // namespace

std::uint32_t StringHeap::reserve_locked(std::uint64_t count) {
    std::uint64_t first = owners_.size();
    if (first + count > std::uint64_t{std::numeric_limits<std::uint32_t>::max()} + 1) {
        throw ValueError("string: too many string blocks");
    }
    // Segments are allocated once and never move, so readers index them without the mutex.
    for (int s = 0; s < kSegments; ++s) {
        std::uint64_t start = kFirstSegment * ((std::uint64_t{1} << s) - 1);
        if (start >= first + count) {
            break;
        }
        if (!segment_memory_[static_cast<std::size_t>(s)]) {
            std::size_t entries = kFirstSegment << s;
            segment_memory_[static_cast<std::size_t>(s)] = std::make_unique<const char*[]>(entries);
            segments_[static_cast<std::size_t>(s)].store(
                segment_memory_[static_cast<std::size_t>(s)].get(), std::memory_order_release);
        }
    }
    owners_.resize(first + count);
    used_.resize(first + count, 0);
    open_ = false;
    return static_cast<std::uint32_t>(first);
}

void StringHeap::set_locked(std::uint32_t index, BufferRef block, std::size_t used) {
    std::uint64_t q = index / kFirstSegment + 1;
    int s = std::bit_width(q) - 1;
    const char* data = block ? static_cast<const char*>(block->data()) : kNoBytes;
    segment_memory_[static_cast<std::size_t>(s)]
                   [index - kFirstSegment * ((std::uint64_t{1} << s) - 1)] = data;
    owners_[index] = std::move(block);
    used_[index] = used;
}

StringElement StringHeap::make(std::string_view text) {
    check_length(text.size());
    if (text.size() <= kInlineBytes) {
        return inline_element(text);
    }
    StringElement e{};
    e.length = static_cast<std::uint32_t>(text.size());
    std::memcpy(e.prefix, text.data(), 4);
    std::lock_guard<std::mutex> lock(mutex_);
    if (!open_ || used_.back() + text.size() > owners_.back()->size()) {
        std::uint32_t index = reserve_locked(1);
        set_locked(index, Buffer::allocate(std::max(kBlockBytes, text.size()), false), 0);
        open_ = true;
    }
    auto index = static_cast<std::uint32_t>(owners_.size() - 1);
    // Bytes past `used` are not visible to readers yet, so writing them needs no ordering.
    std::memcpy(static_cast<char*>(owners_.back()->data()) + used_.back(), text.data(),
                text.size());
    e.buffer = index;
    e.offset = static_cast<std::uint32_t>(used_.back());
    used_.back() += text.size();
    return e;
}

std::vector<std::string_view> StringHeap::contents() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<std::string_view> out;
    out.reserve(owners_.size());
    for (std::size_t k = 0; k < owners_.size(); ++k) {
        const char* data = owners_[k] ? static_cast<const char*>(owners_[k]->data()) : kNoBytes;
        out.emplace_back(data, used_[k]);
    }
    return out;
}

std::uint32_t StringHeap::adopt(const StringHeap& other) {
    std::scoped_lock lock(mutex_, other.mutex_);
    std::size_t count = other.owners_.size();
    std::uint32_t first = reserve_locked(count);
    for (std::size_t k = 0; k < count; ++k) {
        set_locked(first + static_cast<std::uint32_t>(k), other.owners_[k], other.used_[k]);
    }
    return first;
}

std::size_t StringHeap::bytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::size_t total = 0;
    for (std::size_t u : used_) {
        total += u;
    }
    return total;
}

std::uint32_t StringHeap::blocks() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return static_cast<std::uint32_t>(owners_.size());
}

StringAppender::StringAppender(StringHeap& heap, std::int64_t n_blocks)
    : heap_(heap), local_(static_cast<std::size_t>(std::max<std::int64_t>(n_blocks, 0))) {
    std::lock_guard<std::mutex> lock(heap_.mutex_);
    first_ = heap_.reserve_locked(local_.size());
}

StringAppender::~StringAppender() {
    if (!published_) {
        try {
            publish();
        } catch (...) {
            // Only an allocation failure gets here; the elements of unpublished blocks are lost
            // together with the result they belong to.
        }
    }
}

void StringAppender::grow(Local& l, std::size_t bytes) {
    // Doubling from 16 KiB keeps the copies of a growing block few; publish() returns what
    // is left over.
    std::size_t want = std::max(l.size + bytes, 2 * l.capacity);
    want = std::max<std::size_t>(want, std::size_t{1} << 14);
    void* p = std::realloc(l.data, want);
    if (p == nullptr) {
        throw MemoryError("string: could not allocate " + std::to_string(want) +
                          " bytes; free memory or work on smaller arrays");
    }
    l.data = static_cast<char*>(p);
    l.capacity = want;
}

void StringAppender::too_long() {
    throw ValueError("string: the strings of one block exceed 4 GiB; split the input into smaller "
                     "arrays");
}

void StringAppender::reserve(std::int64_t block, std::size_t bytes) {
    Local& l = local_[static_cast<std::size_t>(block)];
    if (l.size + bytes > l.capacity) {
        grow(l, bytes);
    }
}

StringElement StringAppender::make(std::int64_t block, std::string_view text) {
    check_length(text.size());
    if (text.size() <= kInlineBytes) {
        return inline_element(text);
    }
    char* p = scratch(block, text.size());
    std::memcpy(p, text.data(), text.size());
    return commit(block, text.size());
}

void StringAppender::publish() {
    published_ = true;
    std::lock_guard<std::mutex> lock(heap_.mutex_);
    for (std::size_t b = 0; b < local_.size(); ++b) {
        Local& l = local_[b];
        BufferRef block;
        std::size_t used = l.size;
        if (used > 0) {
            if (l.capacity > used + used / 4) {
                if (void* p = std::realloc(l.data, used)) {
                    l.data = static_cast<char*>(p);
                }
            }
            // The buffer takes over the memory; the bytes are not copied.
            char* data = l.data;
            block = Buffer::wrap(data, used, false, [data]() { std::free(data); });
        } else {
            std::free(l.data);
        }
        l = Local{};
        heap_.set_locked(first_ + static_cast<std::uint32_t>(b), std::move(block), used);
    }
}

} // namespace pyst
