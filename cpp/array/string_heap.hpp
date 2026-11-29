// SPDX-License-Identifier: MIT
/**
 * @file
 * Storage of the bytes of long strings (conventions section 9).
 *
 * A string element is a 16-byte view. Strings of at most 12 bytes live inside the element; longer
 * ones keep their first 4 bytes in the element and point into a block of a StringHeap. Bytes are
 * never modified after they are written, so arrays derived from one another share a heap, and
 * appending new strings never disturbs existing elements.
 */

#pragma once

#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string_view>
#include <vector>

#include "base/buffer.hpp"
#include "base/dtype.hpp"

namespace pyst {

/** Longest string stored inside its element. */
inline constexpr std::uint32_t kInlineBytes = 12;

/**
 * An append-only list of byte blocks shared by string arrays.
 *
 * Reading is lock-free: the block directory is a fixed array of segments that never move once
 * published, and a block's bytes are complete before any element refers to them. Writers take a
 * mutex. Appends from the blocks of a parallel loop go through a StringAppender, which keeps the
 * layout independent of how the loop's blocks were assigned to threads.
 */
class StringHeap {
public:
    StringHeap() = default;
    StringHeap(const StringHeap&) = delete;
    StringHeap& operator=(const StringHeap&) = delete;

    /**
     * An element holding `text`, appending its bytes to this heap when it is long.
     *
     * Safe to call from several threads, but the resulting layout then depends on their order;
     * parallel loops use a StringAppender instead.
     */
    StringElement make(std::string_view text);

    /** The bytes of `e`; valid while this heap is alive. Lock-free. */
    std::string_view view(const StringElement& e) const {
        if (e.length <= kInlineBytes) {
            return {reinterpret_cast<const char*>(&e) + 4, e.length};
        }
        return {block_data(e.buffer) + e.offset, e.length};
    }

    /** The written bytes of every block, in block order (for layout checks). */
    std::vector<std::string_view> contents() const;

    /**
     * Append the blocks of `other`, as they are now, to this heap without copying their bytes.
     *
     * Elements of `other` become elements of this heap by adding the returned index to their
     * `buffer`. The blocks stay shared: `other` may still append to its last block, past the bytes
     * adopted here, which this heap never reads.
     *
     * @return The index that block 0 of `other` has in this heap.
     * @pre `other` is not this heap.
     */
    std::uint32_t adopt(const StringHeap& other);

    /** The bytes written to all blocks. */
    std::size_t bytes() const;

    /** The number of blocks. */
    std::uint32_t blocks() const;

private:
    friend class StringAppender;

    /** Entries of segment 0; segment s holds kFirstSegment << s entries. */
    static constexpr std::uint64_t kFirstSegment = 64;
    /** Enough segments for every 32-bit block index. */
    static constexpr int kSegments = 27;

    /** Start of block `index`, which must be published. */
    const char* block_data(std::uint32_t index) const {
        std::uint64_t q = index / kFirstSegment + 1;
        int s = std::bit_width(q) - 1;
        const char* const* segment =
            segments_[static_cast<std::size_t>(s)].load(std::memory_order_acquire);
        return segment[index - kFirstSegment * ((std::uint64_t{1} << s) - 1)];
    }

    /** Reserve `count` consecutive block indices; returns the first. Needs the mutex held. */
    std::uint32_t reserve_locked(std::uint64_t count);

    /** Make block `index` refer to `block`, of which `used` bytes are written. Mutex held. */
    void set_locked(std::uint32_t index, BufferRef block, std::size_t used);

    mutable std::mutex mutex_; ///< Taken by writers only.
    std::array<std::atomic<const char**>, kSegments> segments_{};
    std::array<std::unique_ptr<const char*[]>, kSegments> segment_memory_;
    std::vector<BufferRef> owners_; ///< Indexed by block.
    std::vector<std::size_t> used_; ///< Written bytes, indexed by block.
    bool open_ = false;             ///< Whether make() may append to the last block.
};

/**
 * Appends the strings made by the blocks of a parallel loop to a heap in block order.
 *
 * Block b of the loop writes into its own storage, which becomes heap block `first + b` when the
 * appender is published. The heap layout therefore depends only on the loop's block structure,
 * never on the number of threads or on which thread ran which block.
 */
class StringAppender {
public:
    /** Reserve heap blocks for a loop of at most `n_blocks` blocks. */
    StringAppender(StringHeap& heap, std::int64_t n_blocks);
    StringAppender(const StringAppender&) = delete;
    StringAppender& operator=(const StringAppender&) = delete;

    /** Publishes what was written if publish() was not called (after an exception). */
    ~StringAppender();

    /** Make room for `bytes` more bytes in the storage of `block`. */
    void reserve(std::int64_t block, std::size_t bytes);

    /**
     * Room for `bytes` bytes after the strings of `block`, in which the next string is written
     * before commit() makes it an element. The pointer is valid until the next call for `block`.
     */
    char* scratch(std::int64_t block, std::size_t bytes) {
        Local& l = local_[static_cast<std::size_t>(block)];
        if (l.size + bytes > l.capacity) {
            grow(l, bytes);
        }
        return l.data + l.size;
    }

    /**
     * The element of the `length` bytes written at scratch() of `block`.
     *
     * A string of at most kInlineBytes bytes goes into the element and leaves the storage as it
     * was; a longer one stays in the storage.
     * @throws ValueError when the strings of one block exceed 4 GiB.
     */
    StringElement commit(std::int64_t block, std::size_t length) {
        Local& l = local_[static_cast<std::size_t>(block)];
        StringElement e{};
        e.length = static_cast<std::uint32_t>(length);
        if (length <= kInlineBytes) {
            std::memcpy(reinterpret_cast<char*>(&e) + 4, l.data + l.size, length);
            return e;
        }
        if (l.size + length > kMaxBlockBytes) {
            too_long();
        }
        std::memcpy(e.prefix, l.data + l.size, 4);
        e.buffer = first_ + static_cast<std::uint32_t>(block);
        e.offset = static_cast<std::uint32_t>(l.size);
        l.size += length;
        return e;
    }

    /**
     * An element holding `text`, appending long strings to the storage of `block`.
     *
     * One thread at a time per block; different blocks may be written concurrently.
     * @throws ValueError when the strings of one block exceed 4 GiB.
     */
    StringElement make(std::int64_t block, std::string_view text);

    /** Hand the storage of every block to the heap; elements made here become readable. */
    void publish();

private:
    /** Largest storage of one block: offsets are 32-bit. */
    static constexpr std::size_t kMaxBlockBytes = std::size_t{0xffffffff};

    /**
     * One block's storage, on its own cache line so that blocks do not share one. The memory is
     * from malloc, so that growing it neither clears nor copies more than the written bytes.
     */
    struct alignas(64) Local {
        char* data = nullptr;
        std::size_t size = 0;
        std::size_t capacity = 0;
    };

    /** Make room for `bytes` more bytes in `l`. */
    static void grow(Local& l, std::size_t bytes);

    [[noreturn]] static void too_long();

    StringHeap& heap_;
    std::uint32_t first_ = 0;
    std::vector<Local> local_;
    bool published_ = false;
};

/** The bytes of an element of `heap` (inline strings need no heap). */
inline std::string_view string_of(const StringElement& e, const StringHeap* heap) {
    if (e.length <= kInlineBytes) {
        return {reinterpret_cast<const char*>(&e) + 4, e.length};
    }
    return heap->view(e);
}

} // namespace pyst
