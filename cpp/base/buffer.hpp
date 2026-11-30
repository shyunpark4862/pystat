// SPDX-License-Identifier: MIT
/**
 * @file
 * Reference-counted memory shared by arrays, views and exported buffers.
 */

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>

namespace pyst {

/** Alignment of every buffer allocated by pystat: one cache line. */
inline constexpr std::size_t kAlignment = 64;

class BufferRef;

/**
 * One block of memory with an intrusive, atomic reference count. Buffers are held through
 * BufferRef, so views keep their memory alive. A buffer either owns its memory (allocated here)
 * or wraps external memory together with a release function that runs when the last reference
 * goes away.
 *
 * The common buffer costs one allocation: the header and the data share one block from the
 * system allocator. Large zeroed buffers take their data from cleared pages instead, and wrapped
 * memory keeps its release function in a separate allocation; both are rare.
 */
class Buffer {
public:
    /**
     * Allocate `bytes` bytes aligned to kAlignment.
     *
     * @param bytes   Size in bytes; zero gives a valid empty buffer.
     * @param zeroed  Whether the memory must read as zero. Large zeroed buffers take pages that
     *                the system has already cleared, so they cost no writes.
     * @param written Whether the caller writes into a large zeroed buffer right away, which
     *                selects the pages that are cheaper to touch.
     * @throws MemoryError when the allocation fails.
     */
    static BufferRef allocate(std::size_t bytes, bool zeroed, bool written = false);

    /**
     * Wrap memory owned elsewhere.
     *
     * @param data       Start of the memory.
     * @param bytes      Size in bytes.
     * @param writeable  Whether pystat may write to it.
     * @param release    Called once when the buffer is destroyed.
     */
    static BufferRef wrap(void* data, std::size_t bytes, bool writeable,
                          std::function<void()> release);

    /** The memory a wrapped buffer describes. */
    struct Memory {
        void* data;
        std::size_t bytes;
        bool writeable;
    };

    /** Called once with the storage of a buffer made by wrap_in_place when it is destroyed. */
    using StorageRelease = void (*)(void* storage);

    /**
     * Wrap memory owned elsewhere whose description lives in the buffer itself: one allocation
     * holds the header and `storage_bytes` bytes of storage, aligned to kAlignment. `init(storage)`
     * fills the storage and returns the memory; `release(storage)` runs when the buffer is
     * destroyed. When `init` throws, nothing is released and the exception propagates.
     *
     * @throws MemoryError when the allocation fails.
     */
    template <class Init>
    static BufferRef wrap_in_place(std::size_t storage_bytes, StorageRelease release, Init&& init);

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    void* data() const { return data_; }
    std::size_t size() const { return size_; }
    bool writeable() const { return writeable_; }

private:
    friend class BufferRef;

    enum class Kind : std::uint8_t { Heap, Mapped, Zeroed, External, InPlace };

    /** A header block with room for `storage_bytes` bytes after the header. */
    static void* header_with_storage(std::size_t storage_bytes);
    /** Return a block of header_with_storage(storage_bytes). */
    static void free_header(void* block, std::size_t storage_bytes) noexcept;
    /** The storage of a header block. */
    static void* storage_of(void* block) noexcept;
    /** The buffer of an initialized header block. */
    static BufferRef adopt_in_place(void* block, std::size_t storage_bytes, const Memory& memory,
                                    StorageRelease release);

    Buffer(void* data, std::size_t size, bool writeable, Kind kind)
        : data_(data), size_(size), writeable_(writeable), kind_(kind) {}
    ~Buffer() = default;

    void retain() noexcept { references_.fetch_add(1, std::memory_order_relaxed); }

    void release() noexcept {
        // The last release must see every write made through the other references.
        if (references_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            destroy();
        }
    }

    /** Free the memory and the header. */
    void destroy() noexcept;

    std::atomic<std::int64_t> references_{1};
    void* data_;
    std::size_t size_;
    bool writeable_;
    Kind kind_;
    std::uint8_t storage_units_ = 0;           ///< In-place buffers only: the block's storage size.
    std::function<void()>* release_ = nullptr; ///< External buffers only.
    StorageRelease storage_release_ = nullptr; ///< In-place buffers only.
};

/**
 * An owning reference to a Buffer (or none). Copies share the buffer; the last reference
 * destroys it. Safe to copy and destroy from several threads at once, like std::shared_ptr.
 */
class BufferRef {
public:
    BufferRef() noexcept = default;

    BufferRef(const BufferRef& other) noexcept : p_(other.p_) {
        if (p_ != nullptr) {
            p_->retain();
        }
    }

    BufferRef(BufferRef&& other) noexcept : p_(std::exchange(other.p_, nullptr)) {}

    BufferRef& operator=(const BufferRef& other) noexcept {
        BufferRef copy(other);
        std::swap(p_, copy.p_);
        return *this;
    }

    BufferRef& operator=(BufferRef&& other) noexcept {
        BufferRef moved(std::move(other));
        std::swap(p_, moved.p_);
        return *this;
    }

    ~BufferRef() {
        if (p_ != nullptr) {
            p_->release();
        }
    }

    Buffer* get() const noexcept { return p_; }
    Buffer* operator->() const noexcept { return p_; }
    Buffer& operator*() const noexcept { return *p_; }
    explicit operator bool() const noexcept { return p_ != nullptr; }

    /** Drop the reference. */
    void reset() noexcept { BufferRef().swap(*this); }

    void swap(BufferRef& other) noexcept { std::swap(p_, other.p_); }

    friend bool operator==(const BufferRef& a, const BufferRef& b) noexcept { return a.p_ == b.p_; }

private:
    friend class Buffer;

    /** Adopt the one reference a new buffer starts with. */
    explicit BufferRef(Buffer* p) noexcept : p_(p) {}

    Buffer* p_ = nullptr;
};

template <class Init>
BufferRef Buffer::wrap_in_place(std::size_t storage_bytes, StorageRelease release, Init&& init) {
    void* block = header_with_storage(storage_bytes);
    Memory memory;
    try {
        memory = init(storage_of(block));
    } catch (...) {
        free_header(block, storage_bytes);
        throw;
    }
    return adopt_in_place(block, storage_bytes, memory, release);
}

} // namespace pyst
