// SPDX-License-Identifier: MIT
/**
 * @file
 * Reference-counted memory shared by arrays, views and exported buffers.
 */

#pragma once

#include <cstddef>
#include <functional>
#include <memory>

namespace pyst {

/** Alignment of every buffer allocated by pystat: one cache line. */
inline constexpr std::size_t kAlignment = 64;

/**
 * One block of memory. Buffers are held through `std::shared_ptr`, so views keep their memory
 * alive. A buffer either owns its memory (allocated here) or wraps external memory together with
 * a release function that runs when the last reference goes away.
 */
class Buffer {
public:
    /**
     * Allocate `bytes` bytes aligned to kAlignment.
     *
     * @param bytes   Size in bytes; zero gives a valid empty buffer.
     * @param zeroed  Whether the memory must read as zero. Large zeroed buffers take fresh pages
     *                from the operating system, which are already cleared, so they cost no writes.
     * @throws MemoryError when the allocation fails.
     */
    static std::shared_ptr<Buffer> allocate(std::size_t bytes, bool zeroed);

    /**
     * Wrap memory owned elsewhere.
     *
     * @param data       Start of the memory.
     * @param bytes      Size in bytes.
     * @param writeable  Whether pystat may write to it.
     * @param release    Called once when the buffer is destroyed.
     */
    static std::shared_ptr<Buffer> wrap(void* data, std::size_t bytes, bool writeable,
                                        std::function<void()> release);

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer();

    void* data() const { return data_; }
    std::size_t size() const { return size_; }
    bool writeable() const { return writeable_; }

private:
    enum class Kind { Heap, Mapped, External };

    Buffer(void* data, std::size_t size, bool writeable, Kind kind, std::function<void()> release);

    void* data_;
    std::size_t size_;
    bool writeable_;
    Kind kind_;
    std::function<void()> release_;
};

} // namespace pyst
