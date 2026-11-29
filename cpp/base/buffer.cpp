// SPDX-License-Identifier: MIT
/**
 * @file
 * Allocation and release of buffers.
 */

#include "base/buffer.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <utility>

#include <sys/mman.h>

#include "base/error.hpp"

namespace pyst {

namespace {

// Zeroed buffers above this size come straight from the operating system, whose pages arrive
// cleared, so they cost no writes. Other buffers of any size come from the system allocator,
// which reuses released pages: fresh mapped pages cost a fault on first touch (an 8 MB copy takes
// 3 times as long into them).
constexpr std::size_t kMappedThreshold = std::size_t{1} << 20;

// The header of a buffer occupies the first kAlignment bytes of its block, so the data that
// follows keeps the block's alignment.
constexpr std::size_t kHeaderBytes = kAlignment;

[[noreturn]] void fail(std::size_t bytes) {
    throw MemoryError("pystat: could not allocate " + std::to_string(bytes) +
                      " bytes; free memory or work on smaller arrays");
}

/** A block of at least `bytes` bytes aligned to kAlignment, or null. */
void* aligned_block(std::size_t bytes) {
    // aligned_alloc needs a size that is a multiple of the alignment.
    return std::aligned_alloc(kAlignment, (bytes + kAlignment - 1) / kAlignment * kAlignment);
}

// Blocks of small buffers are kept for reuse by the thread that releases them: the system
// allocator's release of a small block costs more than the work of a small array operation (it
// clears the block and reads the clock), and arrays of a few elements are made on every call.
// Blocks are cached by their data size in units of kAlignment bytes, up to kCachedUnits units
// and kCachedBlocks blocks per size. The sanitizer build caches nothing, so that its allocator
// sees every use of released memory.
constexpr std::size_t kCachedUnits = 16;
constexpr int kCachedBlocks = 8;

/** One thread's cached blocks. Trivially destructible, so that it stays valid until the thread
 * ends; CacheRelease empties it first. */
struct BlockCache {
    void* blocks[kCachedUnits + 1][kCachedBlocks];
    int count[kCachedUnits + 1];
    bool registered; ///< The release at thread exit is set up.
    bool closed;     ///< The thread is ending: blocks go back to the system allocator.
};

constinit thread_local BlockCache t_cache{};

/** Returns the cached blocks of a thread to the system allocator when the thread ends. */
struct CacheRelease {
    ~CacheRelease() {
        t_cache.closed = true;
        for (std::size_t u = 0; u <= kCachedUnits; ++u) {
            for (int k = 0; k < t_cache.count[u]; ++k) {
                std::free(t_cache.blocks[u][k]);
            }
            t_cache.count[u] = 0;
        }
    }
};

thread_local CacheRelease t_release;

/** Data units of a heap block that holds `bytes` bytes of data. */
std::size_t data_units(std::size_t bytes) {
    return (std::max<std::size_t>(bytes, 1) + kAlignment - 1) / kAlignment;
}

/** A cached block for `units` units of data, or null. */
void* take_cached(std::size_t units) {
    if (PYSTAT_SANITIZED || units > kCachedUnits) {
        return nullptr;
    }
    BlockCache& c = t_cache;
    int& n = c.count[units];
    return n > 0 ? c.blocks[units][--n] : nullptr;
}

/** Keep a released block for reuse, or give it back to the system allocator. */
void release_block(void* block, std::size_t units) {
    BlockCache& c = t_cache;
    if (!PYSTAT_SANITIZED && units <= kCachedUnits && !c.closed && c.count[units] < kCachedBlocks) {
        if (!c.registered) {
            // Taking the address constructs the thread's CacheRelease, whose destructor runs at
            // thread exit.
            static_cast<void>(&t_release);
            c.registered = true;
        }
        c.blocks[units][c.count[units]++] = block;
        return;
    }
    std::free(block);
}

} // namespace

BufferRef Buffer::allocate(std::size_t bytes, bool zeroed) {
    static_assert(sizeof(Buffer) <= kHeaderBytes);
    if (zeroed && bytes >= kMappedThreshold) {
        void* header = aligned_block(kHeaderBytes);
        if (header == nullptr) {
            fail(bytes);
        }
        void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (p == MAP_FAILED) {
            std::free(header);
            fail(bytes);
        }
        return BufferRef(::new (header) Buffer(p, bytes, true, Kind::Mapped));
    }
    if (bytes > std::numeric_limits<std::size_t>::max() - 2 * kHeaderBytes) {
        fail(bytes);
    }
    // One block holds the header and the data; an empty buffer still gets a valid data address.
    auto* block = static_cast<char*>(take_cached(data_units(bytes)));
    if (block == nullptr) {
        block = static_cast<char*>(aligned_block(kHeaderBytes + std::max<std::size_t>(bytes, 1)));
    }
    if (block == nullptr) {
        fail(bytes);
    }
    char* data = block + kHeaderBytes;
    if (zeroed) {
        std::memset(data, 0, bytes);
    }
    return BufferRef(::new (block) Buffer(data, bytes, true, Kind::Heap));
}

BufferRef Buffer::wrap(void* data, std::size_t bytes, bool writeable,
                       std::function<void()> release) {
    auto owned = std::make_unique<std::function<void()>>(std::move(release));
    void* header = aligned_block(kHeaderBytes);
    if (header == nullptr) {
        throw std::bad_alloc();
    }
    auto* b = ::new (header) Buffer(data, bytes, writeable, Kind::External);
    b->release_ = owned.release();
    return BufferRef(b);
}

void Buffer::destroy() noexcept {
    switch (kind_) {
    case Kind::Heap: {
        std::size_t units = data_units(size_);
        this->~Buffer();
        release_block(this, units);
        return;
    }
    case Kind::Mapped:
        munmap(data_, size_);
        break;
    case Kind::External: {
        std::unique_ptr<std::function<void()>> release(release_);
        if (*release) {
            (*release)();
        }
        break;
    }
    }
    this->~Buffer();
    std::free(this);
}

} // namespace pyst
