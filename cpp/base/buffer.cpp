// SPDX-License-Identifier: MIT
/**
 * @file
 * Allocation and release of buffers.
 */

#include "base/buffer.hpp"

#include <algorithm>
#include <cstdint>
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
// cleared, so they cost no writes until they are touched. A zeroed buffer that its caller is
// about to write into comes from calloc instead, whose pages arrive cleared and five times
// cheaper to touch (eye of 3162 x 3162 writes one element per page: 0.33 ms against 1.7 ms), at
// a fixed cost of about 0.3 ms per 80 MB that untouched mapped pages do not have. Large calloc
// blocks are page-aligned; one that is not aligned to kAlignment is replaced by mapped pages.
// Other buffers of any size come from the system allocator, which reuses released pages: fresh
// mapped pages cost a fault on first touch (an 8 MB copy takes 3 times as long into them).
constexpr std::size_t kMappedThreshold = std::size_t{1} << 20;

// The header of a buffer occupies the first kAlignment bytes of its block, so the data that
// follows keeps the block's alignment.
constexpr std::size_t kHeaderBytes = kAlignment;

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

void allocation_failed(std::size_t bytes) {
    throw MemoryError("pystat: could not allocate " + std::to_string(bytes) +
                      " bytes; free memory or work on smaller arrays");
}

BufferRef Buffer::allocate(std::size_t bytes, bool zeroed, bool written) {
    static_assert(sizeof(Buffer) <= kHeaderBytes);
    if (zeroed && bytes >= kMappedThreshold) {
        void* header = aligned_block(kHeaderBytes);
        if (header == nullptr) {
            allocation_failed(bytes);
        }
        if (void* c = written ? std::calloc(1, bytes) : nullptr) {
            if (reinterpret_cast<std::uintptr_t>(c) % kAlignment == 0) {
                return BufferRef(::new (header) Buffer(c, bytes, true, Kind::Zeroed));
            }
            std::free(c);
        }
        void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (p == MAP_FAILED) {
            std::free(header);
            allocation_failed(bytes);
        }
        return BufferRef(::new (header) Buffer(p, bytes, true, Kind::Mapped));
    }
    if (bytes > std::numeric_limits<std::size_t>::max() - 2 * kHeaderBytes) {
        allocation_failed(bytes);
    }
    // One block holds the header and the data; an empty buffer still gets a valid data address.
    auto* block = static_cast<char*>(take_cached(data_units(bytes)));
    if (block == nullptr) {
        block = static_cast<char*>(aligned_block(kHeaderBytes + std::max<std::size_t>(bytes, 1)));
    }
    if (block == nullptr) {
        allocation_failed(bytes);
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
        allocation_failed(kHeaderBytes);
    }
    auto* b = ::new (header) Buffer(data, bytes, writeable, Kind::External);
    b->release_ = owned.release();
    return BufferRef(b);
}

// A header block with storage has the size of a heap block with as many data units, so the two
// share the block cache: imports, which make one such block each, then skip the system allocator.
void* Buffer::header_with_storage(std::size_t storage_bytes) {
    void* block = take_cached(data_units(storage_bytes));
    if (block == nullptr) {
        block = aligned_block(kHeaderBytes + std::max<std::size_t>(storage_bytes, 1));
    }
    if (block == nullptr) {
        allocation_failed(kHeaderBytes + storage_bytes);
    }
    return block;
}

void Buffer::free_header(void* block, std::size_t storage_bytes) noexcept {
    release_block(block, data_units(storage_bytes));
}

void* Buffer::storage_of(void* block) noexcept {
    return static_cast<char*>(block) + kHeaderBytes;
}

BufferRef Buffer::adopt_in_place(void* block, std::size_t storage_bytes, const Memory& memory,
                                 StorageRelease release) {
    static_assert(kCachedUnits < std::numeric_limits<std::uint8_t>::max());
    auto* b = ::new (block) Buffer(memory.data, memory.bytes, memory.writeable, Kind::InPlace);
    b->storage_release_ = release;
    // Any count above kCachedUnits sends the block back to the system allocator.
    b->storage_units_ =
        static_cast<std::uint8_t>(std::min(data_units(storage_bytes), kCachedUnits + 1));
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
    case Kind::Zeroed:
        std::free(data_);
        break;
    case Kind::InPlace: {
        storage_release_(storage_of(this));
        const std::size_t units = storage_units_;
        this->~Buffer();
        release_block(this, units);
        return;
    }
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
