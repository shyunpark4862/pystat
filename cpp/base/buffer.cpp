// SPDX-License-Identifier: MIT
/**
 * @file
 * Allocation and release of buffers.
 */

#include "base/buffer.hpp"

#include <cstdlib>
#include <cstring>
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

[[noreturn]] void fail(std::size_t bytes) {
    throw MemoryError("could not allocate " + std::to_string(bytes) + " bytes");
}

} // namespace

Buffer::Buffer(void* data, std::size_t size, bool writeable, Kind kind,
               std::function<void()> release)
    : data_(data), size_(size), writeable_(writeable), kind_(kind), release_(std::move(release)) {}

std::shared_ptr<Buffer> Buffer::allocate(std::size_t bytes, bool zeroed) {
    if (zeroed && bytes >= kMappedThreshold) {
        void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (p == MAP_FAILED) {
            fail(bytes);
        }
        return std::shared_ptr<Buffer>(new Buffer(p, bytes, true, Kind::Mapped, {}));
    }
    // aligned_alloc needs a size that is a multiple of the alignment, and a nonzero size.
    std::size_t rounded = (bytes + kAlignment - 1) / kAlignment * kAlignment;
    if (rounded == 0) {
        rounded = kAlignment;
    }
    void* p = std::aligned_alloc(kAlignment, rounded);
    if (p == nullptr) {
        fail(bytes);
    }
    if (zeroed) {
        std::memset(p, 0, rounded);
    }
    return std::shared_ptr<Buffer>(new Buffer(p, bytes, true, Kind::Heap, {}));
}

std::shared_ptr<Buffer> Buffer::wrap(void* data, std::size_t bytes, bool writeable,
                                     std::function<void()> release) {
    return std::shared_ptr<Buffer>(
        new Buffer(data, bytes, writeable, Kind::External, std::move(release)));
}

Buffer::~Buffer() {
    switch (kind_) {
    case Kind::Heap:
        std::free(data_);
        break;
    case Kind::Mapped:
        munmap(data_, size_);
        break;
    case Kind::External:
        if (release_) {
            release_();
        }
        break;
    }
}

} // namespace pyst
