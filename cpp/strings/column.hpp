// SPDX-License-Identifier: MIT
/**
 * @file
 * Reading and writing string arrays in the kernels of pyst.strings and of the string dtype.
 *
 * A Column presents the elements of a string array in C order as one contiguous run (or one
 * broadcast element). Output arrays are filled in parallel blocks whose sizes depend on the
 * element count only; each block appends its long strings to its own heap block through a
 * StringAppender, so the heap layout is the same for every thread count. An output may adopt the
 * heap blocks of an input, so that strings that are unchanged or are substrings of an input string
 * are stored as elements only, without copying their bytes. The block loops, stable partitions
 * and running counts here are the parallel building blocks of every kernel of the module.
 */

#pragma once

#include <cstdint>
#include <cstring>
#include <memory>
#include <string_view>
#include <vector>

#include "array/ndarray.hpp"
#include "array/string_heap.hpp"
#include "base/thread_pool.hpp"

namespace pyst::strings {

/** The elements of a string array in C order, contiguous, or one element broadcast. */
class Column {
public:
    Column() = default;

    /** The elements of `a`; non-contiguous arrays are copied (elements only, heap shared). */
    explicit Column(const NDArray& a);

    std::int64_t size() const { return n_; }
    const StringElement* elements() const { return e_; }
    const StringHeap* heap() const { return heap_; }

    /** The element at position `i` (any `i` for a broadcast element). */
    const StringElement& operator[](std::int64_t i) const { return e_[i * step_]; }

    /** The bytes of element `i`; valid while the column lives. */
    std::string_view view(std::int64_t i) const {
        return {bytes(e_[i * step_]), e_[i * step_].length};
    }

    /** Start of the bytes of `e`, an element of this column (or one on its heap). */
    const char* bytes(const StringElement& e) const {
        if (e.length <= kInlineBytes) {
            return reinterpret_cast<const char*>(&e) + 4;
        }
        // A block the snapshot lacks was appended after it (by an assignment into the input from
        // another thread); the heap's directory has it.
        return e.buffer < blocks_.size() ? blocks_[e.buffer] + e.offset : heap_->view(e).data();
    }

    /** The string of `e`, an element of this column (or one on its heap). */
    std::string_view view_of(const StringElement& e) const { return {bytes(e), e.length}; }

    /** Whether one element stands for every position. */
    bool broadcast() const { return step_ == 0; }

    /** Present this column's single element at every position. */
    void broadcast_to(std::int64_t n) {
        step_ = 0;
        n_ = n;
    }

private:
    NDArray hold_;
    /** Start of every heap block, read once so that long strings cost one load. */
    std::vector<const char*> blocks_;
    const StringElement* e_ = nullptr;
    const StringHeap* heap_ = nullptr;
    std::int64_t n_ = 0;
    std::int64_t step_ = 1;
};

/** Start of the bytes of element `e`, inline or in `heap`. */
inline const char* bytes_of(const StringElement& e, const StringHeap* heap) {
    return e.length <= kInlineBytes ? reinterpret_cast<const char*>(&e) + 4
                                    : string_of(e, heap).data();
}

/**
 * Copy `n` <= kInlineBytes bytes from `s` to `d` with fixed-size moves (two that overlap), reading
 * and writing only those bytes.
 */
inline void copy_short(char* d, const char* s, std::size_t n) {
    if (n >= 8) {
        std::uint64_t a, b;
        std::memcpy(&a, s, 8);
        std::memcpy(&b, s + n - 8, 8);
        std::memcpy(d, &a, 8);
        std::memcpy(d + n - 8, &b, 8);
    } else if (n >= 4) {
        std::uint32_t a, b;
        std::memcpy(&a, s, 4);
        std::memcpy(&b, s + n - 4, 4);
        std::memcpy(d, &a, 4);
        std::memcpy(d + n - 4, &b, 4);
    } else if (n > 0) {
        d[0] = s[0];
        d[n / 2] = s[n / 2];
        d[n - 1] = s[n - 1];
    }
}

/** An element for `length` bytes at `p`, which lie inside the long string `source`. */
inline StringElement substring_element(const StringElement& source, const char* source_bytes,
                                       const char* p, std::size_t length) {
    StringElement e{};
    e.length = static_cast<std::uint32_t>(length);
    if (length <= kInlineBytes) {
        copy_short(reinterpret_cast<char*>(&e) + 4, p, length);
        return e;
    }
    std::memcpy(e.prefix, p, 4);
    e.buffer = source.buffer;
    e.offset = source.offset + static_cast<std::uint32_t>(p - source_bytes);
    return e;
}

/** Bytes that copy_string may write past the end of the string. */
inline constexpr std::size_t kCopySlack = kInlineBytes;

/**
 * Copy the string of `e` to `d`, which must have kCopySlack writable bytes after the string:
 * fixed-size copies without a call for strings of up to 32 bytes, reading only the string.
 */
inline void copy_string(char* d, const StringElement& e, const StringHeap* heap) {
    std::size_t n = e.length;
    if (n <= kInlineBytes) {
        std::memcpy(d, reinterpret_cast<const char*>(&e) + 4, kInlineBytes);
        return;
    }
    const char* s = string_of(e, heap).data();
    if (n <= 16) {
        // Two words that overlap cover 13 to 16 bytes.
        std::uint64_t a, b;
        std::memcpy(&a, s, 8);
        std::memcpy(&b, s + n - 8, 8);
        std::memcpy(d, &a, 8);
        std::memcpy(d + n - 8, &b, 8);
    } else if (n <= 32) {
        char a[16], b[16];
        std::memcpy(a, s, 16);
        std::memcpy(b, s + n - 16, 16);
        std::memcpy(d, a, 16);
        std::memcpy(d + n - 16, b, 16);
    } else {
        std::memcpy(d, s, n);
    }
}

/** An element for at most kInlineBytes bytes. */
inline StringElement inline_element(const char* p, std::size_t length) {
    StringElement e{};
    e.length = static_cast<std::uint32_t>(length);
    copy_short(reinterpret_cast<char*>(&e) + 4, p, length);
    return e;
}

/**
 * A column of `a` broadcast to `shape`, which has `n` elements: one element at every position when
 * `a` has one element, a strided view of `a` copied to C order otherwise. The caller has checked
 * that `a` broadcasts to `shape`.
 */
Column broadcast_column(const NDArray& a, const Shape& shape, std::int64_t n);

/** Longest string of a result: element lengths are 32-bit. */
inline constexpr std::size_t kMaxStringBytes = 0xffffffff;

/** @throws ValueError naming `name`: a result string would exceed kMaxStringBytes. */
[[noreturn]] void string_too_long(const char* name);

/**
 * The byte length `base + count * unit` of one result string of `name`, checked before any byte
 * is written.
 *
 * @throws ValueError when it exceeds kMaxStringBytes (or 64 bits).
 */
inline std::size_t result_length(const char* name, std::size_t base, std::size_t count,
                                 std::size_t unit) {
    std::size_t extra = 0;
    std::size_t total = 0;
    if (__builtin_mul_overflow(count, unit, &extra) ||
        __builtin_add_overflow(base, extra, &total) || total > kMaxStringBytes) [[unlikely]] {
        string_too_long(name);
    }
    return total;
}

/**
 * Most elements of the kernels that number elements or distinct values with 32-bit integers
 * (sorting, distinct values, membership).
 */
inline constexpr std::int64_t kMaxIndexed = 0xffffffff;

/** @throws ValueError naming `name` when `n` exceeds kMaxIndexed. */
void check_indexed(std::int64_t n, const char* name);

/**
 * A new C-contiguous string array whose elements are not initialized, with an empty heap of its
 * own.
 */
NDArray new_strings(const Shape& shape);

/**
 * Whether an output with `n` elements may adopt the blocks of `heap`: only when the heap is not
 * much larger than the output's own elements, so that a small result never keeps a large heap
 * alive.
 */
bool may_adopt(const StringHeap& heap, std::int64_t n);

/** Elements per block of the loops that make strings. */
inline constexpr std::int64_t kStringBlock = std::int64_t{1} << 11;

/** Elements per block of the loops that compute values from strings. */
inline constexpr std::int64_t kValueBlock = std::int64_t{1} << 13;

/** Number of blocks of `block` elements that cover `n` elements. */
inline std::int64_t block_count(std::int64_t n, std::int64_t block) {
    return n == 0 ? 0 : (n + block - 1) / block;
}

/**
 * Elements below which a loop runs on the calling thread: waking the pool costs about 10
 * microseconds, the time of some 10^4 to 10^5 elements of the string kernels.
 */
inline constexpr std::int64_t kSerialValues = std::int64_t{1} << 15;
/** The same for kernels of about a nanosecond per element or less. */
inline constexpr std::int64_t kSerialCheap = std::int64_t{1} << 17;
/** The same for kernels that make strings. */
inline constexpr std::int64_t kSerialStrings = std::int64_t{1} << 12;

/**
 * Run `f(b, begin, end)` over consecutive blocks of `block` elements, in parallel from `serial`
 * elements on. The blocks depend on `n` and `block` only.
 */
template <class F>
void for_blocks(std::int64_t n, std::int64_t block, F&& f, std::int64_t serial = kSerialValues) {
    std::int64_t blocks = block_count(n, block);
    auto run = [&](std::int64_t b) {
        std::int64_t begin = b * block;
        f(b, begin, std::min(n, begin + block));
    };
    if (n < serial) {
        for (std::int64_t b = 0; b < blocks; ++b) {
            run(b);
        }
        return;
    }
    parallel_for(blocks, run);
}

/**
 * Stable partition of elements 0 .. n into `parts` parts in two passes over blocks of `per`
 * elements: `first(i)` gives the part of element i in the first pass (and may store what it
 * computed), `again(i)` gives it once more in the second, where `place(i, position)` puts element
 * i at its position. Parts follow each other in order and keep the element order inside, so the
 * positions do not depend on the thread count. Returns the start of every part and then n.
 *
 * @pre n <= kMaxIndexed (positions are counted in 32 bits).
 */
template <class First, class Again, class Place>
std::vector<std::size_t> partition(std::int64_t n, std::int64_t per, std::size_t parts,
                                   First&& first, Again&& again, Place&& place) {
    std::int64_t blocks = block_count(n, per);
    // Per block and part: first the count, then the next position.
    std::vector<std::uint32_t> next(static_cast<std::size_t>(blocks) * parts, 0);
    for_blocks(n, per, [&](std::int64_t b, std::int64_t begin, std::int64_t end) {
        std::uint32_t* h = next.data() + static_cast<std::size_t>(b) * parts;
        for (std::int64_t i = begin; i < end; ++i) {
            ++h[first(i)];
        }
    });
    // Part-major, then block order.
    std::vector<std::size_t> starts(parts + 1, 0);
    std::size_t at = 0;
    for (std::size_t p = 0; p < parts; ++p) {
        starts[p] = at;
        for (std::int64_t b = 0; b < blocks; ++b) {
            std::uint32_t& slot = next[static_cast<std::size_t>(b) * parts + p];
            std::uint32_t count = slot;
            slot = static_cast<std::uint32_t>(at);
            at += count;
        }
    }
    starts[parts] = at;
    for_blocks(n, per, [&](std::int64_t b, std::int64_t begin, std::int64_t end) {
        std::uint32_t* h = next.data() + static_cast<std::size_t>(b) * parts;
        for (std::int64_t i = begin; i < end; ++i) {
            place(i, h[again(i)]++);
        }
    });
    return starts;
}

/**
 * A running count of the elements 0 .. n for which `flag(i)` holds, by blocks of `per` elements:
 * counts per block and their running sum, then `ready(total)` with the number of flagged
 * elements, then `visit(i, k)` for every element i with k the number of flagged elements up to
 * and including i. The counts do not depend on the thread count.
 */
template <class Flag, class Ready, class Visit>
void running_count(std::int64_t n, std::int64_t per, Flag&& flag, Ready&& ready, Visit&& visit) {
    std::int64_t blocks = block_count(n, per);
    std::vector<std::int64_t> before(static_cast<std::size_t>(blocks) + 1, 0);
    for_blocks(n, per, [&](std::int64_t b, std::int64_t begin, std::int64_t end) {
        std::int64_t d = 0;
        for (std::int64_t i = begin; i < end; ++i) {
            d += flag(i) ? 1 : 0;
        }
        before[static_cast<std::size_t>(b) + 1] = d;
    });
    for (std::size_t b = 0; b < static_cast<std::size_t>(blocks); ++b) {
        before[b + 1] += before[b];
    }
    ready(before.back());
    for_blocks(n, per, [&](std::int64_t b, std::int64_t begin, std::int64_t end) {
        std::int64_t k = before[static_cast<std::size_t>(b)];
        for (std::int64_t i = begin; i < end; ++i) {
            k += flag(i) ? 1 : 0;
            visit(i, k);
        }
    });
}

/**
 * Fill the elements of `out` (contiguous, `n` elements) by `f(appender, b, i)`, which returns
 * element i and may append bytes to block b of the appender. When `adopt` is given, the heap of
 * `out` first adopts its blocks, so `f` may return elements of `adopt` (indices unchanged).
 */
template <class F>
void fill_strings(NDArray& out, const StringHeap* adopt, F&& f) {
    std::int64_t n = out.size();
    StringHeap& heap = *out.strings();
    if (adopt != nullptr) {
        heap.adopt(*adopt);
    }
    auto* o = reinterpret_cast<StringElement*>(out.data());
    StringAppender appender(heap, block_count(n, kStringBlock));
    for_blocks(
        n, kStringBlock,
        [&](std::int64_t b, std::int64_t begin, std::int64_t end) {
            for (std::int64_t i = begin; i < end; ++i) {
                o[i] = f(appender, b, i);
            }
        },
        kSerialStrings);
    appender.publish();
}

} // namespace pyst::strings
