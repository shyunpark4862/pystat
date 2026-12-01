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
 * are stored as elements only, without copying their bytes. The running counts here, with
 * parallel_blocks and parallel_stable_partition of base/thread_pool.hpp, are the parallel building
 * blocks of every kernel of the module.
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string_view>
#include <vector>

#include <arm_neon.h>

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

    /**
     * The column's view of its heap as a value, for loops that keep it in registers: element
     * stores may alias the column's members, a local copy of this cannot.
     */
    struct HeapBytes {
        const char* const* starts;
        std::size_t count;
        const StringHeap* heap;

        /**
         * The bytes of `e` for a heap string, `fallback` for an inline one, chosen by a select
         * rather than a branch on the length (which mispredicts on mixed lengths).
         */
        const char* or_inline(const StringElement& e, const char* fallback) const {
            bool short_string = e.length <= kInlineBytes;
            std::uint32_t b = short_string ? 0 : e.buffer;
            if (b >= count) [[unlikely]] {
                return short_string ? fallback : heap->view(e).data();
            }
            const char* p = starts[b] + (short_string ? 0 : e.offset);
            return __builtin_unpredictable(short_string) ? fallback : p;
        }
    };

    HeapBytes heap_bytes() const { return {blocks_.data(), blocks_.size(), heap_}; }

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

/**
 * An inline element for the `length` <= kInlineBytes bytes at lane `at` of the 16 bytes
 * `window`, by one table lookup: its length lanes and the lanes past the text are zero, as in an
 * element built byte by byte.
 */
inline StringElement inline_from_window(uint8x16_t window, std::size_t at, std::size_t length) {
    static constexpr std::uint8_t kLanes[16] = {0, 1, 2,  3,  4,  5,  6,  7,
                                                8, 9, 10, 11, 12, 13, 14, 15};
    uint8x16_t lane = vld1q_u8(kLanes);
    // Lane j of the text (4 <= j < 4 + length) takes lane at + j - 4; other lanes take index
    // 0xFF, which the lookup turns into zero.
    uint8x16_t text = vandq_u8(vcgeq_u8(lane, vdupq_n_u8(4)),
                               vcltq_u8(lane, vdupq_n_u8(static_cast<std::uint8_t>(4 + length))));
    uint8x16_t from = vaddq_u8(lane, vdupq_n_u8(static_cast<std::uint8_t>(at - 4)));
    StringElement e;
    vst1q_u8(reinterpret_cast<std::uint8_t*>(&e), vqtbl1q_u8(window, vornq_u8(from, text)));
    e.length = static_cast<std::uint32_t>(length);
    return e;
}

/** An element for `length` bytes at `p`, which lie inside the string of element `source`. */
inline StringElement substring_element(const StringElement& source, const char* source_bytes,
                                       const char* p, std::size_t length) {
    if (length <= kInlineBytes) {
        // Without a branch on the lengths: from the element itself, or from 16 bytes of a heap
        // string (more than 12 bytes) that hold the substring, read as two words inside it.
        auto at = static_cast<std::size_t>(p - source_bytes);
        if (source.length <= kInlineBytes) {
            return inline_from_window(vld1q_u8(reinterpret_cast<const std::uint8_t*>(&source)),
                                      4 + at, length);
        }
        std::size_t n = source.length;
        // Bytes [start, start + 16) of the string, those past its end zero.
        std::size_t start = n >= 16 ? std::min<std::size_t>(at, n - 16) : 0;
        std::size_t high = std::min(start + 8, n - 8);
        std::uint64_t w0, w1;
        std::memcpy(&w0, source_bytes + start, 8);
        std::memcpy(&w1, source_bytes + high, 8);
        w1 >>= 8 * (start + 8 - high);
        return inline_from_window(vcombine_u8(vcreate_u8(w0), vcreate_u8(w1)), at - start, length);
    }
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
 * Elements below which a loop of kernels of about a nanosecond per element or less runs on the
 * calling thread (kSerialElements for the others).
 */
inline constexpr std::int64_t kSerialCheap = std::int64_t{1} << 17;
/** The same for kernels that make strings. */
inline constexpr std::int64_t kSerialStrings = std::int64_t{1} << 12;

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
    parallel_blocks(n, per, [&](std::int64_t b, std::int64_t begin, std::int64_t end) {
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
    parallel_blocks(n, per, [&](std::int64_t b, std::int64_t begin, std::int64_t end) {
        std::int64_t k = before[static_cast<std::size_t>(b)];
        for (std::int64_t i = begin; i < end; ++i) {
            k += flag(i) ? 1 : 0;
            visit(i, k);
        }
    });
}

/**
 * Fill the elements of `out` (contiguous) block by block: `f(appender, b, begin, end, o)` writes
 * o[begin, end), the elements of block b, and may append bytes to block b of the appender. When
 * `adopt` is given, the heap of `out` first adopts its blocks, so `f` may write elements of
 * `adopt` (indices unchanged). For loops that keep their state in registers across a block.
 */
template <class F>
void fill_string_blocks(NDArray& out, const StringHeap* adopt, F&& f) {
    std::int64_t n = out.size();
    StringHeap& heap = *out.strings();
    if (adopt != nullptr) {
        heap.adopt(*adopt);
    }
    auto* o = reinterpret_cast<StringElement*>(out.data());
    StringAppender appender(heap, block_count(n, kStringBlock));
    parallel_blocks(
        n, kStringBlock,
        [&](std::int64_t b, std::int64_t begin, std::int64_t end) {
            f(appender, b, begin, end, o);
        },
        kSerialStrings);
    appender.publish();
}

/**
 * Fill the elements of `out` (contiguous, `n` elements) by `f(appender, b, i)`, which returns
 * element i and may append bytes to block b of the appender. When `adopt` is given, the heap of
 * `out` first adopts its blocks, so `f` may return elements of `adopt` (indices unchanged).
 */
template <class F>
void fill_strings(NDArray& out, const StringHeap* adopt, F&& f) {
    fill_string_blocks(out, adopt,
                       [&](StringAppender& appender, std::int64_t b, std::int64_t begin,
                           std::int64_t end, StringElement* o) {
                           for (std::int64_t i = begin; i < end; ++i) {
                               o[i] = f(appender, b, i);
                           }
                       });
}

} // namespace pyst::strings
