// SPDX-License-Identifier: MIT
/**
 * @file
 * Equality, internal hashing and sort keys of string elements.
 *
 * These rely on the canonical form of elements: a string of at most kInlineBytes bytes is always
 * inline with zero bytes after it, and a longer one always on the heap. Equal strings therefore
 * have equal inline elements, and an inline element never equals a heap element.
 */

#pragma once

#include <bit>
#include <cstdint>
#include <cstring>

#include "array/string_heap.hpp"
#include "strings/text.hpp"

namespace pyst::strings {

/** Multiply and fold the 128-bit product: the mixing step of wyhash (Wang Yi, 2019). */
inline std::uint64_t mix(std::uint64_t a, std::uint64_t b) {
    unsigned __int128 r = static_cast<unsigned __int128>(a) * b;
    return static_cast<std::uint64_t>(r) ^ static_cast<std::uint64_t>(r >> 64);
}

inline constexpr std::uint64_t kSeed0 = 0xa0761d6478bd642fULL;
inline constexpr std::uint64_t kSeed1 = 0xe7037ed1a0b428dbULL;
inline constexpr std::uint64_t kSeed2 = 0x8ebc6af09c88c6e3ULL;

/** The first 8 bytes of an element: its length and the first four bytes of the string. */
inline std::uint64_t head_of(const StringElement& e) {
    std::uint64_t h;
    std::memcpy(&h, &e, 8);
    return h;
}

/** The last 8 bytes of an element (inline bytes 4 to 11, or the block and offset). */
inline std::uint64_t tail_of(const StringElement& e) {
    std::uint64_t t;
    std::memcpy(&t, reinterpret_cast<const char*>(&e) + 8, 8);
    return t;
}

/** A hash of a heap string of `n` > kInlineBytes bytes at `p`, for internal tables only. */
inline std::uint64_t hash_bytes(const char* p, std::size_t n) {
    std::uint64_t h = kSeed2 ^ n;
    if (n <= 16) {
        // The two words cover every byte; with the length they determine the string.
        return mix(load64(p) ^ kSeed0 ^ h, load64(p + n - 8) ^ kSeed1);
    }
    std::size_t i = 0;
    for (; i + 16 < n; i += 16) {
        h = mix(load64(p + i) ^ kSeed0 ^ h, load64(p + i + 8) ^ kSeed1);
    }
    return mix(load64(p + n - 16) ^ kSeed0 ^ h, load64(p + n - 8) ^ kSeed1 ^ n);
}

/** A hash of the string of element `e`, for internal tables only. */
inline std::uint64_t hash_element(const StringElement& e, const StringHeap* heap) {
    if (e.length <= kInlineBytes) {
        return mix(head_of(e) ^ kSeed0, tail_of(e) ^ kSeed1);
    }
    return hash_bytes(heap->view(e).data(), e.length);
}

/** Whether two elements hold the same string. */
inline bool same_string(const StringElement& a, const StringHeap* ha, const StringElement& b,
                        const StringHeap* hb) {
    if (head_of(a) != head_of(b)) {
        return false;
    }
    if (a.length <= kInlineBytes) {
        return tail_of(a) == tail_of(b);
    }
    // Long strings: the first four bytes are equal already.
    return std::memcmp(ha->view(a).data() + 4, hb->view(b).data() + 4, a.length - 4) == 0;
}

/**
 * Bytes [8 d, 8 d + 8) of the string of `e` as a big-endian word, zero after the end, so that
 * unsigned comparison of words is byte order. Needs a string longer than 8 d bytes.
 */
inline std::uint64_t sort_key(const StringElement& e, const StringHeap* heap, std::size_t d) {
    std::size_t n = e.length;
    std::size_t at = 8 * d;
    std::uint64_t w;
    if (n <= kInlineBytes) {
        const char* p = reinterpret_cast<const char*>(&e) + 4;
        if (d == 0) {
            w = low_bytes(load64(p), n);
        } else {
            std::uint32_t t;
            std::memcpy(&t, p + 8, 4);
            w = low_bytes(t, n - 8);
        }
    } else {
        const char* p = heap->view(e).data();
        std::size_t left = n - at;
        // A heap string has at least 13 bytes, so the word ending at its last byte is inside it.
        w = left >= 8 ? load64(p + at) : load64(p + n - 8) >> (8 * (8 - left));
    }
    return std::byteswap(w);
}

} // namespace pyst::strings
