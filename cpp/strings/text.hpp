// SPDX-License-Identifier: MIT
/**
 * @file
 * Byte-level scanning of UTF-8 text: ASCII tests, code point counts, decoding and white space.
 *
 * String arrays hold valid UTF-8 only (it is checked where text enters an array), so these
 * functions decode without validation. Long strings are read in 8-byte words, the last word
 * overlapping the one before, and from 64 bytes on in 16-byte NEON vectors; no load reaches past
 * the last byte of a string, since a string may end at the end of its heap block.
 */

#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include <arm_neon.h>

#include "array/string_heap.hpp"

namespace pyst::strings {

inline constexpr std::uint64_t kHighBits = 0x8080808080808080ULL;

inline std::uint64_t load64(const char* p) {
    std::uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

/** The low `k` bytes of a word (k from 0 to 8). */
inline std::uint64_t low_bytes(std::uint64_t w, std::size_t k) {
    return k >= 8 ? w : w & ((std::uint64_t{1} << (8 * k)) - 1);
}

/** Bytes of a word of the form 10xxxxxx (UTF-8 continuation bytes), as a count. */
inline int continuation_count(std::uint64_t w) {
    return std::popcount(w & ~(w << 1) & kHighBits);
}

/** Byte `c` in every byte of a word. */
inline std::uint64_t broadcast_byte(std::uint8_t c) {
    return 0x0101010101010101ULL * c;
}

/** The high bit of exactly the bytes of `w` that are zero. */
inline std::uint64_t zero_bytes(std::uint64_t w) {
    constexpr std::uint64_t kLow7 = 0x7F7F7F7F7F7F7F7FULL;
    return ~(((w & kLow7) + kLow7) | w | kLow7);
}

/** The high bits of bytes 0 to k - 1 of a word (k from 0 to 8). */
inline std::uint64_t first_bytes_mask(std::size_t k) {
    return low_bytes(kHighBits, k);
}

/**
 * Call `f(position)` for every byte equal to `c` among `n` bytes at `s`, in increasing order,
 * until `f` returns false.
 */
template <class F>
void for_each_byte(const char* s, std::size_t n, std::uint8_t c, F&& f) {
    std::uint64_t pattern = broadcast_byte(c);
    auto scan = [&](std::uint64_t matches, std::size_t base) {
        while (matches != 0) {
            if (!f(base + static_cast<std::size_t>(std::countr_zero(matches)) / 8)) {
                return false;
            }
            matches &= matches - 1;
        }
        return true;
    };
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        if (!scan(zero_bytes(load64(s + i) ^ pattern), i)) {
            return;
        }
    }
    std::size_t r = n - i;
    if (r == 0) {
        return;
    }
    if (n >= 8) {
        // The last word overlaps bytes already scanned; they are its low bytes.
        std::uint64_t w = load64(s + n - 8) >> (8 * (8 - r));
        scan(zero_bytes(w ^ pattern) & first_bytes_mask(r), i);
        return;
    }
    for (; i < n; ++i) {
        if (static_cast<std::uint8_t>(s[i]) == c && !f(i)) {
            return;
        }
    }
}

/** Number of bytes equal to `c` among `n` bytes at `s`. */
inline std::size_t count_byte(const char* s, std::size_t n, std::uint8_t c) {
    std::uint64_t pattern = broadcast_byte(c);
    std::size_t count = 0, i = 0;
    for (; i + 8 <= n; i += 8) {
        count += static_cast<std::size_t>(std::popcount(zero_bytes(load64(s + i) ^ pattern)));
    }
    std::size_t r = n - i;
    if (r > 0 && n >= 8) {
        std::uint64_t w = load64(s + n - 8) >> (8 * (8 - r));
        count +=
            static_cast<std::size_t>(std::popcount(zero_bytes(w ^ pattern) & first_bytes_mask(r)));
    } else {
        for (; i < n; ++i) {
            count += static_cast<std::uint8_t>(s[i]) == c ? 1 : 0;
        }
    }
    return count;
}

/** The 12 bytes of an inline element as two words, with the bytes past its length cleared. */
inline void inline_words(const StringElement& e, std::uint64_t& lo, std::uint64_t& hi) {
    const char* p = reinterpret_cast<const char*>(&e) + 4;
    std::size_t n = e.length;
    lo = low_bytes(load64(p), n);
    std::uint32_t h;
    std::memcpy(&h, p + 8, 4);
    hi = n > 8 ? low_bytes(h, n - 8) : 0;
}

/** Whether `n` bytes at `p` are all ASCII. */
inline bool is_ascii(const char* p, std::size_t n) {
    if (n < 8) {
        std::uint8_t acc = 0;
        for (std::size_t i = 0; i < n; ++i) {
            acc |= static_cast<std::uint8_t>(p[i]);
        }
        return acc < 0x80;
    }
    std::size_t i = 0;
    std::uint64_t acc = 0;
    if (n >= 64) {
        uint8x16_t v = vdupq_n_u8(0);
        for (; i + 16 <= n; i += 16) {
            v = vorrq_u8(v, vld1q_u8(reinterpret_cast<const std::uint8_t*>(p + i)));
        }
        acc = vmaxvq_u8(v) >= 0x80 ? kHighBits : 0;
    }
    for (; i + 8 <= n; i += 8) {
        acc |= load64(p + i);
    }
    if (i < n) {
        acc |= load64(p + n - 8);
    }
    return (acc & kHighBits) == 0;
}

/** Whether the string of element `e`, whose bytes start at `s`, is all ASCII. */
inline bool element_is_ascii(const StringElement& e, const char* s) {
    if (e.length <= kInlineBytes) {
        std::uint64_t lo, hi;
        inline_words(e, lo, hi);
        return ((lo | hi) & kHighBits) == 0;
    }
    return is_ascii(s, e.length);
}

/** Number of code points in `n` bytes of UTF-8 at `p`. */
inline std::size_t count_code_points(const char* p, std::size_t n) {
    if (n < 8) {
        std::size_t c = 0;
        for (std::size_t i = 0; i < n; ++i) {
            c += (static_cast<std::uint8_t>(p[i]) & 0xC0) == 0x80 ? 1 : 0;
        }
        return n - c;
    }
    std::size_t i = 0, c = 0;
    if (n >= 16) {
        // Continuation bytes are those below -64 as signed bytes; each block adds -1 per one.
        int8x16_t floor = vdupq_n_s8(-64);
        auto block = [&](std::size_t at) {
            int8x16_t v = vld1q_s8(reinterpret_cast<const std::int8_t*>(p + at));
            return vreinterpretq_s8_u8(vcltq_s8(v, floor));
        };
        int8x16_t sum = vdupq_n_s8(0);
        for (; i + 16 <= n; i += 16) {
            sum = vaddq_s8(sum, block(i));
            if ((i & 0x7F0) == 0x7F0) {
                // Lanes hold at most 127 counts before they are folded.
                c += static_cast<std::size_t>(-vaddlvq_s8(sum));
                sum = vdupq_n_s8(0);
            }
        }
        if (i < n) {
            // The last 16 bytes, without the lanes counted already.
            static constexpr std::int8_t kLanes[16] = {0, 1, 2,  3,  4,  5,  6,  7,
                                                       8, 9, 10, 11, 12, 13, 14, 15};
            auto skip = static_cast<std::int8_t>(16 - (n - i));
            int8x16_t keep = vreinterpretq_s8_u8(vcgeq_s8(vld1q_s8(kLanes), vdupq_n_s8(skip)));
            sum = vaddq_s8(sum, vandq_s8(block(n - 16), keep));
        }
        return n - (c + static_cast<std::size_t>(-vaddlvq_s8(sum)));
    }
    for (; i + 8 <= n; i += 8) {
        c += static_cast<std::size_t>(continuation_count(load64(p + i)));
    }
    if (i < n) {
        // The last word overlaps bytes already counted; they are its low bytes.
        c += static_cast<std::size_t>(continuation_count(load64(p + n - 8) >> (8 * (8 - (n - i)))));
    }
    return n - c;
}

/** Number of code points of the string of element `e`, whose bytes start at `s`. */
inline std::size_t element_code_points(const StringElement& e, const char* s) {
    if (e.length <= kInlineBytes) {
        std::uint64_t lo, hi;
        inline_words(e, lo, hi);
        return e.length - static_cast<std::size_t>(continuation_count(lo) + continuation_count(hi));
    }
    return count_code_points(s, e.length);
}

/** Length in bytes of the UTF-8 sequence that starts with `lead`. */
inline int sequence_length(std::uint8_t lead) {
    return lead < 0x80 ? 1 : lead < 0xE0 ? 2 : lead < 0xF0 ? 3 : 4;
}

/** Decode the code point at `p` (valid UTF-8) and advance `p` past it. */
inline std::int32_t decode(const char*& p) {
    std::uint32_t b0 = static_cast<std::uint8_t>(p[0]);
    if (b0 < 0x80) {
        ++p;
        return static_cast<std::int32_t>(b0);
    }
    std::uint32_t b1 = static_cast<std::uint8_t>(p[1]) & 0x3Fu;
    if (b0 < 0xE0) {
        p += 2;
        return static_cast<std::int32_t>(((b0 & 0x1Fu) << 6) | b1);
    }
    std::uint32_t b2 = static_cast<std::uint8_t>(p[2]) & 0x3Fu;
    if (b0 < 0xF0) {
        p += 3;
        return static_cast<std::int32_t>(((b0 & 0x0Fu) << 12) | (b1 << 6) | b2);
    }
    std::uint32_t b3 = static_cast<std::uint8_t>(p[3]) & 0x3Fu;
    p += 4;
    return static_cast<std::int32_t>(((b0 & 0x07u) << 18) | (b1 << 12) | (b2 << 6) | b3);
}

/** Start of the code point that ends at `end` (exclusive), at or after `begin`. */
inline const char* previous_start(const char* begin, const char* end) {
    const char* p = end - 1;
    while (p > begin && (static_cast<std::uint8_t>(*p) & 0xC0) == 0x80) {
        --p;
    }
    return p;
}

/** Write code point `c` as UTF-8 at `out`; returns the number of bytes. */
inline int encode(std::int32_t c, char* out) {
    auto u = static_cast<std::uint32_t>(c);
    if (u < 0x80) {
        out[0] = static_cast<char>(u);
        return 1;
    }
    if (u < 0x800) {
        out[0] = static_cast<char>(0xC0 | (u >> 6));
        out[1] = static_cast<char>(0x80 | (u & 0x3F));
        return 2;
    }
    if (u < 0x10000) {
        out[0] = static_cast<char>(0xE0 | (u >> 12));
        out[1] = static_cast<char>(0x80 | ((u >> 6) & 0x3F));
        out[2] = static_cast<char>(0x80 | (u & 0x3F));
        return 3;
    }
    out[0] = static_cast<char>(0xF0 | (u >> 18));
    out[1] = static_cast<char>(0x80 | ((u >> 12) & 0x3F));
    out[2] = static_cast<char>(0x80 | ((u >> 6) & 0x3F));
    out[3] = static_cast<char>(0x80 | (u & 0x3F));
    return 4;
}

/**
 * Bit c set for the ASCII code points that is_space accepts: tab, line feed, vertical tab, form
 * feed, carriage return, the information separators 0x1C to 0x1F, and space.
 */
inline constexpr std::uint64_t kAsciiSpace =
    (std::uint64_t{0x1F} << 9) | (std::uint64_t{0xF} << 0x1C) | (std::uint64_t{1} << 0x20);

/** Whether ASCII byte `c` is white space. */
inline bool ascii_space(std::uint8_t c) {
    return c < 64 && ((kAsciiSpace >> c) & 1) != 0;
}

/** Whether code point `c` is white space (categories Zs, Zl, Zp and the controls above). */
bool is_space(std::int32_t c);

} // namespace pyst::strings
