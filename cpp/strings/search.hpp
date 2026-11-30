// SPDX-License-Identifier: MIT
/**
 * @file
 * Search for a literal pattern in UTF-8 text.
 *
 * Candidates are the positions where both the first and the last byte of the pattern match
 * (W. Mula, "SIMD-friendly algorithms for substring searching", 2016): 16 positions at a time
 * with NEON, 8 at a time in 64-bit words when the text is shorter, then one at a time. Each
 * candidate is confirmed by comparing the bytes between. Loads never pass the end of the text.
 * Matching bytes of valid UTF-8 always start at a code point boundary, so byte search is code
 * point search.
 */

#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

#include <arm_neon.h>

#include "strings/text.hpp"

namespace pyst::strings {

inline constexpr std::size_t kNotFound = static_cast<std::size_t>(-1);

/** A literal pattern prepared for repeated searches. */
class Finder {
public:
    explicit Finder(std::string_view pattern)
        : p_(pattern.data()), m_(pattern.size()),
          first_(m_ > 0 ? static_cast<std::uint8_t>(p_[0]) : 0),
          last_(m_ > 0 ? static_cast<std::uint8_t>(p_[m_ - 1]) : 0) {}

    std::size_t size() const { return m_; }
    std::uint8_t first() const { return first_; }

    /** First position at or after `from` where the pattern starts in `n` bytes at `s`. */
    std::size_t find(const char* s, std::size_t n, std::size_t from = 0) const {
        if (from > n || n - from < m_) {
            return kNotFound;
        }
        if (m_ == 0) {
            return from;
        }
        if (m_ == 1) {
            const void* hit = std::memchr(s + from, first_, n - from);
            return hit == nullptr ? kNotFound
                                  : static_cast<std::size_t>(static_cast<const char*>(hit) - s);
        }
        std::size_t i = from;
        std::size_t inner = m_ - 2;
        if (n >= m_ + 15) {
            uint8x16_t f = vdupq_n_u8(first_), l = vdupq_n_u8(last_);
            auto block16 = [&](std::size_t at) {
                uint8x16_t a = vld1q_u8(reinterpret_cast<const std::uint8_t*>(s + at));
                uint8x16_t b = vld1q_u8(reinterpret_cast<const std::uint8_t*>(s + at + m_ - 1));
                uint8x16_t eq = vandq_u8(vceqq_u8(a, f), vceqq_u8(b, l));
                // Four bits per position.
                std::uint64_t bits =
                    vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(eq), 4)), 0);
                while (bits != 0) {
                    std::size_t k = static_cast<std::size_t>(std::countr_zero(bits)) / 4;
                    if (std::memcmp(s + at + k + 1, p_ + 1, inner) == 0) {
                        return at + k;
                    }
                    bits &= ~(std::uint64_t{0xF} << (4 * k));
                }
                return kNotFound;
            };
            // The first 64 positions in blocks of 16, where a frequent pattern is found; then 64
            // positions at a time up to the first block with a candidate, one test of four
            // vectors per block. The blocks of 16 below take over from there.
            for (std::size_t q = 0; q < 4 && i + m_ + 15 <= n; ++q, i += 16) {
                if (std::size_t hit = block16(i); hit != kNotFound) {
                    return hit;
                }
            }
            for (; i + m_ + 63 <= n; i += 64) {
                uint8x16_t any = vdupq_n_u8(0);
                for (std::size_t q = 0; q < 64; q += 16) {
                    uint8x16_t a = vld1q_u8(reinterpret_cast<const std::uint8_t*>(s + i + q));
                    uint8x16_t b =
                        vld1q_u8(reinterpret_cast<const std::uint8_t*>(s + i + q + m_ - 1));
                    any = vorrq_u8(any, vandq_u8(vceqq_u8(a, f), vceqq_u8(b, l)));
                }
                if (vmaxvq_u32(vreinterpretq_u32_u8(any)) != 0) {
                    break;
                }
            }
            for (; i + m_ + 15 <= n; i += 16) {
                if (std::size_t hit = block16(i); hit != kNotFound) {
                    return hit;
                }
            }
        }
        if (i + m_ + 7 <= n) {
            std::uint64_t f = 0x0101010101010101ULL * first_;
            std::uint64_t l = 0x0101010101010101ULL * last_;
            for (; i + m_ + 7 <= n; i += 8) {
                std::uint64_t z = (load64(s + i) ^ f) | (load64(s + i + m_ - 1) ^ l);
                // High bit of every zero byte (and possibly of some bytes above one), so each
                // candidate is confirmed below.
                std::uint64_t t = (z - 0x0101010101010101ULL) & ~z & kHighBits;
                while (t != 0) {
                    std::size_t k = static_cast<std::size_t>(std::countr_zero(t)) / 8;
                    if (static_cast<std::uint8_t>(s[i + k]) == first_ &&
                        static_cast<std::uint8_t>(s[i + k + m_ - 1]) == last_ &&
                        std::memcmp(s + i + k + 1, p_ + 1, inner) == 0) {
                        return i + k;
                    }
                    t &= t - 1;
                }
            }
        }
        for (; i + m_ <= n; ++i) {
            if (static_cast<std::uint8_t>(s[i]) == first_ &&
                static_cast<std::uint8_t>(s[i + m_ - 1]) == last_ &&
                std::memcmp(s + i + 1, p_ + 1, inner) == 0) {
                return i;
            }
        }
        return kNotFound;
    }

    /**
     * find() for the `n` <= 12 bytes of an inline element at `s`, which has 12 readable bytes:
     * all 12 are tested in two words at once, candidates past the end are masked off.
     */
    std::size_t find_inline(const char* s, std::size_t n, std::size_t from = 0) const {
        if (m_ < 2 || from > n || n - from < m_) {
            return find(s, n, from);
        }
        std::uint64_t lo = load64(s);
        std::uint32_t hi32;
        std::memcpy(&hi32, s + 8, 4);
        unsigned __int128 d = lo | (static_cast<unsigned __int128>(hi32) << 64);
        unsigned __int128 shifted = d >> (8 * (m_ - 1));
        std::uint64_t f = broadcast_byte(first_), l = broadcast_byte(last_);
        std::uint64_t z0 = (lo ^ f) | (static_cast<std::uint64_t>(shifted) ^ l);
        std::uint64_t z1 = (static_cast<std::uint64_t>(d >> 64) ^ f) |
                           (static_cast<std::uint64_t>(shifted >> 64) ^ l);
        // Candidates start in [from, n - m].
        std::size_t last = n - m_;
        std::uint64_t c0 = zero_bytes(z0) & first_bytes_mask(std::min<std::size_t>(last + 1, 8)) &
                           ~first_bytes_mask(std::min<std::size_t>(from, 8));
        std::uint64_t c1 = last >= 8 ? zero_bytes(z1) & first_bytes_mask(last - 7) &
                                           ~first_bytes_mask(from > 8 ? from - 8 : 0)
                                     : 0;
        std::size_t inner = m_ - 2;
        for (std::size_t base = 0; base < 16; base += 8) {
            std::uint64_t c = base == 0 ? c0 : c1;
            while (c != 0) {
                std::size_t i = base + static_cast<std::size_t>(std::countr_zero(c)) / 8;
                if (std::memcmp(s + i + 1, p_ + 1, inner) == 0) {
                    return i;
                }
                c &= c - 1;
            }
        }
        return kNotFound;
    }

    /** Last position where the pattern starts in `n` bytes at `s`. */
    std::size_t rfind(const char* s, std::size_t n) const {
        std::size_t at = std::string_view(s, n).rfind(std::string_view(p_, m_));
        return at == std::string_view::npos ? kNotFound : at;
    }

private:
    const char* p_;
    std::size_t m_;
    std::uint8_t first_, last_;
};

} // namespace pyst::strings
