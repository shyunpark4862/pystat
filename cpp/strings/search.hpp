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
            for (; i + m_ + 15 <= n; i += 16) {
                uint8x16_t a = vld1q_u8(reinterpret_cast<const std::uint8_t*>(s + i));
                uint8x16_t b = vld1q_u8(reinterpret_cast<const std::uint8_t*>(s + i + m_ - 1));
                uint8x16_t eq = vandq_u8(vceqq_u8(a, f), vceqq_u8(b, l));
                // Four bits per position.
                std::uint64_t bits =
                    vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(eq), 4)), 0);
                while (bits != 0) {
                    std::size_t k = static_cast<std::size_t>(std::countr_zero(bits)) / 4;
                    if (std::memcmp(s + i + k + 1, p_ + 1, inner) == 0) {
                        return i + k;
                    }
                    bits &= ~(std::uint64_t{0xF} << (4 * k));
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
