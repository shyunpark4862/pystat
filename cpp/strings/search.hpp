// SPDX-License-Identifier: MIT
/**
 * @file
 * Search for a literal pattern in UTF-8 text.
 *
 * Candidates are the positions where both the first and the last byte of the pattern match
 * (W. Mula, "SIMD-friendly algorithms for substring searching", 2016): 16 positions at a time
 * with NEON, 8 at a time in 64-bit words when the text is shorter, then one at a time. A pattern
 * with a rare byte (by a rough rank of byte frequencies in text) is first looked for by that byte
 * alone, 128 positions at a time, so that long texts cost one test per byte. Each candidate is
 * confirmed by comparing the bytes between. Loads never pass the end of the text.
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
          last_(m_ > 0 ? static_cast<std::uint8_t>(p_[m_ - 1]) : 0) {
        for (std::size_t j = 1; j < m_; ++j) {
            if (rarity(static_cast<std::uint8_t>(p_[j])) >
                rarity(static_cast<std::uint8_t>(p_[rare_]))) {
                rare_ = j;
            }
        }
        rare_alone_ = m_ >= 2 && rarity(static_cast<std::uint8_t>(p_[rare_])) == kRare;
    }

    std::size_t size() const { return m_; }
    std::uint8_t first() const { return first_; }

    /** First position at or after `from` where the pattern starts in `n` bytes at `s`; `early`
     * tests the first 64 positions in blocks of 16 (a caller that has done so passes false). */
    std::size_t find(const char* s, std::size_t n, std::size_t from = 0, bool early = true) const {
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
        if (rare_alone_ && n - from >= m_ + 127) {
            return find_rare(s, n, from);
        }
        std::size_t i = from;
        std::size_t inner = m_ - 2;
        if (n >= m_ + 15) {
            uint8x16_t f = vdupq_n_u8(first_), l = vdupq_n_u8(last_);
            auto block16 = [&](std::size_t at, std::size_t skip = 0) {
                return pair16(s, at, skip, f, l);
            };
            // The first 64 positions in blocks of 16, where a frequent pattern is found; then 64
            // positions at a time up to the first block with a candidate, one test of four
            // vectors per block. The blocks of 16 below take over from there.
            for (std::size_t q = 0; early && q < 4 && i + m_ + 15 <= n; ++q, i += 16) {
                if (std::size_t hit = block16(i); hit != kNotFound) {
                    return hit;
                }
            }
            // Whether a candidate starts in the 128 positions from `at`, from position `from` on.
            auto any128 = [&](std::size_t at, std::size_t from) {
                static constexpr std::int8_t kLanes[16] = {0, 1, 2,  3,  4,  5,  6,  7,
                                                           8, 9, 10, 11, 12, 13, 14, 15};
                int8x16_t lanes = vld1q_s8(kLanes);
                uint8x16_t any = vdupq_n_u8(0);
                for (std::size_t q = 0; q < 128; q += 16) {
                    uint8x16_t a = vld1q_u8(reinterpret_cast<const std::uint8_t*>(s + at + q));
                    uint8x16_t b =
                        vld1q_u8(reinterpret_cast<const std::uint8_t*>(s + at + q + m_ - 1));
                    uint8x16_t c = vandq_u8(vceqq_u8(a, f), vceqq_u8(b, l));
                    if (from > at) {
                        auto skip = static_cast<std::int8_t>(
                            std::min<std::size_t>(from - at > q ? from - at - q : 0, 16));
                        c = vandq_u8(c, vcgeq_s8(lanes, vdupq_n_s8(skip)));
                    }
                    any = vorrq_u8(any, c);
                }
                return vmaxvq_u32(vreinterpretq_u32_u8(any)) != 0;
            };
            bool seen = false;
            for (; i + m_ + 127 <= n; i += 128) {
                if (any128(i, i)) {
                    seen = true;
                    break;
                }
            }
            // The rest at once from the last 128 positions, when the text has them: the blocks
            // of 16 below run only after a candidate.
            if (!seen && n >= m_ + 127 && i + m_ <= n && !any128(n - m_ - 127, i)) {
                return kNotFound;
            }
            for (; i + m_ + 15 <= n; i += 16) {
                if (std::size_t hit = block16(i); hit != kNotFound) {
                    return hit;
                }
            }
            // The last positions: one block of the last 16, without those already tested.
            if (i + m_ <= n) {
                std::size_t j = n - m_ - 15;
                return block16(j, i - j);
            }
            return kNotFound;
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
                        middle_equal(s + i + k + 1, inner)) {
                        return i + k;
                    }
                    t &= t - 1;
                }
            }
        }
        for (; i + m_ <= n; ++i) {
            if (static_cast<std::uint8_t>(s[i]) == first_ &&
                static_cast<std::uint8_t>(s[i + m_ - 1]) == last_ &&
                middle_equal(s + i + 1, inner)) {
                return i;
            }
        }
        return kNotFound;
    }

    /**
     * The code point index of find(s, n), or kNotFound: in the first 64 positions of a text of
     * at least m + 15 bytes the code points before a match are counted from the blocks the
     * search reads, later ones by counting the bytes before the match.
     */
    std::size_t find_code_point(const char* s, std::size_t n) const {
        if (m_ < 2 || n < m_ + 15) {
            std::size_t at = find(s, n);
            return at == kNotFound ? kNotFound : count_code_points(s, at);
        }
        if (n >= m_ + 63) {
            if (rare_alone_ && !rare_in(s, 4)) {
                // No match starts in the first 64 positions.
                std::size_t at = find(s, n, 64, false);
                return at == kNotFound ? kNotFound : count_code_points(s, at);
            }
            // The first 64 positions at once, as bit masks of the candidates and of the
            // continuation bytes before them; then the search goes on from 64.
            std::uint64_t candidates = 0;
            std::uint64_t cont = 0;
            masks64(s, candidates, cont);
            while (candidates != 0) {
                auto k = static_cast<std::size_t>(std::countr_zero(candidates));
                if (middle_equal(s + k + 1, m_ - 2)) {
                    std::uint64_t below = cont & ((std::uint64_t{1} << k) - 1);
                    return k - static_cast<std::size_t>(std::popcount(below));
                }
                candidates &= candidates - 1;
            }
            std::size_t at = find(s, n, 64, false);
            if (at == kNotFound) {
                return kNotFound;
            }
            return 64 - static_cast<std::size_t>(std::popcount(cont)) +
                   count_code_points(s + 64, at - 64);
        }
        uint8x16_t f = vdupq_n_u8(first_), l = vdupq_n_u8(last_);
        int8x16_t floor = vdupq_n_s8(-64);
        // Minus the continuation bytes before i, per lane.
        int8x16_t cont = vdupq_n_s8(0);
        std::size_t inner = m_ - 2;
        // The block of 16 positions from `at`, without the first `skip`: the code point index of
        // a match, or kNotFound.
        auto block = [&](std::size_t at, std::size_t skip) {
            uint8x16_t a = vld1q_u8(reinterpret_cast<const std::uint8_t*>(s + at));
            uint8x16_t b = vld1q_u8(reinterpret_cast<const std::uint8_t*>(s + at + m_ - 1));
            uint8x16_t eq = vandq_u8(vceqq_u8(a, f), vceqq_u8(b, l));
            std::uint64_t keep = ~std::uint64_t{0} << (4 * skip);
            std::uint64_t bits =
                vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(eq), 4)), 0) &
                keep;
            while (bits != 0) {
                int nib = std::countr_zero(bits);
                std::size_t k = static_cast<std::size_t>(nib) / 4;
                if (middle_equal(s + at + k + 1, inner)) {
                    uint8x16_t c = vcltq_s8(vreinterpretq_s8_u8(a), floor);
                    std::uint64_t below =
                        vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(c), 4)),
                                      0) &
                        keep & ((std::uint64_t{1} << (nib & ~3)) - 1);
                    std::size_t before = static_cast<std::size_t>(-vaddlvq_s8(cont)) +
                                         static_cast<std::size_t>(std::popcount(below)) / 4;
                    return at + k - before;
                }
                bits &= ~(std::uint64_t{0xF} << (4 * k));
            }
            cont = vaddq_s8(cont, vcltq_s8(vreinterpretq_s8_u8(a), floor));
            return kNotFound;
        };
        std::size_t i = 0;
        for (std::size_t q = 0; q < 4 && i + m_ + 15 <= n; ++q, i += 16) {
            if (std::size_t k = block(i, 0); k != kNotFound) {
                return k;
            }
        }
        if (i + m_ + 15 > n) {
            // The last positions: one block of the last 16, without those already tested.
            if (i + m_ > n) {
                return kNotFound;
            }
            std::size_t j = n - m_ - 15;
            return block(j, i - j);
        }
        std::size_t at = find(s, n, i, false);
        if (at == kNotFound) {
            return kNotFound;
        }
        return i - static_cast<std::size_t>(-vaddlvq_s8(cont)) + count_code_points(s + i, at - i);
    }

    /**
     * find() in a text of `n` <= 16 bytes at `s`, given as the vector `v` of its bytes (lanes
     * from n on are ignored): every position at once, without a loop over the bytes. With
     * `code_points` the result is the code point index of the match.
     */
    std::size_t find16(uint8x16_t v, const char* s, std::size_t n, bool code_points) const {
        if (m_ < 2 || n < m_) {
            std::size_t at = find(s, n);
            return at == kNotFound || !code_points ? at : count_code_points(s, at);
        }
        static constexpr std::uint8_t kLanes[16] = {0, 1, 2,  3,  4,  5,  6,  7,
                                                    8, 9, 10, 11, 12, 13, 14, 15};
        uint8x16_t lanes = vld1q_u8(kLanes);
        // Byte j + m - 1 in lane j (zero past the vector).
        uint8x16_t ahead =
            vqtbl1q_u8(v, vaddq_u8(lanes, vdupq_n_u8(static_cast<std::uint8_t>(m_ - 1))));
        uint8x16_t eq =
            vandq_u8(vceqq_u8(v, vdupq_n_u8(first_)), vceqq_u8(ahead, vdupq_n_u8(last_)));
        eq = vandq_u8(eq, vcleq_u8(lanes, vdupq_n_u8(static_cast<std::uint8_t>(n - m_))));
        std::uint64_t bits =
            vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(eq), 4)), 0);
        std::size_t inner = m_ - 2;
        while (bits != 0) {
            int nib = std::countr_zero(bits);
            std::size_t k = static_cast<std::size_t>(nib) / 4;
            if (middle_equal(s + k + 1, inner)) {
                if (!code_points) {
                    return k;
                }
                uint8x16_t c = vcltq_s8(vreinterpretq_s8_u8(v), vdupq_n_s8(-64));
                std::uint64_t below =
                    vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(c), 4)), 0) &
                    ((std::uint64_t{1} << (nib & ~3)) - 1);
                return k - static_cast<std::size_t>(std::popcount(below)) / 4;
            }
            bits &= ~(std::uint64_t{0xF} << (4 * k));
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
                if (middle_equal(s + i + 1, inner)) {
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
    /**
     * The first match among the 16 positions from `at` in the text at `s` (which has m + 15
     * readable bytes from `at`), without the first `skip`: the candidates where the first and
     * last bytes of the pattern (`f` and `l`, broadcast) match, confirmed in between.
     */
    std::size_t pair16(const char* s, std::size_t at, std::size_t skip, uint8x16_t f,
                       uint8x16_t l) const {
        uint8x16_t a = vld1q_u8(reinterpret_cast<const std::uint8_t*>(s + at));
        uint8x16_t b = vld1q_u8(reinterpret_cast<const std::uint8_t*>(s + at + m_ - 1));
        uint8x16_t eq = vandq_u8(vceqq_u8(a, f), vceqq_u8(b, l));
        // Four bits per position, without the first `skip`.
        std::uint64_t bits =
            vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(eq), 4)), 0) &
            (~std::uint64_t{0} << (4 * skip));
        while (bits != 0) {
            std::size_t k = static_cast<std::size_t>(std::countr_zero(bits)) / 4;
            if (middle_equal(s + at + k + 1, m_ - 2)) {
                return at + k;
            }
            bits &= ~(std::uint64_t{0xF} << (4 * k));
        }
        return kNotFound;
    }

    /** Whether the rare byte of the pattern is at its offset from one of the 16 * `blocks`
     * positions at `s` (`blocks` even), which has m + 16 * blocks - 1 readable bytes. */
    bool rare_in(const char* s, std::size_t blocks) const {
        uint8x16_t r = vdupq_n_u8(static_cast<std::uint8_t>(p_[rare_]));
        const auto* t = reinterpret_cast<const std::uint8_t*>(s + rare_);
        // Pairs of ORs rather than a chain, which would wait on each step.
        uint8x16_t any0 = vdupq_n_u8(0), any1 = vdupq_n_u8(0);
        for (std::size_t q = 0; q < blocks; q += 2) {
            any0 = vorrq_u8(any0, vceqq_u8(vld1q_u8(t + 16 * q), r));
            any1 = vorrq_u8(any1, vceqq_u8(vld1q_u8(t + 16 * q + 16), r));
        }
        return vmaxvq_u32(vreinterpretq_u32_u8(vorrq_u8(any0, any1))) != 0;
    }

    /**
     * find() from `from` in a text with m + 127 bytes or more after it, for a pattern with a
     * rare byte: 128 positions at a time are tested for that byte alone, one test per byte
     * instead of two, and only those with a hit in blocks of 16 by pair16().
     */
    std::size_t find_rare(const char* s, std::size_t n, std::size_t from) const {
        uint8x16_t f = vdupq_n_u8(first_), l = vdupq_n_u8(last_);
        std::size_t i = from;
        for (; i + m_ + 127 <= n; i += 128) {
            if (rare_in(s + i, 8)) {
                for (std::size_t q = 0; q < 128; q += 16) {
                    if (std::size_t hit = pair16(s, i + q, 0, f, l); hit != kNotFound) {
                        return hit;
                    }
                }
            }
        }
        // The last positions: the window of the last 128, without those already tested.
        std::size_t j = n - m_ - 127;
        if (i + m_ > n || !rare_in(s + j, 8)) {
            return kNotFound;
        }
        for (std::size_t q = 0; q < 128; q += 16) {
            std::size_t at = j + q;
            if (at + 16 <= i) {
                continue;
            }
            std::size_t hit = pair16(s, at, i > at ? i - at : 0, f, l);
            if (hit != kNotFound) {
                return hit;
            }
        }
        return kNotFound;
    }

    /**
     * A rough rank of how rare byte `c` is in text, higher for rarer bytes: blanks, the most
     * frequent English letters and UTF-8 continuation bytes are common, other lower-case letters
     * (but the six least frequent ones), digits and UTF-8 lead bytes less so, other bytes rare.
     * Only the speed of a search depends on it.
     */
    static constexpr int rarity(std::uint8_t c) {
        if (c == ' ' || (c >= 0x80 && c < 0xC0)) {
            return 0;
        }
        if (std::string_view("etaoinshrdlu").find(static_cast<char>(c)) != std::string_view::npos) {
            return 1;
        }
        if (std::string_view("jkqvxz").find(static_cast<char>(c)) == std::string_view::npos &&
            ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c >= 0xC0)) {
            return 2;
        }
        return kRare;
    }

    /** The rarity() of bytes rare enough to be searched for alone. */
    static constexpr int kRare = 3;

    /** For the first 64 positions of a text of at least m + 63 bytes at `s`: bit j of
     * `candidates` for a candidate at j (first and last byte matching), bit j of `cont` for a
     * continuation byte at j. */
    void masks64(const char* s, std::uint64_t& candidates, std::uint64_t& cont) const {
        static constexpr std::uint8_t kBits[16] = {1, 2, 4, 8, 16, 32, 64, 128,
                                                   1, 2, 4, 8, 16, 32, 64, 128};
        uint8x16_t bits = vld1q_u8(kBits);
        uint8x16_t f = vdupq_n_u8(first_), l = vdupq_n_u8(last_);
        int8x16_t floor = vdupq_n_s8(-64);
        uint8x16_t c[4];
        uint8x16_t k[4];
        for (std::size_t q = 0; q < 4; ++q) {
            uint8x16_t a = vld1q_u8(reinterpret_cast<const std::uint8_t*>(s + 16 * q));
            uint8x16_t b = vld1q_u8(reinterpret_cast<const std::uint8_t*>(s + 16 * q + m_ - 1));
            c[q] = vandq_u8(vandq_u8(vceqq_u8(a, f), vceqq_u8(b, l)), bits);
            k[q] = vandq_u8(vcltq_s8(vreinterpretq_s8_u8(a), floor), bits);
        }
        // Pairwise sums gather the bits of each group of eight bytes into one byte.
        auto gather = [](const uint8x16_t* v) {
            uint8x16_t p = vpaddq_u8(vpaddq_u8(v[0], v[1]), vpaddq_u8(v[2], v[3]));
            return vgetq_lane_u64(vreinterpretq_u64_u8(vpaddq_u8(p, p)), 0);
        };
        candidates = gather(c);
        cont = gather(k);
    }

    /** Whether the `inner` bytes at `s` are the pattern's bytes between its first and last: the
     * patterns of two or three bytes without a call. */
    bool middle_equal(const char* s, std::size_t inner) const {
        if (inner <= 1) {
            return inner == 0 || s[0] == p_[1];
        }
        return std::memcmp(s, p_ + 1, inner) == 0;
    }

    const char* p_;
    std::size_t m_;
    std::uint8_t first_, last_;
    /** Offset in the pattern of its rarest byte by rarity(). */
    std::size_t rare_ = 0;
    /** Whether that byte is rare enough to be searched for alone (patterns of two bytes or more).
     */
    bool rare_alone_ = false;
};

} // namespace pyst::strings
