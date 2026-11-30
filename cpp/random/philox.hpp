// SPDX-License-Identifier: MIT
/**
 * @file
 * The Philox4x64-10 block function and the words of an element (docs/design/random.md).
 */

#pragma once

#include <array>
#include <cstdint>

namespace pyst::random {

/** A 128-bit Philox key. */
using Key = std::array<std::uint64_t, 2>;

/** A 256-bit Philox counter, or one output block of four words. */
using Block = std::array<std::uint64_t, 4>;

namespace detail {

inline constexpr std::uint64_t kPhiloxM0 = 0xD2E7470EE14C6C93ULL;
inline constexpr std::uint64_t kPhiloxM1 = 0xCA5A826395121157ULL;
inline constexpr std::uint64_t kPhiloxW0 = 0x9E3779B97F4A7C15ULL;
inline constexpr std::uint64_t kPhiloxW1 = 0xBB67AE8584CAA73BULL;

/**
 * Philox4x64-10 on L independent counters at once, words kept in scalars rather than arrays so
 * that they stay in registers. With L > 1 the rounds of different counters interleave and the
 * loop is bound by the multiplier's throughput instead of the latency of one chain of rounds.
 * Always inlined: as a call, the words would pass through memory.
 */
template <int L>
[[gnu::always_inline]] inline void philox_lanes(std::uint64_t (&c0)[L], std::uint64_t (&c1)[L],
                                                std::uint64_t (&c2)[L], std::uint64_t (&c3)[L],
                                                Key k) {
    std::uint64_t k0 = k[0], k1 = k[1];
    for (int round = 0; round < 10; ++round) {
        if (round > 0) {
            k0 += kPhiloxW0;
            k1 += kPhiloxW1;
        }
        for (int l = 0; l < L; ++l) {
            unsigned __int128 p0 = static_cast<unsigned __int128>(kPhiloxM0) * c0[l];
            unsigned __int128 p1 = static_cast<unsigned __int128>(kPhiloxM1) * c2[l];
            std::uint64_t n0 = static_cast<std::uint64_t>(p1 >> 64U) ^ c1[l] ^ k0;
            std::uint64_t n2 = static_cast<std::uint64_t>(p0 >> 64U) ^ c3[l] ^ k1;
            c1[l] = static_cast<std::uint64_t>(p1);
            c3[l] = static_cast<std::uint64_t>(p0);
            c0[l] = n0;
            c2[l] = n2;
        }
    }
}

} // namespace detail

/** The Philox4x64-10 block function. */
inline Block philox(Block c, Key k) {
    std::uint64_t c0[1] = {c[0]}, c1[1] = {c[1]}, c2[1] = {c[2]}, c3[1] = {c[3]};
    detail::philox_lanes<1>(c0, c1, c2, c3, k);
    return {c0[0], c1[0], c2[0], c3[0]};
}

/**
 * Blocks `(draw, first + b, position, stream)` for b in [0, count), written as four words each
 * to out[4 b .. 4 b + 4): four counters at a time.
 */
inline void philox_blocks(Key k, std::uint64_t draw, std::uint64_t first, std::int64_t count,
                          std::uint64_t position, std::uint64_t stream, std::uint64_t* out) {
    constexpr int kLanes = 4;
    std::int64_t b = 0;
    for (; b + kLanes <= count; b += kLanes) {
        std::uint64_t c0[kLanes], c1[kLanes], c2[kLanes], c3[kLanes];
        for (int l = 0; l < kLanes; ++l) {
            c0[l] = draw;
            c1[l] = first + static_cast<std::uint64_t>(b + l);
            c2[l] = position;
            c3[l] = stream;
        }
        detail::philox_lanes<kLanes>(c0, c1, c2, c3, k);
        for (int l = 0; l < kLanes; ++l) {
            std::uint64_t* o = out + 4 * (b + l);
            o[0] = c0[l];
            o[1] = c1[l];
            o[2] = c2[l];
            o[3] = c3[l];
        }
    }
    for (; b < count; ++b) {
        Block r = philox({draw, first + static_cast<std::uint64_t>(b), position, stream}, k);
        for (int w = 0; w < 4; ++w) {
            out[4 * b + w] = r[static_cast<std::size_t>(w)];
        }
    }
}

/** Where a call draws from: the key, the call's reserved position and a stream number. */
struct Draws {
    Key key{};
    std::uint64_t position = 0;
    std::uint64_t stream = 0;

    /** Block `(draw, element, position, stream)`. */
    [[nodiscard]] Block block(std::uint64_t draw, std::uint64_t element) const {
        return philox({draw, element, position, stream}, key);
    }

    /** Word 0 of element `i` (shared blocks, four elements to a block). */
    [[nodiscard]] std::uint64_t first(std::uint64_t i) const { return block(0, i >> 2U)[i & 3U]; }

    /** Word `k >= 1` of element `i`. */
    [[nodiscard]] std::uint64_t extra(std::uint64_t i, std::uint64_t k) const {
        return block(1 + ((k - 1) >> 2U), i)[(k - 1) & 3U];
    }

    /**
     * The 32-bit word 0 of element `i` of a 32-bit output: two elements share word 0 of 64-bit
     * element i div 2, the low half for even i and the high half for odd i.
     */
    [[nodiscard]] std::uint32_t half(std::uint64_t i) const {
        return static_cast<std::uint32_t>(first(i >> 1U) >> (32U * (i & 1U)));
    }

    /** The 32-bit word `k >= 1` of element `i` of a 32-bit output: the halves of element i's
     * words 1, 2, ... in order, the low half first. */
    [[nodiscard]] std::uint32_t half_extra(std::uint64_t i, std::uint64_t k) const {
        return static_cast<std::uint32_t>(extra(i, 1 + ((k - 1) >> 1U)) >> (32U * ((k - 1) & 1U)));
    }

    /** Fill `out[0, n)` with word 0 of elements `start .. start + n`. */
    void fill_first(std::uint64_t start, std::int64_t n, std::uint64_t* out) const {
        std::int64_t k = 0;
        // Leading elements up to a block boundary, whole blocks, then the tail.
        while (k < n && ((start + static_cast<std::uint64_t>(k)) & 3U) != 0) {
            out[k] = first(start + static_cast<std::uint64_t>(k));
            ++k;
        }
        std::int64_t whole = (n - k) / 4;
        philox_blocks(key, 0, (start + static_cast<std::uint64_t>(k)) >> 2U, whole, position,
                      stream, out + k);
        k += 4 * whole;
        for (; k < n; ++k) {
            out[k] = first(start + static_cast<std::uint64_t>(k));
        }
    }
};

/** The words of one element in order: word 0, then words 1, 2, ... on demand. */
class ElementWords {
public:
    ElementWords(const Draws& d, std::uint64_t i, std::uint64_t word0)
        : draws_(d), element_(i), word0_(word0) {}

    std::uint64_t next() {
        if (k_ == 0) {
            ++k_;
            return word0_;
        }
        if (((k_ - 1) & 3U) == 0) {
            block_ = draws_.block(1 + ((k_ - 1) >> 2U), element_);
        }
        return block_[(k_++ - 1) & 3U];
    }

private:
    const Draws& draws_;
    std::uint64_t element_;
    std::uint64_t word0_;
    std::uint64_t k_ = 0;
    Block block_{};
};

/** A float64 in [0, 1): a multiple of 2^-53. */
inline double unit_double(std::uint64_t w) {
    return static_cast<double>(w >> 11U) * 0x1.0p-53;
}

/** A float64 in (0, 1]: a multiple of 2^-53. */
inline double unit_double_open_low(std::uint64_t w) {
    return static_cast<double>((w >> 11U) + 1) * 0x1.0p-53;
}

/** A float32 in [0, 1) from a 32-bit word: a multiple of 2^-24. */
inline float unit_float(std::uint32_t h) {
    return static_cast<float>(h >> 8U) * 0x1.0p-24F;
}

} // namespace pyst::random
