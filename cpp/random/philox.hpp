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

/** The Philox4x64-10 block function. */
inline Block philox(Block c, Key k) {
    constexpr std::uint64_t kM0 = 0xD2E7470EE14C6C93ULL;
    constexpr std::uint64_t kM1 = 0xCA5A826395121157ULL;
    constexpr std::uint64_t kW0 = 0x9E3779B97F4A7C15ULL;
    constexpr std::uint64_t kW1 = 0xBB67AE8584CAA73BULL;
    for (int round = 0; round < 10; ++round) {
        if (round > 0) {
            k[0] += kW0;
            k[1] += kW1;
        }
        unsigned __int128 p0 = static_cast<unsigned __int128>(kM0) * c[0];
        unsigned __int128 p1 = static_cast<unsigned __int128>(kM1) * c[2];
        auto hi0 = static_cast<std::uint64_t>(p0 >> 64U);
        auto lo0 = static_cast<std::uint64_t>(p0);
        auto hi1 = static_cast<std::uint64_t>(p1 >> 64U);
        auto lo1 = static_cast<std::uint64_t>(p1);
        c = {hi1 ^ c[1] ^ k[0], lo1, hi0 ^ c[3] ^ k[1], lo0};
    }
    return c;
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

    /** Fill `out[0, n)` with word 0 of elements `start .. start + n`. */
    void fill_first(std::uint64_t start, std::int64_t n, std::uint64_t* out) const {
        std::int64_t k = 0;
        // Leading elements up to a block boundary, whole blocks, then the tail.
        while (k < n && ((start + static_cast<std::uint64_t>(k)) & 3U) != 0) {
            out[k] = first(start + static_cast<std::uint64_t>(k));
            ++k;
        }
        for (; k + 4 <= n; k += 4) {
            Block b = block(0, (start + static_cast<std::uint64_t>(k)) >> 2U);
            out[k] = b[0];
            out[k + 1] = b[1];
            out[k + 2] = b[2];
            out[k + 3] = b[3];
        }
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

/** A float32 in [0, 1): a multiple of 2^-24. */
inline float unit_float(std::uint64_t w) {
    return static_cast<float>(w >> 40U) * 0x1.0p-24F;
}

} // namespace pyst::random
