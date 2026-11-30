// SPDX-License-Identifier: MIT
/**
 * @file
 * Sampling kernels. Element i of every output depends on the draws and i only
 * (docs/design/random.md), so results do not depend on the thread count.
 */

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "array/iterate.hpp"
#include "base/thread_pool.hpp"
#include "random/philox.hpp"

namespace pyst::random {

/** Elements whose word 0 is generated together before the per-element work. */
inline constexpr std::int64_t kWordChunk = 1024;

/**
 * Run `body(i, word0)` for i in [0, n), with word0 the word 0 of element first + i of `d`, in
 * parallel blocks.
 */
template <class Body>
void each_element(const Draws& d, std::uint64_t first, std::int64_t n, Body body) {
    parallel_blocks(n, kBlockElements, [&](std::int64_t, std::int64_t begin, std::int64_t end) {
        std::array<std::uint64_t, kWordChunk> words{};
        for (std::int64_t s = begin; s < end; s += kWordChunk) {
            std::int64_t m = std::min(kWordChunk, end - s);
            d.fill_first(first + static_cast<std::uint64_t>(s), m, words.data());
            for (std::int64_t k = 0; k < m; ++k) {
                body(s + k, words[static_cast<std::size_t>(k)]);
            }
        }
    });
}

/**
 * Run `body(i, half0)` for i in [0, n), with half0 the 32-bit word 0 of element i of a 32-bit
 * output of `d` (Draws::half: two elements to a 64-bit word), in parallel blocks.
 */
template <class Body>
void each_half(const Draws& d, std::int64_t n, Body body) {
    parallel_blocks(n, kBlockElements, [&](std::int64_t, std::int64_t begin, std::int64_t end) {
        // One word more than a chunk's pairs, for a chunk that starts on an odd element.
        std::array<std::uint64_t, kWordChunk + 1> words{};
        for (std::int64_t s = begin; s < end; s += 2 * kWordChunk) {
            std::int64_t e = std::min(end, s + 2 * kWordChunk);
            std::int64_t w0 = s >> 1;
            d.fill_first(static_cast<std::uint64_t>(w0), ((e + 1) >> 1) - w0, words.data());
            for (std::int64_t i = s; i < e; ++i) {
                std::uint64_t w = words[static_cast<std::size_t>((i >> 1) - w0)];
                body(i, static_cast<std::uint32_t>(w >> (32 * (i & 1))));
            }
        }
    });
}

/** Neumaier's compensated sum of v[0 .. n) in index order. */
inline double compensated_sum(const double* v, std::size_t n) {
    double sum = 0;
    double carry = 0;
    for (std::size_t i = 0; i < n; ++i) {
        double x = v[i];
        double t = sum + x;
        carry += std::fabs(sum) >= std::fabs(x) ? (sum - t) + x : (x - t) + sum;
        sum = t;
    }
    return sum + carry;
}

/** Uniform values in [0, 1) for elements 0 .. n, as T (float64, or float32 from half words). */
template <class T>
void fill_uniform(const Draws& d, std::int64_t n, T* out);

/**
 * Integers in [low, high) for elements 0 .. n, written as T (int64, int32 or uint8; int32 from
 * half words, with bounded32);
 * `low[i * low_step]` and `high[i * high_step]` give element i's bounds (steps are 0 or 1). The
 * caller checks that low < high everywhere and that the values fit in T.
 */
template <class T>
void fill_integers(const Draws& d, std::int64_t n, const std::int64_t* low, std::int64_t low_step,
                   const std::int64_t* high, std::int64_t high_step, T* out);

/** An unbiased integer in [0, range) for element i whose word 0 is `word0` (range >= 1). */
std::uint64_t bounded(const Draws& d, std::uint64_t i, std::uint64_t word0, std::uint64_t range);

/**
 * An unbiased integer in [0, range) for element i of a 32-bit output whose 32-bit word 0 is
 * `half0` (1 <= range <= 2^32): Lemire's method on 32-bit words, further words from
 * Draws::half_extra.
 */
std::uint32_t bounded32(const Draws& d, std::uint64_t i, std::uint32_t half0, std::uint64_t range);

/** The order of elements start .. start + n by their random keys: out[k] in [0, n). */
void random_order(const Draws& d, std::uint64_t start, std::int64_t n, std::int64_t* out);

/**
 * Shuffle `lanes` consecutive lanes of n items of `size` bytes from `src` into `dst` (which do
 * not overlap): lane l is put in the order random_order(d, l * n, n) gives. Short lanes are
 * ordered in parallel, each on one thread; long ones one after the other, each in parallel.
 */
void shuffle_lanes(const Draws& d, std::int64_t lanes, std::int64_t n, std::int64_t size,
                   const char* src, char* dst);

/** A uniform ordered sample of k of the n items 0 .. n, without replacement. */
void random_order_prefix(const Draws& d, std::int64_t n, std::int64_t k, std::int64_t* out);

/**
 * The first k indices in the order of the keys E_j / p_j (E_j standard exponential): a weighted
 * draw without replacement. The caller checks that at least k weights are positive.
 */
void weighted_order_prefix(const Draws& d, const double* p, std::int64_t n, std::int64_t k,
                           std::int64_t* out);

/** Walker's alias table of the probabilities p[0 .. n). */
struct AliasTable {
    std::vector<std::uint64_t> threshold; ///< Column kept when the low word is below this.
    std::vector<std::int64_t> alias;      ///< Column taken otherwise.
};

/** The alias table of `p`, which the caller has checked and normalized. */
AliasTable alias_table(const double* p, std::int64_t n);

/** Draws from an alias table for elements 0 .. count. */
void fill_alias(const Draws& d, const AliasTable& table, std::int64_t count, std::int64_t* out);

/** A standard normal value from the words of one element (ziggurat). */
double standard_normal(ElementWords& words);

/** A standard exponential value from the words of one element (ziggurat). */
double standard_exponential(ElementWords& words);

/** A gamma value with the given shape (> 0) and scale 1 from the words of one element. */
double standard_gamma(ElementWords& words, double shape);

/** Standard normal values for elements 0 .. n. */
void fill_normal(const Draws& d, std::int64_t n, double* out);

/** Standard exponential values for elements 0 .. n. */
void fill_exponential(const Draws& d, std::int64_t n, double* out);

/** Gamma values with the given shape and scale 1 for elements 0 .. n. */
void fill_gamma(const Draws& d, double shape, std::int64_t n, double* out);

} // namespace pyst::random
