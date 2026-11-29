// SPDX-License-Identifier: MIT
/**
 * @file
 * Sampling kernels. Element i of every output depends on the draws and i only
 * (docs/design/random.md), so results do not depend on the thread count.
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "array/iterate.hpp"
#include "base/thread_pool.hpp"
#include "random/philox.hpp"

namespace pyst::random {

/** Run `body(begin, end)` over [0, n) in fixed blocks, in parallel when n is large. */
template <class Body>
void for_blocks(std::int64_t n, Body body) {
    if (n < kSerialElements) {
        body(std::int64_t{0}, n);
        return;
    }
    std::int64_t blocks = (n + kBlockElements - 1) / kBlockElements;
    parallel_for(blocks, [&](std::int64_t b) {
        body(b * kBlockElements, std::min(n, (b + 1) * kBlockElements));
    });
}

/** Uniform float64 values in [0, 1) for elements 0 .. n. */
void fill_uniform(const Draws& d, std::int64_t n, double* out);

/** Uniform float32 values in [0, 1) for elements 0 .. n. */
void fill_uniform(const Draws& d, std::int64_t n, float* out);

/**
 * Integers in [low, high) for elements 0 .. n, written as T (int64, int32 or uint8);
 * `low[i * low_step]` and `high[i * high_step]` give element i's bounds (steps are 0 or 1). The
 * caller checks that low < high everywhere and that the values fit in T.
 */
template <class T>
void fill_integers(const Draws& d, std::int64_t n, const std::int64_t* low, std::int64_t low_step,
                   const std::int64_t* high, std::int64_t high_step, T* out);

/** An unbiased integer in [0, range) for element i whose word 0 is `word0` (range >= 1). */
std::uint64_t bounded(const Draws& d, std::uint64_t i, std::uint64_t word0, std::uint64_t range);

/** The order of elements start .. start + n by their random keys: out[k] in [0, n). */
void random_order(const Draws& d, std::uint64_t start, std::int64_t n, std::int64_t* out);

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
