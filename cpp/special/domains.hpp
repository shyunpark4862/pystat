// SPDX-License-Identifier: MIT
/**
 * @file
 * Guaranteed accuracy domains of the special functions, generated from contracts/special.toml, and
 * the per-element test that counts an element for AccuracyWarning.
 */

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace pyst::special {

/** A box of the domain: the closed interval of each of N arguments. */
template <std::size_t N>
struct Box {
    std::array<std::array<double, 2>, N> bounds;
};

inline constexpr double kInf = std::numeric_limits<double>::infinity();
inline constexpr double kNan = std::numeric_limits<double>::quiet_NaN();

/** True when the arguments lie in some box. */
template <std::size_t N, std::size_t M>
[[gnu::always_inline]] inline bool inside(const std::array<Box<N>, M>& boxes,
                                          const std::array<double, N>& args) {
    for (const Box<N>& box : boxes) {
        bool in = true;
        for (std::size_t i = 0; i < N && in; ++i) {
            in = args[i] >= box.bounds[i][0] && args[i] <= box.bounds[i][1];
        }
        if (in) {
            return true;
        }
    }
    return false;
}

/**
 * True when an element counts for AccuracyWarning: every argument is finite, the result is not
 * nan (nan marks the outside of the mathematical domain, which never warns), and the arguments lie
 * in no box. An infinite result counts like a finite one, so an overflow outside the guaranteed
 * domain warns; exact poles and limits are boxes of their own in the contract. Always inlined
 * into the kernel loops: a call per element would cost more than the test.
 */
template <std::size_t N, std::size_t M>
[[gnu::always_inline]] inline bool counts_outside(const std::array<Box<N>, M>& boxes,
                                                  const std::array<double, N>& args,
                                                  double result) {
    for (double a : args) {
        if (!std::isfinite(a)) {
            return false;
        }
    }
    return !std::isnan(result) && !inside(boxes, args);
}

/** The largest number of distinct bounds of one argument over the boxes. */
template <std::size_t N, std::size_t M>
constexpr std::size_t distinct_bounds(const std::array<Box<N>, M>& boxes) {
    std::size_t most = 0;
    for (std::size_t i = 0; i < N; ++i) {
        std::array<double, 2 * M> v{};
        for (std::size_t m = 0; m < M; ++m) {
            v[2 * m] = boxes[m].bounds[i][0];
            v[2 * m + 1] = boxes[m].bounds[i][1];
        }
        std::sort(v.begin(), v.end());
        most =
            std::max(most, static_cast<std::size_t>(std::unique(v.begin(), v.end()) - v.begin()));
    }
    return most;
}

/**
 * Membership in a union of up to 64 boxes in a fixed number of steps, for domains of many boxes.
 * Each argument falls into a cell of its distinct bounds (a bound itself, or the open interval
 * between two neighbours); each cell holds the mask of the boxes that contain it, and the
 * arguments lie in some box when the masks of their cells share a bit.
 */
template <std::size_t N, std::size_t B>
struct BoxIndex {
    /** The distinct bounds of each argument in increasing order, padded with +inf to B, a power
     * of two. */
    std::array<std::array<double, B>, N> bounds{};
    /** The boxes that hold cell c = #(bounds < v) + #(bounds <= v) of each argument. */
    std::array<std::array<std::uint64_t, 2 * B + 1>, N> masks{};
};

template <std::size_t B, std::size_t N, std::size_t M>
constexpr BoxIndex<N, B> box_index(const std::array<Box<N>, M>& boxes) {
    static_assert(M <= 64);
    BoxIndex<N, B> index;
    for (std::size_t i = 0; i < N; ++i) {
        std::array<double, 2 * M> v{};
        for (std::size_t m = 0; m < M; ++m) {
            v[2 * m] = boxes[m].bounds[i][0];
            v[2 * m + 1] = boxes[m].bounds[i][1];
        }
        std::sort(v.begin(), v.end());
        auto count = static_cast<std::size_t>(std::unique(v.begin(), v.end()) - v.begin());
        for (std::size_t j = 0; j < B; ++j) {
            index.bounds[i][j] = j < count ? v[j] : kInf;
        }
        for (std::size_t c = 0; c <= 2 * B; ++c) {
            std::uint64_t mask = 0;
            for (std::size_t m = 0; m < M; ++m) {
                double lo = boxes[m].bounds[i][0];
                double hi = boxes[m].bounds[i][1];
                // Odd cells are the bound c / 2, even cells the interval below the bound c / 2.
                bool in = c % 2 == 1
                              ? c / 2 < count && lo <= v[c / 2] && v[c / 2] <= hi
                              : c > 0 && c / 2 < count && lo <= v[c / 2 - 1] && v[c / 2] <= hi;
                mask |= in ? std::uint64_t{1} << m : 0;
            }
            index.masks[i][c] = mask;
        }
    }
    return index;
}

/** True when the finite arguments lie in some box of the index. */
template <std::size_t N, std::size_t B>
[[gnu::always_inline]] inline bool inside(const BoxIndex<N, B>& index,
                                          const std::array<double, N>& args) {
    static_assert((B & (B - 1)) == 0, "B is a power of two");
    std::uint64_t in = ~std::uint64_t{0};
    for (std::size_t i = 0; i < N; ++i) {
        // #(bounds < v) and #(bounds <= v) by branch-free binary searches.
        const double* b = index.bounds[i].data();
        double v = args[i];
        std::size_t below = 0;
        std::size_t upto = 0;
        for (std::size_t step = B / 2; step > 0; step /= 2) {
            below += b[below + step - 1] < v ? step : 0;
            upto += b[upto + step - 1] <= v ? step : 0;
        }
        below += b[below] < v ? 1 : 0;
        upto += b[upto] <= v ? 1 : 0;
        in &= index.masks[i][below + upto];
    }
    return in != 0;
}

/** counts_outside for a domain given as a BoxIndex. */
template <std::size_t N, std::size_t B>
[[gnu::always_inline]] inline bool
counts_outside(const BoxIndex<N, B>& index, const std::array<double, N>& args, double result) {
    for (double a : args) {
        if (!std::isfinite(a)) {
            return false;
        }
    }
    return !std::isnan(result) && !inside(index, args);
}

#include "special/domains.inc"

} // namespace pyst::special
