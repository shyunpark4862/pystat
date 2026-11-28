// SPDX-License-Identifier: MIT
/**
 * @file
 * Guaranteed accuracy domains of the special functions, generated from contracts/special.toml, and
 * the per-element test that counts an element for AccuracyWarning.
 */

#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>

namespace pyst::special {

/** A box of the domain: the closed interval of each of N arguments. */
template <std::size_t N>
struct Box {
    std::array<std::array<double, 2>, N> bounds;
};

inline constexpr double kInf = std::numeric_limits<double>::infinity();

/** True when the arguments lie in some box. */
template <std::size_t N, std::size_t M>
bool inside(const std::array<Box<N>, M>& boxes, const std::array<double, N>& args) {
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
 * domain warns; exact poles and limits are boxes of their own in the contract.
 */
template <std::size_t N, std::size_t M>
bool counts_outside(const std::array<Box<N>, M>& boxes, const std::array<double, N>& args,
                    double result) {
    for (double a : args) {
        if (!std::isfinite(a)) {
            return false;
        }
    }
    return !std::isnan(result) && !inside(boxes, args);
}

#include "special/domains.inc"

} // namespace pyst::special
