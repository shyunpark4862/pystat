// SPDX-License-Identifier: MIT
/**
 * @file
 * Guaranteed accuracy domains of the special functions, generated from contracts/special.toml.
 */

#pragma once

#include <array>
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

#include "special/domains.inc"

} // namespace pyst::special
