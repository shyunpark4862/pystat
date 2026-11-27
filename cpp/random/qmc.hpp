// SPDX-License-Identifier: MIT
/**
 * @file
 * Quasi-random point sets and their discrepancy (docs/design/random.md section 6).
 */

#pragma once

#include <cstdint>

#include "random/philox.hpp"

namespace pyst::random {

/**
 * Halton points `start .. start + n` in `dim` dimensions into `out` (row-major n x dim).
 * `draws` gives the digit permutations; null means no scrambling.
 */
void halton(std::int64_t n, std::int64_t dim, std::int64_t start, const Draws* draws, double* out);

/** Dimensions for which Sobol direction numbers exist. */
std::int64_t sobol_max_dim();

/**
 * Sobol points `start .. start + n` in `dim` dimensions into `out` (row-major n x dim), in
 * Gray-code order. `draws` gives the nested scrambling; null means no scrambling.
 */
void sobol(std::int64_t n, std::int64_t dim, std::int64_t start, const Draws* draws, double* out);

/** A Latin hypercube sample of n points in `dim` dimensions into `out` (row-major n x dim). */
void latin_hypercube(std::int64_t n, std::int64_t dim, bool centered, const Draws& draws,
                     double* out);

/** The closed-form L2 discrepancies. */
enum class Discrepancy { Centered, WrapAround, Mixture, L2Star };

/** The discrepancy of the n points `x` (row-major n x dim, inside [0, 1]^dim). */
double discrepancy(const double* x, std::int64_t n, std::int64_t dim, Discrepancy method);

} // namespace pyst::random
