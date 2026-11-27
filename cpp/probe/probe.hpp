// SPDX-License-Identifier: MIT
/**
 * @file
 * Declarations of the infrastructure probe kernel.
 */

#pragma once

#include <cstdint>

namespace pyst::probe {

/**
 * Evaluate the error function with the platform's libm.
 *
 * @param x  Argument.
 * @return   erf(x).
 */
double erf(double x);

} // namespace pyst::probe

namespace pyst::probe {

/**
 * Sum the values sin(i) for i in [0, n) in blocks of `block` values with parallel_for, combining
 * the block sums in index order. The result must not depend on the thread count.
 */
double parallel_sum(std::int64_t n, std::int64_t block);

/** Run a parallel loop in which block `failing` throws ValueError. */
void parallel_raise(std::int64_t n_blocks, std::int64_t failing);

} // namespace pyst::probe
