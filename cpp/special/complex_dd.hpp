// SPDX-License-Identifier: MIT
/**
 * @file
 * The complex exponential and logarithm with double-double parts (base/double_double.hpp).
 */

#pragma once

#include "base/double_double.hpp"
#include "special/double_double.hpp"

namespace pyst::special {

/** exp(z) = m 2^e: the modulus is carried as a binary exponent so that it never overflows
 * (detail::exp_split for the real part). */
ComplexDd exp_split(ComplexDd z, int& e);

/** The principal logarithm of z != 0. */
ComplexDd log_cdd(ComplexDd z);

} // namespace pyst::special
